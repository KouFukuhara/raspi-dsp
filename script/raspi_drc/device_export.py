"""Read-only export of a saved design to DDRC-24 and Dirac Live files."""
import csv
from datetime import date
from io import BytesIO, StringIO
import math
import struct
import time
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.signal import butter, sosfreqz

from . import hat_profile
from .crossover import sections
from .filters import validate_peq
from .input_design import SIDES, sos_for_peq
from .measurement_model import electrical_response
from .model import band, fingerprint, number

RATE = 48000
CURTAINS = (71, 16000)  # Historical stereo design window, editable for the exported target.
IDENTITY = (1., 0., 0., 0., 0.)


def decimal(value):
    return str(int(value)) if float(value).is_integer() else str(float(value))


def targetcurve(report, title, limits):
    """Only a target. Never substitute PEQ values or the curve currently open in the editor."""
    points = report.get('target_points')
    if not isinstance(points, list) or not 2 <= len(points) <= 1024:
        raise ValueError('この結果にはターゲットの制御点がありません')
    checked = []
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError('ターゲット制御点が不正です')
        hz = number(point[0], 0, RATE/2, '周波数')
        gain = number(point[1], -120, 120, '目標レベル')
        if checked and hz <= checked[-1][0]:
            raise ValueError('ターゲット周波数は昇順が必要です')
        checked.append((hz, gain))
    if checked[0][0] > 0:
        checked.insert(0, (0, checked[0][1]))
    if checked[-1][0] < RATE/2:
        checked.append((RATE/2, checked[-1][1]))
    low, high = band(limits, 1, RATE/2, 'Dirac Live補正範囲')
    lines = ['NAME', title, 'DEVICENAME', 'DDRC-24', 'BREAKPOINTS']
    lines.extend(f'{hz:.12g} {gain:.12g}' for hz, gain in checked)
    lines.extend(['LOWLIMITHZ', f'{low:.12g}', 'HIGHLIMITHZ', f'{high:.12g}', ''])
    return '\n'.join(lines).encode('ascii')


def _bank(sos, count):
    if len(sos) > count:
        raise ValueError(f'DDRC-24の係数上限（{count}段）を超えています。省略せず出力を中止しました')
    result = []
    for b0, b1, b2, a0, a1, a2 in sos:
        # miniDSP stores feedback with the opposite sign to scipy SOS.
        coeff = np.array([b0, b1, b2, -a1, -a2])/a0
        packed = coeff.astype(np.float32)
        if not np.isfinite(packed).all() or max(abs(np.roots([1., -packed[3], -packed[4]]))) >= 1:
            raise ValueError('単精度で不安定なフィルターは出力できません')
        result.append(tuple(map(float, coeff)))
    return result + [IDENTITY] * (count-len(result))


def _basic(order, hz, kind):
    # Device Console stores each Butterworth section with unit passband gain.
    sos = butter(order, hz, btype=kind, fs=RATE, output='sos')
    sign = 1 if kind == 'lowpass' else -1
    axis = np.array([1, sign, 1])
    sos[:, :3] *= ((sos[:, 3:] @ axis)/(sos[:, :3] @ axis))[:, None]
    return _bank(sos, 4)


def _xover(row):
    lo, hi = row['protection']
    basic = _basic(row['order'], hi, 'lowpass') + _basic(row['order'], lo, 'highpass')
    bank = [s for s in basic + row['extra'] if s != IDENTITY]
    if len(bank) > 8:
        raise ValueError('保護と追加クロスの合計がDDRC-24の8段を超えます')
    return bank + [IDENTITY] * (8-len(bank))


def _check_transfer(native, outputs):
    """Compare linear IIR paths with the archived CamillaDSP configuration."""
    if native['devices']['samplerate'] != RATE:
        raise ValueError('DSPのサンプルレートが異なります')
    mapping = {m['dest']+1: m['sources'] for m in native['mixers']['routing']['mapping']
               if not m.get('mute') and m['sources']}
    if set(mapping) != set(outputs):
        raise ValueError('保存した出力割当が一致しません')
    # Inputs are logical L/R in the manifest. On RCA the physical ADC indices
    # may be non-contiguous. The compiler emits sources in L, R order.
    inputs = {}
    for ch, row in outputs.items():
        active = [i for i, gain in enumerate(row['route']) if gain]
        if len(active) != len(mapping[ch]):
            raise ValueError('ミキサーの入力数が一致しません')
        for side, source in zip(active, mapping[ch]):
            index = source['channel']+1
            if (inputs.setdefault(side, index) != index or source.get('mute') or source.get('inverted')
                    or source['scale'] != 'linear' or source['gain'] != row['route'][side]):
                raise ValueError('ミキサーの入力設定が一致しません')
    if len(set(inputs.values())) != len(inputs):
        raise ValueError('左右の入力割当が重複しています')
    frequencies = np.geomspace(10, 22000, 256)
    for ch, row in outputs.items():
        if row['fir']:
            continue  # Explicitly labeled, partial IIR export in the ZIP only.
        sos = [[b0,b1,b2,1,-a1,-a2] for b0,b1,b2,a1,a2 in _xover(row)+row['peq_bank']]
        transfer = sosfreqz(sos, worN=frequencies, fs=RATE)[1]
        transfer *= row['polarity']*10**(row['gain']/20)*np.exp(-2j*np.pi*frequencies*row['delay']/RATE)
        for side, index in inputs.items():
            expected = electrical_response(native, ch, frequencies, input_channel=index)
            if not np.allclose(transfer*row['route'][side], expected, rtol=1e-7, atol=1e-10):
                raise ValueError(f'OUT{ch} の書き出し係数と元のDSP構成が一致しません')


def _biquad_file(bank):
    lines = []
    for i, values in enumerate(bank, 1):
        lines.append(f'biquad{i}')
        lines.extend(k+'='+decimal(v) for k, v in zip(('b0','b1','b2','a1','a2'), values))
    return (',\n'.join(lines)+'\n').encode('ascii')


def _outputs(report, manifest):
    inputs = manifest.get('input_eq') or {}
    if inputs != (report.get('selected_input_eq') or {}) or set(inputs)-set(SIDES):
        raise ValueError('入力EQと設計結果が一致しません')
    result = {}
    for row in manifest['outputs']:
        if row['muted'] is True:
            continue
        ch, key = row['physical_channel'], row['id']
        if type(ch) is not int or not 1 <= ch <= 4 or ch in result or row['muted'] is not False:
            raise ValueError('DDRC-24の対象は物理出力1～4です。自動で出力を詰め替えることはできません')
        band(row['protection_hz'], 1, RATE/2-1, '保護帯域')
        if type(row['order']) is not int or row['order'] not in (2, 4, 6, 8):
            raise ValueError('保護フィルター次数が不正です')
        route = row['route']
        if len(route) != 2 or not any(route):
            raise ValueError('ステレオ入力の割当が必要です')
        sources = []
        for side, weight in zip(SIDES, route):
            number(weight, 0, 1, 'ミキサー係数')
            if weight:
                number(20*math.log10(weight), -72, 0, 'ミキサーゲイン')
                sources.append(inputs.get(side, {}))
        if any(x != sources[0] for x in sources):
            raise ValueError('異なる左右入力EQを加算する出力はDDRC-24の出力EQに移せません')
        if row.get('peq', []) != report.get('selected_filters', {}).get(key, []):
            raise ValueError('保存した出力PEQと設計結果が一致しません')
        filters = sources[0].get('peq', []) + row.get('peq', [])
        peq = validate_peq(filters, RATE, dict(max_filters=10, frequency_hz=[1, RATE/2-1],
                            gain_db=[-24, 0], q=[.1, 50], max_total_cut_db=60))
        polarity = row.get('polarity', 1)
        delay = row.get('delay_samples', 0)
        if type(polarity) is not int or polarity not in (-1, 1) or type(delay) is not int or delay < 0:
            raise ValueError('極性または遅延が不正です')
        if report.get('selected_delays', {}).get(key, 0) != delay:
            raise ValueError('保存した遅延と設計結果が一致しません')
        gain = number(row['headroom_gain_db'], -72, 0, 'ヘッドルーム')
        gain += number(row.get('trim_db', 0), -12, 0, 'トリム')
        number(gain, -72, 0, '出力ゲイン')
        fir = bool(row.get('fir_taps') or report.get('selected_firs', {}).get(key) or sources[0].get('fir'))
        result[ch] = dict(route=route, delay=delay, polarity=polarity, gain=gain, peq=peq,
                          peq_bank=_bank(sos_for_peq(peq, RATE), 10), fir=fir,
                          order=row['order'], protection=row['protection_hz'],
                          extra=_bank(sections(row, RATE), 8) if row.get('crossover') else [])
    if not result:
        raise ValueError('有効出力がありません')
    return result


def _item(root, name, address, value=0, integer=False):
    item = ET.SubElement(root, 'item', name=name, addr=str(address))
    ET.SubElement(item, 'dec').text = decimal(value)
    ET.SubElement(item, 'hex').text = struct.pack('>I' if integer else '>f', value).hex()


def _filter(root, name, address, bank, kind, freq, q=0, boost=0, bypass=False):
    item = ET.SubElement(root, 'filter', name=name, addr=str(address))
    for key, value in [('freq',decimal(freq)), ('q',decimal(q)), ('boost',decimal(boost)),
                       ('type',kind), ('bypass',str(int(bypass)))]:
        ET.SubElement(item, key).text = value
    values = [x for section in bank for x in section]
    ET.SubElement(item, 'dec').text = ','.join(map(decimal, values))
    ET.SubElement(item, 'hex').text = ','.join(struct.pack('>f', x).hex() for x in values)


def _xml(outputs):
    """DDRC-24 preset schema observed in four Device Console 1.2.5 exports."""
    root = ET.Element('setting', version='1.2.5', defn='2.0')
    now = time.time_ns()
    ET.SubElement(root, 'timestamp').text = str(now//10**9)
    ET.SubElement(root, 'lastsaved').text = str(now//10**6)
    ET.SubElement(root, 'dspversion').text = '101'
    for key, count in [('Dirac', 2), ('Output', 4)]:
        for i in range(1, count+1):
            ET.SubElement(root, 'label', name=f'{key}{i}', text=f'{key} {i}')
    for status in (True, False):
        for i in range(2):
            for j in range(4):
                weight = outputs.get(j+1, {}).get('route', [0,0])[i]
                key = f'Mixer_{i}_{j}'
                if status:
                    _item(root, key+'_status', 4*i+j, 2 if weight else 1, True)
                else:
                    _item(root, key, 8+4*i+j, 20*math.log10(weight) if weight else 0)
    address = 16
    for key, count in [('D_In',2), ('D_Out',2), ('Mixer',4), ('Comp',4), ('Out',4)]:
        for i in range(1,count+1):
            _item(root, f'Meter_{key}_{i}', address)
            address += 1
    for ch in range(1,5):
        row = outputs.get(ch)
        base = 32+104*(ch-1)
        _item(root, f'DGain_{ch}_0_status', base, 2, True)
        _item(root, f'COMP_{ch}_0_status', base+1, 3, True)
        _item(root, f'DGain_{ch}_0', base+2, row['gain'] if row else -72)
        for i, (key, value) in enumerate([('threshold',-30), ('gain',0), ('ratio',4),
                                         ('knee',20), ('atime',40), ('rtime',100)]):
            _item(root, f'COMP_{ch}_0_{key}', base+3+i, value)
        _item(root, f'Delay_{ch}_0', base+9, 0, True)
        for i in (0,1,2):
            _item(root, f'Meter_{ch}_{i}', base+10+i)
        _item(root, f'polarity_out_{ch}_0', base+13, int(bool(row and row['polarity']==-1)), True)
    for ch in range(1,5):
        row = outputs.get(ch)
        base = 32+104*(ch-1)
        for i in range(10):
            used = row and i < len(row['peq'])
            peq = row['peq'][i] if used else dict(frequency_hz=20*2**i, q=.707, gain_db=0)
            _filter(root, f'PEQ_{ch}_{i+1}', base+14+5*i,
                    [row['peq_bank'][i] if used else IDENTITY], 'PK',
                    peq['frequency_hz'], peq['q'], peq['gain_db'], not used)
        for i, (direction, tag) in enumerate([('lowpass','LPF'),('highpass','HPF')]):
            freq = row['protection'][1-i] if row else 10
            order = row['order'] if row else 4
            _filter(root, f'BPF_{ch}_{1+4*i}', base+64+20*i, _basic(order, freq, direction),
                    f'BW{tag}_{order}', freq, bypass=not row)
    ET.SubElement(root, 'link').text = ''
    ET.indent(root, space='  ')
    return b'<?xml version="1.0"?>\n'+ET.tostring(root, encoding='utf-8')+b'\n'


def _limitations(outputs):
    reasons = []
    if any(row['extra'] for row in outputs.values()):
        reasons.append('保護フィルターと追加クロスの直列接続はXoverのAdvanced係数で移してください。')
    if any(row['delay'] for row in outputs.values()):
        reasons.append('非ゼロ遅延のXML保存単位は未確認です。settings.csvのms値を入力してください。')
    if any(row['fir'] for row in outputs.values()):
        reasons.append('FIRは移行対象外です。係数ファイルにはIIR成分だけを収録しています。')
    return reasons


def _archive(outputs, title):
    stream = BytesIO()
    notes = _limitations(outputs)
    instructions = [
        'DDRC-24 / 48 kHz　'+title,
        '検証用の書き出しです。実機から切り離したDevice Consoleで確認してください。',
        '既存プリセットを退避し、アンプを切り離して配線・保護帯域・ゲインを確認してください。',
        'CamillaDSPの最終リミッター、入力制限、Dirac Liveの補正は含まれません。',
        '安全な音量と機器側の保護は別途設定してください。未使用出力は無接続にしてください。',
        *notes,
        'XMLがある場合はプリセットのIMPORTで読み込みます。係数の重複適用は不要です。',
        '個別に移す場合はsettings.csvの経路・ゲイン・極性・遅延を設定してください。',
        'route_L/Rは線形倍率（0は切断）、gain_dbはヘッドルームと出力トリムの合計です。',
        'OUTごとにXoverのAdvancedへxover.txtを貼り付け、PEQのLOAD BIQUADS FILEでpeq.txtを読み込みます。',
        '各ファイルは未使用段も含む全段を置き換えます。出力ごとにリンクとバイパスの状態を確認してください。',
        'Dirac Liveで再測定する際は、既存の補正EQとの重複やカーテンの範囲を確認してください。',
    ]
    table = StringIO()
    csv_out = csv.writer(table)
    csv_out.writerow(['OUT','route_L','route_R','gain_db','polarity','delay_samples','delay_ms','HPF_Hz','LPF_Hz','FIR_excluded'])
    with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('README.txt', '\n'.join(instructions)+'\n')
        if not notes:
            archive.writestr(title+'.xml', _xml(outputs))
        for ch, row in sorted(outputs.items()):
            lo, hi = row['protection']
            csv_out.writerow([ch, *row['route'], row['gain'], row['polarity'], row['delay'],
                              f"{row['delay']*1000/RATE:.6f}", lo, hi, row['fir']])
            archive.writestr(f'OUT{ch}-xover.txt', _biquad_file(_xover(row)))
            archive.writestr(f'OUT{ch}-peq.txt', _biquad_file(row['peq_bank']))
        archive.writestr('settings.csv', table.getvalue())
    return stream.getvalue()


def download(params):
    if (set(params)-{'id','format','low','high'} or any(len(v) != 1 for v in params.values())
            or 'id' not in params or 'format' not in params):
        raise ValueError('書き出し条件が不正です')
    kind = params['format'][0]
    if kind not in ('xml','dirac','zip') or (kind != 'dirac' and len(params) != 2):
        raise ValueError('書き出し形式が不正です')
    folder = hat_profile.directory(params['id'][0])
    report = hat_profile.read(folder/'report.json')
    if report.get('diagnostic_only'):
        raise ValueError('診断単独の結果は対象外です')
    manifest = hat_profile.read(folder/'manifest.json') if (folder/'manifest.json').is_file() else {}
    created = manifest.get('created_date') or report.get('created_date')
    stamp = date.fromisoformat(created) if created else date.fromtimestamp((folder/'report.json').stat().st_mtime)
    title = f'raspi-dsp-{stamp}-{folder.name[:8]}'
    if kind == 'dirac':
        limits = [float(params.get(k, [v])[0]) for k,v in zip(('low','high'), CURTAINS)]
        return title+'.targetcurve', 'application/octet-stream', targetcurve(report, title, limits)
    if not manifest or manifest.get('sample_rate') != RATE or manifest.get('source') not in ('rca','airplay'):
        raise ValueError('DDRC-24には保存済みの48 kHz再生用設計が必要です')
    native = hat_profile.read(folder/'candidate.json')
    if (report.get('measurement_only') or not (report.get('complete') or report.get('provisional'))
            or not manifest.get('settings_hash') or report.get('settings_hash') != manifest['settings_hash']
            or manifest.get('configuration_hash') != fingerprint(native)):
        raise ValueError('再生用候補と設計条件の整合を確認できません')
    outputs = _outputs(report, manifest)
    _check_transfer(native, outputs)
    if kind == 'xml':
        reasons = _limitations(outputs)
        if reasons:
            raise ValueError(' '.join(reasons)+' 係数ZIPをご利用ください。')
        return title+'.xml', 'application/xml', _xml(outputs)
    return title+'.zip', 'application/zip', _archive(outputs, title)
