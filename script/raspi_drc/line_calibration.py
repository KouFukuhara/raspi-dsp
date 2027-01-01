"""Display-only, pair-specific calibration of completed HAT electrical diagnostics.

No measurement worker, DSP, optimizer or playback configuration consumes these files.
"""
from datetime import date
import math

import numpy as np

from . import diagnostics, hat_profile as hp
from .model import atomic_json, fingerprint
from .usb_level_check import require

PAIRS = diagnostics.LOOPBACK_PORTS
REFERENCE_HZ = 500
SNAPSHOT = 'line-references.json'
INVALID = (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError, StopIteration)


def _pair(data):
    output = data['output']
    require(data['mode'] == 'loopback' and output in PAIRS and
            data['input_channel'] == PAIRS[output], '専用の電気測定を選択してください')
    return output


def _path(output):
    require(output in PAIRS, '校正端子が不正です')
    return hp.RUNS_DIR/'electrical_calibration'/(output+'.json')


def _route(config, data, native):
    from .measurement_model import electrical_response
    output = _pair(data)
    hw = config['hat_workflow']
    row = next(r for r in diagnostics.loopback_config(config, output)['outputs'] if r['id']==output)
    devices = native['devices']
    require(devices['samplerate']==config['sample_rate'] and
            devices['playback']['device']==hw['playback_device'] and
            devices['capture']['device']==hw['measurement_capture_device'] and
            devices['playback']['channels']==config['physical_outputs'], '電気測定の機器構成不一致')
    gain = float(abs(electrical_response(native,PAIRS[output],[REFERENCE_HZ],input_channel=1)[0]))
    require(math.isfinite(gain) and gain>0, '測定用DSPの基準レベル不正')
    return dict(output=output, input_channel=data['input_channel'], sample_rate=config['sample_rate'],
                reference_gain_db=round(20*math.log10(gain),6),
                inputs=config['physical_inputs'], outputs=config['physical_outputs'],
                device=hw['playback_device'], capture=hw['measurement_capture_device'],
                source=hw['measurement_playback_device'], repeats=config['measurement']['repeats'],
                format=devices['playback']['format'], limit_dbfs=row['measurement_max_dbfs'],
                band=row['measurement_hz'], protection=row['protection_hz'], order=row['order'],
                settings={k:v for k,v in data['settings'].items() if k != 'auto'})


def _relative(f, y):
    # Only interpolate the 500 Hz anchor between adjacent 1/120 octave bins.
    k = int(np.searchsorted(f, REFERENCE_HZ))
    if k < len(f) and f[k] == REFERENCE_HZ:
        return y-y[k]
    require(0 < k < len(f) and f[k]/f[k-1] < 1.01, '500 Hz付近の有効測定が不足しています')
    return y-np.interp(REFERENCE_HZ, f, y)


def _sweep(level, cfg, route):
    require(level['valid'] is True and math.isfinite(level['input_dbfs'])
            and math.isfinite(level['snr_db']), '無効な測定段階です')
    require(level['snr_db']>=cfg['quality']['snr_db'] and math.isfinite(level['output_peak_dbfs'])
            and level['output_peak_dbfs']<=route['limit_dbfs'], '測定のSNRまたは出力上限を確認してください')
    f, measured, path, dsp = (np.asarray(level[k],dtype=float) for k in
                             ('frequency_hz','response_db','electrical_response_db','dsp_response_db'))
    require(f.ndim==1 and 3<=len(f)<=1201 and all(a.shape==f.shape and np.isfinite(a).all()
            for a in (f,measured,path,dsp)) and (np.diff(f)>0).all() and f[0]>=20 and f[-1]<=20000
            and np.allclose(measured-dsp,path,rtol=0,atol=1e-6), '電気測定の周波数・振幅データ不正')
    return f, measured, path


def _tones(data):
    result = {}
    for row in data.get('thd',[]):
        if not all(row.get(k) is True for k in ('valid','path_confirmed','diagnostic_qualified')):
            continue
        f = row['frequency_hz']
        if f in data['settings']['frequencies_hz'] and row['input_dbfs']==data['input_dbfs']:
            value = row['fundamental_rms_dbfs']-row['input_dbfs']
            require(math.isfinite(value) and f not in result, '単音の測定値不正')
            result[f] = value
    return result


def _reference(run_id, output):
    from .measurement_model import electrical_response
    root = hp.directory(run_id)
    report = hp.read(root/'report.json')
    conditions = hp.read(root/'conditions.json')
    cfg = conditions['config']
    require(report.get('diagnostic_only') is True and report.get('complete') is True
            and report.get('simulated') is False and not (root/'failure.json').exists()
            and hp.read(root/'resolution.json')['state']=='restored'
            and fingerprint(cfg)==conditions['settings_hash']==report['settings_hash'],
            '正常終了・復元済みの単独電気測定を選択してください')
    data = report['diagnostics']
    require(_pair(data)==output==_pair(conditions['options']['diagnostic_request']),
            '測定と基準の端子が一致しません')
    native = hp.read(root/'diagnostic-configuration.json')
    route = _route(cfg,data,native)
    levels = []
    for row in data['levels']:
        f, _, path = _sweep(row,cfg,route)
        levels.append(dict(input_dbfs=row['input_dbfs'],frequency_hz=f.tolist(),
                           path_db=_relative(f,path).tolist()))
    require(len(levels)==data['settings']['levels']>=2 and levels[0]['input_dbfs']==data['input_dbfs']
            and len({v['input_dbfs'] for v in levels})==len(levels),
            '校正には全段階の有効な測定が必要です')
    tones = _tones(data)
    points = []
    if REFERENCE_HZ in tones:
        freq = np.array(sorted(tones))
        response = electrical_response(native,PAIRS[output],freq,input_channel=1)
        require(np.isfinite(response).all() and (abs(response)>0).all(),'測定用DSPの応答不正')
        path = np.array([tones[f] for f in freq])-20*np.log10(abs(response))
        points = [dict(hz=int(f),path_db=float(v)) for f,v in zip(freq,_relative(freq,path))]
    return dict(schema_version=1,source_run=run_id,created_date=hp.read(root/'diagnostic-summary.json')['created_date'],
                registered_date=date.today().isoformat(),route=route,input_dbfs=data['input_dbfs'],
                levels=levels,tones=points)


def _unpack(record,output):
    profile=record['profile']
    require(profile['schema_version']==1 and profile['route']['output']==output and
            profile['route']['input_channel']==PAIRS[output] and fingerprint(profile)==record['revision'],
            '電気校正基準の整合性不良')
    return profile


def status():
    result={}
    for output in PAIRS:
        path=_path(output)
        try:
            if not path.exists():
                continue
            saved=hp.read(path)
            p=_unpack(saved,output)
            result[output]=dict(revision=saved['revision'],source_run=p['source_run'],
                                created_date=p['created_date'],sample_rate=p['route']['sample_rate'])
        except INVALID:
            result[output]=dict(revision='invalid',error='基準ファイルが不正です。解除または再登録してください')
    return result


def update(body):
    output=body['output']
    path=_path(output)
    current=status().get(output,{})
    require(body.get('confirmed') is True and body.get('revision')==current.get('revision'),
            '登録内容が変更されました。画面を更新してください')
    if body['action']=='register':
        try:
            profile=_reference(body['id'],output)
        except ValueError:
            raise
        except INVALID as error:
            raise ValueError('基準測定の保存内容が不足しています') from error
        atomic_json(path,dict(profile=profile,revision=fingerprint(profile)))
    elif body['action']=='clear':
        require(bool(current),'登録された基準がありません')
        path.unlink()
    else:
        raise ValueError('電気校正の操作が不正です')
    return status()


def snapshot(selections,outputs):
    """Freeze only the reference versions confirmed for this particular connection."""
    require(isinstance(selections,dict) and set(selections)<=set(outputs)<=set(PAIRS),
            '選択した電気測定と校正端子が一致しません')
    records={}
    for output,revision in selections.items():
        record=hp.read(_path(output))
        _unpack(record,output)
        require(record['revision']==revision,'電気校正基準が変更されました。再確認してください')
        records[output]=record
    return records


def _compare(cfg, data, ref, run_id, native):
    require(ref['source_run']!=run_id,'基準自身には適用できません')
    require(_route(cfg,data,native)==ref['route'],'機器・レート・測定条件が異なります')
    require(ref['input_dbfs']==data['input_dbfs'],'測定レベルが異なります')
    rows = []
    for row in data['levels']:
        if row.get('valid') is not True:
            continue
        baseline = next((b for b in ref['levels'] if b['input_dbfs']==row['input_dbfs']),None)
        require(baseline is not None,'音量段階が一致しません')
        f, raw, _ = _sweep(row,cfg,ref['route'])
        common, i, j = np.intersect1d(f,baseline['frequency_hz'],return_indices=True)
        require(len(common)>=3,'共通の有効帯域がありません')
        measured = _relative(common,raw[i])
        corrected = measured-np.asarray(baseline['path_db'])[j]
        require(np.isfinite(corrected).all(),'校正結果が不正です')
        rows.append(dict(input_dbfs=row['input_dbfs'],frequency_hz=common.tolist(),
                         raw_db=measured.tolist(),calibrated_db=corrected.tolist()))
    require(len(data['levels'])==len(rows)==len(ref['levels'])==len({r['input_dbfs'] for r in rows}),
            '全段階の有効な測定が必要です')
    tones=_tones(data)
    points=[]
    for point in ref['tones']:
        f=point['hz']
        if REFERENCE_HZ in tones and f in tones:
            raw=tones[f]-tones[REFERENCE_HZ]
            points.append(dict(hz=f,raw_db=raw,calibrated_db=raw-point['path_db']))
    return dict(applied=True,source_run=ref['source_run'],created_date=ref['created_date'],
                reference_hz=REFERENCE_HZ,levels=rows,tones=points)


def results(root, report, records=None):
    """Derived view only. Never write into the original report or feed the optimizer."""
    require(report.get('complete') is True and report.get('simulated') is False
            and not (root/'failure.json').exists(),'完了した実測結果が必要です')
    if records is None:
        records=hp.read(root/SNAPSHOT) if (root/SNAPSHOT).exists() else {}
    individual=report.get('diagnostic_only')
    items=[report['diagnostics']] if individual else report.get('electrical_diagnostics',[])
    result={}
    for data in items:
        if data.get('mode')!='loopback' or data.get('output') not in PAIRS:
            continue
        output=data['output']
        if output not in records:
            continue
        try:
            ref=_unpack(records[output],output)
            conditions=hp.read(root/'conditions.json')
            cfg=conditions['config']
            require(fingerprint(cfg)==conditions['settings_hash']==report['settings_hash'],
                    '測定設定の整合性不良')
            if individual:
                require(output==_pair(conditions['options']['diagnostic_request']),'端子の不一致')
            else:
                require(conditions['options'].get('electrical_diagnostics') is True,'同時収録の電気測定がありません')
            folder=root if individual else root/('electrical-'+output)
            native=hp.read(folder/'diagnostic-configuration.json')
            result[output]=_compare(cfg,data,ref,root.name,native)
        except INVALID as error:
            result[output]=dict(applied=False,reason=str(error) if isinstance(error,ValueError) else '電気校正基準を確認できません')
    return result
