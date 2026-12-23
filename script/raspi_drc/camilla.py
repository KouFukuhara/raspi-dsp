"""Offline CamillaDSP v4.1.3 configuration generation and verification."""
import argparse
from datetime import date
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.signal import sosfilt, sosfreqz

from .backend import active_outputs
from .filters import peak_coefficients, protection_sos, signal_sos, validate_filters
from .measurement import output_plan

from .model import atomic_json, capture_channels, fingerprint, load, validate
from .paths import CONFIG_DIR


def muted_preview(config, capture, playback, chunksize=1024, *, monitor_inputs=False):
    for device in (capture, playback):
        if not isinstance(device, str) or not re.fullmatch(r'hw:CARD=[A-Za-z0-9_-]+,DEV=[0-9]+(?:,SUBDEV=[0-9]+)?', device):
            raise ValueError('安定した ALSA カードID (hw:CARD=...,DEV=...) を指定')
    channels = capture_channels(config)
    mapping = [{'dest': i, 'mute': True, 'sources': []} for i in range(8)]
    if monitor_inputs:
        indices = [0,1] if config['source'] == 'airplay' else [ch-1 for ch in (config['input_channels'] or [])]
        if indices:
            mapping[0] = dict(dest=0, mute=False, sources=[dict(channel=index, gain=0., scale='linear') for index in indices])
    return {
        'description': 'raspi-drc offline all-muted preview '+fingerprint(config),
        'devices': {
            'samplerate': config['sample_rate'], 'chunksize': chunksize,
            'enable_rate_adjust': config['source'] == 'airplay',
            'capture': {'type': 'Alsa', 'channels': channels, 'device': capture, 'format': 'S32_LE'},
            'playback': {'type': 'Alsa', 'channels': 8, 'device': playback, 'format': 'S32_LE'},
        },
        'mixers': {'silence': {'channels': {'in': channels, 'out': 8}, 'mapping': mapping}},
        'pipeline': [{'type': 'Mixer', 'name': 'silence'}],
    }


def configure_measurement_capture(devices, config):
    """Use the measurement Loopback clock and its configured playback buffer target."""
    hw = config.get('hat_workflow', {})
    devices['enable_rate_adjust'] = True
    if 'measurement_target_level' in hw:
        target = hw['measurement_target_level']
        maximum = (2 + (devices.get('queuelimit') or 4)) * devices['chunksize']
        if type(target) is not int or not 1 <= target <= maximum:
            raise ValueError('測定用再生バッファ目標が対応範囲外です')
        devices['target_level'] = target


def impulse_l1_bound(sos, fir=None):
    """Bound peak gain of a stable SOS cascade for a bounded input.

    Sum the computed impulse response and bound the infinite tail in Scipy's
    transposed direct-form II state coordinates using a contracting state block.
    """
    sos = np.asarray(sos, dtype=float)
    if not np.isfinite(sos).all() or any(np.max(np.abs(np.roots(section[3:]))) >= 1 for section in sos):
        raise ValueError('保護フィルターの係数が不安定です')
    shape = (len(sos), 2)
    states = np.eye(2*len(sos))
    transition = np.column_stack([sosfilt(sos, [0.], zi=state.reshape(shape))[1].ravel() for state in states])
    samples = 1024
    block = np.linalg.matrix_power(transition, samples)
    while np.linalg.norm(block, ord=np.inf) >= .25 and samples < 2**20:
        block = block @ block
        samples *= 2
    contraction = float(np.linalg.norm(block, ord=np.inf))
    if not np.isfinite(contraction) or contraction >= .25:
        raise ValueError('保護フィルターの残響上限を検証できません')
    if fir is None:
        impulse = np.zeros(samples)
        impulse[0] = 1.
    else:
        fir = np.asarray(fir, dtype=float)
        if fir.ndim != 1 or not np.isfinite(fir).all() or not np.any(fir):
            raise ValueError('FIR係数不正')
        # FIR followed by the SOS cascade. Evaluate the entire finite input and
        # a zero-input settling block, then bound the remaining infinite tail.
        impulse = np.r_[fir, np.zeros(samples)]
    response, state = sosfilt(sos, impulse, zi=np.zeros(shape))
    zeros = np.zeros(samples)
    state_output_bound = sum(np.sum(np.abs(sosfilt(sos, zeros, zi=basis.reshape(shape))[0])) for basis in states)
    tail = float(state_output_bound*np.max(np.abs(state))/(1-contraction))
    bound = float(np.sum(np.abs(response))+tail)
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError('保護フィルターのピーク上限不正')
    return bound


def routing_step(native):
    return next(step for step in native['pipeline'] if step['type']=='Mixer' and step['name']=='routing')


def input_steps(native):
    """Physical capture filters before the logical output routing mixer."""
    index=native['pipeline'].index(routing_step(native))
    return native['pipeline'][:index]


def output_step(native, channel):
    index=native['pipeline'].index(routing_step(native))
    return next(step for step in native['pipeline'][index+1:]
                if step['type']=='Filter' and step['channels']==[channel])


def rebind_inputs(native, channel_map, count):
    """Rebind logical stereo to new capture channels without moving its EQ."""
    routing=native['mixers']['routing']
    routing['channels']['in']=count
    for mapping in routing['mapping']:
        for source in mapping['sources']:
            source['channel']=channel_map[source['channel']]
    for step in input_steps(native):
        if step['type']!='Filter':
            raise ValueError('通常再生の入力段が不正です')
        step['channels']=[channel_map[ch] for ch in step['channels']]

def protected_preview(config, capture, playback, chunksize=1024, measurement_output=None, filters=None, firs=None, delays=None,
                      *, limit_playback_input=False, profile_date=None, input_eq=None):
    """Compile a protected baseline or an isolated stereo measurement route."""
    validate(config)
    result = muted_preview(config, capture, playback, chunksize)
    if limit_playback_input and (measurement_output is not None or filters or firs or delays or input_eq):
        raise ValueError('入力ピーク制限は補正前の音楽再生専用です')
    mode = 'protected_playback' if limit_playback_input else 'protected_baseline'
    created_date = (profile_date or date.today()).isoformat()
    active = {row['physical_channel']:row for row in active_outputs(config)}
    if filters is None:
        filters = {}
    if not isinstance(filters, dict):
        raise ValueError('出力ID別のPEQ設定が必要です')
    if measurement_output is not None and set(filters) - {measurement_output}:
        raise ValueError('測定対象以外の補正PEQは指定できません')
    filters = {output: validate_filters(config, output, peq) for output, peq in filters.items()}
    firs = {} if firs is None else firs
    delays = {} if delays is None else delays
    allowed = {row['id'] for row in active.values()} if measurement_output is None else {measurement_output}
    if not isinstance(firs, dict) or not isinstance(delays, dict) or (set(firs)|set(delays))-allowed:
        raise ValueError('FIR・時間補正の対象出力不正')
    if firs or delays:
        from .advanced import validate_options, validate_fir
        validate_options(config)
    from .input_design import validate_input_eq, sos_for_peq, SIDES
    input_eq=validate_input_eq(config,input_eq,filters,firs)
    if measurement_output is not None and input_eq:
        raise ValueError('個別枝の測定では入力EQを固定・除外してください')
    if any(filters.values()) or firs or delays or input_eq:
        mode = 'protected_peq'
    channels = capture_channels(config)
    input_indices = [0,1] if config['source'] == 'airplay' else [ch-1 for ch in (config['input_channels'] or [])]
    if measurement_output is not None:
        row = output_plan(config, [measurement_output])[0]
        if capture == playback:
            raise ValueError('測定専用入力とDAC出力を別に指定してください')
        mode = 'isolated_measurement'
        # Compile all active paths first so isolation never changes relative headroom.
        channels = 2
        input_indices = [0,1]
        result['devices']['capture']['channels'] = channels
        configure_measurement_capture(result['devices'], config)
    result['description'] = 'raspi-drc offline '+mode+' '+fingerprint(config)
    result['devices']['volume_limit'] = 0.0
    mapping = result['mixers'].pop('silence')['mapping']
    result['mixers']['routing'] = {'channels': {'in': channels, 'out': config['physical_outputs']},
                                   'mapping': mapping}
    result['pipeline'] = [{'type': 'Mixer', 'name': 'routing'}]
    result['filters'] = {}
    manifest = dict(schema_version=1, applied=False, created_date=created_date, settings_hash=fingerprint(config),
                    mode=mode, source=config['source'] if measurement_output is None else 'measurement',
                    sample_rate=config['sample_rate'], capture_channels=channels,
                    physical_outputs=config['physical_outputs'], outputs=[])
    input_bounds=np.ones(2)
    if input_eq:
        for side, eq in input_eq.items():
            i=SIDES.index(side)
            sos=sos_for_peq(eq['peq'],config['sample_rate'])
            names=[]
            for n,peak in enumerate(eq['peq']):
                b0,b1,b2,a0,a1,a2=map(float,sos[n])
                name=f'input_{side}_peq_{n+1}_{created_date}'
                result['filters'][name]=dict(type='Biquad',parameters=dict(type='Free',b0=b0/a0,b1=b1/a0,
                      b2=b2/a0,a1=a1/a0,a2=a2/a0))
                names.append(name)
            if eq['fir'] is not None:
                name=f'input_{side}_fir_{created_date}'
                result['filters'][name]=dict(type='Conv',parameters=dict(type='Values',values=eq['fir']))
                names.append(name)
            result['pipeline'].insert(0,dict(type='Filter',channels=[input_indices[i]],names=names))
            input_bounds[i]=impulse_l1_bound(sos,eq['fir'])
        manifest['input_eq']=input_eq
        manifest['input_eq_l1_bounds']=input_bounds.tolist()
        manifest['input_eq_hash']=fingerprint(input_eq)
    if measurement_output is not None:
        manifest['measurement_output'] = measurement_output
        manifest['measurement_input_channel'] = 1
    configured = {row['physical_channel']:row for row in config['outputs']}
    for physical in range(1, config['physical_outputs']+1):
        row = configured.get(physical)
        details = dict(physical_channel=physical, id=row['id'] if row else None, muted=True)
        if physical in active:
            row = active[physical]
            index = physical-1
            protection = protection_sos(row, config['sample_rate'])
            base = signal_sos(row, config['sample_rate'])
            trim_section = bool(row.get('trim_db') or row.get('polarity',1)!=1)
            peq = filters.get(row['id'], [])
            fir = validate_fir(config, row, firs[row['id']], peq) if row['id'] in firs else None
            if peq or fir is not None:
                from .diagnostics import check_diagnostic_gain
                from .numerics import core
                gain_check=check_diagnostic_gain(peq,fir,np.zeros(len(core.GRID),dtype=bool))
                if not gain_check['accepted']:
                    raise ValueError('未診断帯域の増幅を検出しました')
                details['diagnostic_gain_check']=gain_check
            delay = delays.get(row['id'],0)
            if type(delay) is not int or delay<0 or (delay and delay>config['hat_workflow']['advanced']['timing_max_ms']*config['sample_rate']/1000):
                raise ValueError('時間補正サンプル数不正')
            sections = []
            for filt in peq:
                numerator, denominator = peak_coefficients(filt, config['sample_rate'])
                sections.append(np.asarray([*numerator, *denominator])/denominator[0])
            sos = np.vstack((base, sections)) if sections else base
            low, high = row['protection_hz']
            nyquist = config['sample_rate']/2
            frequencies = [low/2, low, float(np.sqrt(low*high)), high, min(high*2, (high+nyquist)/2)]
            _, response = sosfreqz(protection, worN=frequencies, fs=config['sample_rate'])
            _, combined = sosfreqz(sos, worN=frequencies, fs=config['sample_rate'])
            if not np.isfinite(response).all() or np.max(np.abs(response)) > 1+1e-8:
                raise ValueError('保護フィルターの周波数応答不正')
            if not np.isfinite(combined).all() or np.any(np.abs(combined) > np.abs(response)+1e-8):
                raise ValueError('補正後の保護フィルター応答不正')
            if row.get('crossover') or row.get('trim_db') or row.get('polarity',1)!=1:
                grid = np.geomspace(1, nyquist-1, 16384)
                _, original = sosfreqz(protection, worN=grid, fs=config['sample_rate'])
                _, extended = sosfreqz(sos, worN=grid, fs=config['sample_rate'])
                if not np.isfinite(extended).all() or np.any(abs(extended)>abs(original)+1e-8):
                    raise ValueError('クロスオーバー合成応答が保護制約を超えています')
            response_db = (20*np.log10(np.maximum(np.abs(response), 1e-15))).tolist()
            bound = impulse_l1_bound(sos, fir)
            route = row['route'] if measurement_output is None else [1, 0]
            cap = row['cap_dbfs']
            if measurement_output is not None and row.get('measurement_max_dbfs') is not None:
                cap = min(cap, row['measurement_max_dbfs'])
            route_norm = float(np.dot(np.abs(route),input_bounds))
            # Keep an extra 1 dB margin, and constrain the final filter separately.
            normal_route_norm = float(np.dot(np.abs(row['route']),input_bounds))
            gain = float(cap-1-20*np.log10(max(1., bound*max(route_norm, normal_route_norm))))
            mapping[index] = dict(dest=index, mute=False, sources=[
                dict(channel=input_index, gain=abs(value), inverted=value<0, scale='linear')
                for input_index, value in zip(input_indices, route) if value != 0])
            names = []
            def add(name, filter_type, parameters):
                name = f'{name}_{created_date}'
                result['filters'][name] = dict(type=filter_type, parameters=parameters)
                names.append(name)
            if limit_playback_input:
                # Limit after mixing and before the speaker filters. The impulse
                # bound includes any peak increase due to those filters.
                input_limit = float(cap-1-20*np.log10(max(1., bound)))
                add(f'ch{physical}_input_limit', 'Limiter', dict(clip_limit=input_limit, soft_clip=False))
                details['input_limit_dbfs'] = input_limit
                gain = 0.
                peak_bound_dbfs = float(20*np.log10(bound*min(route_norm, 10**(input_limit/20))))
            else:
                add(f'ch{physical}_headroom', 'Gain', dict(gain=gain))
                peak_bound_dbfs = float(gain+20*np.log10(bound*route_norm))
            for section_index, section in enumerate(sos, 1):
                b0,b1,b2,a0,a1,a2 = map(float, section)
                if section_index <= len(protection):
                    kind = f'protect_{section_index}'
                elif trim_section and section_index == len(base):
                    kind = 'output_trim'
                elif section_index <= len(base):
                    kind = f'crossover_{section_index-len(protection)}'
                else:
                    kind = f'peq_{section_index-len(base)}'
                add(f'ch{physical}_{kind}', 'Biquad', dict(type='Free',
                    b0=b0/a0, b1=b1/a0, b2=b2/a0, a1=a1/a0, a2=a2/a0))
            if fir is not None:
                add(f'ch{physical}_fir', 'Conv', dict(type='Values',values=fir.tolist()))
            if delay:
                add(f'ch{physical}_delay', 'Delay', dict(delay=delay,unit='samples',subsample=False))
            add(f'ch{physical}_limit', 'Limiter', dict(clip_limit=cap, soft_clip=False))
            result['pipeline'].append(dict(type='Filter', channels=[index], names=names))
            details.update(muted=False, route=route, protection_hz=row['protection_hz'], order=row['order'],
                           cap_dbfs=cap, headroom_gain_db=gain, impulse_l1_bound=bound,
                           routed_input_l1_bound=route_norm,
                           protection_response_hz=frequencies, protection_response_db=response_db,
                           peq=peq, combined_response_db=(20*np.log10(np.maximum(np.abs(combined), 1e-15))).tolist(),
                           predicted_peak_bound_dbfs=peak_bound_dbfs)
            if fir is not None:
                details.update(fir_taps=len(fir),fir_sha256=fingerprint(fir.tolist()))
            if row.get('crossover'):
                details['crossover'] = row['crossover']
            if row.get('trim_db'):
                details['trim_db']=row['trim_db']
            if row.get('polarity',1)!=1:
                details['polarity']=row['polarity']
            details['delay_samples'] = delay
            if fir is not None:
                from .advanced import fir_response
                details['combined_response_db'] = (np.asarray(details['combined_response_db'])+fir_response(fir,frequencies)).tolist()
            if measurement_output is not None:
                details.update(measurement_hz=row['measurement_hz'], initial_dbfs=row['initial_dbfs'])
        manifest['outputs'].append(details)
    # The first filter is a safety stage. Keep the least permissive gain or
    # input ceiling common; output trims remain part of the actual SOS path.
    enabled = [row for row in manifest['outputs'] if not row['muted']]
    if enabled:
        common = min(row['input_limit_dbfs'] if limit_playback_input else row['headroom_gain_db']
                     for row in enabled)
        for row in enabled:
            index = row['physical_channel']-1
            step = output_step(result,index)
            parameters = result['filters'][step['names'][0]]['parameters']
            if limit_playback_input:
                row['required_input_limit_dbfs'] = row['input_limit_dbfs']
                row['input_limit_dbfs'] = parameters['clip_limit'] = common
                row['predicted_peak_bound_dbfs'] = float(20*np.log10(
                    row['impulse_l1_bound']*min(sum(abs(v) for v in row['route']),10**(common/20))))
            else:
                row['required_headroom_gain_db'] = row['headroom_gain_db']
                row['predicted_peak_bound_dbfs'] += common-row['headroom_gain_db']
                row['headroom_gain_db'] = parameters['gain'] = common
        manifest['common_safety_db'] = common
    if measurement_output is not None:
        # Physics and headroom are compiled once across the entire system.
        # Only the selected output survives in the isolated native route.
        selected = next(row for row in enabled if row['id'] == measurement_output)
        index = selected['physical_channel']-1
        step = output_step(result,index)
        result['pipeline'] = [routing_step(result), step]
        result['filters'] = {name: result['filters'][name] for name in step['names']}
        for row in enabled:
            if row is not selected:
                physical = row['physical_channel']
                mapping[physical-1] = dict(dest=physical-1,mute=True,sources=[])
                manifest['outputs'][physical-1] = dict(physical_channel=physical,id=row['id'],muted=True)
    manifest['configuration_hash'] = fingerprint(result)
    return result, manifest


def check_configuration(configuration, executable='camilladsp'):
    """Validate using the installed DSP parser, without opening an audio device."""
    version = subprocess.run([executable, '--version'], capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    if not version.startswith('CamillaDSP 4.1.3 '):
        raise ValueError('検証対象のCamillaDSP 4.1.3が必要です')
    with tempfile.TemporaryDirectory(prefix='raspi-camilla-check-') as folder:
        path = Path(folder)/'preview.yml'
        atomic_json(path, configuration)
        result = subprocess.run([executable, '--check', str(path)], capture_output=True, text=True, timeout=10)
        if result.returncode:
            raise ValueError('CamillaDSP構成検証失敗: '+(result.stderr or result.stdout)[-1000:])
    return version


def main():
    parser = argparse.ArgumentParser(description='オフラインCamillaDSP構成プレビュー')
    parser.add_argument('--protected', action='store_true', help='承認済み出力の保護付き基準構成を生成・検証')
    parser.add_argument('--measurement-output', help='測定専用ステレオ入力を指定出力IDへ隔離する構成を生成')
    parser.add_argument('--peq-profile', type=Path, help='出力IDをキーとするPEQ配列のJSONを指定して保護付き構成を生成')
    parser.add_argument('--settings', type=Path, help='指定設定でプレビューを生成')
    parser.add_argument('--capture', help='入力デバイス。AirPlay選択時は設定値を使用可能')
    parser.add_argument('--playback', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('既存ファイルへの上書きは不可')
    config = load(args.settings) if args.settings else load()
    capture = args.capture
    if capture is None and config['source'] == 'airplay' and args.measurement_output is None:
        capture = config.get('airplay_capture_device')
    if capture is None:
        parser.error('入力デバイスを指定してください')
    if args.protected or args.measurement_output is not None or args.peq_profile is not None:
        manifest_path = args.output.with_suffix(args.output.suffix+'.manifest.json')
        if manifest_path.exists():
            parser.error('既存manifestへの上書きは不可')
        configuration, manifest = protected_preview(config, capture, args.playback,
                                                     measurement_output=args.measurement_output,
                                                     filters=json.loads(args.peq_profile.read_text()) if args.peq_profile else None)
        settings_path = (args.settings or CONFIG_DIR/'settings.json').resolve()
        manifest['settings_file'] = str(settings_path)
        manifest['simulated'] = settings_path == (CONFIG_DIR/'mock_settings.json').resolve()
        manifest['camilladsp_version'] = check_configuration(configuration)
        manifest['configuration_check_passed'] = True
        atomic_json(args.output, configuration)
        atomic_json(manifest_path, manifest)
    else:
        atomic_json(args.output, muted_preview(config, capture, args.playback))


if __name__ == '__main__':
    main()
