"""Verify a complete repeated A path before reusing it in a one-position supplement."""
from datetime import date
import json
import numpy as np

from . import combined
from .camilla import protected_preview
from .measurement_model import _repeat
from .model import fingerprint
from .numerics import core
from .usb_level_check import require


def read(path):
    return json.loads(path.read_text())


def bass_span(options):
    from .crossover import evaluation_band
    plan = options.get('fixed_crossover_plan')
    require(plan and len(plan['trials']) == 1, '低域補足には固定クロスオーバーが必要です')
    low, high = evaluation_band(plan)
    require(60 <= low < high <= 120, '低域補足の評価範囲外です')
    return low, high


def band_deficit(snr, band, target):
    # The original validity mask also rejects bins near low-SNR neighbours.
    # Predict only the required input increase. Actual recordings decide validity.
    delta = max(0., target - float(snr[band].min()))
    while delta < 10 and not core.smoothed_valid(snr + delta >= target)[band].all():
        delta += .1
    return min(10., delta)


def bass_goal(folder, config, options, weights=None):
    """Estimate generator level from the weakest band across both full sweeps."""
    level = read(folder/'level.json')
    state = level['final_state']
    previous = level['input_dbfs']
    cap = level['cap_dbfs'] if weights is not None else state['output_limit_dbfs']
    require(level.get('weights')==weights and state['response_confirmed'] is True
            and state['input_dbfs']==previous and -90 <= previous <= 0
            and state['output_peak_dbfs'] <= cap, '前回の合成測定レベル不一致')
    verify_stimulus(folder, config, level['measurement_hz'], previous)
    low, high = bass_span(options)
    goal = config['quality']['band_snr_db'] + 5
    increases = []
    worst = []
    for i in range(1,config['measurement']['repeats']+1):
        path, quality = _repeat(folder,i)
        with np.load(path,allow_pickle=False) as record:
            freq = record['frequency']
            band = (freq >= low) & (freq <= high)
            require(band.any() and np.allclose(freq,core.GRID)
                    and np.isfinite(record['band_snr_db'][band]).all(), '80 Hzの帯域記録不足')
            increases.append(band_deficit(record['band_snr_db'], band, goal))
            worst.append(float(record['band_snr_db'][band].min()))
    # Include 5 dB for repeat variation. Bound any single supplement to +10 dB.
    return dict(evaluation_hz=[low, high], previous_dbfs=previous, minimum_snr_db=min(worst), target_snr_db=goal,
                input_goal_dbfs=previous+max(increases))


def check_position(folder, prior, config, options, position):
    from .partial_run_design import load_source
    source, _, _, positions = load_source(folder)
    groups = options.get('bass_groups')
    outputs = options.get('bass_outputs')
    if outputs is not None or groups is not None:
        low, high = bass_span(options)
        if outputs is not None:
            eligible = {row['id'] for row in config['outputs'] if row['enabled'] and not row['muted']
                        and row['measurement_hz'][0] <= low and row['measurement_hz'][1] >= high}
            require(groups is None and isinstance(outputs,list) and outputs and set(outputs) <= eligible
                    and len(set(outputs))==len(outputs), '80 Hz個別補足の出力指定不正')
        else:
            require(isinstance(groups,list) and 0 < len(groups) <= 3
                    and all(g in ('left','right','all') for g in groups) and len(set(groups))==len(groups)
                    and all(g in prior['combined_baseline_paths'][position] for g in groups), '合成補足経路不正')
        require(not prior['options'].get('bass_outputs')
                and positions==[position] and prior.get('complete') is True
                and prior.get('measurement_only') and prior.get('snr_mode')=='quiet'
                and not prior.get('skipped_baselines') and not prior.get('electrical_diagnostics')
                and not prior['options'].get('bass_groups')
                and prior['feedback_transaction']['conditions_hash']==fingerprint(read(folder/'conditions.json'))
                and prior['feedback_transaction']['state']=='restored'
                ,
                '80 Hz補足元の測定条件不一致')
    elif prior.get('baseline_collection_complete'):
        require(any(item['position']==position for item in prior['skipped_baselines']),
                '指定位置に欠測がありません')
        checkpoint = read(folder/'initial-positions'/position/'checkpoint.json')
        require(checkpoint['position'] == position and all(checkpoint[k] == prior[k] for k in
                ('settings_hash','calibration_sha256','recovery_policy')), '補足元地点の保存条件不一致')
    else:
        # The group level test can stop before the end-of-position checkpoint.
        # Only reuse a full set of individual A repeats from this one position.
        progress = read(folder/'progress.json')
        transaction = prior['feedback_transaction']
        ids = {row['id'] for row in config['outputs'] if row['enabled'] and not row['muted']}
        require(positions == [position] and prior.get('complete') is False
                and prior.get('measurement_only') is True and not prior.get('skipped_baselines')
                and not prior.get('electrical_diagnostics') and not prior.get('collection')
                and progress.get('stage') == '合成レベル試験' and progress.get('position') == position
                and read(folder/'failure.json') == dict(reason='暗騒音が変動',state='restored')
                and transaction['state'] == 'restored'
                and transaction['conditions_hash'] == fingerprint(read(folder/'conditions.json'))
                and read(folder/'resolution.json')['configuration_hash'] == prior['original_configuration_hash']
                and len(prior['initial_positions']) == 1 and prior['initial_positions'][0]['position']==position
                and {row['id'] for row in prior['initial_positions'][0]['outputs']} == ids
                and set(prior['confirmed_individual_peaks_dbfs'][position]) == ids
                and not prior.get('combined_baseline_paths',{}).get(position),
                '合成レベル試験の再開条件不一致')
    require(options.get('same_conditions_confirmed') is True and position in positions
            and source['options'] == read(folder/'conditions.json')['options']
            and prior.get('measurement_level_search') == config['measurement']['level_search']
            and prior.get('measurement_duration_s') == min(4,config['measurement']['duration_s'])
            and prior.get('microphone_orientation_deg') == options.get('microphone_orientation_deg')
            and prior.get('snr_mode') == options.get('snr_mode')
            and prior['options'].get('virtual_design') and options.get('virtual_design')
            and options.get('compare_filters') and options.get('timing')
            and (groups is not None or outputs is not None or not prior['options'].get('retry_from'))
            and not options.get('crossover') and not options.get('reference_output'),
            '補足元の測定条件・現場確認が不足しています')


def verify_stimulus(folder, config, band, level):
    from .replay import excerpt
    require(-90 <= level <= 0, '保存した測定レベル不正')
    for index in range(1,config['measurement']['repeats']+1):
        path, quality = _repeat(folder, index)
        expected = core.make_signal(*band, config['measurement']['duration_s'], level,
                                    marker_hz=quality.get('marker_hz'))[0]
        actual = excerpt(path.with_name(path.stem+'-signal.wav'), 4)
        require(actual.shape == expected.shape and np.max(np.abs(actual-expected)) < 1e-7,
                '保存した測定刺激が一致しません')


def verify_individual(folder, config, row, position, gain, expected_gain):
    level = read(folder/'level.json')
    if read(folder/'A-manifest.json').get('adaptive_stimulus') is True:
        expected_gain = 0.
    require(level['position']==position and level['measurement_hz']==row['measurement_hz']
            and level['duration_s']==config['measurement']['duration_s']
            and level['snr_mode']==config['quality']['snr_mode']
            and level['final_state']['response_confirmed'] is True
            and np.isclose(gain,expected_gain,rtol=0,atol=1e-8),
            '補足元の個別経路・ゲイン不一致')
    verify_stimulus(folder,config,row['measurement_hz'],level['input_dbfs'])


def verify_group(folder, config, rows, name, weights, peaks, captured_date):
    from .input_design import read_group_measurements
    meta = read(folder/'measurement-manifest.json')
    hw = config['hat_workflow']
    playback = hw['playback_device']
    capture = config['airplay_capture_device'] if config['source']=='airplay' else playback
    normal = protected_preview(config,capture,playback,profile_date=date.fromisoformat(captured_date))
    routes, details = combined.measurement_pair(config,(normal,),weights,rows,peaks,
        use_sweep_peak=True,use_approved_cap=meta['level_ceiling_method']=='approved',group_name=name,
        adaptive_stimulus=meta['path_records'][0].get('adaptive_stimulus') is True)
    require(meta['id']==name and meta['duration_s']==config['measurement']['duration_s']
            and meta['path_records']==details['path_records']
            and fingerprint(routes[0])==fingerprint(read(folder/'A-configuration.json'))
            and read(folder/'level.json')['weights']==weights,
            '補足元の合成経路・ゲイン不一致')
    verify_stimulus(folder,config,details['measurement_hz'],meta['input_dbfs'])
    position = folder.parents[2].name
    item = read_group_measurements(folder.parents[4],config,[position],{}).get((position,name))
    require(item is not None and item['measured_band'].any(),'合成基準の反復共通帯域なし')
    return meta
