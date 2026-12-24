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


def check_position(folder, prior, config, options, position):
    from .partial_run_design import load_source
    source, _, _, positions = load_source(folder)
    require(any(item['position']==position for item in prior['skipped_baselines']),
            '指定位置に欠測がありません')
    checkpoint = read(folder/'initial-positions'/position/'checkpoint.json')
    require(options.get('same_conditions_confirmed') is True and position in positions
            and checkpoint['position'] == position and source['options'] == read(folder/'conditions.json')['options']
            and all(checkpoint[k] == prior[k] for k in ('settings_hash','calibration_sha256','recovery_policy'))
            and prior.get('measurement_level_search') == config['measurement']['level_search']
            and prior.get('measurement_duration_s') == min(4,config['measurement']['duration_s'])
            and prior.get('microphone_orientation_deg') == options.get('microphone_orientation_deg')
            and prior.get('snr_mode') == options.get('snr_mode')
            and prior['options'].get('virtual_design') and options.get('virtual_design')
            and options.get('compare_filters') and options.get('timing')
            and not prior['options'].get('retry_from')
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
        use_sweep_peak=True,use_approved_cap=meta['level_ceiling_method']=='approved',group_name=name)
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
