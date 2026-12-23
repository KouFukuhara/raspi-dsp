"""Offline cut-only PEQ proposals from an accepted USB stereo measurement."""
import argparse
from datetime import date, datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np

from .filters import equalizer_response
from .model import atomic_json, fingerprint, load, number
from .numerics import core
from .paths import CONFIG_DIR, RUNS_DIR
from .usb_measurement import ranges, require, settings as measurement_settings


def measurement_directory(run_id):
    require(isinstance(run_id, str) and re.fullmatch(r'[0-9a-f]{32}', run_id), '測定ID不正')
    root = (RUNS_DIR/'usb_measurement').resolve()
    destination = (root/run_id).resolve()
    require(destination.parent == root and destination.is_dir(), '測定結果がありません')
    return destination


def matches_baseline(conditions, current):
    return (all(conditions.get(key) == current.get(key) for key in
                ('dsp_title', 'dsp_capture_device', 'dsp_output_device'))
            and conditions.get('dsp_fir_enabled', True) == current.get('dsp_fir_enabled', True))


def measurement_history():
    result = []
    current = measurement_settings()
    for destination in (RUNS_DIR/'usb_measurement').glob('*'):
        if not re.fullmatch(r'[0-9a-f]{32}', destination.name):
            continue
        try:
            conditions = json.loads((destination/'conditions.json').read_text())
            metadata_path = destination/'run.json'
            metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
            position = conditions['position']
            channels = conditions['channels']
            if metadata.get('simulated') is True or position not in (
                    'listening_center', 'listening_left', 'listening_right', 'near_left', 'near_right'):
                continue
            complete = metadata.get('complete') is True and (destination/'report.json').is_file()
            failure_path = destination/'failure.json'
            failure = json.loads(failure_path.read_text()) if failure_path.is_file() else None
            completed_channels = channels if complete else []
            if not complete and (destination/'report.json').is_file():
                report = json.loads((destination/'report.json').read_text())
                completed_channels = [row['channel'] for row in report['channels'] if row['channel'] in channels]
            timestamp = max((destination/name).stat().st_mtime for name in ('conditions.json', 'run.json', 'failure.json')
                            if (destination/name).is_file())
            comparable = complete and channels == [1, 2] and position.startswith('listening_') and all(
                isinstance(metadata.get(key), str) and len(metadata[key]) == 64
                for key in ('dsp_fingerprint', 'calibration_sha256'))
            result.append(dict(id=destination.name, position=position, channels=channels,
                               completed_channels=completed_channels, complete=complete,
                               status='complete' if complete else 'failed' if failure else 'incomplete',
                               reason=failure.get('reason') if failure else None,
                               finished_at=datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
                               current_baseline=matches_baseline(conditions, current),
                               comparable=bool(comparable)))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(result, key=lambda row:row['finished_at'], reverse=True)


def candidate_route(candidate):
    """Require the measurement data and route used to design the candidate."""
    ids = candidate.get('measurement_ids', [candidate.get('measurement_id')])
    hashes = candidate.get('measurement_hashes', [candidate.get('measurement_hash')])
    require(isinstance(ids, list) and len(ids) in (1, 3) and isinstance(hashes, list)
            and len(ids) == len(hashes), '設計元の測定情報が不正です')
    routes = set()
    for run_id, digest in zip(ids, hashes):
        directory = measurement_directory(run_id)
        report = json.loads((directory/'report.json').read_text())
        run = json.loads((directory/'run.json').read_text())
        require(report.get('complete') is True and run.get('complete') is True
                and report.get('simulated') is False and run.get('simulated') is False
                and fingerprint(report) == digest, '設計元の測定が変更されました')
        route = run.get('dsp_fingerprint')
        require(isinstance(route, str) and re.fullmatch(r'[0-9a-f]{64}', route),
                '測定時のDSP経路が不明です。再測定してください')
        routes.add(route)
    require(len(routes) == 1, '設計元のDSP経路が異なります')
    return routes.pop()


def read_measurement(destination):
    destination = Path(destination)
    def read(name):
        return json.loads((destination/name).read_text())
    report, run, conditions = (read(name) for name in ('report.json', 'run.json', 'conditions.json'))
    require(report['complete'] is True and run['complete'] is True and report['simulated'] is False
            and run['simulated'] is False and report['position'] in ('listening_center', 'listening_left', 'listening_right')
            and conditions['position'] == report['position'] and conditions['channels'] == [1, 2]
            and run['settings_hash'] == fingerprint(conditions), '完了済みの左右リスニング位置測定が必要')
    require([row['channel'] for row in report['channels']] == [1, 2]
            and np.array_equal(report['frequency_hz'], core.GRID), '測定出力または周波数軸不正')
    measurements, masks = [], []
    for row in report['channels']:
        values, valid = [], []
        require(len(row['quality']) == conditions['repeats'] >= 2, '反復測定不足')
        for repeat, quality in enumerate(row['quality'], 1):
            require(quality['snr_db'] >= conditions['quality']['snr_db'], '測定SNR不足')
            with np.load(destination/f"ch{row['channel']}"/f'sweep-{repeat}.npz', allow_pickle=False) as data:
                require(np.array_equal(data['frequency'], core.GRID), '周波数軸不一致')
                magnitude, mask = data['magnitude'], data['valid']
                require(magnitude.shape == mask.shape == core.GRID.shape and np.isfinite(magnitude).all()
                        and mask.dtype == np.bool_, '測定数値不正')
                values.append(magnitude); valid.append(mask)
        values = np.array(values)
        mask = np.logical_and.reduce(valid) & np.isfinite(np.array(row['magnitude_db'], dtype=float))
        mask &= np.ptp(values, axis=0) <= conditions['quality']['repeat_p95_db']
        require(mask.any() and core.rms(np.ptp(values, axis=0)[mask]) <= conditions['quality']['repeat_rms_db'], '反復品質不足')
        measurements.append(values); masks.append(mask)
    return dict(destination=destination, report=report, run=run, conditions=conditions,
                measurements=measurements, masks=masks)


def target_editor_limits():
    return json.loads((CONFIG_DIR/'target_profiles.json').read_text())['editor_limits']


def validate_target_points(points, limits):
    require(isinstance(points, list) and 2 <= len(points) <= limits['max_points'],
            'ターゲットの制御点数が不正です')
    result = []
    for point in points:
        require(isinstance(point, list) and len(point) == 2, 'ターゲット制御点形式不正')
        hz = number(point[0], *limits['frequency_hz'], 'ターゲット周波数')
        gain = number(point[1], *limits['gain_db'], 'ターゲットレベル')
        require(not result or hz > result[-1][0], '周波数は重複なしの昇順にしてください')
        result.append([hz, gain])
    return result


def read_custom_target():
    path = CONFIG_DIR/'custom_target.json'
    if not path.is_file():
        return None
    custom = json.loads(path.read_text())
    require(custom.get('schema_version') == 1 and custom.get('id') == 'custom', '手動ターゲット設定不正')
    custom['target_points'] = validate_target_points(custom['target_points'], target_editor_limits())
    return custom


def load_target_profiles(include_custom=True):
    data = json.loads((CONFIG_DIR/'target_profiles.json').read_text())
    require(data.get('schema_version') == 1, '音質ターゲット設定バージョン不正')
    profiles = data['profiles']
    require(isinstance(profiles, list) and 1 <= len(profiles) <= 12, '音質ターゲット数不正')
    seen = set()
    for profile in profiles:
        target_id = profile['id']
        require(isinstance(target_id, str) and re.fullmatch(r'[a-z0-9_-]{1,32}', target_id)
                and target_id not in seen and target_id != 'custom', '音質ターゲットID不正')
        seen.add(target_id)
        for key in ('name', 'description'):
            require(isinstance(profile[key], str) and 0 < len(profile[key]) <= 160, '音質ターゲット表示名不正')
        points = profile['offset_points']
        require(isinstance(points, list) and (not points or 2 <= len(points) <= 32), 'ターゲット補正点不正')
        previous = 0
        for point in points:
            require(isinstance(point, list) and len(point) == 2, 'ターゲット補正点形式不正')
            frequency = number(point[0], 1, 20000, 'ターゲット周波数')
            number(point[1], -6, 6, 'ターゲット補正量')
            require(frequency > previous, 'ターゲット周波数は昇順で指定してください')
            previous = frequency
    require(profiles[0]['id'] == 'standard' and not profiles[0]['offset_points'], '先頭は標準ターゲットが必要です')
    if include_custom:
        custom = read_custom_target()
        if custom is not None:
            profiles.append(custom)
    return profiles


def target_configuration(config, profile):
    if profile['id'] == 'custom':
        return dict(config, target_points=profile['target_points'])
    points = profile['offset_points']
    if not points:
        return config
    base, offset = np.asarray(config['target_points']), np.asarray(points)
    frequencies = np.unique(np.r_[base[:, 0], offset[:, 0]])
    log_frequency = np.log(frequencies)
    values = np.interp(log_frequency, np.log(base[:, 0]), base[:, 1])
    values += np.interp(log_frequency, np.log(offset[:, 0]), offset[:, 1])
    return dict(config, target_points=np.column_stack((frequencies, values)).tolist())


def target_editor_state():
    config = load()
    presets = [dict(id=profile['id'], name=profile['name'],
                    target_points=target_configuration(config, profile)['target_points'])
               for profile in load_target_profiles(include_custom=False)]
    custom = read_custom_target()
    return dict(presets=presets, custom=custom, revision=fingerprint(custom) if custom else None,
                limits=target_editor_limits())


def save_custom_target(points, revision):
    state = target_editor_state()
    require(revision == state['revision'], '手動ターゲットが別の端末で変更されました。再読込してください')
    custom = dict(schema_version=1, id='custom', name='手動ターゲット',
                  description='手動調整したターゲット曲線', created_date=date.today().isoformat(),
                  target_points=validate_target_points(points, state['limits']))
    atomic_json(CONFIG_DIR/'custom_target.json', custom)
    return dict(state, custom=custom, revision=fingerprint(custom))


@lru_cache(maxsize=4)
def _read_variants(path, revision):
    return json.loads(path.read_text())['candidates']


def candidate_variants(destination):
    path = Path(destination)/'candidate_variants.json'
    if path.is_file():
        return _read_variants(path, path.stat().st_mtime_ns)
    path = Path(destination)/'candidate.json'
    if not path.is_file():
        return []
    candidate = json.loads(path.read_text())
    candidate.setdefault('target_profile', dict(id='standard', name='標準', description='基準ターゲット'))
    return [candidate]


def candidate_detail(candidate):
    return dict(candidate, revision=fingerprint(candidate))


def candidate_options(candidates):
    return [dict(target_profile=row['target_profile'], revision=fingerprint(row),
                 filter_count=sum(len(ch['filters']) for ch in row['channels']),
                 predicted_improvement_db=row['predicted_improvement_db'],
                 meets_prediction_threshold=row['meets_prediction_threshold']) for row in candidates]


def select_candidate(destination, target_id=None, revision=None):
    candidates = candidate_variants(destination)
    require(bool(candidates), '設計候補がありません')
    profile = candidates[0] if target_id is None else next((row for row in candidates if row['target_profile']['id'] == target_id), None)
    require(profile is not None, '指定された音質候補がありません')
    if revision is not None:
        require(revision == fingerprint(profile), '設計候補が更新されました。再読込してください')
    return profile


def design(destination, config, additional=(), profiles=None):
    center = read_measurement(destination)
    require(center['report']['position'] == 'listening_center', 'リスニング中央測定が必要')
    sources = [center, *(read_measurement(path) for path in additional)]
    if additional:
        require(len(sources) == 3 and [s['report']['position'] for s in sources] ==
                ['listening_center', 'listening_left', 'listening_right'], '中央・左・右の3点が必要')
        base_conditions = {key:value for key,value in center['conditions'].items() if key != 'position'}
        for source in sources:
            require({key:value for key,value in source['conditions'].items() if key != 'position'} == base_conditions,
                    '測定点間で設定変更')
            for key in ('dsp_fingerprint', 'calibration_sha256'):
                expected = center['run'].get(key)
                require(isinstance(expected, str) and len(expected) == 64 and source['run'].get(key) == expected,
                        '測定点間でDSPまたは校正が一致しないため再測定が必要')
    measurements = [np.concatenate([source['measurements'][channel] for source in sources]) for channel in range(2)]
    masks = [mask for source in sources for mask in source['masks']]
    report, run = center['report'], center['run']
    common = np.logical_and.reduce(masks)
    spans = [span for span in ranges(common) if span[1]/span[0] >= 1.4]
    require(bool(spans), '左右共通の連続有効帯域が不足')
    lo, hi = spans[0][0], spans[-1][1]
    band = np.logical_or.reduce([(core.GRID >= low) & (core.GRID <= high) for low,high in spans]) & common
    # All variants share the same anchor measured against the standard target.
    target = core.target(config)
    anchor = float(np.median(np.concatenate(measurements, axis=0)[:, band] - target[band]))
    profiles = load_target_profiles()[:1] if profiles is None else profiles
    results = [design_target(destination, target_configuration(config, profile), profile,
                             sources, measurements, band, spans, anchor) for profile in profiles]
    atomic_json(destination/'candidate_variants.json', dict(schema_version=1, candidates=results))
    atomic_json(destination/'candidate.json', results[0])
    return results[0]


def design_target(destination, config, profile, sources, measurements, band, spans, anchor):
    report, run = sources[0]['report'], sources[0]['run']
    lo, hi = spans[0][0], spans[-1][1]
    target = core.target(config)
    result = dict(schema_version=1, simulated=False, applied=False, accepted=False, created_date=date.today().isoformat(),
                  target_profile=profile, measurement_id=destination.name, measurement_hash=fingerprint(report),
                  measurement_ids=[source['destination'].name for source in sources],
                  measurement_positions=[source['report']['position'] for source in sources],
                  measurement_hashes=[fingerprint(source['report']) for source in sources],
                  measurement_settings_hash=run['settings_hash'], design_settings={key:config[key] for key in ('target_points','peq','quality')},
                  reference_db=anchor, evaluation_hz=[lo, hi], evaluation_ranges_hz=spans, frequency_hz=core.GRID[band].tolist(),
                  target_db=target[band].tolist(), channels=[])
    for channel, values in enumerate(measurements, 1):
        errors = values-anchor-target
        filters, response = core.fit_peq(errors, band, config)
        _, dense = equalizer_response(filters, core.FS, np.geomspace(1, core.FS/2-1, 16384))
        require(np.isfinite(dense).all() and dense.max() <= 1e-6
                and dense.min() >= -config['peq']['max_total_cut_db']-1e-6, 'PEQ合成応答の制約違反')
        before = core.rms(errors[:, band]); after = core.rms((errors+response)[:, band])
        result['channels'].append(dict(channel=channel, filters=filters, before_error_db=before,
            predicted_error_db=after, improvement_db=before-after,
            before_db=(values.mean(axis=0)-anchor)[band].tolist(),
            predicted_db=(values.mean(axis=0)-anchor+response)[band].tolist(),
            filter_response_db=response[band].tolist()))
    result['position_metrics'] = []
    for source in sources:
        before, after = [], []
        for channel, row in enumerate(result['channels']):
            errors = source['measurements'][channel][:, band]-anchor-target[band]
            before.append(core.rms(errors)); after.append(core.rms(errors+np.asarray(row['filter_response_db'])))
        result['position_metrics'].append(dict(position=source['report']['position'],
                                               before_db=core.rms(before), predicted_db=core.rms(after)))
    result['predicted_improvement_db'] = core.rms([row['before_error_db'] for row in result['channels']])-core.rms([row['predicted_error_db'] for row in result['channels']])
    result['meets_prediction_threshold'] = bool(result['predicted_improvement_db'] >= config['quality']['improvement_db'])
    result['prediction_threshold_db'] = config['quality']['improvement_db']
    return result


def main():
    parser = argparse.ArgumentParser(description='実測済みUSB左右応答からPEQ候補を生成')
    parser.add_argument('measurement_id')
    parser.add_argument('--additional', nargs=2, metavar=('LEFT_ID', 'RIGHT_ID'), default=())
    args = parser.parse_args()
    destination = measurement_directory(args.measurement_id)
    try:
        result = design(destination, load(), [measurement_directory(run_id) for run_id in args.additional], load_target_profiles())
    except (ValueError, OSError, KeyError, TypeError) as error:
        atomic_json(destination/'design_failure.json', {'reason': str(error)})
        raise SystemExit(1) from error
    print(json.dumps({ 'measurement_id':result['measurement_id'], 'evaluation_hz':result['evaluation_hz'],
        'channels':[{k:row[k] for k in ('channel','filters','before_error_db','predicted_error_db','improvement_db')}
                    for row in result['channels']]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
