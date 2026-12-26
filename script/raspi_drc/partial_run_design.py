"""Design provisional per-output PEQ from qualified A repeats of a stopped Pi run."""

import argparse
from datetime import date
import json
from pathlib import Path
import re
import uuid

import numpy as np

from . import crossover
from .camilla import protected_preview
from .feedback import common_reliable_band
from .filters import validate_filters
from .measurement import output_plan, ranges
from .measurement_model import _digest, _load_repeat, _repeat, electrical_response
from .model import atomic_json, fingerprint
from .multi_run_design import read, run_path
from .numerics import core
from .paths import CALIBRATION_DIR, RUNS_DIR


def fit(config, row, observed):
    """Fit on earlier repeats and score on the held-out last repeat at each location."""
    lo, hi = row['correction_hz']
    band = common_reliable_band(
        (core.GRID >= lo) & (core.GRID <= hi),
        [(values.mean(axis=0), np.all(valid, axis=0), np.ptp(values, axis=0))
         for values, valid in observed.values()], config)
    if not band.any():
        return dict(status='insufficient_band', reason='反復・地点で共通する補正帯域が不足')
    train = np.array([values[:-1].mean(axis=0) for values, _ in observed.values()])
    held = np.array([values[-1] for values, _ in observed.values()])
    error, anchor = core.errors(train, band, config)
    filters, correction = core.fit_peq(error, band, config)
    filters = validate_filters(config, row['id'], filters)
    held_error = held - anchor[:, None] - core.target(config)
    before = np.sqrt(np.mean(held_error[:, band] ** 2, axis=1))
    after = np.sqrt(np.mean((held_error[:, band] + correction[band]) ** 2, axis=1))
    threshold = config['quality']['improvement_db']
    improved = bool(filters and np.all(before - after >= threshold))
    return dict(
        status='provisional' if improved else 'no_candidate',
        reason='独立反復の予測で改善' if improved else '独立反復の予測が改善基準に未達',
        filters=filters if improved else [],
        exploratory_filters=filters if not improved and np.all(before > after) else [],
        valid_ranges_hz=ranges(band),
        held_out_prediction={
            p: dict(before_db=float(b), after_db=float(a), improvement_db=float(b-a))
            for p, b, a in zip(observed, before, after)
        },
    )


def check_route(folder, config, row):
    manifest = read(folder / 'A-manifest.json')
    route = read(folder / 'A-configuration.json')
    if (manifest.get('mode') != 'isolated_measurement'
            or manifest.get('measurement_output') != row['id']
            or manifest.get('configuration_hash') != fingerprint(route)):
        raise ValueError('基準Aの設定・出力経路が一致しません')
    hardware = config['hat_workflow']
    expected, expected_manifest = protected_preview(
        config, hardware['measurement_capture_device'], hardware['playback_device'],
        measurement_output=row['id'])
    channel = row['physical_channel']
    gain = next(f['parameters']['gain'] for f in route['filters'].values() if f['type'] == 'Gain')
    ceiling = expected_manifest['outputs'][channel-1]['headroom_gain_db']
    if manifest.get('adaptive_stimulus') is True:
        if gain != 0. or not np.isclose(manifest.get('initial_input_offset_db', np.nan), ceiling-3, rtol=0, atol=1e-8):
            raise ValueError('基準Aの自動レベル設定不一致')
        ceiling = 0.
    if not np.isfinite(gain) or gain > ceiling + 1e-8:
        raise ValueError('基準Aの出力余裕が不足')
    for filt in expected['filters'].values():
        if filt['type'] == 'Gain':
            filt['parameters']['gain'] = gain
    if (route['mixers']['routing'] != expected['mixers']['routing']
            or not np.allclose(electrical_response(route, channel), electrical_response(expected, channel),
                               rtol=1e-8, atol=1e-10)):
        raise ValueError('基準Aの保護・電気経路が一致しません')
    return gain


def get_repeats(folder, config, row, *, include_gain=False):
    gain = check_route(folder, config, row)
    values, masks = [], []
    for index in range(1, config['measurement']['repeats'] + 1):
        path, quality = _repeat(folder, index)
        correlations = quality.get('marker_correlations', [])
        if (len(correlations) != 2 or not np.isfinite(correlations).all()
                or min(correlations) < .12
                or not abs(quality.get('drift_ppm', float('inf'))) <= config['quality']['drift_ppm']
                or not -100 < quality.get('output_peak_dbfs', float('inf')) <= row['measurement_max_dbfs']):
            raise ValueError('同期・出力上限の記録が合格条件を満たしません')
        magnitude, valid, _, _ = _load_repeat(path)
        if not valid.any():
            raise ValueError('有効なSNR帯域がありません')
        values.append(magnitude)
        masks.append(valid)
    result = np.asarray(values), np.asarray(masks)
    return (*result, gain) if include_gain else result


def load_source(source):
    saved = read(source / 'report.json')
    conditions = read(source / 'conditions.json')
    config = conditions['config']
    digest = fingerprint(config)
    if (saved.get('simulated') is not False
            or (saved.get('complete') is not False and saved.get('measurement_only') is not True)
            or read(source / 'resolution.json').get('state') != 'restored'
            or saved.get('settings_hash') != digest or conditions.get('settings_hash') != digest):
        raise ValueError('安全に復元された未完了実測の設定を照合できません')
    if (config['measurement']['repeats'] < 2
            or saved.get('calibration_sha256') != _digest(CALIBRATION_DIR / config['hat_workflow']['calibration_file'])):
        raise ValueError('独立反復または一致するマイク校正が不足')
    options = conditions['options']
    config = crossover.fixed_config(config, options.get('fixed_crossover_plan'))
    if saved.get('baseline_crossovers') != crossover.selected_sections(config):
        raise ValueError('固定クロスオーバーが測定時と一致しません')
    config['target_points'] = options['target_points']
    if saved.get('snr_mode') != options.get('snr_mode',config['quality']['snr_mode']):
        raise ValueError('保存された測定環境が一致しません')
    config['quality']['snr_mode'] = saved['snr_mode']
    if 'measurement_duration_s' in saved:
        config['measurement']['duration_s'] = saved['measurement_duration_s']
    if config['target_points'] != saved.get('target_points'):
        raise ValueError('保存されたターゲットが一致しません')
    positions = saved['positions']
    if not positions or len(set(positions)) != len(positions) or any(
            not re.fullmatch(r'[a-z][a-z0-9_-]{0,31}', position) for position in positions):
        raise ValueError('測定位置が不正です')
    return saved, config, digest, positions


def design(source: Path, additional=()):
    saved, config, digest, positions = load_source(source)
    destinations = {position: source/'initial-positions'/position for position in positions}
    ids = [source.name]
    comparable = ('target_points', 'baseline_crossovers', 'snr_mode', 'calibration_sha256',
                  'microphone', 'microphone_orientation_deg', 'diagnostic_mic_signature',
                  'original_configuration_hash', 'measurement_duration_s', 'recovery_policy')
    for other in additional:
        if other.name in ids:
            raise ValueError('測定IDが重複しています')
        info, _, other_digest, other_positions = load_source(other)
        if (not info.get('measurement_only') or other_digest != digest
                or any(info.get(key) != saved.get(key) for key in comparable)):
            raise ValueError('追加基準Aの測定・校正・DSP条件が一致しません')
        for position in other_positions:
            folder = other/'initial-positions'/position
            if not folder.is_dir():
                raise ValueError(f'追加測定位置の記録なし: {position}')
            if position in destinations and destinations[position].is_dir():
                # Only a restored, explicitly linked supplement may replace a
                # position, and only as a whole (never splice single takes).
                retry=info.get('options',{})
                if not (destinations[position].parents[1]==source and info.get('complete') is True
                        and retry.get('retry_from')==source.name and retry.get('same_conditions_confirmed') is True
                        and other_positions==[position] and not info.get('skipped_baselines')
                        and any(e['position']==position for e in saved.get('skipped_baselines',[]))):
                    raise ValueError(f'測定データのある位置が重複: {position}')
            destinations[position] = folder
        ids.append(other.name)
    from . import baseline_review, filters
    outputs, observations = {}, {}
    rows = output_plan(config)
    for row in rows:
        observations[row['id']] = {}
        observed, missing = {}, {}
        for position, directory in destinations.items():
            folder = directory / f"ch{row['physical_channel']}"
            if not folder.is_dir():
                missing[position] = '未測定'
                continue
            try:
                values,masks,gain = get_repeats(folder,config,row,include_gain=True)
                observed[position] = values,masks
                observations[row['id']][position] = values,masks,gain
            except FileNotFoundError:
                missing[position] = '基準Aの設定または反復が不足'
            except (ValueError, KeyError, StopIteration) as error:
                missing[position] = str(error)
        result = fit(config, row, observed) if observed else dict(status='unmeasured', filters=[])
        outputs[row['id']] = dict(name=row['name'], measured_positions=list(observed), unavailable=missing,
                                  **result)
    groups = {p:baseline_review.read_position(directory.parents[1],config,p) for p,directory in destinations.items()}
    curves = {k:filters.equalizer_response(o.get('filters',[]),core.FS,core.GRID)[1] for k,o in outputs.items()}
    stereo = baseline_review.branch_review(rows, observations, config, {'baseline':dict.fromkeys(outputs,0.),'prediction':curves})
    for pair in stereo:
        metrics = pair['metrics']
        if metrics['prediction']['total_rms_db'] > metrics['baseline']['total_rms_db'] + 1e-8:
            for k in (pair['left'], pair['right']):
                if outputs[k].get('filters'):
                    outputs[k].update(status='no_candidate',reason='同一地点の個別左右差が悪化',
                                      exploratory_filters=outputs[k]['filters'],filters=[])
    return dict(schema_version=1, source_run=source.name, source_runs=ids, settings_hash=digest,
                position_sources={p:d.parents[1].name for p,d in destinations.items()},
                combined_evidence=groups, individual_stereo=stereo,
                created_date=date.today().isoformat(), provisional=True, application_allowed=False,
                validation='held_out_repeat_prediction', method='cut_only_iir_peq', outputs=outputs)


def write_design(source, additional=()):
    report = design(source, additional)
    path = RUNS_DIR / 'partial_design' / uuid.uuid4().hex / 'report.json'
    atomic_json(path, report)
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, help='未完了の実測ジョブID')
    parser.add_argument('--add-run', action='append', default=[], help='同条件の追加基準A測定ID')
    args = parser.parse_args()
    if (RUNS_DIR / 'hat_measurement' / 'active.json').exists():
        parser.error('測定中は設計を保留します')
    path, report = write_design(run_path(args.run), [run_path(item) for item in args.add_run])
    print(json.dumps(dict(path=str(path), outputs=report['outputs']),
                     ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
