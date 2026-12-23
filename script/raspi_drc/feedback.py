"""Measured A/B/A2 acceptance with fixed baseline references."""
import numpy as np

from .numerics import core


class InsufficientBand(ValueError):
    """A safe measurement has no continuous reliable correction band."""


def common_reliable_band(band, measurements, config):
    """Retain repeatable continuous bins shared by every compared recording."""
    from .measurement import ranges
    band = band.copy()
    for measurement in measurements:
        band &= measurement[1] & (measurement[2] <= min(config['quality']['repeat_p95_db'],
                                                        config['quality']['repeat_rms_db']))
    for lo, hi in ranges(band):
        if hi / lo < 1.4:
            band &= ~((core.GRID >= lo) & (core.GRID <= hi))
    return band


def evaluate(baseline, trial, restored, band, config, anchor, filters):
    """Compare measurements over the original valid band and fixed reference."""
    baseline, trial, restored = [np.atleast_2d(np.asarray(values,dtype=float)) for values in (baseline,trial,restored)]
    if (baseline.shape != trial.shape or baseline.shape != restored.shape or baseline.shape[1] != len(core.GRID)
            or not np.any(band) or not all(np.isfinite(values[:,band]).all() for values in (baseline,trial,restored))):
        raise ValueError('比較測定の条件・数値が不正です')
    anchor = np.asarray(anchor,dtype=float)
    if anchor.shape != (len(baseline),) or not np.isfinite(anchor).all():
        raise ValueError('固定基準が不正です')
    target = core.target(config)
    before = baseline[:,band]-anchor[:,None]-target[band]
    after = trial[:,band]-anchor[:,None]-target[band]
    variation = core.rms((baseline-restored)[:,band])
    before_db, after_db = core.rms(before), core.rms(after)
    improvement = before_db-after_db
    point_improvements = np.sqrt(np.mean(before**2,axis=1))-np.sqrt(np.mean(after**2,axis=1))
    threshold = max(config['quality']['improvement_db'], variation)
    if not filters:
        reason = '補正候補なし'
    elif variation > config['quality']['baseline_rms_db']:
        reason = '基準測定の再現性不足'
    elif improvement < threshold or min(point_improvements) < 0:
        reason = '実測改善不足'
    else:
        reason = '実測改善基準達成'
    return dict(accepted=reason=='実測改善基準達成', before_db=before_db, after_db=after_db,
                improvement_db=improvement, baseline_drift_db=variation, acceptance_threshold_db=threshold,
                point_improvements_db=point_improvements.tolist(), reason=reason)


def residual_candidate(measured, band, config, anchor, current_filters):
    """Redesign the total PEQ using the measured residual and fixed reference.

    The known current response is removed in the numerical model before fitting;
    candidate filters replace the current correction instead of stacking on it.
    """
    measured = np.atleast_2d(np.asarray(measured,dtype=float))
    anchor = np.asarray(anchor,dtype=float)
    if measured.shape[1] != len(core.GRID) or anchor.shape != (len(measured),) or not np.any(band):
        raise ValueError('残差設計の測定条件不正')
    current_response = np.zeros(len(core.GRID))
    for filt in current_filters:
        current_response += core.peak_response(filt['frequency_hz'],filt['q'],filt['gain_db'])
    residual = measured-anchor[:,None]-core.target(config)
    uncorrected = residual-current_response
    filters, response = core.fit_peq(uncorrected,band,config)
    predicted = residual+response-current_response
    before, after = core.rms(residual[:,band]),core.rms(predicted[:,band])
    improvements = np.sqrt(np.mean(residual[:,band]**2,axis=1))-np.sqrt(np.mean(predicted[:,band]**2,axis=1))
    eligible = bool(filters != current_filters and before-after >= config['quality']['improvement_db'] and min(improvements)>=0)
    return dict(filters=filters, before_db=before, predicted_db=after, predicted_improvement_db=before-after,
                eligible=eligible, reason='次候補の試験測定が必要' if eligible else '残差改善不足・収束')


def optimize(config, row, measure, iterations, record=lambda result: None, *, measure_with_band=None, manual_filters=None, constraint_mask=None, candidate_check=None):
    """Measure A/B/A2 at a fixed level and replace the total correction each round."""
    from .measurement import ranges
    from .filters import validate_filters

    baseline = measure('A', [])
    lo, hi = row['correction_hz']
    band = ((core.GRID >= lo) & (core.GRID <= hi) & baseline[1]
            & (baseline[2] <= config['quality']['repeat_p95_db']))
    if constraint_mask is not None:
        band &= np.asarray(constraint_mask(),dtype=bool)
    partial = config['quality'].get('partial_band_retries') is not None
    if partial:
        band = common_reliable_band(band, [baseline], config)
    for low, high in ranges(band):
        if high / low < 1.4:
            band &= ~((core.GRID >= low) & (core.GRID <= high))
    if not band.any() or core.rms(baseline[2][band]) > config['quality']['repeat_rms_db']:
        raise InsufficientBand('基準測定の連続有効帯域・反復品質不足')
    _, anchor = core.errors(np.atleast_2d(baseline[0]), band, config)
    measure_comparison = measure if measure_with_band is None else lambda label, filters: measure_with_band(label, filters, band)
    best, best_filters = baseline, []
    history = []
    for index in range(1, (min(iterations,1) if manual_filters is not None else iterations)+1):
        if manual_filters is not None:
            manual = validate_filters(config,row['id'],manual_filters)
            design = dict(eligible=bool(manual),filters=manual,predicted_improvement_db=None)
        else:
            design = residual_candidate(best[0], band, config, anchor, best_filters)
        if not design['eligible']:
            break
        filters = validate_filters(config, row['id'], design['filters'])
        if manual_filters is not None and any(not band[np.argmin(abs(core.GRID-f['frequency_hz']))] for f in filters):
            event=dict(iteration=index,accepted=False,filters=filters,reason='手動PEQの中心帯域品質不足')
            history.append(event);record(event)
            break
        trial = measure_comparison(f'B{index}', filters)
        restored = measure_comparison(f'A2-{index}', [])
        if candidate_check is not None and not candidate_check(f'B{index}'):
            event=dict(iteration=index,accepted=False,filters=filters,reason='歪み・音量別応答の候補検証不合格')
            history.append(event);record(event)
            break
        comparison_band = common_reliable_band(band, [baseline, best, trial, restored], config) if partial else band
        if partial and (not comparison_band.any() or any(not comparison_band[np.argmin(abs(core.GRID-f['frequency_hz']))] for f in filters)):
            event = dict(iteration=index, accepted=False, filters=filters, reason='候補の補正中心帯域を実測確認できません',
                         valid_ranges_hz=ranges(comparison_band))
            history.append(event)
            record(event)
            if not comparison_band.any() or np.array_equal(comparison_band, band) or best_filters:
                break
            band = comparison_band
            continue
        for measurement in (trial, restored):
            if partial:
                continue
            if (not np.all(measurement[1][band])
                    or np.max(measurement[2][band]) > config['quality']['repeat_p95_db']
                    or core.rms(measurement[2][band]) > config['quality']['repeat_rms_db']):
                raise ValueError('比較測定で基準の有効帯域・反復品質を維持できません')
        comparison = evaluate(baseline[0], trial[0], restored[0], comparison_band, config, anchor, filters)
        relative = evaluate(best[0], trial[0], best[0], comparison_band, config, anchor, filters)
        accepted = comparison['accepted'] and relative['accepted']
        event = dict(comparison, iteration=index, accepted=accepted, filters=filters,
                     predicted_improvement_db=design['predicted_improvement_db'],
                     incremental_improvement_db=relative['improvement_db'], valid_ranges_hz=ranges(comparison_band))
        if comparison['accepted'] and not accepted:
            event['reason'] = '最良候補からの実測改善不足'
        history.append(event)
        record(event)
        if not accepted:
            break
        band = comparison_band
        best, best_filters = trial, filters
    target = core.target(config)[band]
    before = baseline[0][band]-anchor[0]
    after = best[0][band]-anchor[0]
    return dict(accepted=bool(best_filters), best_filters=best_filters, iterations=history,
                reason=history[-1]['reason'] if history else '残差改善不足・収束',
                valid_ranges_hz=ranges(band), frequency_hz=core.GRID[band].tolist(),
                before=before.tolist(), after=after.tolist(), target=target.tolist(), anchor_db=float(anchor[0]),
                before_db=core.rms(before-target), after_db=core.rms(after-target),
                improvement_db=core.rms(before-target)-core.rms(after-target))
