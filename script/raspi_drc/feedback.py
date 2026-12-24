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


def acceptance(improvement, drift, point_improvements, config, *, candidate=True, missing=False, constraints=None):
    """One acceptance policy for individual, stereo and multipoint measurements."""
    constraints=dict(constraints or {})
    limit=min(1.,config['quality']['baseline_rms_db'])
    invalid=(drift is not None and (not np.isfinite(drift) or drift<0)
             or improvement is not None and not np.isfinite(improvement)
             or not np.isfinite(point_improvements).all())
    threshold=max(.35,config['quality']['improvement_db'],0. if invalid else drift or 0.)
    eps=1e-9
    if any(constraints.get(key) is False for key in ('clipping','protection','load')):
        status,reason='safety_stop','クリップ・保護・負荷制約違反'
    elif invalid or missing or improvement is None or drift is None or not point_improvements:
        status,reason='remeasure','必須経路・基準有効帯域・復元A2の測定不足'
    elif drift>limit+eps:
        status,reason='invalid_reference','基準測定の再現性不足'
    elif not candidate:
        status,reason='no_candidate','補正候補なし'
    elif any(value is not True for value in constraints.values()):
        status,reason='constraint_failed','必須制約の検証不足または不合格'
    elif improvement+eps<threshold or min(point_improvements)<-eps:
        status,reason='insufficient_improvement','実測改善不足'
    else:
        status,reason='accepted','実測改善基準達成'
    return dict(accepted=status=='accepted',status=status,reason=reason,
                acceptance_threshold_db=float(threshold),baseline_drift_limit_db=float(limit),
                constraints=constraints)


def evaluate(baseline, trial, restored, band, config, anchor, filters, *, quality_masks=None, constraints=None):
    """Compare measurements over the original valid band and fixed reference."""
    band=np.asarray(band,bool)
    missing=trial is None or restored is None
    if quality_masks is not None:
        missing |= not all(np.all(np.asarray(mask,bool)[...,band]) for mask in quality_masks)
    if missing:
        return dict(acceptance(None,None,[],config,missing=True,constraints=constraints),before_db=None,
                    after_db=None,improvement_db=None,baseline_drift_db=None,point_improvements_db=[])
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
    point_improvements = (np.sqrt(np.mean(before**2,axis=1))-np.sqrt(np.mean(after**2,axis=1))).tolist()
    return dict(acceptance(improvement,variation,point_improvements,config,candidate=bool(filters),constraints=constraints),
                before_db=before_db,after_db=after_db,improvement_db=improvement,baseline_drift_db=variation,
                point_improvements_db=point_improvements)


def repeat_budget(group_signal,group_wall,outputs,individual_signal,individual_wall,diagnostics,diagnostic_wall):
    # Group totals already include every microphone position. Reserve one
    # complete individual pass and both diagnostics without extending limits.
    return dict(signal_seconds=group_signal+outputs*3*individual_signal+2*sum(diagnostics.values()),
                wall_seconds=group_wall+outputs*3*individual_wall+2*sum(diagnostic_wall.values()))


def _index_round(result,positions,groups):
    if (result.get('complete') is not True or result.get('diagnostics_verified') is False
            or result.get('decision',{}).get('status') in ('invalid_reference','safety_stop','remeasure')):
        return {}
    paths={}
    seen=set()
    for point in result.get('points',[]):
        pos=point['position']
        records=point['groups']
        if not records or pos in seen or (groups is not None and {g['id'] for g in records}!=set(groups)):
            return {}
        seen.add(pos)
        for g in records:
            key=(pos,g['id'])
            if positions is not None and (not g.get('baseline_id') or not g.get('candidate_id')
                    or not g.get('outputs') or 'input_dbfs' not in g or 'attenuation_db' not in g
                    or not np.isfinite(g.get('duration_s',0)) or g.get('duration_s',0)<=0):
                return {}
            freq=np.asarray(g['frequency_hz'],float)
            if (g.get('status') in ('invalid_reference','safety_stop','remeasure') or key in paths or freq.ndim!=1 or not freq.size or not np.all(np.diff(freq)>0)
                    or not np.isfinite(freq).all() or g.get('missing_bins') or not g.get('centers_verified',True)
                    or g.get('baseline_id')!=g.get('restored_id')
                    or not np.isfinite([g['anchor_db'],g.get('attenuation_db',0.),g['baseline_drift_db'],
                                        g.get('input_dbfs',0.)]).all() or g['baseline_drift_db']<0):
                return {}
            for name in ('target','before','after','restored'):
                values=np.asarray(g[name],float)
                if values.shape!=freq.shape or not np.isfinite(values).all():
                    return {}
            paths[key]=g
    return paths if positions is None or set(positions)==seen else {}


def compare_rounds(first, trial, config, *, positions=None, groups=None):
    """Compare a later measured candidate with the best on its original A reference.

    Repeated A levels are translated using the recorded electrical attenuation.
    All positions, paths, frequency bins and target values must match.
    """
    try:
        old,new=(_index_round(item,positions,groups) for item in (first,trial))
    except (ValueError,TypeError,KeyError):
        old,new={},{}
    if trial.get('accepted') is not True or not old or set(old)!=set(new):
        return dict(accepted=False,reason='最良候補と比較する必須経路の品質不足')
    points={};records=[];primary=[]
    for key,a in old.items():
        b=new[key]
        if (a['frequency_hz']!=b['frequency_hz'] or a['target']!=b['target']
                or not a['frequency_hz']
                or a.get('baseline_id')!=b.get('baseline_id')
                or a.get('duration_s')!=b.get('duration_s') or a.get('outputs')!=b.get('outputs')
                or ('input_dbfs' in a)!=('input_dbfs' in b)
                or (a.get('input_dbfs') is not None and abs(a['input_dbfs']-b.get('input_dbfs',float('inf')))>.05)):
            return dict(accepted=False,reason='最良候補の固定評価帯域・ターゲット不一致')
        offset=(b['anchor_db']-b.get('attenuation_db',0.))-(a['anchor_db']-a.get('attenuation_db',0.))
        target=np.asarray(a['target'])
        original=np.asarray(a['before'])
        old_after=np.asarray(a['after']) if first.get('accepted') else original
        before=np.asarray(b['before'])+offset
        after=np.asarray(b['after'])+offset
        restored=np.asarray(b['restored'])+offset
        drift=max(core.rms(original-before),core.rms(original-restored),b['baseline_drift_db'],
                  a['baseline_drift_db'],core.rms(original-np.asarray(a['restored'])))
        if drift>min(1.,config['quality']['baseline_rms_db'])+1e-9:
            return dict(accepted=False,reason='最良候補の固定基準Aの再現性不足',baseline_drift_db=drift)
        improvement=core.rms(old_after-target)-core.rms(after-target)
        original_improvement=core.rms(original-target)-core.rms(after-target)
        records.append(dict(position=key[0],group=key[1],incremental_improvement_db=improvement,
                            original_improvement_db=original_improvement,baseline_drift_db=drift))
        points.setdefault(key[0],[]).append(improvement)
        if key[1] in ('left','right') or not any(k[1] in ('left','right') for k in old):
            primary.append(improvement)
    drift=max(r['baseline_drift_db'] for r in records)
    # Each trial may improve on A yet undo the stereo balance of the best B.
    for position in points:
        if not all((position,side) in old for side in ('left','right')):
            continue
        left,right=(old[position,s] for s in ('left','right'))
        _,i,j=np.intersect1d(left['frequency_hz'],right['frequency_hz'],return_indices=True)
        if not i.size:
            return dict(accepted=False,reason='最良候補と左右共通帯域を照合できません')
        def difference(items,stage):
            def level(side,indices):
                g=items[position,side]
                return np.asarray(g[stage])[indices]+g['anchor_db']-g.get('attenuation_db',0.)
            return level('left',i)-level('right',j)
        best=difference(old,'after' if first.get('accepted') else 'before')
        next_lr=difference(new,'after')
        uncertainty=core.rms(difference(old,'before')-difference(new,'restored'))
        if core.rms(next_lr)>core.rms(best)+min(uncertainty,drift)+1e-9:
            return dict(accepted=False,reason='最良候補より左右差が悪化',position=position,
                        previous_lr_db=core.rms(best),trial_lr_db=core.rms(next_lr))
    improvements=[min(v) for v in points.values()]
    result=acceptance(float(np.mean(primary)),drift,improvements,config)
    result.update(records=records,incremental_improvement_db=float(np.mean(primary)))
    return result


def bounded_residual_update(residual, *, rate=.5, max_change_db=1.):
    """Apply a damped model correction without unbounded extrapolation."""
    value=np.asarray(residual,float)
    if not np.isfinite(value).all() or not 0<rate<=1 or not 0<max_change_db<=1:
        raise ValueError('実測残差更新条件不正')
    return np.clip(rate*value,-max_change_db,max_change_db)


def total_filter_change(config, before, after, before_firs=None, after_firs=None):
    """Maximum realized response change on the dense full-Nyquist grid."""
    from .input_design import filter_response
    rate=config['sample_rate'];grid=np.linspace(0,rate/2,16385)
    before_firs,after_firs=before_firs or {},after_firs or {}
    result={}
    for output in set(before)|set(after)|set(before_firs)|set(after_firs):
        a=filter_response(before.get(output,[]),before_firs.get(output),rate,grid)
        b=filter_response(after.get(output,[]),after_firs.get(output),rate,grid)
        result[output]=float(np.max(abs(core.db(b)-core.db(a))))
    return result


def peq_variants(current, proposed, config):
    """Complete replacements, including small gain steps when a new fit is too large."""
    from copy import deepcopy
    yield proposed
    for i,peak in enumerate(current):
        for change in (-.5,.5):
            gain=peak['gain_db']+change
            if -config['peq']['max_filter_cut_db']<=gain<=0:
                candidate=deepcopy(current)
                if gain==0:
                    del candidate[i]
                else:
                    candidate[i]['gain_db']=gain
                yield candidate
    if len(current)<config['peq']['max_filters']:
        for peak in proposed:
            candidate=dict(peak,gain_db=-.5)
            if not any(f['frequency_hz']==candidate['frequency_hz'] and f['q']==candidate['q'] for f in current):
                yield [*current,candidate]


def residual_candidate(measured, band, config, anchor, current_filters, *, baseline=None):
    """Fit a total PEQ to a damped estimate of A; replace the old correction."""
    from .filters import equalizer_response
    measured=np.atleast_2d(np.asarray(measured,dtype=float))
    anchor=np.asarray(anchor,dtype=float)
    if measured.shape[1]!=len(core.GRID) or anchor.shape!=(len(measured),) or not np.any(band):
        raise ValueError('残差設計の測定条件不正')
    rate=config['sample_rate']
    _,current_response=equalizer_response(current_filters,rate,core.GRID)
    residual=measured-anchor[:,None]-core.target(config)
    uncorrected=residual-current_response
    prediction_error=None;update_db=0.
    if current_filters and baseline is not None:
        a=np.atleast_2d(np.asarray(baseline,float))-anchor[:,None]-core.target(config)
        if a.shape!=residual.shape:
            raise ValueError('残差の固定基準Aが不一致')
        prediction_error=residual-a-current_response
        qualified=band & np.all(a>=-12.,axis=0)
        uncorrected=a.copy()
        update=bounded_residual_update(prediction_error[:,qualified])
        uncorrected[:,qualified]+=update
        update_db=float(np.max(abs(update),initial=0.))
    proposed,_=core.fit_peq(uncorrected,band,config)
    before=core.rms(residual[:,band])
    best=None
    grid=np.linspace(0,rate/2,8193)
    _,old_full=equalizer_response(current_filters,rate,grid)
    for candidate in peq_variants(current_filters,proposed,config) if current_filters else (proposed,):
        if candidate==current_filters:
            continue
        _,full=equalizer_response(candidate,rate,grid)
        step=float(np.max(abs(full-old_full)))
        if (np.min(full)<-config['peq']['max_total_cut_db']-1e-8 or
                current_filters and step>1.+1e-8):
            continue
        _,response=equalizer_response(candidate,rate,core.GRID)
        predicted=residual+response-current_response
        after=core.rms(predicted[:,band])
        improvements=np.sqrt(np.mean(residual[:,band]**2,axis=1))-np.sqrt(np.mean(predicted[:,band]**2,axis=1))
        if min(improvements)>=-1e-9 and before-after>=max(.35,config['quality']['improvement_db']) and (best is None or after<best[0]):
            best=(after,candidate,step)
    after,filters,step=best if best else (before,current_filters,0.)
    return dict(filters=filters,before_db=before,predicted_db=after,predicted_improvement_db=before-after,
                prediction_error_db=float(core.rms(prediction_error[:,band])) if prediction_error is not None else None,
                model_update_max_db=update_db,filter_change_max_db=step,eligible=best is not None,
                reason='次候補の試験測定が必要' if best else '残差改善不足・収束')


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
    best_restored=baseline
    termination='収束・改善不足'
    for index in range(1, (min(iterations,1) if manual_filters is not None else min(iterations,2))+1):
        if manual_filters is not None:
            manual = validate_filters(config,row['id'],manual_filters)
            design = dict(eligible=bool(manual),filters=manual,predicted_improvement_db=None)
        else:
            design = residual_candidate(best[0], band, config, anchor, best_filters,baseline=baseline[0])
        if not design['eligible']:
            termination=design.get('reason','改善不足')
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
        comparison_band = common_reliable_band(band, [baseline,best,trial,restored], config) if partial else band
        quality_ok=(np.array_equal(comparison_band,band) and all(
            np.all(measurement[1][band]) and np.max(measurement[2][band])<=config['quality']['repeat_p95_db']
            and core.rms(measurement[2][band])<=config['quality']['repeat_rms_db'] for measurement in (trial,restored)))
        if not quality_ok:
            event=dict(iteration=index,accepted=False,status='remeasure',filters=filters,
                       reason='比較測定で固定基準の有効帯域・反復品質を維持できません',
                       valid_ranges_hz=ranges(band),missing_ranges_hz=ranges(band & ~comparison_band))
            history.append(event);record(event)
            break
        comparison = evaluate(baseline[0], trial[0], restored[0], comparison_band, config, anchor, filters)
        relative = evaluate(best[0], trial[0], best[0], comparison_band, config, anchor, filters)
        accepted = comparison['accepted'] and relative['accepted'] and relative['improvement_db']+1e-9>=comparison['acceptance_threshold_db']
        from .filters import equalizer_response
        _,response=equalizer_response(filters,config['sample_rate'],core.GRID)
        measured_prediction_error=core.rms((trial[0]-baseline[0]-response)[band])
        event = dict(comparison, iteration=index, accepted=accepted, filters=filters,
                     predicted_improvement_db=design['predicted_improvement_db'],
                     prediction_error_db=measured_prediction_error,model_update_max_db=design.get('model_update_max_db'),
                     filter_change_max_db=design.get('filter_change_max_db'),
                     incremental_improvement_db=relative['improvement_db'], valid_ranges_hz=ranges(comparison_band))
        if comparison['accepted'] and not accepted:
            event['reason'] = '最良候補からの実測改善不足'
        history.append(event)
        record(event)
        if not accepted:
            termination=event['reason']
            break
        best, best_filters,best_restored = trial,filters,restored
    else:
        termination='試行回数上限（初回を含む）'
    target = core.target(config)[band]
    before = baseline[0][band]-anchor[0]
    after = best[0][band]-anchor[0]
    return dict(accepted=bool(best_filters), best_filters=best_filters, iterations=history,
                reason=history[-1]['reason'] if history else '残差改善不足・収束',
                termination=termination,max_trials=min(iterations,2),initial_trial_included=True,
                best_iteration=next((e['iteration'] for e in reversed(history) if e['accepted']),None),
                valid_ranges_hz=ranges(band), frequency_hz=core.GRID[band].tolist(),
                before=before.tolist(), after=after.tolist(), restored=(best_restored[0][band]-anchor[0]).tolist(),
                target=target.tolist(), anchor_db=float(anchor[0]),
                before_db=core.rms(before-target), after_db=core.rms(after-target),
                improvement_db=core.rms(before-target)-core.rms(after-target))
