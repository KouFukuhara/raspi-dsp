"""Bounded offline candidate search. No audio devices or DSP clients are opened."""
from copy import deepcopy
import json
from pathlib import Path
from datetime import date
import uuid

import numpy as np

from . import advanced
from .camilla import protected_preview
from .feedback import common_reliable_band
from .filters import equalizer_response, validate_filters
from .measurement import output_plan, ranges
from .measurement_model import load_model, save_model, validate_coherent_model
from .model import atomic_json, fingerprint
from .numerics import core
from .paths import RUNS_DIR


# Virtual comparison policy. The measurement/adoption quality gates are separate.
MAX_POSITION_DEGRADATION_DB = 0.5
TARGET_RMS_GOAL_DB = 4.0


def position_quality(observations):
    """Score locations equally from fixed-band, fixed-anchor RMS pairs.

    For each position, average available observations within each category,
    then average categories. An absent category never creates a synthetic score.
    Also bound each available observation so averaging cannot hide degradation.
    """
    locations = {}
    worst_degradation = 0.
    for position, categories in observations.items():
        means = []
        for pairs in categories.values():
            values = np.asarray(pairs, dtype=float)
            if values.ndim != 2 or values.shape[1] != 2 or not len(values) or not np.isfinite(values).all():
                raise ValueError('位置別RMS評価データ不正')
            means.append(values.mean(axis=0))
            worst_degradation = max(worst_degradation, float(np.max(values[:,1]-values[:,0])))
        if not means:
            raise ValueError('位置別RMS評価データ不足')
        before, after = np.mean(means, axis=0)
        locations[position] = dict(before_db=float(before), after_db=float(after),
            improvement_db=float(before-after), target_goal_achieved=bool(after<=TARGET_RMS_GOAL_DB),
            target_goal_excess_db=float(max(0.,after-TARGET_RMS_GOAL_DB)))
    if not locations:
        raise ValueError('位置別RMS評価データ不足')
    return dict(positions=locations, mean_improvement_db=float(np.mean([v['improvement_db'] for v in locations.values()])),
        maximum_observed_degradation_db=worst_degradation, allowed_degradation_db=MAX_POSITION_DEGRADATION_DB,
        target_rms_goal_db=TARGET_RMS_GOAL_DB, within_degradation_limit=worst_degradation<=MAX_POSITION_DEGRADATION_DB+1e-9)


def _fit_output(config, row, model, index, constraint, *, comparisons=None, broad_anchor=False):
    values = model.magnitude[:,index]
    band = np.all(model.valid[:,index],axis=(0,1))
    lo, hi = row['correction_hz']
    band &= (core.GRID>=lo)&(core.GRID<=hi)
    # Anchor on the repeatable passband, but fit only where diagnostics pass.
    reference = common_reliable_band(band, [], config) if broad_anchor else None
    if constraint is not None:
        band &= constraint
    band = common_reliable_band(band, [], config)
    if not band.any():
        return None
    # Last repeat is independent of the filter fitting and reference anchor.
    training = values[:,:-1].mean(axis=1)
    validation = values[:,-1]
    target = core.target(config)
    error, anchor = core.errors(training,reference if broad_anchor else band,config)
    test_error = validation-anchor[:,None]-target
    peq, response = core.fit_peq(error,band,config,guard_band=reference) if broad_anchor else core.fit_peq(error,band,config)
    peq = validate_filters(config,row['id'],peq)
    candidates = {'iir': (peq,None)}
    length_reports={}
    def summarize(kind,details):
        if comparisons is None:
            return
        for trial in details['candidates']:
            comparisons.append(dict(output=row['id'],mode=kind,peq_scale=details.get('peq_scale'),
                taps=trial['taps'],selected_length=trial['taps']==details['selected_taps'],
                training_improvement_db=trial.get('training_improvement_db'),reason=trial['reason']))
    for kind, initial in (('fir',[]),('hybrid',peq)):
        if kind=='hybrid' and not peq:
            continue
        choices=[]
        reports=[]
        for filters,h,details in advanced.hybrid_candidates(config,row,error,band,initial):
            summarize(kind,details)
            reports.append(details)
            if h is None:
                continue
            _,eq=equalizer_response(filters,config['sample_rate'],core.GRID)
            corrected=error[:,band]+eq[band]+advanced.fir_response(h,core.GRID[band])
            rms=np.sqrt(np.mean(corrected**2,axis=1))
            from .optimization import settings
            score=float(rms.mean()+settings()['fir']['worst_position_weight']*rms.max())
            choices.append((score,filters,h,details))
        if choices:
            _,filters,h,details=min(choices,key=lambda choice:choice[0])
            candidates[kind]=(filters,h)
            length_reports[kind]=dict(details,compared_peq_scales=[r['peq_scale'] for r in reports])
    # Linear/mixed phase stay research-only, with the same precursor and length checks.
    data=dict(frequency_hz=core.GRID[band].tolist(),valid_ranges_hz=ranges(band),
              after=error.min(axis=0)[band].tolist(),target=np.zeros(band.sum()).tolist(),best_filters=[])
    for phase in ('linear','mixed'):
        name='fir_'+phase
        h,length_reports[name]=advanced.select_fir_length(config,row,data,error[:,band],phase=phase)
        summarize(name,length_reports[name])
        if h is not None:
            candidates[name]=([],h)
    result = {}
    for kind,(filters,fir) in candidates.items():
        _, correction = equalizer_response(filters,config['sample_rate'],core.GRID)
        if fir is not None:
            correction += advanced.fir_response(fir)
        train_before = np.sqrt(np.mean(error[:,band]**2,axis=1))
        test_before = np.sqrt(np.mean(test_error[:,band]**2,axis=1))
        train_after = np.sqrt(np.mean((error[:,band]+correction[band])**2,axis=1))
        test_after = np.sqrt(np.mean((test_error[:,band]+correction[band])**2,axis=1))
        training_eligible=bool(np.min(train_before-train_after)>=-MAX_POSITION_DEGRADATION_DB-1e-8
            and np.mean(train_before-train_after)>=config['quality']['improvement_db'] and (filters or fir))
        def preserves_passband(errors):
            if not broad_anchor:
                return True
            old = errors[:,reference]
            delta = correction[reference]
            return bool(np.all(np.mean((old+delta)**2,axis=1)<=np.mean(old**2,axis=1)+1e-8)
                        and not np.any((old < -2) & (delta < -.5-1e-8)))
        training_eligible = training_eligible and preserves_passband(error)
        independently_improved = bool(training_eligible and preserves_passband(test_error)
            and np.min(test_before-test_after)>=-MAX_POSITION_DEGRADATION_DB-1e-8
            and np.mean(test_before-test_after)>=config['quality']['improvement_db'])
        result[kind] = dict(filters=filters,fir=fir,reference_db=anchor.tolist(),valid_ranges_hz=ranges(band),
            frequency_hz=core.GRID[band].tolist(),target=target[band].tolist(),
            before=(validation[0,band]-anchor[0]).tolist(),
            predicted_after=(validation[0,band]-anchor[0]+correction[band]).tolist(),
            training_before_db=train_before.tolist(),training_after_db=train_after.tolist(),
            validation_before_db=test_before.tolist(),validation_after_db=test_after.tolist(),
            validation_improvement_db=float(np.mean(test_before-test_after)),
            training_improvement_db=float(np.mean(train_before-train_after)),training_eligible=training_eligible,
            fir_length_comparison=length_reports.get(kind),
            target_rms_goal_db=TARGET_RMS_GOAL_DB,
            target_goal_achieved=[bool(value<=TARGET_RMS_GOAL_DB) for value in test_after],
            eligible=independently_improved and bool(filters or fir))
    return result


def design(config, model, *, constraints=None, independent=False, coherent=None):
    """Compare mode families on the same held-out repeat and fixed anchors."""
    if model.outputs != [r['id'] for r in output_plan(config)]:
        raise ValueError('設計モデルの出力割当不一致')
    constraints = constraints or {}
    rows = output_plan(config)
    comparisons=[]
    by_output = {row['id']:_fit_output(config,row,model,i,constraints.get(row['id']),comparisons=comparisons,broad_anchor=independent)
                 for i,row in enumerate(rows)}
    modes = {}
    hw = config['hat_workflow']
    capture = hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
    for kind in ('iir','fir','hybrid','fir_linear','fir_mixed'):
        filters, firs, gains, training_gains = {}, {}, [], []
        independent_pass=True
        output_results = {}
        for row in rows:
            output = row['id']
            value = (by_output[output] or {}).get(kind)
            if value is None:
                continue
            output_results[output] = {k:v for k,v in value.items() if k not in ('filters','fir')}
            if value['training_eligible']:
                independent_pass &= value['eligible']
                training_gains.append(value['training_improvement_db'])
                filters[output] = value['filters']
                if value['fir'] is not None:
                    firs[output] = value['fir']
                gains.append(value['validation_improvement_db'])
        # Linear/mixed phase candidates alter absolute latency. Preserve their
        # predictions, but do not make them eligible without common timing data.
        phase_ok = kind not in ('fir_linear','fir_mixed')
        training_eligible = bool(any(filters.values()) or firs) and phase_ok
        eligible = training_eligible and independent_pass
        reason = '独立反復で改善・実測検証待ち' if eligible else ('共通時間基準の検証が必要' if not phase_ok else '独立反復で改善候補なし')
        if training_eligible:
            try:
                _, manifest = protected_preview(config,capture,hw['playback_device'],filters=filters,firs=firs)
                configuration_hash=manifest['configuration_hash']
            except ValueError as error:
                eligible=False;training_eligible=False;reason=str(error);configuration_hash=None
        else:
            configuration_hash=None
        score=float(sum(gains)/len(rows)) if gains else 0.
        observations = {}
        for i, position in enumerate(model.positions):
            pairs = [(value['validation_before_db'][i],
                      value['validation_after_db'][i] if output in filters else value['validation_before_db'][i])
                     for output,value in output_results.items()]
            if pairs:
                observations[position] = {'individual': pairs}
        quality = position_quality(observations) if observations else None
        modes[kind]=dict(eligible=eligible,training_eligible=training_eligible,reason=reason,score_db=score,
            training_score_db=float(sum(training_gains)/len(rows)),
            estimated_taps=sum(len(x) for x in firs.values()),outputs=output_results,
            filters=filters,firs=firs,configuration_hash=configuration_hash,position_quality=quality)
    ranked=sorted((kind for kind in modes if modes[kind]['training_eligible']),
                  key=lambda kind:-modes[kind]['training_score_db'])
    chosen=None
    if ranked:
        optimum=modes[ranked[0]]['training_score_db']
        chosen=min((kind for kind in ranked if modes[kind]['training_score_db']>=optimum-.05),
                   key=lambda kind:(modes[kind]['estimated_taps']+16*sum(len(x) for x in modes[kind]['filters'].values()),
                                    -modes[kind]['training_score_db']))
    if independent:
        from .four_branch import search
        mode = search(config,model.outputs,model.positions,by_output,coherent or {})
        modes['independent'] = mode
        chosen = 'independent' if mode['training_eligible'] else None
        ranked = [chosen] if chosen else []
    selected=chosen if chosen and modes[chosen]['eligible'] else None
    return dict(schema_version=1, predicted=True, measured=False, settings_hash=model.settings_hash,
        design_settings_hash=fingerprint(config),positions=model.positions,outputs=model.outputs,
        phase_reference='individual_marker',crossover_status='共通基準と合成実測の検証後に探索',
        diagnostic_constraints=bool(constraints),ranked=ranked,modes=modes,fir_comparisons=comparisons,
        virtual_quality_policy=dict(max_position_degradation_db=MAX_POSITION_DEGRADATION_DB,target_rms_goal_db=TARGET_RMS_GOAL_DB),
        selection_repeat='training',training_selected=chosen,selected=selected,
        revalidation_required=bool(chosen and not selected))


def coherent_search(config, models, *, positions=None, initial_arrivals=None):
    """Search only the measured fixed crossover; other settings need a new A."""
    from .alignment import search_fixed
    from .crossover import selected_sections, search_plans
    rows=output_plan(config)
    fixed=selected_sections(config)
    frequencies=[section['frequency_hz'] for sections in fixed.values() for section in sections]
    comparison_band=(min(frequencies)/2**.25,max(frequencies)*2**.25) if frequencies else None
    result=search_fixed(config,models,positions=positions,comparison_band=comparison_band,
                        initial_arrivals=initial_arrivals)
    try:
        result['alternative_crossovers']=[dict(high_outputs=plan['high_outputs'],low_outputs=plan['low_outputs'],
             trials=plan['trials'],requires_new_baseline=True) for plan in search_plans(config,rows)]
    except (ValueError,KeyError,OSError):
        result['alternative_crossovers']=[]
    return result


def shared_constraints(config,model,report,constraints):
    from .measurement_model import excitation_compatibility
    from .diagnostics import settings as diagnostic_settings
    output_records={item['position']:{row['id']:row for row in item.get('outputs',[])}
                    for item in report.get('initial_positions',[])}
    compatible,excitation=excitation_compatibility(model,output_records,diagnostic_settings()['maximum_level_deviation_db'])
    if len(model.positions)>1:
        if constraints is None and not report.get('collection'):
            constraints=compatible
        else:
            masks={}
            for output in model.outputs:
                mask=compatible[output].copy()
                if constraints is not None:
                    mask &= np.asarray(constraints.get(output,np.zeros(len(core.GRID),bool)),bool)
                for pos in model.positions:
                    diag=output_records.get(pos,{}).get(output,{}).get('diagnostics',{}).get('A',{})
                    mask &= np.isin(core.GRID,diag.get('valid_frequency_hz',[])) & (diag.get('accepted') is True)
                masks[output]=mask
            constraints=masks
    return constraints,excitation


def from_run(source, config, *, positions=None, settings_hash=None, constraints=None, destination=None, coherent_source=None, joint_study=False, independent=False):
    model=load_model(source,config,positions=positions,settings_hash=settings_hash)
    report=json.loads((Path(source)/'report.json').read_text())
    constraints,excitation=shared_constraints(config,model,report,constraints)
    coherent=validate_coherent_model(source if coherent_source is None else coherent_source,config,model.positions)
    result=design(config,model,constraints=constraints,independent=independent,coherent=coherent)
    from .optimization import settings
    result['optimization_policy']=settings()
    result['excitation_compatibility']=excitation
    if coherent:
        if any(value.get('independent_phase_verified') for value in coherent.values()):
            result['phase_reference']='verified_common_reference'
        result['coherent_groups']=[dict(position=key[0],group=key[1],validation_rms_db=value['validation_rms_db'],
            valid_ranges_hz=value['valid_ranges_hz'],
            independent_phase_verified=value.get('independent_phase_verified',False),
            phase_verified_ranges_hz=value.get('phase_verified_ranges_hz',[])) for key,value in coherent.items()]
    timing=report.get('timing',{})
    arrivals=timing.get('before') if timing.get('reference_verified') and set(timing.get('before',{}))==set(model.outputs) else None
    result['coherent_search']=coherent_search(config,coherent,positions=model.positions,initial_arrivals=arrivals)
    from .input_design import read_group_measurements, design_input_eq
    direct=read_group_measurements(source if coherent_source is None else coherent_source,
                                  config,model.positions,coherent)
    result['input_eq_design']=design_input_eq(config,direct,model.positions,diagnostic_masks=constraints)
    if joint_study:
        from .offline_review import time_review
        result['time_review']=time_review(source if coherent_source is None else coherent_source,config,
                                          direct,model.positions,result['input_eq_design'])
        from .joint_study import compare
        studies=[compare(config,direct,model.positions)]
        mode=result.get('selected')
        if mode and direct:
            studies.append(compare(config,direct,model.positions,mode=mode,eq=result['modes'][mode]))
        result['joint_studies']=studies

    destination=Path(destination) if destination else RUNS_DIR/'offline_design'/uuid.uuid4().hex
    save_model(model,destination)
    if coherent:
        entries=list(coherent.items())
        electrical=np.zeros((len(entries),len(model.outputs),len(core.GRID)),complex)
        for index,(_,item) in enumerate(entries):
            electrical[index,item['active']]=item['electrical']
        transfer=np.asarray([item['transfer'] for _,item in entries])
        np.savez_compressed(destination/'coherent-model.npz',frequency=core.GRID,
            positions=[key[0] for key,_ in entries],groups=[key[1] for key,_ in entries],
            output_ids=model.outputs,reference_ids=[item['reference'] for _,item in entries],
            transfer_real=transfer.real,transfer_imag=transfer.imag,
            electrical_real=electrical.real,electrical_imag=electrical.imag,
            mask_phase=np.asarray([item['valid'] for _,item in entries]),
            mask_independent_phase=np.asarray([item.get('phase_verified',np.zeros(len(core.GRID),bool)) for _,item in entries]),
            validation_rms_db=np.asarray([item['validation_rms_db'] for _,item in entries]))
    result.update(id=destination.name,source_run=Path(source).name,
                  coherent_source_run=Path(source if coherent_source is None else coherent_source).name,
                  created_date=date.today().isoformat())
    atomic_json(destination/'report.json',result)
    return result


def residual_feedback(source, config, original_model_hash, observations, candidate, destination, *, constraints=None, independent=False, coherent_source=None):
    """Update training-only model from measured B minus predicted B; keep A immutable."""
    model=load_model(source,config,settings_hash=original_model_hash)
    report=json.loads((Path(source)/'report.json').read_text())
    constraints,_=shared_constraints(config,model,report,constraints)
    changes=[]
    seen=set()
    for row in observations:
        if not row.get('accepted') or row.get('baseline_drift_db',float('inf'))>min(1.,config['quality']['baseline_rms_db']):
            continue
        output=row['id']; index=model.outputs.index(output)
        if output in seen:
            raise ValueError('残差測定の出力が重複しています')
        seen.add(output)
        frequencies=np.asarray(row['frequency_hz'])
        band=np.isin(core.GRID,frequencies)
        if (not frequencies.size or not np.array_equal(core.GRID[band],frequencies)
                or not np.isfinite(row['baseline_drift_db']) or row['baseline_drift_db']<0):
            continue
        _, response=equalizer_response(candidate['filters'].get(output,[]),config['sample_rate'],core.GRID)
        if output in candidate['firs']:
            response+=advanced.fir_response(candidate['firs'][output])
        if any(np.shape(row[k])!=frequencies.shape or not np.isfinite(row[k]).all()
               for k in ('before','after','target')):
            continue
        residual=np.asarray(row['after'])-np.asarray(row['before'])-response[band]
        if not np.isfinite(residual).all():
            continue
        # B and A2 are measured at the center. Do not extrapolate the residual
        # to other positions or replace the independent validation repeat.
        from .feedback import bounded_residual_update
        use=np.asarray(row['before'])-np.asarray(row['target'])>=-12.
        valid=band.copy()
        valid[band]=use
        valid &= model.valid[0,index,:-1].all(axis=0)
        if constraints is not None:
            valid &= constraints.get(output,False)
        if not valid.any():
            continue
        update=bounded_residual_update(residual[valid[band]])
        model.magnitude[0,index,:-1][:,valid]+=update[None,:]
        changes.append(dict(output=output,prediction_error_db=float(core.rms(residual)),updated_bins=int(valid.sum()),
                            max_model_update_db=float(np.max(abs(update),initial=0.))))
    if not changes:
        return dict(selected=None,reason='品質確認済みの残差データなし',changes=[])
    coherent = validate_coherent_model(coherent_source or source,config,model.positions) if independent else None
    result=design(config,model,constraints=constraints,independent=independent,coherent=coherent)
    selected=result.get('selected')
    if selected:
        mode=result['modes'][selected]
        from .feedback import total_filter_change
        delta=total_filter_change(config,candidate['filters'],mode['filters'],candidate['firs'],mode['firs'])
        result['filter_change_max_db']=delta
        if max(delta.values(),default=0.)>1.+1e-8:
            result.update(selected=None,reason='残差候補の全段応答変更幅が1 dBを超過')
        else:
            from .input_design import filter_response
            gains=[]
            for index,output in enumerate(model.outputs):
                info=mode['outputs'].get(output)
                if not info:
                    continue
                band=np.isin(core.GRID,info['frequency_hz'])
                if not band.any():
                    continue
                training=model.magnitude[:,index,:-1].mean(axis=1)
                error,_=core.errors(training,band,config)
                old=core.db(filter_response(candidate['filters'].get(output,[]),candidate['firs'].get(output),config['sample_rate']))
                new=core.db(filter_response(mode['filters'].get(output,[]),mode['firs'].get(output),config['sample_rate']))
                gains.extend((np.sqrt(np.mean((error[:,band]+old[band])**2,axis=1))-
                              np.sqrt(np.mean((error[:,band]+new[band])**2,axis=1))).tolist())
            incremental=float(np.mean(gains)) if gains else 0.
            result['predicted_incremental_improvement_db']=incremental
            if not gains or min(gains)<-1e-9 or incremental<max(.35,config['quality']['improvement_db']):
                result.update(selected=None,reason='残差更新後の予測改善量不足・収束')
    result.update(changes=changes,source_run=Path(source).name,created_date=date.today().isoformat())
    save_model(model,destination)
    atomic_json(Path(destination)/'report.json',result)
    return result
