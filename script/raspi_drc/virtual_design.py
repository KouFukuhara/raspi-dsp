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


def _fit_output(config, row, model, index, constraint):
    values = model.magnitude[:,index]
    band = np.all(model.valid[:,index],axis=(0,1))
    lo, hi = row['correction_hz']
    band &= (core.GRID>=lo)&(core.GRID<=hi)
    if constraint is not None:
        band &= constraint
    band = common_reliable_band(band, [], config)
    if not band.any():
        return None
    # Last repeat is independent of the filter fitting and reference anchor.
    training = values[:,:-1].mean(axis=1)
    validation = values[:,-1]
    target = core.target(config)
    error, anchor = core.errors(training,band,config)
    test_error = validation-anchor[:,None]-target
    peq, response = core.fit_peq(error,band,config)
    peq = validate_filters(config,row['id'],peq)
    candidates = {'iir': (peq, None), 'fir': ([], None), 'hybrid': (peq,None)}
    for kind, initial in (('fir',[]),('hybrid',peq)):
        _, eq = equalizer_response(initial,config['sample_rate'],core.GRID)
        # Correct only excess shared by all positions.
        residual = np.min(error+eq,axis=0)
        data = dict(frequency_hz=core.GRID[band].tolist(),valid_ranges_hz=ranges(band),
                    after=residual[band].tolist(),target=np.zeros(np.count_nonzero(band)).tolist(),
                    best_filters=initial)
        for phase in ('minimum','linear','mixed') if kind=='fir' else ('minimum',):
            coefficients = advanced.design_fir(config,row,data,phase=phase)
            if coefficients is not None:
                candidates[kind if phase=='minimum' else 'fir_'+phase] = (initial,coefficients)
    result = {}
    for kind,(filters,fir) in candidates.items():
        _, correction = equalizer_response(filters,config['sample_rate'],core.GRID)
        if fir is not None:
            correction += advanced.fir_response(fir)
        train_before = np.sqrt(np.mean(error[:,band]**2,axis=1))
        test_before = np.sqrt(np.mean(test_error[:,band]**2,axis=1))
        train_after = np.sqrt(np.mean((error[:,band]+correction[band])**2,axis=1))
        test_after = np.sqrt(np.mean((test_error[:,band]+correction[band])**2,axis=1))
        independently_improved = bool(np.min(train_before-train_after)>=-MAX_POSITION_DEGRADATION_DB-1e-8
            and np.min(test_before-test_after)>=-MAX_POSITION_DEGRADATION_DB-1e-8
            and np.mean(test_before-test_after)>=config['quality']['improvement_db'])
        result[kind] = dict(filters=filters,fir=fir,valid_ranges_hz=ranges(band),
            frequency_hz=core.GRID[band].tolist(),target=target[band].tolist(),
            before=(validation[0,band]-anchor[0]).tolist(),
            predicted_after=(validation[0,band]-anchor[0]+correction[band]).tolist(),
            training_before_db=train_before.tolist(),training_after_db=train_after.tolist(),
            validation_before_db=test_before.tolist(),validation_after_db=test_after.tolist(),
            validation_improvement_db=float(np.mean(test_before-test_after)),
            target_rms_goal_db=TARGET_RMS_GOAL_DB,
            target_goal_achieved=[bool(value<=TARGET_RMS_GOAL_DB) for value in test_after],
            eligible=independently_improved and bool(filters or fir))
    return result


def design(config, model, *, constraints=None):
    """Compare mode families on the same held-out repeat and fixed anchors."""
    if model.outputs != [r['id'] for r in output_plan(config)]:
        raise ValueError('設計モデルの出力割当不一致')
    constraints = constraints or {}
    rows = output_plan(config)
    by_output = {row['id']:_fit_output(config,row,model,i,constraints.get(row['id']))
                 for i,row in enumerate(rows)}
    modes = {}
    hw = config['hat_workflow']
    capture = hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
    for kind in ('iir','fir','hybrid','fir_linear','fir_mixed'):
        filters, firs, gains = {}, {}, []
        output_results = {}
        for row in rows:
            output = row['id']
            value = (by_output[output] or {}).get(kind)
            if value is None:
                continue
            output_results[output] = {k:v for k,v in value.items() if k not in ('filters','fir')}
            if value['eligible']:
                filters[output] = value['filters']
                if value['fir'] is not None:
                    firs[output] = value['fir']
                gains.append(value['validation_improvement_db'])
        # Linear/mixed phase candidates alter absolute latency. Preserve their
        # predictions, but do not make them eligible without common timing data.
        phase_ok = kind not in ('fir_linear','fir_mixed')
        eligible = bool(any(filters.values()) or firs) and phase_ok
        reason = '独立反復で改善・実測検証待ち' if eligible else ('共通時間基準の検証が必要' if not phase_ok else '独立反復で改善候補なし')
        if eligible:
            try:
                _, manifest = protected_preview(config,capture,hw['playback_device'],filters=filters,firs=firs)
                configuration_hash=manifest['configuration_hash']
            except ValueError as error:
                eligible=False;reason=str(error);configuration_hash=None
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
        modes[kind]=dict(eligible=eligible,reason=reason,score_db=score,outputs=output_results,
            filters=filters,firs=firs,configuration_hash=configuration_hash,position_quality=quality)
    ranked=sorted((kind for kind in modes if modes[kind]['eligible']), key=lambda kind:-modes[kind]['score_db'])
    return dict(schema_version=1, predicted=True, measured=False, settings_hash=model.settings_hash,
        design_settings_hash=fingerprint(config),positions=model.positions,outputs=model.outputs,
        phase_reference='individual_marker',crossover_status='共通基準と合成実測の検証後に探索',
        diagnostic_constraints=bool(constraints),ranked=ranked,modes=modes,
        virtual_quality_policy=dict(max_position_degradation_db=MAX_POSITION_DEGRADATION_DB,target_rms_goal_db=TARGET_RMS_GOAL_DB),
        selected=ranked[0] if ranked else None)


def coherent_search(config, models):
    """Rank realizable crossover, trim, polarity and delay variants on validated groups."""
    from scipy.signal import sosfreqz
    from . import crossover
    from .filters import signal_sos
    rows=output_plan(config)
    if not models:
        return dict(eligible=False,reason='独立合成Aで検証された共通位相帯域なし',candidates=[])
    try:
        plans=crossover.search_plans(config,rows)
    except (ValueError,KeyError,OSError) as error:
        return dict(eligible=False,reason=str(error),candidates=[])
    required=[(p,g) for p in {key[0] for key in models} for g in ('all','left','right')]
    if not all(key in models for key in required):
        return dict(eligible=False,reason='全体・左右の共通位相モデルが不足',candidates=[])
    baseline=np.asarray([sosfreqz(signal_sos(row,config['sample_rate']),worN=core.GRID,fs=config['sample_rate'])[1] for row in rows])
    options=config['hat_workflow']['advanced'];rate=config['sample_rate']
    cases=[(dict(name='baseline'),config,{})]
    for plan in plans:
        for trial in plan['trials']:
            candidate=crossover.candidate_config(config,trial,plan)
            cases.append((dict(crossover=trial,evaluation_octaves=plan['evaluation_octaves']),candidate,{}))
            step=round(plan['phase_step_ms']*rate/1000)
            if step<=options['timing_max_ms']*rate/1000:
                for outputs in (plan['low_outputs'],plan['high_outputs']):
                    cases.append((dict(crossover=trial,evaluation_octaves=plan['evaluation_octaves']),candidate,{output:step for output in outputs}))
            inverted=deepcopy(candidate)
            for row in inverted['outputs']:
                if row['id'] in plan['low_outputs']:
                    row['polarity']=-row.get('polarity',1)
            cases.append((dict(crossover=trial,evaluation_octaves=plan['evaluation_octaves'],polarity_trial=True),inverted,{}))
            trimmed=deepcopy(candidate)
            for row in trimmed['outputs']:
                if row['id'] in plan['low_outputs']:
                    row['trim_db']=max(-12.,row.get('trim_db',0)-1)
            cases.append((dict(crossover=trial,evaluation_octaves=plan['evaluation_octaves'],trim_trial=True),trimmed,{}))
    results=[]
    hw=config['hat_workflow']
    capture=hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
    for label,candidate,delays in cases:
        try:
            _,manifest=protected_preview(candidate,capture,hw['playback_device'],delays=delays)
        except ValueError:
            continue
        candidate_rows=output_plan(candidate)
        native=np.asarray([sosfreqz(signal_sos(row,rate),worN=core.GRID,fs=rate)[1] for row in candidate_rows])
        correction=np.divide(native,baseline,out=np.ones_like(native),where=abs(baseline)>1e-8)
        for index,row in enumerate(rows):
            correction[index]*=np.exp(-2j*np.pi*core.GRID*delays.get(row['id'],0)/rate)
        scores=[];train=[];details=[];training_observations={};validation_observations={}
        for key in required:
            model=models[key];active=model['active'];band=model['valid'].copy()
            if 'crossover' in label:
                frequency=label['crossover']['frequency_hz']
                band &= (core.GRID>=frequency/2**label['evaluation_octaves'])&(core.GRID<=frequency*2**label['evaluation_octaves'])
            if not band.any() or np.count_nonzero(band)<10:
                break
            updated=np.sum(model['transfer'][active]*model['electrical'][:,None,:]*correction[active,None,:],axis=0)
            # Keep the observed A and its fixed reference. Use only the predicted
            # difference rather than substituting the prediction for the measurement.
            before=model['measured']
            after=before+core.db(updated)-core.db(model['predicted'])
            target=core.target(config)
            anchor=np.median(before[:-1,band]-target[band])
            a=np.sqrt(np.mean((before[:,band]-anchor-target[band])**2,axis=1))
            b=np.sqrt(np.mean((after[:,band]-anchor-target[band])**2,axis=1))
            train.append(float(np.mean(a[:-1]-b[:-1])));scores.append(float(a[-1]-b[-1]))
            training_observations.setdefault(key[0],{}).setdefault('combined',[]).append((float(a[:-1].mean()),float(b[:-1].mean())))
            validation_observations.setdefault(key[0],{}).setdefault('combined',[]).append((float(a[-1]),float(b[-1])))
            details.append(dict(position=key[0],group=key[1],validation_improvement_db=scores[-1],
                validation_rms_db=model['validation_rms_db'],valid_ranges_hz=ranges(band)))
        if len(scores)!=len(required):
            continue
        training_quality=position_quality(training_observations)
        validation_quality=position_quality(validation_observations)
        eligible=bool(training_quality['within_degradation_limit'] and validation_quality['within_degradation_limit']
                      and validation_quality['mean_improvement_db']>=config['quality']['improvement_db'])
        results.append(dict(label,delays=delays,eligible=eligible,score_db=validation_quality['mean_improvement_db'],groups=details,
            training_position_quality=training_quality,validation_position_quality=validation_quality,
            configuration_hash=manifest['configuration_hash'],crossovers=crossover.selected_sections(candidate),
            trims_db={row['id']:row.get('trim_db',0) for row in candidate_rows},
            polarities={row['id']:row.get('polarity',1) for row in candidate_rows}))
    ranked=sorted((row for row in results if row['eligible']),key=lambda row:-row['score_db'])
    return dict(eligible=bool(ranked),reason='複素合成の独立実測検証済み帯域を探索・候補Bの位相再測定が必要',
                selected=ranked[0] if ranked else None,candidates=results)


def from_run(source, config, *, positions=None, settings_hash=None, constraints=None, destination=None, coherent_source=None):
    model=load_model(source,config,positions=positions,settings_hash=settings_hash)
    from .measurement_model import excitation_compatibility
    from .diagnostics import settings as diagnostic_settings
    report=json.loads((Path(source)/'report.json').read_text())
    output_records={item['position']:{row['id']:row for row in item.get('outputs',[])}
                    for item in report.get('initial_positions',[])}
    compatible,excitation=excitation_compatibility(model,output_records,diagnostic_settings()['maximum_level_deviation_db'])
    if len(model.positions)>1:
        if constraints is None:
            constraints = compatible
        else:
            constraints = {output:np.asarray(constraints.get(output,np.zeros(len(core.GRID),bool)))&compatible[output]
                           &np.logical_and.reduce([np.isin(core.GRID,output_records.get(pos,{}).get(output,{}).get('diagnostics',{}).get('A',{}).get('valid_frequency_hz',[])) for pos in model.positions])
                           for output in model.outputs}
    result=design(config,model,constraints=constraints)
    result['excitation_compatibility']=excitation
    coherent=validate_coherent_model(source if coherent_source is None else coherent_source,config,model.positions)
    if coherent:
        result['phase_reference']='verified_common_reference'
        result['coherent_groups']=[dict(position=key[0],group=key[1],validation_rms_db=value['validation_rms_db'],
            valid_ranges_hz=value['valid_ranges_hz']) for key,value in coherent.items()]
    result['coherent_search']=(coherent_search(config,coherent)
        if report.get('options',{}).get('crossover') and not report.get('options',{}).get('fixed_crossover_plan')
        else dict(eligible=False,reason='固定クロス・保護設定を維持',candidates=[]))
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
            validation_rms_db=np.asarray([item['validation_rms_db'] for _,item in entries]))
    result.update(id=destination.name,source_run=Path(source).name,
                  coherent_source_run=Path(source if coherent_source is None else coherent_source).name,
                  created_date=date.today().isoformat())
    atomic_json(destination/'report.json',result)
    return result


def residual_feedback(source, config, original_model_hash, observations, candidate, destination, *, constraints=None):
    """Update training-only model from measured B minus predicted B; keep A immutable."""
    model=load_model(source,config,settings_hash=original_model_hash)
    changes=[]
    for row in observations:
        if not row.get('accepted') or row.get('baseline_drift_db',float('inf'))>config['quality']['baseline_rms_db']:
            continue
        output=row['id']; index=model.outputs.index(output)
        frequencies=np.asarray(row['frequency_hz'])
        band=np.isin(core.GRID,frequencies)
        if np.count_nonzero(band)!=len(frequencies):
            continue
        _, response=equalizer_response(candidate['filters'].get(output,[]),config['sample_rate'],core.GRID)
        if output in candidate['firs']:
            response+=advanced.fir_response(candidate['firs'][output])
        residual=np.asarray(row['after'])-np.asarray(row['before'])-response[band]
        if not np.isfinite(residual).all():
            continue
        # B and A2 are measured at the center. Do not extrapolate the residual
        # to other positions or replace the independent validation repeat.
        bound=config['quality']['repeat_rms_db']
        update=.5*np.clip(residual,-bound,bound)
        model.magnitude[0,index,:-1][:,band]+=update[None,:]
        changes.append(dict(output=output,prediction_error_db=float(core.rms(residual)),updated_bins=int(band.sum())))
    if not changes:
        return dict(selected=None,reason='品質確認済みの残差データなし',changes=[])
    result=design(config,model,constraints=constraints)
    result.update(changes=changes,source_run=Path(source).name,created_date=date.today().isoformat())
    save_model(model,destination)
    atomic_json(Path(destination)/'report.json',result)
    return result
