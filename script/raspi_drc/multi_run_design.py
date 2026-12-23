"""Read saved measurements from multiple locations and design on the Pi."""
import argparse
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import re
import uuid

import numpy as np

from .hat_workflow import prepared_config
from .measurement_model import MeasurementModel, load_model, save_model, validate_coherent_model, excitation_compatibility
from .model import atomic_json, fingerprint
from .numerics import core
from .paths import RUNS_DIR
from .virtual_design import design, position_quality, MAX_POSITION_DEGRADATION_DB
from .feedback import common_reliable_band
from .filters import peak_coefficients, validate_filters
from .measurement import output_plan, ranges
from .camilla import protected_preview
from scipy.signal import freqz


def read(path):
    return json.loads(path.read_text())


def run_path(identifier):
    if not re.fullmatch('[0-9a-f]{32}', identifier):
        raise ValueError('測定IDが不正です')
    path = RUNS_DIR / 'hat_measurement' / identifier
    if not (path / 'report.json').is_file():
        raise ValueError('指定された測定が存在しません')
    return path


def load_locations(sources):
    """Combine independently recorded A-only models and preserve run provenance."""
    if not sources or len({item[0] for item in sources}) != len(sources):
        raise ValueError('測定位置は重複できません')
    first = run_path(sources[0][1])
    initial_report = read(first/'report.json')
    conditions = read(first/'conditions.json')
    config = prepared_config(deepcopy(conditions['config']))
    settings_hash = fingerprint(config)
    from .crossover import fixed_config
    config = fixed_config(config,initial_report.get('options',{}).get('fixed_crossover_plan'))
    config['target_points'] = initial_report['target_points']
    config['quality']['snr_mode'] = initial_report['snr_mode']
    config['measurement']['duration_s'] = min(config['measurement']['duration_s'], 4)
    config['quality']['full_band_measurement'] = bool(initial_report['options'].get('compare_filters'))
    identities = ('settings_hash','calibration_sha256','microphone','original_configuration_hash',
                  'target_points','snr_mode','baseline_crossover_hash')
    models, diagnostic, coherent, position_outputs = [], [], {}, {}
    for position, baseline_id, reference_id in sources:
        baseline, reference = run_path(baseline_id), run_path(reference_id)
        reports = [read(path/'report.json') for path in (baseline,reference)]
        if any(report.get('simulated') is not False or report.get('positions') != [position]
               or any(report.get(key) != initial_report.get(key) for key in identities)
               for report in reports):
            raise ValueError('測定位置・設定・校正・DSP構成の一致を確認できません')
        if baseline != reference and reports[1].get('initial_source_run') != baseline_id:
            raise ValueError('共通時間基準と個別基準Aの出所不一致')
        model = load_model(baseline,config,positions=[position],settings_hash=settings_hash)
        for record in model.records:
            record['source_run'] = baseline_id
        models.append(model)
        position_outputs[position]={row['id']:row for row in reports[0].get('initial_outputs',[])}
        coherent.update(validate_coherent_model(reference,config,[position]))
        diagnostic.append({row['id']:np.isin(core.GRID,row.get('diagnostics',{}).get('A',{}).get('valid_frequency_hz',[]))
                           for row in reports[0].get('initial_outputs',[])})
    if any(model.outputs != models[0].outputs for model in models):
        raise ValueError('基準の出力割当が一致しません')
    model = MeasurementModel([item[0] for item in sources],models[0].outputs,
        *[np.concatenate([getattr(value,key) for value in models],axis=0)
          for key in ('magnitude','valid','transfer','phase_valid','electrical')],
        [record for value in models for record in value.records],settings_hash)
    constraints={output:np.logical_and.reduce([value.get(output,np.zeros(len(core.GRID),bool))
                                               for value in diagnostic]) for output in model.outputs}
    from .diagnostics import settings as diagnostic_settings, diagnostic_coverage
    d=diagnostic_settings()
    compatible,details=excitation_compatibility(model,position_outputs,d['maximum_level_deviation_db'])
    for output in model.outputs:
        constraints[output] &= compatible[output]
    for record in model.records:
        record['excitation_compatibility']=details[record['output']]
        saved=position_outputs.get(record['position'],{}).get(record['output'],{}).get('diagnostics',{}).get('A',{})
        coverage=diagnostic_coverage(saved.get('thd',[]),saved.get('levels',[]),d)
        record['diagnostic_coverage']=dict(tone_counts=coverage['tone_counts'],tone_total=coverage['tone_total'],
                                          bins=coverage['diagnostic_bins'], excluded_tones=coverage['excluded_tones'],
                                          next_measurement='診断測定を実施' if not saved else None)
    # Full multi-location design remains read-only. Old incompatible levels
    # retain their measured data for exploratory reporting.
    return config,model,constraints,coherent


def joint_peq(config, model, coherent):
    """Bounded training-only search using all verified groups; never grants adoption."""
    rows=output_plan(config)
    target=core.target(config)
    individual=[]
    for index,row in enumerate(rows):
        lo,hi=row['correction_hz']
        band=common_reliable_band(np.all(model.valid[:,index],axis=(0,1)) &
            (core.GRID>=lo)&(core.GRID<=hi),[],config)
        if not band.any():
            continue
        raw=model.magnitude[:,index]
        anchor=np.median(raw[:,:-1,band].mean(axis=1)-target[band],axis=1)
        error=raw-anchor[:,None,None]-target
        individual.append((index,row,band,error))
    if not individual or not coherent:
        return dict(reason='個別応答または独立検証済み合成応答不足',selected=None)
    groups=[]
    for key,value in coherent.items():
        band=value['valid']
        anchor=np.median(value['measured'][:-1,band]-target[band])
        groups.append((key,value,band,value['measured']-anchor-target))

    def evaluate(filters, *, train):
        h=np.ones((len(rows),len(core.GRID)),complex)
        for i,row in enumerate(rows):
            for peq in filters.get(row['id'],[]):
                h[i]*=freqz(*peak_coefficients(peq,config['sample_rate']),worN=core.GRID,fs=config['sample_rate'])[1]
        obs={p:{} for p in model.positions}
        def pair(before,after,band):
            a=np.sqrt(np.mean(before[...,band]**2,axis=-1))
            b=np.sqrt(np.mean(after[...,band]**2,axis=-1))
            return (float(a[:-1].mean()),float(b[:-1].mean())) if train else (float(a[-1]),float(b[-1]))
        for index,row,band,error in individual:
            correction=core.db(h[index])
            if train and np.any((error[:,:-1,band]<-2)&(correction[band]<-.5)):
                return None
            for i,p in enumerate(model.positions):
                obs[p].setdefault('individual',[]).append(pair(error[i],error[i]+correction,band))
        for key,value,band,error in groups:
            active=value['active']
            updated=np.sum(value['transfer'][active]*value['electrical'][:,None,:]*h[active,None,:],axis=0)
            correction=core.db(updated)-core.db(value['predicted'])
            obs[key[0]].setdefault('combined',[]).append(pair(error,error+correction,band))
        return position_quality(obs)

    choices={}
    for index,row,band,error in individual:
        training=error[:,:-1].mean(axis=1)
        fit,_=core.fit_peq(training,band,config)
        ranked=[]
        for f in core.GRID[::20]:
            if not any(lo*1.08<=f<=hi/1.08 for lo,hi in ranges(band)):
                continue
            if np.interp(f,core.GRID,np.min(training,axis=0))<1:
                continue
            for q in config['peq']['q_values']:
                for gain in np.arange(-.5,-config['peq']['max_filter_cut_db']-.01,-.5):
                    peak=dict(type='PK',frequency_hz=float(round(f,1)),q=q,gain_db=float(gain))
                    response=core.peak_response(peak['frequency_hz'],q,gain)
                    if np.any((training[:,band]<-2)&(response[band]<-.5)):
                        continue
                    before=np.sqrt(np.mean(training[:,band]**2,axis=1))
                    after=np.sqrt(np.mean((training[:,band]+response[band])**2,axis=1))
                    if min(before-after)<-MAX_POSITION_DEGRADATION_DB:
                        continue
                    ranked.append((float(np.mean(before-after)),peak))
        ranked.sort(key=lambda item:-item[0])
        variants=[[],fit]+[[peak] for _,peak in ranked[:24]]
        unique={}
        for filters in variants:
            try:
                valid=validate_filters(config,row['id'],filters)
            except ValueError:
                continue
            unique[json.dumps(valid,sort_keys=True)]=valid
        choices[row['id']]=list(unique.values())
    lows=[row['id'] for row in rows if row['id'] in choices and
          (row['protection_hz'][1]<=350 or (any(s['type']=='lowpass' for s in row.get('crossover',[])) and
                                        not any(s['type']=='highpass' for s in row.get('crossover',[]))))]
    blocks=[([output],variants) for output,variants in choices.items() if output not in lows]
    if lows:
        common={}
        for output in lows:
            for variant in choices[output]:
                try:
                    for other in lows:
                        validate_filters(config,other,variant)
                except ValueError:
                    continue
                common[json.dumps(variant,sort_keys=True)]=variant
        blocks.append((lows,list(common.values())))
    selected={}
    quality=evaluate(selected,train=True)
    counted=0
    for _ in range(3):
        changed=False
        for outputs,variants in blocks:
            best=selected
            best_quality=quality
            for filters in variants:
                candidate=dict(selected)
                for output in outputs:
                    if filters:
                        candidate[output]=filters
                    else:
                        candidate.pop(output,None)
                tested=evaluate(candidate,train=True)
                counted+=1
                if tested and tested['within_degradation_limit'] and tested['mean_improvement_db']>best_quality['mean_improvement_db']+1e-9:
                    best,best_quality=candidate,tested
            if best!=selected:
                selected,quality=best,best_quality
                changed=True
        if not changed:
            break
    validation=evaluate(selected,train=False)
    if selected:
        hw=config['hat_workflow']
        capture=hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
        _,manifest=protected_preview(config,capture,hw['playback_device'],filters=selected)
        configuration_hash=manifest['configuration_hash']
    else:
        configuration_hash=None
    return dict(selected=selected or None, training=quality, validation=validation,
        candidates_evaluated=counted, common_low_outputs=lows,configuration_hash=configuration_hash, application_allowed=False)


def run(sources, *, exploratory=False):
    if (RUNS_DIR/'hat_measurement'/'active.json').exists():
        raise ValueError('測定中のため設計計算を保留します')
    config,model,constraints,coherent=load_locations(sources)
    report=design(config,model,constraints=constraints)
    report['sources']=[dict(position=p,baseline_run=a,reference_run=b) for p,a,b in sources]
    report['diagnostic_bins']={output:int(mask.sum()) for output,mask in constraints.items()}
    report['excitation_compatibility']={record['output']:record['excitation_compatibility'] for record in model.records}
    report['measurement_coverage']={}
    for j,output in enumerate(model.outputs):
        masks=np.all(model.valid[:,j],axis=1)
        phase_masks=np.all(model.phase_valid[:,j],axis=1)
        report['measurement_coverage'][output]=dict(
            grid_bins=len(core.GRID), position_bins={p:int(m.sum()) for p,m in zip(model.positions,masks)},
            position_phase_bins={p:int(m.sum()) for p,m in zip(model.positions,phase_masks)},
            all_positions_bins=int(np.all(masks,axis=0).sum()),
            at_least_two_positions_bins=int((masks.sum(axis=0)>=2).sum()),
            position_diagnostic={record['position']:record['diagnostic_coverage'] for record in model.records
                                 if record['output']==output},
            diagnostic_and_level_bins=int(constraints[output].sum()),
            boost_allowed_bins=0)

    report['coherent_groups']=[dict(position=key[0],group=key[1],validation_rms_db=value['validation_rms_db'],
                                   valid_ranges_hz=value['valid_ranges_hz'],
                                   phase_verified_ranges_hz=value.get('phase_verified_ranges_hz',[])) for key,value in coherent.items()]
    from .virtual_design import coherent_search
    from .input_design import read_group_measurements,design_input_eq
    report['coherent_search']=coherent_search(config,coherent,positions=model.positions)
    direct={}
    for position,_,reference_id in sources:
        direct.update(read_group_measurements(run_path(reference_id),config,[position],coherent))
    report['input_eq_design']=design_input_eq(config,direct,model.positions,diagnostic_masks=constraints)
    if exploratory:
        report['exploratory']=design(config,model)
        report['exploratory']['application_allowed']=False
        report['exploratory']['joint_peq']=joint_peq(config,model,coherent)
    report['application_allowed']=False
    destination=RUNS_DIR/'offline_design'/uuid.uuid4().hex
    report.update(id=destination.name,created_date=date.today().isoformat())
    save_model(model,destination)
    if coherent:
        entries=list(coherent.items())
        electrical=np.zeros((len(entries),len(model.outputs),len(core.GRID)),complex)
        for i,(_,value) in enumerate(entries):
            electrical[i,value['active']]=value['electrical']
        transfer=np.asarray([value['transfer'] for _,value in entries])
        np.savez_compressed(destination/'coherent-model.npz',frequency=core.GRID,
            positions=[key[0] for key,_ in entries],groups=[key[1] for key,_ in entries],
            output_ids=model.outputs,reference_ids=[value['reference'] for _,value in entries],
            transfer_real=transfer.real,transfer_imag=transfer.imag,
            electrical_real=electrical.real,electrical_imag=electrical.imag,
            mask_phase=np.asarray([value['valid'] for _,value in entries]),
            mask_independent_phase=np.asarray([value.get('phase_verified',np.zeros(len(core.GRID),bool)) for _,value in entries]),
            validation_rms_db=np.asarray([value['validation_rms_db'] for _,value in entries]))
    atomic_json(destination/'report.json',report)
    return dict(id=report['id'],positions=model.positions,selected=report['selected'],
                diagnostic_bins=report['diagnostic_bins'],coherent_groups=len(coherent),
                exploratory_selected=report.get('exploratory',{}).get('selected'),
                joint_peq=report.get('exploratory',{}).get('joint_peq',{}).get('selected'),application_allowed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',action='append',nargs=3,metavar=('POSITION','A_RUN','REFERENCE_RUN'),required=True)
    parser.add_argument('--exploratory',action='store_true')
    args=parser.parse_args()
    print(json.dumps(run(args.source,exploratory=args.exploratory),ensure_ascii=False,separators=(',',':')))


if __name__ == '__main__':
    main()
