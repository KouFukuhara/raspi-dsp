"""Stereo input equalization and fixed-branch measurement planning."""
from copy import deepcopy
import numpy as np
from scipy.signal import freqz

from . import advanced
from .filters import limits, validate_peq, peak_coefficients
from .measurement import output_plan, ranges
from .model import fingerprint
from .numerics import core


SIDES=('left','right')
DEFAULT_WEIGHTS=dict(target=.32,level=.12,shape=.10,crossover=.16,spatial=.08,
                     arrival=.07,phase=.07,combined=.04,regularization=.04)
DEFAULT_SCALES=dict(target=2.,level=1.,shape=2.,crossover=2.,spatial=1.5,
                    arrival=.20,phase_degrees=30.,group_delay_ms=1.,combined=2.)


def measurement_plan(output_count, positions=3, repeats=2, *, branches_changed=False):
    if not 1<=output_count<=8 or positions<1 or repeats<1:
        raise ValueError('測定計画の出力・位置・反復数不正')
    initial=(output_count+3)*positions*repeats
    stereo=3*positions*repeats
    return dict(initial_state_sweeps=initial,input_eq_state_sweeps=stereo,
                input_eq_aba2_sweeps=3*stereo,comparison_state_sweeps=initial if branches_changed else stereo,
                comparison_aba2_sweeps=3*(initial if branches_changed else stereo),
                individual_remeasurement_required=branches_changed,
                reference_extra_sweeps_if_separate=output_count*positions*repeats,
                initial_with_separate_reference_sweeps=initial+output_count*positions*repeats,
                independent_group_reference_extra_sweeps=stereo,
                initial_with_all_separate_references_sweeps=2*initial,
                counts_exclude_level_checks_diagnostics_retries=True)


def branch_fingerprint(config, filters=None, firs=None, delays=None):
    """Changing any approved output or measurement condition invalidates input-only reuse."""
    return fingerprint(dict(settings=config,output_filters=filters or {},output_firs=firs or {},delays=delays or {}))


def stereo_metrics(left,right, *, level_mask=None, weights=None):
    left,right=np.asarray(left,float),np.asarray(right,float)
    if left.shape!=right.shape or not left.size or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('左右評価データ不正')
    difference=left-right
    level=float(np.mean(difference if level_mask is None else difference[...,level_mask]))
    shape=float(np.sqrt(np.average((difference-np.average(difference,weights=weights))**2,weights=weights)))
    return dict(level_db=level,shape_rms_db=shape)


def predict_stereo(left,right,left_filter,right_filter):
    """Coherent sum for a correlated mono stimulus at the two inputs."""
    return np.asarray(left)*np.asarray(left_filter)+np.asarray(right)*np.asarray(right_filter)


def input_row(config, side):
    index=SIDES.index(side)
    rows=[row for row in output_plan(config) if row['route'][index]]
    if not rows:
        raise ValueError('入力EQ対象の出力がありません')
    return dict(id=side,correction_hz=[min(r['correction_hz'][0] for r in rows),
                                      max(r['correction_hz'][1] for r in rows)])


def sos_for_peq(filters, rate):
    sections=[]
    for peak in filters:
        b,a=peak_coefficients(peak,rate)
        sections.append(np.asarray([*b,*a])/a[0])
    return np.asarray(sections or [[1.,0.,0.,1.,0.,0.]])


def filter_response(peq, fir, rate, grid=core.GRID):
    response=np.ones(len(grid),complex)
    for peak in peq:
        response*=freqz(*peak_coefficients(peak,rate),worN=grid,fs=rate)[1]
    if fir is not None:
        response*=freqz(fir,worN=grid,fs=rate)[1]
    return response


def realized_eq(peq, fir, rate, grid):
    p=core.db(filter_response(peq,None,rate,grid))
    h=core.db(np.fft.rfft(fir,2*(len(grid)-1))) if fir is not None else np.zeros(len(grid))
    return p,h


def validate_input_eq(config, input_eq, filters=None, firs=None):
    """Shared PEQ count and realized cascade cut budgets per routed branch."""
    if input_eq is None:
        return {}
    if not isinstance(input_eq,dict) or set(input_eq)-set(SIDES):
        raise ValueError('左右入力EQ形式不正')
    filters,firs=filters or {},firs or {}
    rate=config['sample_rate'];grid=np.fft.rfftfreq(65536,1/rate)
    result={}
    for side, value in input_eq.items():
        if not isinstance(value,dict) or set(value)-{'peq','fir'}:
            raise ValueError('入力EQ項目不正')
        virtual=input_row(config,side)
        peq=validate_peq(value.get('peq',[]),rate,limits(config,virtual))
        fir=value.get('fir')
        if fir is not None:
            fir=advanced.validate_fir(config,virtual,fir,peq).tolist()
        if not peq and fir is None:
            continue
        p,h=realized_eq(peq,fir,rate,grid)
        for row in output_plan(config):
            if not row['route'][SIDES.index(side)]:continue
            output_peq=filters.get(row['id'],[])
            output_fir=firs.get(row['id'])
            if len(peq)+len(output_peq)>config['peq']['max_filters']:
                raise ValueError('入力・出力PEQ合計本数が上限を超えています')
            op,oh=realized_eq(output_peq,output_fir,rate,grid)
            options=config['hat_workflow']['advanced']
            cascade=options.get('combined_fir_cut_db',options['fir_max_cut_db'])
            if cascade!=options['fir_max_cut_db'] and not (options['fir_max_cut_db']==3 and 3<=cascade<=4):
                raise ValueError('入力・出力FIRの合算上限不正')
            if (np.min(p+op)<-config['peq']['max_total_cut_db']-1e-5
                    or np.min(h+oh)<-cascade-1e-5
                    or np.min(p+h+op+oh)<-options['fir_max_total_cut_db']-1e-5
                    or np.max(p+h+op+oh)>1e-5):
                raise ValueError('入力・出力EQ合算カットまたは増幅制約違反')
        result[side]=dict(peq=peq,fir=fir)
    return result


def robust_loss(error,scale):
    x=np.abs(np.asarray(error)/scale)
    return np.where(x<=2,x*x,4*x-4)


def read_group_measurements(directory, config, positions, coherent):
    """Read independent acoustic L/R/all A with its recorded common attenuation."""
    import json
    from pathlib import Path
    from .measurement_model import _repeat, _load_repeat
    root=Path(directory)
    result={}
    for position in positions:
        for group in (*SIDES,'all'):
            folder=root/'initial-positions'/position/'shared-reference'/'groups'/('combined-'+group)
            path=folder/'measurement-manifest.json'
            if not path.is_file():
                continue
            meta=json.loads(path.read_text())
            records=meta.get('path_records',[])
            if not records or meta.get('group_name',group)!=group or not np.isfinite(meta.get('attenuation_db',np.nan)):
                continue
            path_native=folder/'A-configuration.json'
            if not path_native.is_file():
                continue
            record=records[0]
            if (record.get('measurement_configuration_hash')!=fingerprint(json.loads(path_native.read_text()))
                    or not record.get('outputs') or any(not output.get('comparison',{}).get('accepted')
                                                        for output in record['outputs'])
                    or record.get('group_attenuation_db')!=meta['attenuation_db']):
                continue
            try:
                repeats=[_load_repeat(_repeat(folder,i)[0]) for i in range(1,config['measurement']['repeats']+1)]
            except ValueError:
                continue
            data=np.array([r[0] for r in repeats])-meta['attenuation_db']
            from .baseline_review import repeat_mask
            valid=repeat_mask(data,[r[1] for r in repeats],config)
            if 'measurement_hz' in meta:
                lo,hi=meta['measurement_hz']
                valid &= (core.GRID>=lo)&(core.GRID<=hi)
            item=dict(coherent.get((position,group),{}))
            item.update(response_db=data,measured_band=valid,normal_hash=records[0]['normal_configuration_hash'],
                        attenuation_db=meta['attenuation_db'], group=group)
            if item.get('predicted') is not None:
                item['normalized_prediction']=item['predicted']/10**(meta['attenuation_db']/20)
            result[position,group]=item
    return result


def objective_policy(config, phase_ready=False, arrivals_ready=False, crossover_ready=True):
    options=config.get('hat_workflow',{}).get('input_eq_design',{})
    weights=dict(DEFAULT_WEIGHTS,**options.get('weights',{}))
    scales=dict(DEFAULT_SCALES,**options.get('scales',{}))
    if (set(weights)!=set(DEFAULT_WEIGHTS) or set(scales)!=set(DEFAULT_SCALES)
            or any(not isinstance(v,(int,float)) or not np.isfinite(v) or v<=0 for v in (*weights.values(),*scales.values()))):
        raise ValueError('入力共同設計の目的関数設定不正')
    excluded=[]
    if not phase_ready:excluded.extend(('crossover','phase','combined'))
    elif not crossover_ready:excluded.append('crossover')
    if not arrivals_ready:excluded.append('arrival')
    for term in excluded:weights.pop(term)
    total=sum(weights.values())
    return dict(weights={k:v/total for k,v in weights.items()},scales=scales,
                omitted_terms=excluded,position_weights='equal',primary_position_reference=[.5,.25,.25],
                mode='complex' if phase_ready else 'amplitude_only')


def design_input_eq(config, groups, positions, *, branches=None, diagnostic_masks=None, previous_input_eq=None, fixed_anchor_db=None, fixed_ranges=None):
    """Fit stereo input EQ on measured L/R. Selection uses training repeats only."""
    from .alignment import octave_bins,bin_average
    from .camilla import protected_preview
    rows=output_plan(config)
    plan=measurement_plan(len(rows),len(positions),config['measurement']['repeats'])
    if len(positions)!=3 or len(set(positions))!=3 or config['measurement']['repeats']<2 or any((p,g) not in groups for p in positions for g in (*SIDES,'all')):
        return dict(eligible=False,application_allowed=False,reason='初回の3地点×L/R/同時の独立測定が必要',measurement_plan=plan)
    required=[groups[p,g] for p in positions for g in (*SIDES,'all')]
    if len({item.get('normal_hash') for item in required})!=1 or not required[0].get('normal_hash'):
        return dict(eligible=False,application_allowed=False,reason='出力固定構成のハッシュ不一致',measurement_plan=plan)
    if any(np.shape(g['response_db'])!=(config['measurement']['repeats'],len(core.GRID)) for g in required):
        return dict(eligible=False,application_allowed=False,reason='学習・検証反復不足',measurement_plan=plan)
    target=core.target(config)
    lr=np.asarray([[groups[p,g]['response_db'] for g in SIDES] for p in positions])
    masks=np.asarray([[groups[p,g]['measured_band'] for g in SIDES] for p in positions])
    side_ranges=[input_row(config,side)['correction_hz'] for side in SIDES]
    band=np.all(masks,axis=(0,1))&(core.GRID>=max(71,*(x[0] for x in side_ranges)))&(core.GRID<=min(16000,*(x[1] for x in side_ranges)))
    if diagnostic_masks is not None:
        # Require known qualification of every contributing branch in its
        # correction range. The input stage affects all routed outputs.
        for j,row in enumerate(rows):
            inside=(core.GRID>=row['correction_hz'][0])&(core.GRID<=row['correction_hz'][1])
            band &= ~inside | np.asarray(diagnostic_masks.get(row['id'],np.zeros(len(core.GRID),bool)))
    band &= np.logical_and.reduce([groups[p,'all']['measured_band'] for p in positions])
    if fixed_ranges is not None:
        fixed=np.zeros(len(core.GRID),bool)
        for lo,hi in fixed_ranges:fixed |= (core.GRID>=lo)&(core.GRID<=hi)
        if not np.all(band[fixed]):
            return dict(eligible=False,application_allowed=False,reason='残差更新の固定有効帯域不足',measurement_plan=plan)
        band=fixed
    bins=octave_bins(core.GRID,band)
    anchor_band=band&(core.GRID>=500)&(core.GRID<=2000)
    anchor_bins=octave_bins(core.GRID,anchor_band)
    if len(bins)<12 or len(anchor_bins)<24:
        return dict(eligible=False,application_allowed=False,
                    reason='左右共通有効帯域または500–2000 Hzの基準不足・全地点の再測定が必要',
                    measurement_plan=plan,available_anchor_bins=len(anchor_bins))
    anchor=np.array(fixed_anchor_db,float) if fixed_anchor_db is not None else np.mean(
        np.median(bin_average(lr[:,:,:-1].mean(axis=2)-target,anchor_bins),axis=-1),axis=1)
    if anchor.shape!=(len(positions),) or not np.isfinite(anchor).all():
        raise ValueError('入力EQ残差更新の固定基準不正')
    errors=lr-anchor[:,None,None,None]-target
    phase_ready=all(np.all(np.asarray(item.get('phase_verified',np.zeros(len(core.GRID),bool)))[band])
                    and item.get('normalized_prediction') is not None for item in required)
    f=core.GRID
    cross_band=np.zeros(len(f),bool)
    for row in rows:
        for section in row.get('crossover',[]):
            fc=section['frequency_hz']
            cross_band |= (f>=fc/2**.25)&(f<=fc*2**.25)
    cross_bins=octave_bins(f,band&cross_band)
    policy=objective_policy(config,phase_ready,crossover_ready=bool(cross_bins))
    weights=policy['weights'];scales=policy['scales']
    centers=np.array([np.exp(np.mean(np.log(f[ix]))) for ix in bins])
    level_band=(centers>=500)&(centers<=2000)
    base=bin_average(errors,bins)
    # Seat variance is invariant under common EQ. Penalize the worst seat instead.
    primary=np.array([.5 if p in ('driver_center','center') else .25 for p in positions])
    primary/=primary.sum()
    policy.update(positions=list(positions),primary_position_reference=primary.tolist(),spatial_metric='worst_position_target_loss')
    # Phase is only consumed if independent group A also verified it on the fixed band.
    def evaluate(corrections, repeat, complexity=0.):
        corrected=base[:,:,repeat]+bin_average(core.db(corrections),bins)[None,:,:]
        difference=corrected[:,0]-corrected[:,1]
        level=difference[:,level_band].mean(axis=-1)
        shape=difference-difference.mean(axis=-1)[:,None]
        point_rms=np.sqrt(np.mean(corrected**2,axis=(1,2)))
        lr_rms=np.sqrt(np.mean(difference**2,axis=-1))
        terms=dict(target=float(np.mean(robust_loss(corrected,scales['target']))),
                   level=float(np.mean(robust_loss(level,scales['level']))),
                   shape=float(np.mean(robust_loss(shape,scales['shape']))),
                   spatial=float(np.max(np.mean(robust_loss(corrected,scales['spatial']),axis=(1,2)))))
        response_db=bin_average(core.db(corrections),bins)
        curvature=np.diff(response_db,n=2,axis=-1)
        terms['regularization']=float((np.mean(robust_loss(response_db,6.))+
                                      np.mean(robust_loss(curvature,2.))+complexity)/3)
        if phase_ready:
            combined_errors=[];cross_errors=[];losses=[];phase_errors=[];delays=[]
            for pos_index,pos in enumerate(positions):
                left=groups[pos,'left']['normalized_prediction'][repeat]
                right=groups[pos,'right']['normalized_prediction'][repeat]
                all_db=groups[pos,'all']['response_db'][repeat]
                new=predict_stereo(left,right,corrections[0],corrections[1])
                original=predict_stereo(left,right,np.ones(len(f)),np.ones(len(f)))
                if np.any(abs(original[band])<=1e-10):
                    return None
                relative=core.db(new)-core.db(original)
                combined_errors.append(bin_average(all_db+relative-target-anchor[pos_index],bins))
                if cross_bins:
                    for side_index,side in enumerate(SIDES):
                        group=groups[pos,side]
                        active=group['active']
                        branch=group['transfer'][active,repeat]*group['electrical']
                        summed=branch.sum(axis=0)
                        loss=core.db(abs(branch).sum(axis=0))-core.db(summed)
                        losses.append(bin_average(loss,cross_bins))
                        cross_errors.append(bin_average(errors[pos_index,side_index,repeat]+core.db(corrections[side_index]),cross_bins))
                phi=np.angle(left*corrections[0]*np.conj(right*corrections[1]))
                phase_errors.extend(np.angle(np.exp(1j*phi[band]),deg=True))
                # Differentiate only contiguous verified samples.
                for indices in np.split(np.flatnonzero(band),np.flatnonzero(np.diff(np.flatnonzero(band))>1)+1):
                    if len(indices)>1:
                        delays.extend(-np.diff(np.unwrap(phi[indices]))/np.diff(f[indices])/(2*np.pi)*1000)
            terms['combined']=float(np.mean(robust_loss(combined_errors,scales['combined'])))
            if cross_bins:
                terms['crossover']=float(.5*np.mean(robust_loss(cross_errors,scales['crossover']))+
                                          .5*np.mean(robust_loss(losses,scales['crossover'])))
            terms['phase']=float(.5*np.mean(robust_loss(phase_errors,scales['phase_degrees']))+
                                  .5*np.mean(robust_loss(delays,scales['group_delay_ms'])))
        return dict(score=float(sum(weights[name]*terms[name] for name in weights)),terms=terms,
                    target_rms_db=float(np.sqrt(np.mean(corrected**2))),
                    lr_rms_db=lr_rms.tolist(),position_rms_db=point_rms.tolist(),
                    worst_position_rms_db=float(point_rms.max()),
                    center_weighted_rms_db=float(np.sqrt(primary @ (point_rms**2))),
                    center_weighted_lr_db=float(np.sqrt(primary @ (lr_rms**2))),
                    path_rms_db=np.sqrt(np.mean(corrected**2,axis=-1)).tolist(),
                    level_db=level.tolist(),shape_rms_db=np.sqrt(np.mean(shape**2,axis=-1)).tolist())
    training_repeat=0;validate_repeat=lr.shape[2]-1
    previous=previous_input_eq or {}
    previous_response=np.array([filter_response(previous.get(side,{}).get('peq',[]),
        previous.get(side,{}).get('fir'),config['sample_rate']) for side in SIDES])
    baseline=evaluate(previous_response,training_repeat)
    reference=evaluate(previous_response,validate_repeat)
    dense=np.linspace(0,config['sample_rate']/2,16385)
    side_candidates=[]
    branches=branches or {}
    for j,side in enumerate(SIDES):
        row=input_row(config,side)
        err=errors[:,j,:-1].mean(axis=1)
        peq,_=core.fit_peq(err,band,config)
        peq=validate_peq(peq,config['sample_rate'],limits(config,row))
        variants=[('bypass',{},None),('iir',dict(peq=peq),None)]
        # Cut only a repeatable surplus above both target and opposite side.
        surplus=err-errors[:,1-j,:-1].mean(axis=1)
        if np.any(np.min(np.minimum(err,surplus),axis=0)[band]>=1):
            balance,_=core.fit_peq(np.minimum(err,surplus),band,config)
            if balance:
                variants.append(('balance_iir',dict(peq=balance),None))
        for kind,initial in (('fir',[]),('hybrid',peq)):
            if kind=='hybrid' and not peq:
                continue
            for filters,fir,report in advanced.hybrid_candidates(config,row,err,band,initial):
                if fir is not None:
                    variants.append((kind,dict(peq=filters,fir=fir),report))
        if previous_input_eq is not None:
            from .feedback import peq_variants
            old=previous.get(side,{})
            variants.append(('previous',old,None))
            for peq_variant in peq_variants(old.get('peq',[]),peq,config):
                variants.append(('residual',dict(peq=peq_variant,fir=old.get('fir')),None))
        choices=[]
        for kind,eq,report in variants:
            try:
                normalized=validate_input_eq(config,{side:eq},branches.get('filters'),branches.get('firs'))
            except ValueError:
                continue
            normalized=normalized.get(side,{})
            response=filter_response(normalized.get('peq',[]),normalized.get('fir'),config['sample_rate'])
            change=0.
            if previous_input_eq is not None:
                old=previous.get(side,{})
                old_response=filter_response(old.get('peq',[]),old.get('fir'),config['sample_rate'],dense)
                new_response=filter_response(normalized.get('peq',[]),normalized.get('fir'),config['sample_rate'],dense)
                change=float(np.max(abs(core.db(new_response)-core.db(old_response))))
                if change>1.+1e-8:
                    continue
            choices.append(dict(kind=kind,eq=normalized,response=response,fir_comparison=report,change=change))
        side_candidates.append(choices)
    candidates=[]
    best=None
    for left in side_candidates[0]:
        for right in side_candidates[1]:
            eq={side:c['eq'] for side,c in zip(SIDES,(left,right)) if c['eq']}
            response=np.array([left['response'],right['response']])
            complexity=sum(len(value.get('peq',[]))/max(1,config['peq']['max_filters'])+
                           len(value.get('fir') or [])/4096 for value in eq.values())/4
            assessment=evaluate(response,training_repeat,complexity)
            if assessment is None:continue
            improvement=baseline['target_rms_db']-assessment['target_rms_db']
            allowed=(np.all(np.asarray(assessment['lr_rms_db'])<=np.asarray(baseline['lr_rms_db'])+1e-8)
                     and np.all(np.asarray(assessment['path_rms_db'])<=np.asarray(baseline['path_rms_db'])+.5)
                     and np.all(abs(np.asarray(assessment['level_db']))<=abs(np.asarray(baseline['level_db']))+.5))
            record=dict(methods=[left['kind'],right['kind']],input_eq=eq,training=assessment,
                        eligible=bool(eq and eq!=previous and allowed and improvement>=max(.35,config['quality']['improvement_db'])),
                        length_comparison=[left['fir_comparison'],right['fir_comparison']],complexity=complexity,filter_change_max_db=[left['change'],right['change']])
            if record['eligible']:
                hw=config['hat_workflow'];capture=hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
                try:
                    _,manifest=protected_preview(config,capture,hw['playback_device'],filters=branches.get('filters'),
                       firs=branches.get('firs'),delays=branches.get('delays'),input_eq=eq)
                    record['configuration_hash']=manifest['configuration_hash']
                except ValueError as exc:
                    record.update(eligible=False,reason=str(exc))
            if record['eligible'] and (best is None or assessment['score']<best[0]['training']['score']):
                best=(record,response)
            candidates.append({k:v for k,v in record.items() if k!='input_eq'})
    if best is None:
        return dict(eligible=False,application_allowed=False,reason='学習で改善する安全な入力EQ候補なし',
                    candidates=candidates,policy=policy,measurement_plan=plan)
    from .offline_review import weight_sensitivity,repeat_sensitivity
    selected,response=best
    sensitivity=weight_sensitivity(candidates,policy)
    robustness=repeat_sensitivity(base,bin_average(core.db(response),bins),positions,
                                  previous=bin_average(core.db(previous_response),bins))
    validation=evaluate(response,validate_repeat,selected['complexity'])
    pass_validation=bool(validation and np.all(np.asarray(validation['lr_rms_db'])<=np.asarray(reference['lr_rms_db'])+1e-8)
                         and reference['target_rms_db']-validation['target_rms_db']>=config['quality']['improvement_db']
                         and np.all(np.asarray(validation['path_rms_db'])<=np.asarray(reference['path_rms_db'])+.5)
                         and np.all(abs(np.asarray(validation['level_db']))<=abs(np.asarray(reference['level_db']))+.5))
    selected.update(training_before=baseline,validation=validation,validation_before=reference,validation_passed=pass_validation)
    return dict(eligible=pass_validation,application_allowed=False,
                reason='独立反復の改善を確認・全9経路B/A2の実測待ち' if pass_validation else '独立反復不合格・別収録で再評価',
                selected=selected,candidates=candidates,policy=policy,measurement_plan=plan,
                weight_sensitivity=sensitivity,repeat_sensitivity=robustness,
                fixed_branch_hash=branch_fingerprint(config,branches.get('filters'),branches.get('firs'),branches.get('delays')),
                valid_ranges_hz=ranges(band),selection_repeat='training',normal_configuration_hash=required[0]['normal_hash'],fixed_anchor_db=anchor.tolist())

def residual_input_eq(config, groups, positions, comparison, initial_design, *, diagnostic_masks=None):
    """Update training A from measured B minus the current L/R filter prediction.

    Keep independent A validation, target anchor, fixed branches and original
    evaluation ranges. Group phase is unavailable for these updated estimates.
    """
    from .feedback import bounded_residual_update
    current=initial_design['selected']['input_eq']
    if not comparison.get('complete') or not comparison.get('accepted'):
        return dict(eligible=False,reason='残差更新の実測候補品質不足')
    updated=deepcopy(groups)
    changes=[]
    measured={(point['position'],g['id']):g for point in comparison['points'] for g in point['groups']}
    for pos in positions:
        for side in SIDES:
            item=updated.get((pos,side))
            group=measured.get((pos,side))
            if item is None or group is None or group.get('missing_bins') or group.get('baseline_drift_db') is None:
                return dict(eligible=False,reason='残差更新の必須経路欠落')
            f=np.asarray(group['frequency_hz']);mask=np.isin(core.GRID,f)
            if not np.array_equal(core.GRID[mask],f):
                return dict(eligible=False,reason='残差更新の周波数格子不一致')
            eq=current.get(side,{})
            predicted=core.db(filter_response(eq.get('peq',[]),eq.get('fir'),config['sample_rate']))
            residual=np.asarray(group['after'])-np.asarray(group['before'])-predicted[mask]
            # Actual deep cancellation or unreliable bands must not be inverted.
            qualified=(np.asarray(group['before'])-np.asarray(group['target'])>=-12.)&item['measured_band'][mask]
            usable=mask.copy();usable[mask]=qualified
            update=bounded_residual_update(residual[qualified])
            item['response_db'][:-1,usable]+=update[None,:]
            changes.append(dict(position=pos,group=side,prediction_error_db=core.rms(residual),
                                max_model_update_db=float(np.max(abs(update),initial=0.)),updated_bins=int(usable.sum())))
    for item in updated.values():
        item['phase_verified']=np.zeros(len(core.GRID),bool)
    result=design_input_eq(config,updated,positions,diagnostic_masks=diagnostic_masks,previous_input_eq=current,
                           fixed_anchor_db=initial_design['fixed_anchor_db'],fixed_ranges=initial_design['valid_ranges_hz'])
    result.update(changes=changes,model_update_rate=.5,model_update_limit_db=1.)
    return result
