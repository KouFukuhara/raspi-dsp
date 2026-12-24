"""Prediction-only joint crossover, relative delay, polarity and level comparison."""
import numpy as np
from scipy.signal import sosfreqz

from . import combined, crossover, optimization
from .alignment import octave_bins, bin_average
from .camilla import check_configuration
from .input_design import filter_response
from .measurement import output_plan, ranges
from .measurement_model import electrical_response
from .numerics import core


def _reference(groups,positions,rows,band,plan,config):
    """Use identical verified paths for every trial and one training anchor per seat/side pair."""
    keys=[(p,g) for p in positions for g in ('left','right','all')]
    if len(set(positions))!=3 or len(positions)!=3 or any(key not in groups for key in keys):
        raise ValueError('3地点の左右・同相全体の9経路が必要')
    hashes={groups[key].get('normal_hash') for key in keys}
    if len(hashes)!=1 or not all(hashes):
        raise ValueError('合成Aの通常経路が不一致')
    n=config['measurement']['repeats']
    if n<2:
        raise ValueError('独立反復不足')
    branches=np.zeros((len(keys),len(rows),n,int(band.sum())),complex)
    routes=dict(combined.groups(rows,('left','right','all')))
    errors=[]
    target=core.target(config)
    for j,key in enumerate(keys):
        item=groups[key]
        if 'active' not in item:
            raise ValueError('/'.join(key)+' 共通時間基準の合成モデルが未検証')
        active=np.asarray(item['active'],int)
        expected=[i for i,row in enumerate(rows) if row['id'] in routes.get(key[1],{})]
        if not np.array_equal(active,expected):
            raise ValueError('/'.join(key)+' 出力の割当不一致')
        if (not item.get('independent_phase_verified') or item['validation_rms_db']>config['quality']['repeat_rms_db']
                or not np.isfinite(item['validation_rms_db']) or not item.get('reference')
                or item['reference']!=groups[key[0],'left']['reference']):
            raise ValueError('/'.join(key)+' 共通基準または独立位相の検証不足')
        for mask in ('phase_verified','valid','measured_band'):
            if not np.asarray(item[mask],bool)[band].all():
                raise ValueError('/'.join(key)+' 比較帯域の欠落 '+mask)
        ids={rows[i]['id'] for i in active}
        if any(not ids.intersection(plan[which]) for which in ('low_outputs','high_outputs')):
            raise ValueError('/'.join(key)+' クロス両側の経路不足')
        h=item['transfer'][active][:,:,band]*item['electrical'][:,None,band]
        if (h.shape!=(len(active),n,int(band.sum())) or not np.isfinite(h).all()
                or not np.allclose(h.sum(axis=0),item['predicted'][:,band],rtol=1e-7,atol=1e-12)):
            raise ValueError('個別応答と合成予測の不一致')
        branches[j,active]=h
        measured=np.asarray(item['response_db'])
        if measured.shape!=(n,len(core.GRID)) or not np.isfinite(measured[:,band]).all():
            raise ValueError('反復振幅の不正')
        errors.append(measured-target)
    errors=np.array(errors)
    anchors=[]
    for index,p in enumerate(positions):
        mask=(core.GRID>=500)&(core.GRID<=2000)
        for name in ('left','right','all'):
            mask &= groups[p,name]['measured_band']
        bins=octave_bins(core.GRID,mask)
        if len(bins)<24:
            raise ValueError(p+' 500–2000 Hzの固定基準不足')
        slot=slice(index*3,index*3+3)
        ref=np.median(bin_average(errors[slot,:-1].mean(axis=1),bins),axis=1)
        anchor=[float(ref[:2].mean())]*2+[float(ref[2])]
        if not np.isfinite(anchor).all():
            raise ValueError('固定基準不正')
        anchors.append(anchor)
        errors[slot]-=np.array(anchor)[:,None,None]
    return branches,errors[:,:,band],anchors


def _ratio(rows,candidate,f,rate,eq):
    def response(row):
        sos=crossover.sections(row,rate)
        return sosfreqz(sos,worN=f,fs=rate)[1] if len(sos) else np.ones(len(f),complex)
    new={r['id']:r for r in output_plan(candidate)}
    changes=[]
    for row in rows:
        key=row['id']
        base=response(row)
        if np.min(abs(base))<1e-5:
            raise ValueError('測定時のクロス応答が小さく比率を確定できません')
        h=filter_response(eq.get('filters',{}).get(key,[]),eq.get('firs',{}).get(key),rate,f)
        changes.append(h*response(new[key])/base)
    return np.array(changes)


def _metrics(total,low,high,absolute,base,errors,policy):
    # Dimensions: candidate, location/path, repeat, frequency.
    corrected=errors+core.db(total)-core.db(base)
    target=np.sqrt(np.mean(corrected**2,axis=(-2,-1)))
    stereo=np.sqrt(np.mean((corrected[:,0::3]-corrected[:,1::3])**2,axis=(-2,-1)))
    phase=np.angle(low*np.conj(high),deg=True)
    phase_rms=np.sqrt(np.mean(phase**2,axis=(-2,-1)))
    loss=np.mean(core.db(absolute)-core.db(total),axis=(-2,-1))
    score=(target.mean(axis=1)+policy['worst_position_weight']*target.max(axis=1)
           +policy['phase_weight']*phase_rms.mean(axis=1)/180
           +policy['cancellation_weight']*loss.mean(axis=1)
           +policy['stereo_weight']*stereo.mean(axis=1))
    return dict(score=score,target_rms_db=target,lr_rms_db=stereo,phase_rms_deg=phase_rms,cancellation_db=loss)


def _record(stats,index):
    return {name:value[index].tolist() for name,value in stats.items()}


def _domain(config,rows,groups,positions,plan,policy,mode,eq):
    rate=config['sample_rate']
    lo,hi=crossover.evaluation_band(plan)
    mask=(core.GRID>=lo)&(core.GRID<=hi)
    f=core.GRID[mask]
    branches,errors,anchors=_reference(groups,positions,rows,mask,plan,config)
    low=np.array([r['id'] in plan['low_outputs'] for r in rows])
    high=np.array([r['id'] in plan['high_outputs'] for r in rows])
    base=branches.sum(axis=1)
    if not f.size or any(np.any(abs(h)<=1e-10) for h in
                         (base,branches[:,low].sum(axis=1),branches[:,high].sum(axis=1))):
        raise ValueError('合成基準またはクロス両側の位相参照不足')
    limit=int(config['hat_workflow']['advanced']['timing_max_ms']*rate/1000)
    step=max(1,round(plan['phase_step_ms']*rate/1000))
    max_cut=min(12+r.get('trim_db',0) for r in rows if r['id'] in plan['low_outputs'])
    trims=[v for v in policy['trim_db'] if v>=-max_cut]
    def metrics(h,parameters,repeat):
        delay,sign,trim=np.asarray(parameters,float).T
        gain=10**(trim/20)
        delta=(sign*gain)[:,None,None,None]*np.exp(-2j*np.pi*delay[:,None,None,None]*f/rate)
        x=h[:,:,repeat,:]
        sub=x[:,low].sum(axis=1)*delta
        upper=x[:,high].sum(axis=1)
        total=x[:,~low].sum(axis=1)+sub
        absolute=abs(x[:,~low]).sum(axis=1)+abs(x[:,low]).sum(axis=1)*gain[:,None,None,None]
        return _metrics(total,sub,upper,absolute,base[:,repeat],errors[:,repeat],policy)
    train=slice(None,-1)
    held=slice(-1,None)
    original=[(0,1,0)]
    before=metrics(branches,original,train)
    base_record=_record(before,0)
    candidates=[]
    best=None
    for trial in plan['trials']:
        candidate=crossover.candidate_config(config,trial,plan)
        ratio=_ratio(rows,candidate,f,rate,eq)
        changed=branches*ratio[None,:,None,:]
        winner=None
        evaluated=0
        shifts=range(-(limit//step)*step,limit+1,step)
        for refine in (False,True):
            if refine:
                if winner is None or step<=1:
                    break
                center=winner[1][0]
                shifts=range(max(-limit,center-step+1),min(limit,center+step-1)+1)
            params=[(d,sign,t) for d in shifts for sign in (1,-1) for t in trims]
            for start in range(0,len(params),16):
                batch=params[start:start+16]
                values=metrics(changed,batch,train)
                evaluated+=len(batch)
                allowed=(np.all(values['target_rms_db']<=before['target_rms_db']+.5,axis=1)
                         &np.all(values['lr_rms_db']<=before['lr_rms_db']+1e-8,axis=1)
                         &np.isfinite(values['score']))
                if not allowed.any():
                    continue
                i=int(np.argmin(np.where(allowed,values['score'],np.inf)))
                score=float(values['score'][i])
                if winner is None or score<winner[0]-1e-10:
                    winner=(score,batch[i],_record(values,i))
        row=dict(trial=trial,evaluated=evaluated,training=None)
        candidates.append(row)
        if winner is None:
            continue
        score,param,record=winner
        row.update(training=record,relative_delay_samples=param[0],low_polarity_multiplier=param[1],low_trim_db=param[2])
        if best is None or score<best[0]-1e-10:
            best=(score,param,row,candidate,changed,ratio)
    out=dict(predicted=True,application_allowed=False,mode=mode,positions=positions,groups=['left','right','all'],
             evaluation_ranges_hz=ranges(mask),anchor_db=anchors,selection_repeat='training',training_before=base_record,
             high_outputs=plan['high_outputs'],low_outputs=plan['low_outputs'],candidates=candidates,selected=None)
    if best is None or best[0]>=base_record['score']-1e-9:
        return dict(out,reason='学習反復で改善する組み合わせなし')
    _,param,row,candidate,changed,ratio=best
    old=metrics(branches,original,held)
    new=metrics(changed,[param],held)
    gain=old['target_rms_db']-new['target_rms_db']
    passed=bool(np.mean(gain)>=config['quality']['improvement_db'] and gain.min()>=-1e-8
                and np.all(new['lr_rms_db']<=old['lr_rms_db']+1e-8)
                and new['phase_rms_deg'].mean()<=old['phase_rms_deg'].mean()+1e-8
                and new['cancellation_db'].mean()<=old['cancellation_db'].mean()+1e-8)
    delay,sign,trim=param
    stress=policy['relative_time_stress_ms']
    perturbations=np.array([-stress,stress])*rate/1000
    # Use the same low-branch timing error in A and B at each offset.
    perturbed_a=metrics(branches,[(d,1,0) for d in perturbations],held)
    perturbed_b=metrics(changed,[(delay+d,sign,trim) for d in perturbations],held)
    bounds=perturbed_a['target_rms_db']-perturbed_b['target_rms_db']
    sensitivity=[dict(relative_time_ms=delta,mean_improvement_db=float(bounds[i].mean()),
                      worst_improvement_db=float(bounds[i].min()),
                      worst_lr_change_db=float((perturbed_b['lr_rms_db'][i]-perturbed_a['lr_rms_db'][i]).max()))
                 for i,delta in enumerate((-stress,stress))]
    delays={}
    for r in output_plan(candidate):
        sub=r['id'] in plan['low_outputs']
        delays[r['id']]=max(0,delay if sub else -delay)
        if sub:
            r['polarity']=r.get('polarity',1)*sign
            r['trim_db']=r.get('trim_db',0)+trim
    hw=config['hat_workflow']
    capture=hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
    a,b=combined.matched_playback(config,capture,hw['playback_device'],eq.get('filters',{}),
                                  eq.get('firs',{}),delays,candidate_config=candidate)
    for j,r in enumerate(rows):
        expected=ratio[j]*np.exp(-2j*np.pi*f*delays[r['id']]/rate)*(sign*10**(trim/20) if low[j] else 1)
        actual,reference=(electrical_response(path[0],r['physical_channel'],f) for path in (b,a))
        if not np.allclose(actual,reference*expected,rtol=1e-7,atol=1e-10):
            raise ValueError('予測とネイティブ出力経路が不一致')
    version=check_configuration(b[0])
    changed_cross=crossover.selected_sections(config)!=crossover.selected_sections(candidate)
    out.update(selected=dict(row,delays=delays,time_sensitivity=sensitivity,configuration_hash=b[1]['configuration_hash'],parser=version,
                validation_before=_record(old,0),validation=_record(new,0),validation_passed=passed,
                improvement_db=float(gain.mean()),requires_new_baseline=changed_cross),
                reason=('独立反復の予測改善・基準再取得と実測が必要' if changed_cross else '独立反復の予測改善・実測待ち')
                       if passed else '独立反復で改善条件未達・保留')
    return out


def compare(config,groups,positions,*,mode='baseline',eq=None):
    """Each domain is compared against the same original A, never stacked."""
    result=dict(application_allowed=False,predicted=True,domains=[])
    if not groups:
        return dict(result,reason='独立位相付き合成応答なし')
    rows=output_plan(config)
    policy=optimization.settings()['joint']
    try:
        plans=crossover.search_plans(config,rows)
    except (ValueError,KeyError,OSError) as exc:
        return dict(result,reason=str(exc))
    for plan in plans:
        try:
            record=_domain(config,rows,groups,positions,plan,policy,mode,eq or {})
        except (ValueError,KeyError,OSError,IndexError) as exc:
            record=dict(application_allowed=False,selected=None,reason=str(exc),mode=mode)
        result['domains'].append(record)
    return result
