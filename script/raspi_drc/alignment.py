"""Offline, fixed-crossover alignment and historical comparison."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
from scipy.signal import butter, sosfreqz

from .crossover import selected_sections
from .measurement import output_plan, ranges
from .numerics import core


def octave_bins(frequencies, mask):
    """Complete 1/24-octave bins on the existing logarithmic grid."""
    labels=np.floor(24*np.log2(frequencies/20)+.5).astype(int)
    return [indices for label in np.unique(labels)
            if len(indices:=np.flatnonzero(labels==label))>=2 and np.all(mask[indices])]


def bin_average(values, bins):
    return np.stack([np.mean(values[...,indices],axis=-1) for indices in bins],axis=-1)


def predict_group(measured, predicted, branches, correction, band):
    """Preserve measured A, applying only the complex candidate/A sum ratio."""
    measured,predicted,branches,correction,band=map(np.asarray,(measured,predicted,branches,correction,band))
    if (not band.any() or not np.isfinite(predicted[:,band]).all()
            or np.any(abs(predicted[:,band])<=1e-10)):
        raise ValueError('合成基準の有効帯域・分母不足')
    updated=np.sum(branches[:,:,band]*correction[:,None,band],axis=0)
    if not np.isfinite(updated).all():
        raise ValueError('合成候補の数値不正')
    result=np.full(measured.shape,np.nan)
    result[:,band]=measured[:,band]+core.db(updated)-core.db(predicted[:,band])
    return result


def _alignment_candidate(config, rows, delays, trims, signs):
    candidate=deepcopy(config)
    for row in candidate['outputs']:
        if row['id'] in trims:
            row['trim_db']=trims[row['id']]
            row['polarity']=signs[row['id']]
    from .camilla import protected_preview
    hw=config['hat_workflow']
    capture=hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
    _, manifest=protected_preview(candidate,capture,hw['playback_device'],delays=delays)
    return manifest


def search_fixed(config, models, *, positions=None, comparison_band=None, initial_arrivals=None):
    """Joint integer delay, polarity and trim search at the measured crossover.

    A is fixed. Phase coherence of individual shared references is sufficient
    for predictions; independent group phase and all nine paths are still
    required for a measured-adoption decision.
    """
    rows=output_plan(config)
    ids=[r['id'] for r in rows]
    positions=list(positions or sorted({p for p,_ in models}))
    required=[(p,g) for p in positions for g in ('left','right','all')]
    available=[key for key in required if key in models]
    if not available:
        return dict(eligible=False,application_allowed=False,selected=None,candidates=[],
                    reason='共通基準で検証された合成Aがありません',missing_groups=required)
    f=core.GRID
    lo,hi=comparison_band or (20.,20000.)
    requested_band=(f>=lo)&(f<=hi)
    target=core.target(config)
    observations=[]
    anchors={}
    for position in positions:
        if not all((position,side) in models for side in ('left','right')):
            continue
        pair=[models[position,side] for side in ('left','right')]
        shared=(f>=500)&(f<=2000)
        for item in pair:
            shared &= np.all(item.get('measured_valid',np.broadcast_to(item['valid'],item['measured'].shape)),axis=0)
        bins=octave_bins(f,shared)
        if len(bins)>=24:
            anchors[position]=float(np.mean([np.median(bin_average(item['measured'][0]-target,bins)) for item in pair]))
    # Every candidate uses the same fixed mask and A anchor.
    for key in available:
        group=models[key]
        band=np.asarray(group['valid']).copy()&(f>=lo)&(f<=hi)
        band &= np.all(abs(group['predicted'])>1e-10,axis=0)
        if np.count_nonzero(band)<10:
            continue
        active=np.asarray(group['active'],dtype=int)
        branches=group['transfer'][active]*group['electrical'][:,None,:]
        measured=group['measured']
        anchor=anchors.get(key[0],float(np.median(measured[:-1,band]-target[band])))
        observations.append((key,active,band,branches[:,:,band],group['predicted'][:,band],
                             measured[:,band]-target[band]-anchor))
    if not observations:
        return dict(eligible=False,application_allowed=False,selected=None,candidates=[],
                    reason='事前比較帯域の複素応答不足',missing_groups=required)
    original_trim=np.array([r.get('trim_db',0.) for r in rows])
    original_sign=np.array([r.get('polarity',1) for r in rows])
    # The low-frequency branches of a common crossover are adjusted together.
    lows=[i for i,r in enumerate(rows) if any(s['type']=='lowpass' for s in r.get('crossover',[]))
          and not any(s['type']=='highpass' for s in r.get('crossover',[]))]
    if not lows:
        lows=[i for i,r in enumerate(rows) if r['protection_hz'][1]<=350]
    blocks=[[i] for i in range(len(rows)) if i not in lows]
    if lows: blocks.append(lows)
    max_delay=round(config['hat_workflow']['advanced']['timing_max_ms']*config['sample_rate']/1000)
    delay=np.zeros(len(rows),dtype=int)
    trim=original_trim.copy()
    sign=original_sign.copy()
    if initial_arrivals is not None:
        arrivals=np.array([initial_arrivals[name] for name in ids],float)
        if np.isfinite(arrivals).all():
            delay=np.rint(arrivals.max()-arrivals).astype(int)
            if lows:delay[lows]=round(delay[lows].mean())
            delay-=delay.min()
            if delay.max()>max_delay:delay[:]=0
    baseline=np.array([np.sqrt(np.mean(error*error,axis=1)) for *_,error in observations])
    def evaluate(d,t,s):
        if d.min()<0 or d.max()>max_delay or t.min()<-12 or t.max()>0:
            return None
        response=(s/original_sign*10**((t-original_trim)/20))[:,None]*np.exp(-2j*np.pi*d[:,None]*f/config['sample_rate'])
        values=[]
        for _,active,band,branches,predicted,error in observations:
            updated=np.sum(branches*response[active][:,None,band],axis=0)
            delta=core.db(updated)-core.db(predicted)
            values.append(np.sqrt(np.mean((error+delta)**2,axis=1)))
        return np.array(values)
    def score(values):
        if values is None or np.any(values[:,:-1]>baseline[:,:-1]+.5):
            return float('inf')
        train=values[:,:-1].mean(axis=1)
        return float(train.mean()+.5*train.max())
    best=(delay,trim,sign)
    best_value=evaluate(*best)
    if not np.isfinite(score(best_value)):
        best=(np.zeros(len(rows),int),original_trim.copy(),original_sign.copy())
        best_value=baseline
    count=0
    # Coarse and then progressively finer coordinate sweeps; always choose on
    # the training repetitions and keep the previous winner on ties.
    for step in (24,6,1):
        for block in blocks:
            d0,t0,s0=(v.copy() for v in best)
            shifts=range(-max_delay,max_delay+1,step) if step==24 else range(-step*5,step*5+1,step)
            variants=[]
            for shift in shifts:
                d=d0.copy();d[block]+=shift;d-=d.min()
                variants.append((d,t0,s0))
            if step==24:
                s=s0.copy();s[block]*=-1;variants.append((d0,t0,s))
                if block==lows:
                    for attenuation in np.arange(-8.,.01,.5):
                        t=t0.copy();t[block]=np.maximum(-12,original_trim[block]+attenuation)
                        variants.append((d0,t,s0))
            for candidate in variants:
                values=evaluate(*candidate);count+=1
                if score(values)<score(best_value)-1e-10:
                    best=tuple(x.copy() for x in candidate);best_value=values
    delays=dict(zip(ids,map(int,best[0])))
    trims=dict(zip(ids,map(float,best[1])))
    polarities=dict(zip(ids,map(int,best[2])))
    manifest=_alignment_candidate(config,rows,delays,trims,polarities)
    correction=(best[2]/original_sign*10**((best[1]-original_trim)/20))[:,None]*np.exp(-2j*np.pi*best[0][:,None]*f/config['sample_rate'])
    group_results=[]
    for (key,active,band,branches,predicted,_),a,b in zip(observations,baseline,best_value):
        updated=branches*correction[active][:,None,band]
        before_loss=core.db(np.sum(abs(branches),axis=0))-core.db(predicted)
        after_loss=core.db(np.sum(abs(updated),axis=0))-core.db(updated.sum(axis=0))
        item=dict(position=key[0],group=key[1],before_db=float(a[-1]),after_db=float(b[-1]),
            validation_degradation_db=float(b[-1]-a[-1]),valid_ranges_hz=ranges(band),
            cancellation_before_db=float(np.mean(before_loss[-1])),
            cancellation_after_db=float(np.mean(after_loss[-1])),
            shared_target_anchor=key[0] in anchors)
        low=np.isin(active,lows)
        if low.any() and (~low).any():
            def relative_phase(values):
                angle=np.angle(values[low,-1].sum(axis=0)*np.conj(values[~low,-1].sum(axis=0)),deg=True)
                return float(np.sqrt(np.mean(angle**2)))
            item.update(low_high_phase_before_rms_degrees=relative_phase(branches),
                        low_high_phase_after_rms_degrees=relative_phase(updated))
        group_results.append(item)
    amplitude_verified=(comparison_band is not None and len(positions)==3 and len(observations)==9
                        and all(k in models and models[k].get('validation_rms_db',np.inf)<=1.5
                                for k in required)
                        and all(np.all(band[requested_band]) for _,_,band,*_ in observations))
    phase_verified=amplitude_verified and all(
        np.all(np.asarray(models[key].get('phase_verified',np.zeros(len(f),bool)))[band])
        for key,_,band,*_ in observations)
    improved=float(np.mean(baseline[:,-1]-best_value[:,-1]))
    selected=dict(delays=delays,trims_db=trims,polarities=polarities,
                  crossovers=selected_sections(config),groups=group_results,
                  training_score=score(best_value),validation_improvement_db=improved,
                  peak_bounds_dbfs={r['id']:r['predicted_peak_bound_dbfs'] for r in manifest['outputs'] if not r['muted']},
                  configuration_hash=manifest['configuration_hash'])
    eligible=phase_verified and improved>=config['quality']['improvement_db'] and np.all(best_value[:,-1]<=baseline[:,-1]+.5)
    return dict(eligible=bool(eligible),application_allowed=False,selected=selected,candidates=[selected],
                candidates_evaluated=count,missing_groups=[list(k) for k in required if k not in available],
                amplitude_verification_ready=amplitude_verified,phase_verification_ready=phase_verified,
                initial_arrivals_verified=initial_arrivals is not None, initial_arrivals_samples=initial_arrivals,
                reason='固定クロスの整合候補・独立位相および候補B/A2の実測確認待ち')


def historical_comparison(model_directory, measurement_root, target_path):
    """Reproduce the documented exploratory old gain-corrected 4-path study."""
    from .measurement_model import _load_repeat, _repeat
    directory=Path(model_directory)
    provenance=json.loads((directory/'report.json').read_text())
    sources={r['position']:r['reference_run'] for r in provenance['sources']}
    points=np.asarray(json.loads(Path(target_path).read_text())['target_points'])
    with np.load(directory/'coherent-model.npz',allow_pickle=False) as co:
        f=co['frequency']
        take=[i for i,(p,g) in enumerate(zip(co['positions'],co['groups']))
              if p in ('driver_center','driver_left') and g in ('left','right')]
        if len(take)!=4:
            raise ValueError('旧比較の中央・左のL/Rが不足')
        paths=[(str(co['positions'][i]),str(co['groups'][i])) for i in take]
        if not np.array_equal(co['output_ids'],['out1','out2','out3','out4']):
            raise ValueError('旧比較の出力順不一致')
        branches=(co['transfer_real'][take]+1j*co['transfer_imag'][take])*(co['electrical_real'][take]+1j*co['electrical_imag'][take])[:,:,None,:]
        mask=np.all(co['mask_phase'][take],axis=0)&(f>=71)&(f<=16000)
    measured=[];masks=[]
    for pos,group in paths:
        folder=Path(measurement_root)/sources[pos]/'initial-positions'/pos/'shared-reference'/'groups'/('combined-'+group)
        data=[_load_repeat(_repeat(folder,r)[0]) for r in (1,2)]
        measured.append([r[0] for r in data]);masks.append(np.logical_and.reduce([r[1] for r in data]))
    measured=np.asarray(measured);masks=np.asarray(masks)
    target=np.interp(np.log(f),np.log(points[:,0]),points[:,1])
    bins=octave_bins(f,mask)
    anchor=[]
    for start in (0,2):
        band=np.all(masks[start:start+2],axis=0)&(f>=500)&(f<=2000)
        values=bin_average(measured[start:start+2,0]-target,octave_bins(f,band))
        anchor.extend([float(np.median(values,axis=-1).mean())]*2)
    anchor=np.asarray(anchor)
    predicted=branches.sum(axis=1)
    result=[]
    if not bins:
        raise ValueError('旧比較の共通有効帯域不足')
    for fc in (80,90,100):
        fixed=np.asarray([sosfreqz(butter(2,fc,fs=48000,btype='highpass' if j<2 else 'lowpass',output='sos'),
                                    worN=f,fs=48000)[1]**2 for j in range(4)])
        # Documented historical-only headroom difference. Never apply this in
        # current path compilation or to newly measured data.
        fixed[2:]*=10**(-8.7372457221/20)
        def errors(delay,trim):
            correction=fixed.copy()
            correction[:2]*=np.exp(-2j*np.pi*f*delay/48000)
            correction[2:]*=10**(trim/20)
            updated=np.sum(branches*correction[None,:,None,:],axis=1)
            after=measured+core.db(updated)-core.db(predicted)
            e=bin_average(after-target-anchor[:,None,None],bins)
            return np.sqrt(np.mean(e**2,axis=-1))
        initial=errors(0,0)
        candidates=[]
        for delay in range(0,481,6):
            for trim in np.arange(-8.,.01,.5):
                value=errors(delay,trim)
                candidates.append((delay,float(trim),value))
        def choose(training,validation):
            eligible=[c for c in candidates if np.all(c[2][training,0]<=initial[training,0]+.5)]
            delay,trim,v=min(eligible,key=lambda c:float(c[2][training,0].mean()+.5*c[2][training,0].max()))
            return dict(delay_samples=delay,trim_db=trim,validation_mean_db=float(v[validation,1].mean()),
                        validation_worst_db=float(v[validation,1].max()),validation_paths_db=v[validation,1].tolist())
        chosen=choose(np.arange(4),np.arange(4))
        j=paths.index(('driver_left','right'))
        k=int(np.argmin(abs(f-113.1)))
        correction=fixed.copy()
        correction[:2]*=np.exp(-2j*np.pi*f*chosen['delay_samples']/48000)
        correction[2:]*=10**(chosen['trim_db']/20)
        before=measured[j,1,k]+core.db(np.sum(branches[j,:,1,k]*fixed[:,k]))-core.db(predicted[j,1,k])
        after=measured[j,1,k]+core.db(np.sum(branches[j,:,1,k]*correction[:,k]))-core.db(predicted[j,1,k])
        chosen['left_position_right_113hz']=dict(frequency_hz=float(f[k]),before_db=float(before-anchor[j]),
                  after_db=float(after-anchor[j]),target_db=float(target[k]),boost_db=0.)
        result.append(dict(frequency_hz=fc,initial_mean_db=float(initial[:,1].mean()),candidates=len(candidates),
                           selected=chosen,center_to_left=choose(np.arange(2),np.arange(2,4)),
                           left_to_center=choose(np.arange(2,4),np.arange(2))))
    return dict(application_allowed=False,historical=True,missing_positions=['driver_right'],
                paths=paths,common_bins=len(bins),range_hz=[float(f[bins[0][0]]),float(f[bins[-1][-1]])],
                crossovers=result)
