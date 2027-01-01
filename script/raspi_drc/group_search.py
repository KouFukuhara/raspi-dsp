"""Offline 2-way group-first search. Predictions never constitute acceptance."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from scipy.signal import butter, sosfiltfilt, sosfilt
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from . import advanced, combined, crossover, input_design, measurement_model
from .measurement import output_plan, ranges
from .filters import validate_filters
from .numerics import core

F = core.GRID
NAMES = ('left','right','all')


def registration(track,arrivals,template):
    """Use one recorded marker shape across all sources, including both repeats."""
    offsets=[];similarities=[]
    for pos in arrivals:
        m=core.sinc_sample(track,pos+np.arange(-480,23040))
        if template is None:
            template=m[240:-240]
        k,corr,sign=core.locate(m,template,240/core.FS,window=.003)
        if sign!=1 or not np.isfinite([k,corr]).all() or corr<.85 or abs(k-240)>48:
            raise ValueError('出力間マーカー再照合不足')
        offsets.append(k-240)
        similarities.append(corr)
    if len(offsets)!=2 or np.ptp(offsets)>.5:
        raise ValueError('前後マーカーの基準ずれ不一致')
    return template,float(np.mean(offsets)),float(min(similarities))


def model(source, config, report, *, branch_ids=None):
    pos, = report['positions']
    base=Path(source)/'initial-positions'/pos/'shared-reference'
    ref=json.loads((base/'report.json').read_text())['reference']
    direct=input_design.read_group_measurements(source,config,[pos],{})
    rows=output_plan(config,branch_ids)
    if branch_ids is None and len(rows)!=4:
        raise ValueError('4出力の左右割当不一致')
    if len(rows)!=len(output_plan(config)) or [r['route'] for r in rows]!=[[1,0],[0,1]]*(len(rows)//2):
        raise ValueError('測定出力の左右割当不一致')
    from .replay import excerpt
    transfers=[]; masks=[];times=[];irs=[]
    template=None
    for row in rows:
        values=[]; valid=[]; timing=[]; pair=[]
        for i in (1,2):
            with np.load(base/row['id']/f'A-{i}.npz',allow_pickle=False) as z:
                if (str(z['reference_id'])!=ref or str(z['phase_reference'])!='common_reference'
                        or not np.array_equal(z['frequency'],F)):
                    raise ValueError('共通基準不一致')
                h=z['transfer_real']+1j*z['transfer_imag']
                stem=base/row['id']/f'A-{i}'
                meta=json.loads(stem.with_suffix('.json').read_text())
                track=excerpt(stem.with_name(stem.name+'-recording.wav'),3)
                template,shift,similarity=registration(track,z['reference_arrivals']+meta['trigger_sample'],template)
                h*=np.exp(2j*np.pi*F*shift/core.FS)
                impulse=z['raw_ir'].astype(float)
                if int(z['sample_rate'])!=core.FS or int(z['origin_samples'])!=7200 or not np.isfinite(impulse).all():
                    raise ValueError('IRの基準不一致')
                pair.append(impulse)
                timing.append(dict(offset_samples=shift,similarity=similarity))
                if not np.isfinite(h).all():
                    raise ValueError('複素応答不正')
                # Only estimate amplitude changes, never infer a timing approval.
                # Outside the measured sub band use a door-only approximation,
                # still requiring corroboration by an independent group sweep.
                above=F>row['measurement_hz'][1]
                values.append(np.where(above,0.,h))
                valid.append((z['valid'] & z['phase_valid']) | above)
        transfers.append(values);times.append(timing);irs.append(pair)
        masks.append(np.logical_and.reduce(valid))
    h=np.array(transfers)
    groups=[]
    ids_all=list(range(len(rows)))
    for name,ids in zip(NAMES,(ids_all[::2],ids_all[1::2],ids_all)):
        item=direct[pos,name]
        measured=item['response_db']
        band=combined.trim_band(item['measured_band'])
        if measured.shape!=(2,len(F)) or not band.any():
            raise ValueError('合成反復不足')
        total=h[ids].sum(axis=0)
        match=(np.abs(core.db(total)-measured)<=min(1.5,config['quality']['repeat_rms_db'])).all(axis=0)
        use=band & match & np.all(np.array(masks)[ids],axis=0)
        if use.sum()<30:
            raise ValueError('合成予測の照合帯域不足')
        _,anchor=core.errors(measured[:1],band,config)
        err=measured-anchor[0]-core.target(config)
        groups.append((ids,use,err,band))
    return rows,h,groups,times,irs


def choices(config,row,band,previous,allowed):
    """One bounded bell per output plus available minimum-phase FIR options."""
    result=[([],None)]
    if not band.any():
        return result
    centers=F[band & allowed]
    if centers.size:
        for f in np.unique(np.round(centers[np.linspace(0,len(centers)-1,min(6,len(centers))).astype(int)],1)):
            for q,cut in product(config['peq']['q_values'],(.5,1.,1.5,2.,2.5,3.)):
                if cut<=config['peq']['max_filter_cut_db']:
                    result.append(([dict(type='PK',frequency_hz=float(f),q=q,gain_db=-cut)],None))
    for family in ('fir','hybrid'):
        mode=previous.get(family,{})
        fir=mode.get('firs',{}).get(row['id'])
        if not fir:
            continue
        filters=mode['filters'][row['id']]
        if not all(allowed[abs(F-x['frequency_hz']).argmin()] for x in filters):
            continue
        advanced.validate_fir(config,row,fir,filters)
        significant=abs(advanced.fir_response(fir))>config['hat_workflow']['advanced']['fir_outside_tolerance_db']
        if np.all(band[significant]):
            result.append((filters,fir))
    return result


def score_model(h,groups,responses,repeat,step):
    tables=[]
    for ids,use,error,band in groups:
        j=np.flatnonzero(use)[::step]
        parts=h[ids,repeat][:,j]
        relative=parts/parts.sum(axis=0)
        terms=[(k,(responses[k][:,j]-1)*w) for k,w in zip(ids,relative)]
        tables.append((terms,error[repeat,j],core.rms(error[repeat,band]),use.sum()/band.sum()))
    def evaluate(indices):
        gains=[]
        for terms,e,before,coverage in tables:
            y=1+sum(matrix[indices[:,k]] for k,matrix in terms)
            change=core.db(y)
            # Unmodelled points contribute no predicted gain. Keep the original
            # reference and full denominator across all candidates.
            after2=before**2+coverage*np.mean(change*(2*e+change),axis=1)
            gain=before-np.sqrt(np.maximum(0,after2))
            gain[np.min(change,axis=1)<-6]=-np.inf
            gains.append(gain)
        return np.array(gains).T
    return evaluate


def objective(g):
    # A candidate may not buy stereo improvement at the expense of the sum.
    return np.where((g>=-1e-9).all(axis=1),.5*g[:,2]+.25*(g[:,0]+g[:,1]),-np.inf)


def search(config,source,report,*,workers=4):
    start=time.monotonic()
    rows,h,groups,times,irs=model(source,config,report)
    banks=[];responses=[]
    records={x['id']:x['diagnostics']['A'] for x in report['initial_outputs']}
    for i,row in enumerate(rows):
        d=records[row['id']]
        band=np.isin(F,d['valid_frequency_hz']) & bool(d['accepted'])
        allowed=groups[i%2][1] & groups[2][1]
        bank=choices(config,row,band,report['virtual_design']['modes'],allowed)
        banks.append(bank)
        responses.append(np.array([input_design.filter_response(eq,fir,config['sample_rate']) for eq,fir in bank]))
    shape=tuple(map(len,banks))
    count=math.prod(shape)
    # Exhaust the bounded grid on a coarser logarithmic grid, then rescore
    # shortlisted combinations on every matched point before holdout.
    if count>10_000_000:
        raise ValueError('探索空間過大。各出力の候補を事前選別してください')
    train=score_model(h,groups,responses,0,8)
    phase=phase_model(h,groups,responses,0)
    def chunk(start):
        idx=np.array(np.unravel_index(np.arange(start,min(start+512,count)),shape)).T
        score=objective(train(idx))+phase(idx)
        return idx[np.argsort(-score,kind='stable')[:12]]
    nworkers=max(1,min(workers,os.cpu_count() or 1,4))
    with ThreadPoolExecutor(max_workers=nworkers) as pool:
        indices=np.vstack([np.zeros((1,4),int),*pool.map(chunk,range(0,count,512))])
    full=score_model(h,groups,responses,0,1)
    g=np.vstack([full(indices[j:j+256]) for j in range(0,len(indices),256)])
    phase_score=np.concatenate([phase(indices[j:j+256]) for j in range(0,len(indices),256)])
    rank=objective(g)+phase_score
    best=int(np.argmax(rank))
    winner=indices[best]
    held=score_model(h,groups,responses,1,1)(winner[None,:])[0]
    filters={};firs={}
    for row,bank,index in zip(rows,banks,winner):
        eq,fir=bank[index]
        filters[row['id']]=validate_filters(config,row['id'],eq)
        if fir is not None:
            firs[row['id']]=fir
    trial=[(filters[r['id']],firs.get(r['id'])) for r in rows]
    ir=ir_review(irs,times,trial,config)
    phase_check=phase_model(h,groups,responses,1)(winner[None,:],details=True)
    return dict(registration=times,impulse=ir,phase=phase_check,source=Path(source).name,predicted=True,measured=False,eligible_for_adoption=False,
        timing_changed=False,threads=nworkers,counts=shape,combinations=count,shortlist=len(indices),
        filters=filters,firs=firs,training_gain_db=dict(zip(NAMES,g[best].tolist())),
        holdout_gain_db=dict(zip(NAMES,held.tolist())),
        promising=bool(objective(held[None,:])[0]>0 and objective(g)[best]>0 and ir['stable'] and phase_check['improvement_deg']>=0),
        coverage={k:dict(points=int(m.sum()),baseline=int(b.sum()),ranges_hz=ranges(m))
                  for k,(_,m,_,b) in zip(NAMES,groups)},seconds=time.monotonic()-start)


def phase_model(h,groups,responses,repeat):
    """Reward a smaller door/sub phase difference in the verified overlap."""
    cross=(F>=95/2**.25)&(F<=95*2**.25)
    pairs=[]
    for i in range(2):
        j=np.flatnonzero(cross & groups[i][1] & groups[2][1])
        if len(j)<10:
            raise ValueError('共通位相の比較点不足')
        a=h[i,repeat,j]*np.conj(h[i+2,repeat,j])
        pairs.append((i,j,a,np.mean(np.abs(np.angle(a,deg=True)))))
    def evaluate(indices,details=False):
        delta=0.
        values=[]
        for i,j,a,before in pairs:
            ph=a*responses[i][indices[:,i,None],j]*responses[i+2][indices[:,i+2,None],j].conj()
            after=np.mean(np.abs(np.angle(ph,deg=True)),axis=1)
            delta=delta+(before-after)/2
            if details:
                values.append(dict(name=NAMES[i],points=int(len(j)),before_deg=float(before),after_deg=float(after[0])))
        if details:
            return dict(sides=values,improvement_deg=float(delta[0]))
        return delta/100.
    return evaluate


def ir_review(irs,times,trial,config):
    """Compare door main peaks and precursor in the same 300-4000 Hz window."""
    sos=butter(4,[300,4000],fs=core.FS,btype='bandpass',output='sos')
    peaks=np.zeros((2,2,2))
    increase=[]
    for i in range(2):
        eq,fir=trial[i]
        for j,x in enumerate(irs[i]):
            after=sosfilt(input_design.sos_for_peq(eq,core.FS),x)
            if fir is not None:
                from scipy.signal import fftconvolve
                after=fftconvolve(after,fir)[:len(x)]
            prior=[]
            for k,raw in enumerate([x,after]):
                y=sosfiltfilt(sos,raw)
                peak=np.argmax(abs(y[6720:7680]))+6720
                peaks[k,i,j]=peak-7200-times[i][j]['offset_samples']
                prior.append(float(np.sum(y[peak-480:peak-48]**2)/np.sum(y[peak-480:peak+480]**2)))
            increase.append(prior[1]-prior[0])
    gap=peaks[:,0]-peaks[:,1]
    stable=(np.ptp(peaks,axis=2).max()<=config['hat_workflow']['advanced']['timing_repeat_ms']*core.FS/1000
            and np.max(abs(gap[1])-abs(gap[0]))<=1 and max(increase)<.01)
    return dict(stable=bool(stable),door_peak_gap_ms=(gap*1000/core.FS).tolist(),
                peak_samples=peaks.tolist(),max_precursor_fraction_increase=max(increase))


def delay_search(config,source,report,candidate):
    """Optimize independently delayed sub paths, preserving door impulses.

    Freeze training selection before evaluating repeated recordings. Do not
    infer a physical polarity, or use a trial as a registered playback path.
    """
    rows,h,groups,times,irs=model(source,config,report)
    if candidate['source']!=Path(source).name or not candidate['impulse']['stable']:
        raise ValueError('時間基準の再現性不足')
    eq=np.array([input_design.filter_response(candidate['filters'][r['id']],
        candidate['firs'].get(r['id']),core.FS) for r in rows])
    # Restrict relative sub delay to <60 degrees at the upper overlap edge.
    upper=95*2**.25
    limit=min(int(core.FS/(2*95)),int(config['hat_workflow']['advanced']['timing_max_ms']*core.FS/1000))
    lag=np.arange(limit+1)
    bank=np.exp((-2j*np.pi/core.FS)*lag[:,None]*F)
    z=[eq[0:1],eq[1:2],eq[2]*bank,eq[3]*bank]
    a,b=np.triu_indices(limit+1)
    grid=np.concatenate((np.stack((a,b),axis=1),np.stack((b[a!=b],a[a!=b]),axis=1)))
    grid=grid[np.abs(grid[:,0]-grid[:,1])<core.FS/(6*upper)]
    indices=np.pad(grid,((0,0),(2,0)))
    gain=score_model(h,groups,z,0,1)
    phase=phase_model(h,groups,z,0)
    def rank(chunk):
        db=gain(chunk)
        value=objective(db)+phase(chunk)
        # Prefer some margin over apparent improvements at rounding precision.
        value[np.min(db,axis=1)<.01]=-np.inf
        k=np.argmax(value)
        return value[k],chunk[k],db[k]
    with ThreadPoolExecutor(max_workers=min(4,os.cpu_count() or 1)) as pool:
        value,winner,train=max(pool.map(rank,np.array_split(indices,math.ceil(len(indices)/128))),key=lambda x:x[0])
    if not np.isfinite(value):
        raise ValueError('合成が悪化しない遅延候補なし')
    held=score_model(h,groups,z,1,1)(winner[None,:])[0]
    review=phase_model(h,groups,z,1)(winner[None,:],details=True)
    suitable=bool(np.min(held)>=0 and all(x['before_deg']>x['after_deg'] for x in review['sides']))
    return dict(candidate,delays={r['id']:int(x) for r,x in zip(rows,winner)},timing_changed=True,
        delay_trials=len(indices),phase=review,training_gain_db=dict(zip(NAMES,train.tolist())),
        holdout_gain_db=dict(zip(NAMES,held.tolist())),promising=suitable)


def trial_pair(config,trial,digest,source,settings_hash,capture):
    """Construct an isolated diagnostic pair, never a provisional registration."""
    from .model import fingerprint
    rows=output_plan(config)
    ids=[r['id'] for r in rows]
    o=source['options']
    if not (fingerprint(trial)==digest and trial.get('promising') is True
            and trial.get('eligible_for_adoption') is False and source.get('simulated') is False
            and source['settings_hash']==settings_hash and o.get('independent_outputs') is True
            and source['positions']==['driver_center'] and source['target_points']==config['target_points']
            and source['baseline_crossovers']==crossover.selected_sections(config)
            and len(rows)==4 and all(r['measurement_max_dbfs']<=-5 for r in rows)
            and set(trial['filters'])==set(trial['delays'])==set(ids)
            and not trial['firs'] and trial['impulse']['stable']
            and all(type(v) is int and 0<=v<=core.FS//50 for v in trial['delays'].values())):
        raise ValueError('合成再設計の比較条件不一致')
    eq={key:validate_filters(config,key,trial['filters'][key]) for key in ids}
    for x in source['initial_outputs']:
        diag=x['diagnostics']['A']
        mask=np.isin(F,diag['valid_frequency_hz']) & bool(diag['accepted'])
        if any(not mask[abs(F-p['frequency_hz']).argmin()] for p in eq[x['id']]):
            raise ValueError('歪み診断帯域外')
    return combined.matched_playback(config,capture,config['hat_workflow']['playback_device'],eq,
                                     delays=trial['delays'])
