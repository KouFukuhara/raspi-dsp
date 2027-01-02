"""Offline refinement of a pinned stereo slot. Search uses the first repeat only."""
from itertools import product
import time

import numpy as np
from scipy.optimize import minimize
from scipy.signal import freqz

from . import advanced, input_design, model, robust_search, spatial
from .model import require
from .spatial import F, core


def validate(p):
    for k,lo,hi in [('balance_weight',0,5),('tail_fraction',.05,.25),('ap_max_phase_deg',.1,15),
                    ('phase_width_hz',15,80)]:
        model.number(p[k],lo,hi,k)
    for k,limit,lo,hi in [('ap_offsets_hz',9,-5,5),('ap_q_factors',7,.9,1.1),
                           ('fine_peq_db',3,.01,.25),('phase_strengths',4,.01,1),('release_db',3,.01,.1),
                           ('offsets_hz',9,-1,1),('sum_weights',2,0,3)]:
        values=p[k]
        require(isinstance(values,list) and 1<=len(values)<=limit,'連携探索の候補数不正')
        for v in values:
            model.number(v,lo,hi,k)
    model.band(p['ap_q_bounds'],.1,10,'全域通過Q')
    require(len(p['sum_weights'])==2 and 0 in p['offsets_hz'],'合成評価設定不正')
    for value,limit in [(p['refine_count'],4),(p['front_size'],32),(p['max_side_difference_samples'],24)]:
        require(type(value) is int and 1<=value<=limit,'探索上限不正')
    for key in ('phase_count','delay_count'):
        for quality in ('quick','normal','deep'):
            n=p[key][quality]
            require(type(n) is int and 1<=n<=16,'探索量不正')


def shape(data,h,target,repeat,p):
    """Separate overall ripple and the RMS of the lowest fraction of valid bins."""
    residual=(spatial.predict(data,h,repeat)[2]-target)[data['masks'][2]]
    require(residual.size and np.isfinite(residual).all(),'合成有効帯域不足')
    centered=residual-residual.mean()
    n=int(np.ceil(len(centered)*p['tail_fraction']))
    bottom=np.partition(centered,n-1)[:n]
    return np.array([centered.std(),core.rms(np.minimum(bottom,0.))])


def ap_options(profile,keys,mask,p):
    """Retune an existing all-pass only inside a continuous phase reference."""
    from .slot_transfer import biquad
    for side,key in enumerate(keys[:2]):
        bank=profile['outputs'][key].get('phase',[])
        if len(bank)!=1:
            continue
        old=bank[0]
        biquad(old,True)
        x,y=old[:2]
        cosine=-y/(1+x)
        if not -1<cosine<1:
            continue
        omega=np.arccos(cosine)
        center=omega*core.FS/(2*np.pi)
        q0=np.sin(omega)*(1+x)/(2*(1-x))
        original=freqz(old[:3],[1,*old[3:]],worN=F,fs=core.FS)[1]
        for df,factor in product(p['ap_offsets_hz'],p['ap_q_factors']):
            if df==0 and factor==1:
                continue
            f=float(center+df)
            q=float(q0*factor)
            if not p['ap_q_bounds'][0]<=q<=p['ap_q_bounds'][1]:
                continue
            half=f/(2*q)
            band=(F>=min(f,center)-half)&(F<=max(f,center)+half)
            if not 0<f<core.FS/2 or band.sum()<5 or not mask[band].all():
                continue
            w=2*np.pi*f/core.FS
            alpha=np.sin(w)/(2*q)
            a=float(-2*np.cos(w)/(1+alpha))
            b=float((1-alpha)/(1+alpha))
            coefs=[b,a,1.,a,b]
            try:
                biquad(coefs,True)
            except ValueError:
                continue
            ratio=freqz(coefs[:3],[1,a,b],worN=F,fs=core.FS)[1]/original
            if abs(np.angle(ratio,deg=True)).max()<=p['ap_max_phase_deg']:
                yield side,ratio,dict(allpass={key:[coefs]},ap_hz=f,ap_q=q)


def phase_basis(mask,width):
    # A basis function and its taper are contained in one measured interval.
    columns=[]
    for lo,hi in spatial.ranges(mask):
        if hi-lo<2*width or ((F>=lo)&(F<=hi)).sum()<21:
            continue
        taper=np.clip(np.minimum(F-lo,hi-F)/width,0,1)
        for center in np.arange(lo+width/2,hi,width):
            columns.append(taper*np.exp(-.5*((F-center)/width)**2))
    return np.column_stack(columns) if columns else None


def balanced_curve(data,h,basis,regularization):
    """Maximise the smallest fractional error reduction across recordings and metrics."""
    mask=data['mask']
    angles=np.angle(data['relative'][:,0]*h[0]*h[1].conj())
    left=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask,21).all(axis=1))
    right=left+20
    scale=1000/(2*np.pi*(F[right]-F[left]))
    unwrapped=np.unwrap(np.where(mask,angles,0.),axis=-1)
    slope=(unwrapped[:,right]-unwrapped[:,left])*scale
    derivative=(basis[right]-basis[left])*scale[:,None]
    matrices=[]
    gradients=[]
    for M,Y in [(basis[mask],angles[:,mask]),(derivative,slope)]:
        for y in Y:
            energy=max(float(y@y),1e-10)
            matrices.append(M.T@M/energy)
            gradients.append(M.T@y/energy)
    A=np.asarray(matrices)
    b=np.asarray(gradients)
    reg=regularization*np.eye(b.shape[1])/len(basis[mask])
    def losses(v):
        return np.einsum('kij,i,j->k',A,v,v)+2*b@v
    # Solve the small dual on a simplex. Each recording contributes phase
    # and delay error. Regularization makes the inner solve positive definite.
    def coefficients(weights):
        return -np.linalg.solve(reg+np.einsum('i,ijk->jk',weights,A),weights@b)
    def dual(weights):
        v=coefficients(weights)
        return float(-weights@b@v),-losses(v)
    res=minimize(dual,np.full(len(A),1/len(A)),jac=True,method='SLSQP',
        constraints=dict(type='eq',fun=lambda z:z.sum()-1,jac=lambda z:np.ones_like(z)),
        bounds=[(0.,1.)]*len(A),options=dict(maxiter=80,ftol=1e-10))
    if not res.success or not np.isfinite(res.x).all():
        return None
    return basis@coefficients(res.x)


def phase_seeds(data,h,profile,keys,limits,policy,p,quality,check):
    """Rank AP and FIR pairs by both centre sessions before rendering actual taps."""
    mask=data['mask']
    basis=phase_basis(mask,p['phase_width_hz'])
    original=data['relative'][:,0]*h[0]*h[1].conj()
    def timing(z):
        phase,delay=robust_search.phase_errors(F,z,mask,policy['doors_hz'],10)
        return np.r_[phase,delay]
    start=timing(original)
    pool=[]
    def add(side,ratio,meta):
        check()
        path=h.copy()
        path[side]*=ratio
        relative=data['relative'][:,0]*path[0]*path[1].conj()
        curve=balanced_curve(data,path,basis,limits['regularization']) if basis is not None else None
        for strength in [0.,*p['phase_strengths']]:
            if strength and curve is None:
                continue
            phi=curve*strength if strength else np.zeros_like(F)
            change=(start-timing(relative*np.exp(1j*phi)))/np.maximum(start,1e-8)
            if min(change)<-1e-8:
                continue
            pool.append((float(change.min()+change.mean()),path,phi,dict(meta,phase_strength=strength)))
    add(0,1.,{})
    for args in ap_options(profile,keys,mask,p):
        add(*args)
    pool.sort(key=lambda row:-row[0])
    # Also keep the best FIR-only adjustment and the unchanged reference.
    chosen=pool[:p['phase_count'][quality]]
    for subset in ([v for v in pool if 'allpass' not in v[3]],[v for v in pool if not v[3]['phase_strength']]):
        if subset and not any(v is subset[0] for v in chosen):
            chosen.append(subset[0])
    return chosen


def relief(data,h,target,grid,policy=None):
    """Only ease existing cuts where the branch contributes constructively to a dip."""
    valid=data['masks'][2]
    error=spatial.predict(data,h,0)[2]-target
    error=error-error[valid].mean()
    if policy is not None:
        from .response_quality import classify
        _,aligned=classify(data,h,0,policy['cancellation_db'])
        valid=valid & aligned
    branches=data['transfer'][:,0]*h
    total=branches.sum(axis=0)
    # d(sum dB)/d(branch dB), clipped to avoid amplifying a near-null.
    sensitivity=(branches[:2]*total.conj()).real/np.maximum(abs(total)**2,1e-18)
    out=np.zeros((2,len(grid)))
    for side in range(2):
        keep=valid & data['masks'][side] & (error<0) & (sensitivity[side]>0)
        for lo,hi in spatial.ranges(keep):
            inside=(F>=lo)&(F<=hi)
            if inside.sum()<5:
                continue
            selected=(grid>=lo)&(grid<=hi)
            response=np.minimum(1.,sensitivity[side,inside])*np.minimum(1.,-error[inside])
            out[side,selected]=np.interp(grid[selected],F[inside],response)
    return out


def door_paths(data,h,target,profile,rows,limits,params,quality,cfg,policy,check,info):
    """Render finite door FIRs, then re-score their exact response, including truncation."""
    p=params['stereo_search']
    keys=[r['id'] for r in rows]
    outputs=profile['outputs']
    bank={k:v['fir'] for k,v in outputs.items() if v.get('fir')}
    peqs={k:v['peq'] for k,v in outputs.items()}
    yield {},h,dict(phase_strength=0.)
    if not all(k in bank and len(bank[k])//4<=np.argmax(np.abs(bank[k]))<3*len(bank[k])//4
               for k in keys[:2]):
        return
    size=65536
    grid=np.fft.rfftfreq(size,1/core.FS)
    spectra=[np.fft.rfft(bank[k],size) for k in keys[:2]]
    orig=[freqz(bank[k],worN=F,fs=core.FS)[1] for k in keys[:2]]
    seeds=phase_seeds(data,h,profile,keys,limits,policy,p,quality,check)
    info['phase_seeds']=len(seeds)
    for _,path,curve,meta in seeds:
        adjustment=relief(data,path,target,grid,params['response_quality'])
        phase=np.interp(grid,F,curve,left=0,right=0)
        for release in [0.,*p['release_db']]:
            check()
            if not (release or meta.get('allpass') or meta['phase_strength']):
                continue
            trial=path.copy()
            firs={}
            errors=[]
            pre=[]
            for i,row in enumerate(rows[:2]):
                key=row['id']
                spec=spectra[i]
                delta=np.minimum(release*adjustment[i],np.maximum(-core.db(spec),0))
                spectrum=spec*10**(delta/20)*np.exp((1-2*i)*.5j*phase)
                taps=np.fft.irfft(spectrum)[:len(bank[key])]
                taps/=max(1.,np.abs(np.fft.rfft(taps,size)).max())
                error=float(abs(core.db(np.fft.rfft(taps,size))-core.db(spec)).max())
                if error>limits['max_fir_magnitude_change_db']:
                    break
                try:
                    advanced.validate_fir(cfg,row,taps,peqs[key])
                except ValueError:
                    break
                energy=advanced.impulse_metrics(taps,peqs[key],F,core.FS)['pre_energy_db']
                if not np.isfinite(energy) or energy>params['fir']['max_pre_energy_db']:
                    break
                firs[key]=taps.tolist()
                errors.append(error)
                pre.append(float(energy))
                trial[i]*=freqz(taps,worN=F,fs=core.FS)[1]/orig[i]
            if len(firs)!=2:
                continue
            try:
                input_design.validate_input_eq(cfg,profile['input_eq'],peqs,bank|firs)
            except ValueError:
                continue
            info['rendered']+=1
            yield firs,trial,dict(meta,fir_release_db=release,max_fir_delta_db=max(errors),
                                  pre_energy_db=pre)


def delay_pairs(rows,profile,cfg,radius,p):
    delays=[profile['outputs'][row['id']]['delay'] for row in rows[2:4]]
    cap=int(cfg['hat_workflow']['advanced']['timing_max_ms']*core.FS/1000)
    choices=[range(max(-d,-radius),min(cap-d,radius)+1) for d in delays]
    return [(a,b) for a,b in product(*choices) if abs(a-b)<=p['max_side_difference_samples']]


def low_options(data,t,shifts,base,limits,policy,fc,x,count,check):
    """Pre-screen bounded blocks on three seats. Final evaluation uses all bins."""
    mask=data['lmask']
    hz=F[mask]
    z=data['low'][:,:,0]*t[:,mask]
    fixed=z[:,:2].sum(axis=1)+z[:,4:].sum(axis=1)
    previous=base[2]
    selected=[]
    for start in range(0,len(shifts),32):
        check()
        block=shifts[start:start+32]
        ratio=np.exp((-2j*np.pi/core.FS)*np.asarray(block)[:,None,:,None]*hz)
        bass=z[None,:,2:4]*ratio
        levels=core.db(fixed+bass.sum(axis=2))
        delta=levels-previous
        ok=(abs(delta).max(axis=(1,2))<=policy['max_bass_delta_db'])
        avg=abs(delta.mean(axis=2)).max(axis=1)
        for cross in {fc,x}:
            near=abs(np.log2(hz/cross))<=limits['crossover_half_octaves']
            avg=np.maximum(avg,abs(delta[:,:,hz<=cross].mean(axis=2)).max(axis=1))
            ok&=(levels[:,:,near].min(axis=2)-previous[:,near].min(axis=1)>=-limits['max_crossover_dip_loss_db']).all(axis=1)
        angle=np.sqrt((np.angle(z[None,:,:2]*bass.conj(),deg=True)**2).mean(axis=(2,3)))
        ok&=(angle<=base[1][-angle.shape[1]:]+1e-7).all(axis=1) & (avg<=limits['max_mean_bass_change_db'])
        for i in np.flatnonzero(ok):
            selected.append((float(angle[i].mean()),float(avg[i]),block[i]))
    # Preserve the extremes in phase error and bass level, not only one delay.
    ranked=sorted(selected)
    quiet=sorted(selected,key=lambda a:a[1])
    result=[]
    if (0,0) in shifts:
        result.append((0,0))
    for pair in zip(ranked,quiet):
        for _,_,v in pair:
            if v not in result:
                result.append(v)
            if len(result)>=count:
                return result
    return result


def explore(cfg,rows,profile,data,h,target,base,fc,policy,limits,params,quality,
            deadline,consider,info,stage):
    """Only pre-screen the sub pair here. All finalists use the same full assessment."""
    from .joint_refinement import crossover_ratio
    p=params['stereo_search']
    shifts=delay_pairs(rows,profile,cfg,policy['delay_samples'][quality],p)
    stats=dict(rendered=0,phase_seeds=0,low_screened=0,tested=0)
    info['stereo_search']=stats
    def check():
        require(time.monotonic()<deadline,'連携探索時間上限のため中断')
    current=profile['outputs'][rows[0]['id']].get('crossover')
    if not current or not shifts:
        return
    hz=F[data['lmask']]
    span=2**limits['crossover_half_octaves']
    cross=[]
    for offset in p['offsets_hz']:
        x=fc+offset
        if not hz.min()<=x/span<x*span<=hz.max():
            continue
        spec=dict(frequency_hz=x,family=current[0]['family'],order=current[0]['order'])
        try:
            change,sections=crossover_ratio(rows,profile,spec)
        except ValueError:
            continue
        cross.append((x,change,sections))
    stage('全域通過フィルターと左右FIRの振幅・位相を比較')
    paths=list(door_paths(data,h,target,profile,rows,limits,params,quality,cfg,policy,check,stats))
    stage('クロスとサブ左右の個別遅延を3地点で比較')
    for firs,path,meta in paths:
        for x,change,sections in cross:
            signal=path*change
            stats['low_screened']+=len(shifts)
            for left,right in low_options(data,signal,shifts,base,limits,policy,fc,x,
                                          p['delay_count'][quality],check):
                if not firs and not (left or right or x!=fc):
                    continue
                trial=signal.copy()
                trial[2:4]*=np.exp((-2j*np.pi/core.FS)*np.array([[left],[right]])*F)
                stats['tested']+=1
                item=dict(meta,family='joint',sub_samples=left,sub_pair=[left,right],
                          sections=sections,frequency_hz=x)
                # door_paths already validated these exact filters. Only the
                # crossover and integer delays changed since that check.
                consider(item,firs,trial,None,None,trial/h)


class Frontier:
    """Small nondominated archive. Retain the weighted winner and diverse extremes."""
    def __init__(self,limit):
        self.limit=limit
        self.entries=[]

    def include(self,item,bank,trial):
        vector=np.array([*item['after'],item['sum_spread_after_db'],item['sum_tail_after_db'],
                         max(map(abs,item['mean_db'])),max(item['max_db'])])
        require(np.isfinite(vector).all(),'評価値が不正です')
        if any(np.all(row[0]<=vector) for row in self.entries):
            return
        self.entries=[row for row in self.entries if not np.all(vector<=row[0])]
        self.entries.append((vector,item,bank,trial))
        self.entries.sort(key=lambda row:-row[1]['joint_score'])
        if len(self.entries)>self.limit:
            # Remove one crowded point, never the top ranked candidate.
            values=np.asarray([row[0] for row in self.entries])
            span=np.ptp(values,axis=0)
            diff=(values[:,None]-values[None,:])/np.where(span>0,span,1.)
            distances=np.linalg.norm(diff,axis=2)
            np.fill_diagonal(distances,np.inf)
            self.entries.pop(1+int(np.argmin(distances[1:].min(axis=1))))

    def summary(self):
        fields=('joint_score','peq_db','family','frequency_hz','sub_samples','sub_pair','ap_hz','ap_q',
                'phase_strength','fir_release_db','after','sum_spread_after_db','sum_tail_after_db',
                'mean_db','max_db')
        return [{k:v for k,v in row[1].items() if k in fields} for row in self.entries]

    def best(self):
        return self.entries[0][1:] if self.entries else None
