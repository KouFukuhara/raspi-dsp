"""Bounded continuous directions. Only rendered, integer-delay edits enter the search."""
import time
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.signal import freqz

from . import input_design, model, spatial, stereo_refinement as stereo
from .model import require
from .spatial import F, core


def validate(p):
    for key,lo,hi in [('width_hz',25,100),('phase_deg',.1,3),('fir_db',.01,.1),
                      ('peq_db',.01,.5),('crossover_hz',.01,1),('delay_samples',1,12)]:
        model.number(p[key],lo,hi,key)
    require(type(p['delay_samples']) is int,'サブ遅延の単位不正')
    for q in ('quick','normal','deep'):
        n=p['rounds'][q]
        require(type(n) is int and 1<=n<=4,'連続探索回数不正')
    require(isinstance(p['steps'],list) and 1<=len(p['steps'])<=5,'連続探索幅不正')
    for x in p['steps']:
        model.number(x,.01,1,'探索幅')


def direction(jac,bounds,scales,focus):
    """Maximise the weakest predicted improvement with a quadratic step cost."""
    # The final variable is a shared margin. No metric may deteriorate.
    grad=-jac/scales[:,None]
    matrix=np.column_stack((grad,-np.ones(len(grad))))
    obj=np.r_[.12*focus@grad,1.]
    start=np.zeros(len(obj))
    sol=minimize(lambda v: (.04*v@v-obj@v,.08*v-obj),start,jac=True,
                 method='SLSQP',bounds=bounds+[(0.,None)],
                 constraints=dict(type='ineq',fun=lambda v:matrix@v,jac=lambda v:matrix),
                 options=dict(maxiter=60,ftol=1e-9))
    if sol.success and np.isfinite(sol.x).all():
        return sol.x[:-1]
    return None


def explore(cfg,rows,profile,data,h,target,fc,policy,limits,params,quality,deadline,
            consider,info,stage,reference):
    from .joint_refinement import crossover_ratio
    stage('帯域別の誤差からPEQ・FIR位相・クロス・左右遅延を同時調整')
    opt=params['response_quality']
    p=opt['continuous']
    tuning=params['stereo_search']
    keys=[v['id'] for v in rows]
    outputs=profile['outputs']
    fixed={k:v['fir'] for k,v in outputs.items() if v.get('fir')}
    doors=keys[:2]
    stats=dict(tested=0,directions=0,passed=0)
    info['continuous']=stats
    basis=stereo.phase_basis(data['mask'],p['width_hz'])
    if basis is None or not all(k in fixed and len(fixed[k])//4<=np.argmax(abs(np.asarray(fixed[k])))<
                                3*len(fixed[k])//4 for k in doors):
        return
    def check():
        require(time.monotonic()<deadline,'連携探索時間上限のため中断')
    inputs=profile['input_eq']
    common=[inputs.get(k,{}).get('peq',[]) for k in input_design.SIDES]
    banks=[common[0] if common[0]==common[1] else [],*[outputs[k]['peq'] for k in doors]]
    bounds=[]
    indices=[]
    for bank in banks:
        i=next((i for i,v in enumerate(bank) if data['mask'][np.argmin(abs(F-v['frequency_hz']))]),None)
        indices.append(i)
        if i is None:
            bounds.append((0.,0.))
        else:
            g=bank[i]['gain_db']
            bounds.append((max(-1.,(-cfg['peq']['max_filter_cut_db']-g)/p['peq_db']),
                           min(1.,-g/p['peq_db'])))
    move=not any(row.get('crossover') for row in rows[:4])
    bounds += [(-1.,1.) if move else (0.,0.),(-1.,1.),(-1.,1.)]
    radius=min(p['delay_samples'],policy['delay_samples'][quality])
    allowed=set(stereo.delay_pairs(rows,profile,cfg,radius,tuning))
    if not allowed:
        return
    for i in (0,1):
        span=[v[i] for v in allowed]
        bounds[4+i]=(min(span)/radius,max(span)/radius)
    bounds += [(0.,1.)]*2+[(-1.,1.)]*basis.shape[1]
    basis=basis/np.maximum(1.,basis.sum(axis=1,keepdims=True))*np.deg2rad(p['phase_deg'])
    relief=stereo.relief(data,h,target,F,opt)*p['fir_db']
    size=65536
    grid=np.fft.rfftfreq(size,1/core.FS)
    spec=[np.fft.rfft(fixed[k],size) for k in doors]
    original=[freqz(fixed[k],worN=F,fs=core.FS)[1] for k in doors]
    spec_x=outputs[doors[0]]['crossover'][0]
    low=F[data['lmask']]
    span=2**limits['crossover_half_octaves']

    def path(v,render=False):
        check()
        steps=np.round(v[:3]*p['peq_db'],8)
        gain=np.ones_like(h)
        eq=inputs
        peqs={}
        for i,(bank,index) in enumerate(zip(banks,indices)):
            if index is None:
                continue
            peaks=bank.copy()
            peaks[index]=dict(bank[index],gain_db=float(bank[index]['gain_db']+steps[i]))
            ratio=(input_design.filter_response(peaks,None,core.FS)/
                   input_design.filter_response(bank,None,core.FS))
            if i:
                gain[i-1]*=ratio
                peqs[doors[i-1]]=peaks
            else:
                gain*=ratio
                eq={k:dict(item,peq=peaks) for k,item in inputs.items()}
        x=float(fc+v[3]*p['crossover_hz'])
        if not low.min()<=x/span<x*span<=low.max():
            return None
        if v[3]:
            try:
                change,sections=crossover_ratio(rows,profile,dict(frequency_hz=x,
                    family=spec_x['family'],order=spec_x['order']))
            except ValueError:
                return None
            gain*=change
        else:
            sections={}
        shift=v[4:6]*radius
        gain[2:4]*=np.exp(-2j*np.pi*F*shift[:,None]/core.FS)
        phase=basis@v[8:]
        bank=fixed.copy()
        error=0.
        for i,k in enumerate(doors):
            delta=relief[i]*v[6+i]
            phi=phase*(.5-i)
            if not render:
                gain[i]*=10**(delta/20)*np.exp(1j*phi)
                continue
            db=np.minimum(np.interp(grid,F,delta),np.maximum(0.,-core.db(spec[i])))
            taps=np.fft.irfft(spec[i]*10**(db/20)*np.exp(1j*np.interp(grid,F,phi)))[:len(fixed[k])]
            taps/=max(1.,abs(np.fft.rfft(taps,size)).max())
            error=max(error,float(abs(core.db(np.fft.rfft(taps,size))-core.db(spec[i])).max()))
            if error>limits['max_fir_magnitude_change_db']:
                return None
            bank[k]=taps.tolist()
            gain[i]*=freqz(taps,worN=F,fs=core.FS)[1]/original[i]
        if not render:
            return h*gain
        pair=np.rint(shift).astype(int).tolist()
        record=dict(family='joint',continuous=True,frequency_hz=x,sections=sections,
                    peq_db=steps.tolist(),peqs=peqs,sub_samples=pair[0],sub_pair=pair,
                    input_peqs={k:item['peq'] for k,item in eq.items() if 'peq' in item},
                    max_fir_delta_db=error,phase_peak_deg=float(np.rad2deg(abs(phase).max())))
        return record,bank,h*gain,eq,peqs,gain

    def metrics(signal):
        values,detail,_=spatial.metrics(data,signal,target,0,policy)
        return np.r_[values[:2],detail,stereo.shape(data,signal,target,0,tuning),
                     reference.evaluate(signal)[1]]

    baseline=metrics(h)
    jac=np.zeros((len(baseline),len(bounds)))
    for i,(lo,hi) in enumerate(bounds):
        if lo==hi:
            continue
        v=np.zeros(len(bounds))
        v[i]=.01 if hi>=.01 else -.01
        signal=path(v)
        if signal is not None:
            jac[:,i]=(metrics(signal)-baseline)/v[i]
    scales=np.maximum(np.linalg.norm(jac,axis=1),1e-8)
    active=scales>1e-8
    if not active.any():
        return
    for n in range(p['rounds'][quality]):
        focus=np.zeros(len(baseline))
        group=[[-1,-2,-3],[1,2,3,4,5],[6,7,8],[-1,1]][n]
        focus[group]=1/len(group)
        step=direction(jac[active],bounds,scales[active],focus[active])
        if step is None:
            continue
        stats['directions']+=1
        for fraction in p['steps']:
            v=step*fraction
            for pair in product(*(sorted({int(np.floor(x)),int(np.ceil(x))}) for x in v[4:6]*radius)):
                if pair not in allowed:
                    continue
                v[4:6]=np.asarray(pair)/radius
                candidate=path(v,True)
                if candidate is None:
                    continue
                stats['tested']+=1
                if not consider(*candidate):
                    stats['passed']+=1
