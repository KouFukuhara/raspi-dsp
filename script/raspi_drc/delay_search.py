"""Offline only. Screen sub delays and common cuts, never deploy predictions."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import freqz

from .center_review import review
from .filters import peak_coefficients
from .numerics import core
from .spatial_review import load_reference, response


def prepare(reference, direct, delayed):
    global f,h,band,curves,eq,spec,base,target,eq2,anchor,zero
    f,h=load_reference(reference)
    config=json.loads((direct/'conditions.json').read_text())
    if review(direct)['stage']!={'sub_samples':0,'peq':[]}:
        raise ValueError('Expected direct 95 Hz trial')
    grid=core.GRID
    band=(grid>=67.66)&(grid<=200)
    bp=grid[band]
    target=np.array(config['options']['target_points'])
    target=np.interp(np.log(bp),np.log(target[:,0]),target[:,1])
    anchor=np.searchsorted(bp,f)
    assert np.array_equal(bp[anchor],f)
    curves=[]
    for root in (direct,delayed):
        r=root/'initial-positions/driver_center/combined-all'
        if json.loads((root/'resolution.json').read_text())['state']!='restored':
            raise ValueError('Incomplete measurement')
        with np.load(r/'A-1.npz') as a:
            mid=(grid>=500)&(grid<=2000)&a['valid']
            offset=np.median(a['magnitude'][mid])
        c=[]
        for n in (1,2):
            with np.load(r/f'B-{n}.npz') as data:
                if not (data['valid'][band] & (data['band_snr_db'][band]>=15)).all():
                    raise ValueError('Insufficient coverage')
                c.append(data['magnitude'][band]-offset-target)
        route=json.loads((r/'B-configuration.json').read_text())['filters']
        seen=[v['parameters']['delay'] for v in route.values() if v['type']=='Delay']
        if seen!=([] if root==direct else [54,54]):
            raise ValueError('Unexpected delay')
        for name,entry in route.items():
            if name.startswith('ch1_peq_'):
                p=entry['parameters']
                _,g=freqz([p[k] for k in ('b0','b1','b2')],[1,p['a1'],p['a2']],worN=bp,fs=core.FS)
                c=np.asarray(c)-20*np.log10(abs(g))
        curves.append(np.array(c))
    base=response(h,f,80,(0,0),[])
    zero=response(h,f,95,(0,0),[])
    spec=[dict(frequency_hz=x,q=q,gain_db=-g/4) for x in range(90,156,2)
          for q in (1,1.4,2,2.4,2.8) for g in range(2,13)]
    eq=np.array([20*np.log10(abs(freqz(*peak_coefficients(p,core.FS),worN=bp,fs=core.FS)[1])) for p in spec])
    eq2=np.sum(eq**2,axis=1)


def screen(pair):
    # The 135-200 Hz range lacks individual phase data. Only interpolate
    # the two measured common-delay endpoints there; penalize asymmetry.
    common=sum(pair)/2
    y=response(h,f,95,pair,[])
    e=curves[0]+common/54*(curves[1]-curves[0])
    e[:,anchor]=curves[0][:,anchor]+(y[0,2]-zero[0,2])
    selected=[]
    correction=np.zeros(len(target))
    for _ in range(2):
        change=eq2+2*(eq@(e[0]+correction))
        k=int(change.argmin())
        if change[k]>=0:
            break
        correction+=eq[k]
        selected.append(spec[k])
    z=e+correction
    shape=(y+correction[anchor]-target[anchor]).std(-1)
    diff=(shape-(base-target[anchor]).std(-1)).max((0,1))
    balance=np.mean((y[:,0]-y[:,1])**2,axis=-1)**.5
    rms=np.mean(z*z,axis=1)**.5
    upper=np.mean(z[:,anchor[-1]+1:]**2,axis=1)**.5
    score=rms+.35*upper+.15*balance.mean(0)+.2*shape[:,2].mean(0)+.015*abs(pair[0]-pair[1])
    return dict(delay=pair,peq=selected,score=score.tolist(),rms=rms.tolist(),
                upper_estimate=upper.tolist(),regression=diff.tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('reference','direct','delayed'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    pairs=[(l,r) for l in range(55) for r in range(55) if abs(l-r)<=12]
    workers=min(4,len(os.sched_getaffinity(0)))
    with ProcessPoolExecutor(workers,initializer=prepare,initargs=(args.reference,args.direct,args.delayed)) as pool:
        trials=list(pool.map(screen,pairs,chunksize=20))
    eligible=[x for x in trials if x['regression'][0]<=.35 and x['upper_estimate'][0]<1.75]
    best=min(eligible,key=lambda x:x['score'][0],default=None)
    print(json.dumps(dict(workers=workers,delay_pairs=len(trials),eligible=len(eligible),
         predicted_only=True,best=best,zero=trials[0],holdout_ok=bool(best and best['regression'][1]<=.35
         and best['upper_estimate'][1]<1.75)),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
