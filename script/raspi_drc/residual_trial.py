"""Offline only. Compare common stereo cuts on a verified center trial."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.signal import freqz

from . import advanced, input_design
from .center_review import review
from .filters import peak_coefficients
from .numerics import core


def fit(root):
    verified=review(root)
    if not verified['center_pass']:
        raise ValueError('Low frequency trial not verified')
    d=json.loads((root/'conditions.json').read_text())
    cfg=d['config']
    t=np.array(d['options']['target_points'])
    p=root/'initial-positions/driver_center/combined-all'
    f=core.GRID
    with np.load(p/'A-1.npz') as a:
        anchor=np.median(a['magnitude'][a['valid']&(f>=500)&(f<=2000)])
    m=(f>=250)&(f<=10000)
    y=[]
    for n in (1,2):
        with np.load(p/f'B-{n}.npz') as data:
            m &= data['valid']&(data['band_snr_db']>=15)
            y.append(data['magnitude'])
    m &= abs(y[0]-y[1])<=1.5
    if m.sum()<.95*((f>=250)&(f<=10000)).sum():
        raise ValueError('Insufficient midrange coverage')
    t=anchor+np.interp(np.log(f[m]),np.log(t[:,0]),t[:,1])
    e=np.array(y)[:,m]-t
    out={row['id']:[dict(type='PK',**b) for b in verified['stage']['peq']]
         for row in cfg['outputs'] if row['enabled'] and not row['muted']}
    for name,entry in verified['stage'].get('doors',{}).items():
        out[name].append(dict(type='PK',**entry['peq']))
    def rms(x):
        return np.mean(x*x,axis=-1)**.5
    def pk(band):
        return core.db(freqz(*peak_coefficients(band,core.FS),worN=f[m],fs=core.FS)[1])
    def choices():
        for fc in np.geomspace(300,8000,121):
            for q in cfg['peq']['q_values']:
                for gain in (-1,-2,-3):
                    b=dict(type='PK',frequency_hz=float(fc),gain_db=gain,q=q)
                    yield rms(e[0]+pk(b)),b
    input_choices=[[]]
    if all(len(bands)<cfg['peq']['max_filters'] for bands in out.values()):
        _,best=min(choices(),key=lambda x:x[0])
        input_choices.append([best])
    result=[]
    row=input_design.input_row(cfg,'left')
    for peq in input_choices:
        gain=pk(best) if peq else 0.
        for taps in (0,256,512,1024,2048,4096):
            c=deepcopy(cfg)
            fir=None
            if taps:
                c['hat_workflow']['advanced']['fir_taps']=taps
                fit_data=dict(frequency_hz=f[m],after=e[0]+gain,target=np.zeros_like(t),
                              valid_ranges_hz=input_design.ranges(m),best_filters=peq)
                fir=advanced.design_fir(c,row,fit_data)
                if fir is None:
                    continue
            value=dict(peq=peq,fir=fir)
            input_design.validate_input_eq(c,{side:value for side in input_design.SIDES},out)
            residual=e+gain+(advanced.fir_response(fir,f[m]) if fir else 0.)
            result.append(dict(taps=taps,peq=peq,rms=rms(residual).tolist(),fir=fir))
    best=min(x['rms'][0] for x in result)
    pick=min((x for x in result if x['rms'][0]<=best+.05),key=lambda x:(x['taps'],len(x['peq'])))
    return dict(predicted_only=True,run=root.name,points=int(m.sum()),
                band=[250,10000],trials=[{k:v for k,v in x.items() if k!='fir'} for x in result],
                selected=pick,holdout_improvement=result[0]['rms'][1]-pick['rms'][1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    print(json.dumps(fit(parser.parse_args().run),indent=2,allow_nan=False))
