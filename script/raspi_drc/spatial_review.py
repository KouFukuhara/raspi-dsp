"""Offline three-position check of the center-derived cuts (driver-phase-v1)."""
import argparse
import hashlib
import io
import json
import zipfile

import numpy as np
from scipy.signal import butter, freqz, sosfreqz

from .filters import peak_coefficients
from .numerics import core


def load_reference(path):
    with zipfile.ZipFile(path) as z:
        entries={name:sha for sha,name in (line.split('  ',1)
                 for line in z.read('SHA256SUMS').decode().splitlines())}
        H=[]
        mask=None
        for pos in ('center','left','right'):
            for output in ('out1','out2','out3','out4'):
                for repeat in (1,2):
                    name=f'{pos}/{output}/A-{repeat}.npz'
                    raw=z.read(name)
                    if hashlib.sha256(raw).hexdigest()!=entries[name]:
                        raise ValueError('Reference checksum mismatch')
                    with np.load(io.BytesIO(raw),allow_pickle=False) as d:
                        f=d['frequency']
                        if (not np.array_equal(f,core.GRID) or d['sample_rate']!=core.FS
                                or str(d['phase_reference'])!='common_reference'
                                or str(d['reference_id'])!='out1'):
                            raise ValueError('Invalid time reference')
                        uncertainty=float(d['timing_uncertainty_samples'])
                        v=(d['valid'] & d['phase_valid'] & (d['band_snr_db']>=15)
                           & (uncertainty>=0) & (360*f*uncertainty/core.FS<=15))
                        mask=v if mask is None else mask&v
                        H.append(d['transfer_real']+1j*d['transfer_imag'])
    h=np.array(H).reshape(3,4,2,-1)
    mask &= (f>=67.66)&(f<=135.33)
    mask &= (abs(np.angle(h[:,:,0]*h[:,:,1].conj(),deg=True))<=15).all((0,1))
    mask &= (abs(np.diff(20*np.log10(np.maximum(abs(h),1e-10)),axis=2))<=1.5).all((0,1,2))
    if mask.sum()<120 or not np.isfinite(h[...,mask]).all():
        raise ValueError('Invalid transfer or insufficient common coverage')
    return f[mask],h[...,mask]


def response(h, f, fc, delay, filters):
    # H already includes LR4 at 80 Hz and speaker protection.
    def lr(freq,kind):
        sos=butter(2,freq,btype=kind,fs=core.FS,output='sos')
        return sosfreqz(sos,worN=f,fs=core.FS)[1]**2
    eq=np.ones_like(f,complex)
    for pk in filters:
        eq*=freqz(*peak_coefficients(pk,core.FS),worN=f,fs=core.FS)[1]
    hp=lr(fc,'highpass')/lr(80,'highpass')
    lp=lr(fc,'lowpass')/lr(80,'lowpass')
    w=-2j*np.pi*f/core.FS
    left=h[:,0]*hp+h[:,2]*lp*np.exp(w*delay[0])
    right=h[:,1]*hp+h[:,3]*lp*np.exp(w*delay[1])
    return 20*np.log10(np.maximum(abs(np.stack([left,right,left+right],axis=1)*eq),1e-10))


def compare(f,h,target,filters):
    """Rank on repeat 1. Check each position and repeat 2 separately."""
    def stats(x):
        shape=(x-target).std(-1)
        balance=np.mean((x[:,0]-x[:,1])**2,axis=-1)**.5
        return shape,balance
    baseline,balance=stats(response(h,f,80,(0,0),[]))
    choices=[]
    for common in range(0,55,3):
        # A shared sub delay keeps the stereo bass pair synchronized.
        for count in range(len(filters)+1):
            shape,lr=stats(response(h,f,95,(common,common),filters[:count]))
            risk=(shape-baseline).max(axis=(0,1))
            objective=shape[:,2].mean(0)+.3*shape.max((0,1))+.2*lr.mean(0)
            choices.append(dict(sub_samples=common,peq=filters[:count],
                score=objective.tolist(),max_regression_db=risk.tolist(),
                all_sd_by_position=shape.mean(2)[:,2].tolist(),
                lr_rms_by_position=lr.mean(1).tolist()))
    feasible=[x for x in choices if x['max_regression_db'][0]<=.35]
    pick=min(feasible,key=lambda x:x['score'][0],default=None)
    return dict(band=[float(f[0]),float(f[-1])],predictions_only=True,count=len(choices),
                baseline_sd=baseline.mean(2)[:,2].tolist(),baseline_lr=balance.mean(1).tolist(),
                trial=choices[len(filters)],best=pick,
                repeat_check=bool(pick and pick['max_regression_db'][1]<=.35))


if __name__=='__main__':
    from .center_review import review
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference')
    parser.add_argument('no_eq_run',type=Path)
    args=parser.parse_args()
    f,h=load_reference(args.reference)
    conditions=json.loads((args.no_eq_run/'conditions.json').read_text())
    points=np.array(conditions['options']['target_points'])
    target=np.interp(np.log(f),np.log(points[:,0]),points[:,1])
    result=review(args.no_eq_run)
    if result['stage']!={'sub_samples':0,'peq':[]}:
        raise ValueError('Expected the no-delay, no-EQ center trial')
    print(json.dumps(compare(f,h,target,result['next_trial']['peq']),allow_nan=False,indent=2))
