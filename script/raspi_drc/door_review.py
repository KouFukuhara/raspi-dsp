"""Offline common-reference door response; sum before magnitude smoothing."""
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

from .numerics import core


def smooth(values):
    return gaussian_filter1d(values,120/6/2.355,axis=-1,mode='nearest')


def read_wave(path):
    rate,x=wavfile.read(path)
    if rate!=core.FS or not np.isfinite(x).all():
        raise ValueError('Invalid audio')
    if x.dtype.kind=='i':
        return x/2**(8*x.dtype.itemsize-1)
    if x.dtype.kind!='f':
        raise ValueError('Unsupported PCM')
    return x.astype(float)


def unsmoothed(stem):
    """Recreate magnitude from the original sweep. Only use validated phase bins."""
    stem=Path(stem)
    info=json.loads(stem.with_suffix('.json').read_text())
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as d:
        if (not np.array_equal(d['frequency'],core.GRID) or d['phase_reference']!='common_reference'
                or d['sample_rate']!=core.FS or d['reference_id']!='out1'
                or stem.parent.name not in ('out1','out2')):
            raise ValueError('Incompatible reference')
        start,end=d['window_samples']
        n=int(d['fft_samples'])
        x=read_wave(str(stem)+'-signal.wav')
        y=read_wave(str(stem)+'-recording.wav')[info['trigger_sample']:]
        if y.ndim==2:
            y=y[:,0]
        scale=1+float(d['drift_ppm'])*1e-6
        times=float(d['reference_delay_samples'])+scale*(np.arange(start,end)-.15*core.FS)
        Y=rfft(core.sinc_sample(y,times),n)
        X=rfft(x[start:end,0 if stem.parent.name=='out1' else 1],n)
        power=abs(X)**2
        h=Y*X.conj()/(power+power.max()*1e-9)
        mag=np.interp(core.GRID,rfftfreq(n,1/core.FS),core.db(h))
        mag-=np.interp(np.log(core.GRID),np.log(d['calibration_hz']),d['calibration_db'])
        valid=d['valid'] & d['phase_valid'] & (d['band_snr_db']>=15)
        if not valid.any() or not np.allclose(smooth(mag)[valid],d['magnitude'][valid],atol=.01):
            raise ValueError('Cannot reproduce saved magnitude')
        phase=np.angle(d['transfer_real']+1j*d['transfer_imag'])
        return 10**(mag/20)*np.exp(1j*phase),valid


def sum_repeats(left,right,valid,delay_samples,filters):
    """Apply output responses before summation. Exclude unreliable neighbours."""
    if len(delay_samples)!=2 or len(filters)!=2:
        raise ValueError('Expected two channels')
    total=0
    for signal,delay,filt in zip((left,right),delay_samples,filters):
        total=total+signal*filt*np.exp(-2j*np.pi*core.GRID*delay/core.FS)
    magnitude=smooth(core.db(total))
    return magnitude,core.smoothed_valid(valid)



def evaluate_delays(args):
    from scipy.signal import freqz
    from .filters import peak_coefficients
    left,right,valid,target,start,stop,peql,peqr=args
    def responses(bands):
        return [1]+[freqz(*peak_coefficients(b,core.FS),worN=core.GRID,fs=core.FS)[1] for b in bands]
    l,r=responses(peql),responses(peqr)
    result=[]
    for relative in range(start,stop):
        delays=[max(relative,0),max(-relative,0)]
        for i,x in enumerate(l):
            for j,y in enumerate(r):
                mag,good=sum_repeats(left,right,valid,delays,(x,y))
                if good.sum()<100:
                    raise ValueError('Too few coherent bins')
                errors=mag[:,good]-target[good]
                rms=np.mean(errors**2,axis=1)**.5
                result.append(dict(samples=delays,indices=[i,j],rms=rms.tolist()))
    return result


def prepare(root):
    """Decode once per fixed set of recordings. Keep only two spectra and the mask."""
    traces=[]
    valid=np.ones(len(core.GRID),bool)
    for side in ('out1','out2'):
        a,va=unsmoothed(root/side/'A-1')
        b,vb=unsmoothed(root/side/'A-2')
        valid &= va & vb & (abs(np.angle(a*b.conj(),deg=True))<=15)
        valid &= abs(smooth(core.db(a))-smooth(core.db(b)))<=1.5
        traces.append(np.stack([a,b]))
    valid &= (core.GRID>=250)&(core.GRID<=2000)
    prepared=(*traces,valid)
    for a in prepared:
        a.setflags(write=False)
    return prepared


def screen(root,target,peq,workers):
    return screen_prepared(prepare(root),target,peq,workers)


def screen_prepared(prepared,target,peq,workers):
    """Share an explicit in-memory snapshot across parameter searches."""
    from concurrent.futures import ProcessPoolExecutor
    args=[(*prepared,target,i,min(21,i+3),*peq) for i in range(-20,21,3)]
    if workers==1:
        return [item for a in args for item in evaluate_delays(a)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [item for batch in pool.map(evaluate_delays,args) for item in batch]


def screen_batches(root,target,batches,workers=4):
    """Decode the same run once for all grids; never cache across runs."""
    prepared=prepare(root)
    return [screen_prepared(prepared,target,grid,workers) for grid in batches]
