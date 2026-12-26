"""Offline residual refinement for paired stereo FIR and common output PEQ.

Never writes startup settings or contacts the DSP. Frequencies in Hz, 48 kHz.
Fit one common transfer so existing spatial phase cues are preserved.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import freqz

FS = 48000
N = 65536
GRID = np.fft.rfftfreq(N, 1 / FS)


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def peak(f, spec):
    hz, q, gain = spec
    w = 2*np.pi*hz/FS
    a = 10**(gain/40)
    alpha = np.sin(w)/(2*q)
    c = -2*np.cos(w)
    return freqz([1+alpha*a, c, 1-alpha*a], [1+alpha/a, c, 1-alpha/a],
                 worN=f, fs=FS)[1]


def select(f, train, valid, old):
    """Use only first repeat residuals. Reserve repeat two for evaluation."""
    if len(f)!=len(valid) or len(f)!=len(train) or not np.all(np.diff(f)>0):
        raise ValueError('Invalid frequency grid')
    mask = valid & (f >= 350) & (f <= 1730)
    if np.count_nonzero((f>=350)&(f<=1730)) != mask.sum() or not np.allclose(
            np.diff(np.log2(f[mask])),1/120,rtol=1e-4):
        raise ValueError('Need continuous 1/120 octave support')
    if mask.sum() < 240 or not np.isfinite(train[mask]).all():
        raise ValueError('Insufficient midrange support')
    if old.shape != (2,2048) or not np.isfinite(old).all():
        raise ValueError('Expected two 2048 tap kernels')
    base = np.fft.rfft(old, N)
    if db(base).min() < -3.001 or db(base).max() > .00001:
        raise ValueError('Invalid baseline gain')
    source = peak(GRID, (116,2.8,-1))
    budget = db(base).mean(0) + db(source)
    x = f[mask]
    y = train[mask]
    prev = np.interp(x, GRID, budget)
    branch = db(peak(x,(122,2,-3)))+np.minimum(
        db(peak(x,(1321,2.8,-3))),db(peak(x,(1585,2.8,-3))))
    # Model measured 1/6-octave smoothing on the 120 samples/octave grid.
    smooth = lambda v: gaussian_filter1d(v, 120/6/2.355, axis=-1)
    stats = []
    for hz in range(1100, 1601, 25):
        for q in (.7, 1., 1.4, 2., 2.8):
            for gain in (-1., -1.5, -2., -2.5, -3.):
                spec = (hz,q,gain)
                pk = db(peak(x, spec))
                # Regularized residual updates; never invert a cancellation.
                floor = np.maximum(-2.94,-7.85-branch-pk)
                curve = prev.copy()
                for _ in range(5):
                    err = y + smooth(curve-prev+pk)
                    curve = np.clip(curve-.75*smooth(err), floor, -.035)
                err = y+smooth(curve-prev+pk)
                score = rms(err)+.05*rms(curve-prev)
                stats.append((score,spec,curve))
    winner = min(stats,key=lambda row:row[0])
    _, spec, curve = winner
    blend = np.interp(GRID,[270,370,1630,1830],[0,1,1,0])
    change = blend*(np.interp(GRID,x,curve)-budget)
    # Causal common correction avoids truncating pre-ringing at sample 0.
    cep = np.fft.irfft(change*np.log(10)/20)
    cep[1:N//2] *= 2
    cep[N//2+1:] = 0
    ideal = base*source*np.exp(np.fft.rfft(cep))
    door_peq = np.stack([db(peak(GRID,(hz,2.8,-3))) for hz in (1321,1585)])
    fixed = db(peak(GRID,(122,2,-3)))+db(peak(GRID,spec))+door_peq
    bank = []
    for taps in (2048,4096):
        for advance in (0,120,240,360):
            h = np.fft.irfft(ideal)
            h = np.roll(h,-advance,axis=-1)[:,:taps].copy()
            edge = np.sin(np.linspace(0,np.pi/2,96))**2
            if advance:
                h[:,:96] *= edge
            h[:,-96:] *= edge[::-1]
            h /= max(1.,np.max(abs(np.fft.rfft(h,N))))*1.000002
            h = h.astype('float32').astype(float)
            H = np.fft.rfft(h,N)
            ratio = H/base*peak(GRID,spec)/source
            diff = ratio[0]/ratio[1]
            phase = float(max(abs(np.angle(diff,deg=True))))
            magnitude = float(max(abs(db(diff))))
            lf = float(np.max(abs(db(ratio[:,GRID<=160]))))
            delta = db(ratio).mean(0)
            score = rms(y+smooth(np.interp(x,GRID,delta)))
            total = float(np.min(db(H)+fixed))
            passed = bool(total >= -8 and fixed.min() >= -6 and
                          db(H).min()>=-3 and db(H).max()<=0 and
                          magnitude<.08 and phase<.5 and lf<.1 and
                          np.max(abs(delta[GRID>=4000]))<.25)
            info = dict(taps=taps,advance=advance,phase_deg=phase,lr_db=magnitude,
                        low_db=lf,min_total_db=total,fit=score,passed=passed)
            bank.append((score+.02*taps/2048+.03*phase-.00003*advance,info,h,ratio))
    ok = [entry for entry in bank if entry[1]['passed']]
    if not ok:
        raise ValueError(str([row[1] for row in bank]))
    _,info,h,ratio = min(ok,key=lambda row:row[0])
    if rms(y)-info['fit'] < .35:
        raise ValueError('No material improvement')
    return dict(peak=spec,choice=info,search_count=len(stats),
                variants=[row[1] for row in bank]),h,ratio
