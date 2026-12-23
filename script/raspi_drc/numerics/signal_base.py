"""Reused from OpenDRC scripts/measure_sync.py (sweep, sinc_sample)."""
import numpy as np
from scipy.signal import chirp
FS = 48000

def sweep(lo, hi, duration, db, fade):
    t = np.arange(round(FS * duration)) / FS
    x = chirp(t, f0=lo, f1=hi, t1=duration, method='logarithmic')
    n = round(FS * fade)
    ramp = np.sin(np.linspace(0, np.pi/2, n))**2
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return (x * 10**(db/20)).astype(np.float32)


def sinc_sample(y, positions):
    """Fractional sample interpolation, 64-tap Lanczos-windowed sinc."""
    offsets = np.arange(-31, 33)
    out = np.empty(len(positions), dtype=np.float64)
    for start in range(0, len(out), 8192):
        p = positions[start:start+8192]
        ix = np.floor(p).astype(np.int64)[:, None] + offsets
        if ix.min() < 0 or ix.max() >= len(y):
            raise ValueError('Aligned recording outside captured data')
        d = p[:, None] - ix
        w = np.sinc(d) * np.sinc(d/32)
        w[np.abs(d) >= 32] = 0
        w /= w.sum(axis=1, keepdims=True)
        out[start:start+len(p)] = (y[ix] * w).sum(axis=1)
    return out.astype(np.float32)


