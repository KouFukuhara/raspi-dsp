"""Offline refinement against a fixed reference. No device or registration access."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Trial:
    parameters: np.ndarray
    loss: float


def loss(errors, baseline, weights, scales, tolerance, worst_weight):
    """Score [candidate, recording, metric] nonnegative errors in fixed units.

    A per-recording limit prevents an average gain from hiding a regression.
    Invalid candidates are rejected without changing the comparison set.
    """
    e, b, w, s, t = (np.asarray(x, float) for x in
                     (errors, baseline, weights, scales, tolerance))
    if (b.ndim != 2 or not b.size or e.ndim != 3 or e.shape[1:] != b.shape
            or any(x.shape != (b.shape[1],) for x in (w, s, t))
            or not all(np.isfinite(x).all() and (x >= 0).all() for x in (b, w, s, t))
            or not w.any() or not s.all() or not 0 <= worst_weight <= 1):
        raise ValueError('探索指標・基準・重みが不正です')
    ok = np.all(np.isfinite(e) & (e >= 0) & (e <= b+t), axis=(1, 2))
    result = np.full(len(e), np.inf)
    delta = ((e[ok]-b)/s) @ (w/w.sum())
    result[ok] = (1-worst_weight)*delta.mean(axis=1) + worst_weight*delta.max(axis=1)
    return result


def refine(evaluate, dimensions, *, seed, batches, batch_size, checkpoint=None):
    """Bounded multi-start search in [-1, 1]. Zero denotes the existing filter.

    Keep several distinct parents. Include global samples at every generation.
    Only training data belongs in evaluate. Never use holdout scores for ranking.
    """
    if any(type(x) is not int or not 1 <= x <= limit for x, limit in
           ((dimensions, 128), (batches, 10000), (batch_size, 512))):
        raise ValueError('探索サイズ不正')
    rng = np.random.default_rng(seed)
    parents = np.zeros((1, dimensions))
    scores = np.zeros(1)
    for step in range(batches):
        x = rng.uniform(-1., 1., (batch_size, dimensions))
        count = int(.85*batch_size) if step else 0
        if count:
            centers = parents[rng.integers(len(parents), size=count)]
            centers[::3] = parents[0]
            radius = .35 * .05**(step/batches)
            noise = rng.normal(size=centers.shape) * radius
            noise[::2] *= rng.random(noise[::2].shape) < .25
            x[:count] = np.clip(centers+noise, -1, 1)
        values = np.asarray(evaluate(x), float)
        if values.shape != (batch_size,):
            raise ValueError('候補評価数不一致')
        prev = scores[0]
        pool = np.vstack((parents, x))
        ranks = np.r_[scores, np.where(np.isfinite(values), values, np.inf)]
        keep = []
        for index in np.argsort(ranks, kind='stable'):
            if ranks[index] >= 0 and keep:
                break
            if not keep or np.min(np.linalg.norm(pool[keep]-pool[index], axis=1)) > .15:
                keep.append(index)
            if len(keep) == 8:
                break
        parents, scores = pool[keep], ranks[keep]
        if checkpoint is not None and scores[0] < prev:
            checkpoint(Trial(parents[0].copy(), float(scores[0])))
    return Trial(parents[0].copy(), float(scores[0]))


def confirm(trial, evaluate):
    """One frozen finalist or the original. A failed holdout ends this run."""
    if trial.loss < 0 and np.isfinite(trial.loss):
        score, = evaluate(trial.parameters[None, :].copy())
        if np.isfinite(score) and score < 0:
            return trial
    return Trial(np.zeros_like(trial.parameters), 0.)


def phase_errors(frequency, relative, valid, band, half_window):
    """RMS interchannel phase (degrees) and relative group delay (ms).

    relative is the complex L/R transfer ratio, possibly batched. Only use
    delay windows whose full support was confirmed on every recording.
    """
    f = np.asarray(frequency, float)
    h = np.asarray(relative, complex)
    valid = np.asarray(valid)
    if (f.ndim != 1 or not f.size or h.shape[-1:] != f.shape or valid.shape != f.shape
            or valid.dtype.kind != 'b' or not np.isfinite(f).all()
            or f[0] <= 0 or not (np.diff(f) > 0).all()
            or type(half_window) is not int or not 0 < 2*half_window < f.size
            or not 0 < band[0] < band[1]):
        raise ValueError('位相評価の周波数・窓・マスク不正')
    selected = valid & (f >= band[0]) & (f <= band[1])
    width = 2*half_window
    complete = np.lib.stride_tricks.sliding_window_view(valid, width+1).all(axis=-1)
    centers = selected[half_window:-half_window] & complete
    if not centers.any() or not np.isfinite(h[..., valid]).all() or (abs(h[..., valid]) == 0).any():
        raise ValueError('共通位相評価点不足または複素応答不正')
    phase = np.angle(np.where(valid, h, 1))
    unwrapped = np.unwrap(phase, axis=-1)
    delta = unwrapped[..., width:] - unwrapped[..., :-width]
    delay = -1000*delta / (2*np.pi*(f[width:]-f[:-width]))
    return (np.sqrt(np.mean(np.degrees(phase[..., selected])**2, axis=-1)),
            np.sqrt(np.mean(delay[..., centers]**2, axis=-1)))
