"""Amplitude-only evidence from repeated baselines, kept separate from phase approval."""
import numpy as np

from .measurement import ranges
from .numerics import core


def repeat_mask(values, masks, config):
    limit = min(config['quality']['repeat_p95_db'], config['quality']['repeat_rms_db'])
    return np.logical_and.reduce(masks) & (np.ptp(values, axis=0) <= limit) & np.isfinite(values).all(axis=0)


def coverage(mask):
    bass = (core.GRID >= 60) & (core.GRID <= 120)
    return dict(common_ranges_hz=ranges(mask), common_bins=int(mask.sum()),
                bass_ranges_hz=ranges(mask & bass), bass_complete=bool(mask[bass].all()))


def difference(left, right, mask):
    """L minus R, without independent target normalization or gap filling."""
    if not mask.any():
        return None
    delta = (left-right)[mask]
    return dict(level_db=float(delta.mean()), shape_rms_db=float(delta.std()),
                total_rms_db=float(core.rms(delta)), **coverage(mask))


def group_review(groups, position):
    paths = {}
    for name in ('left', 'right', 'all'):
        item = groups.get((position, name))
        if item is None:
            paths[name] = dict(recorded=False)
            continue
        valid = item['measured_band']
        paths[name] = dict(recorded=True, **coverage(valid),
            frequency_hz=core.GRID[valid].tolist(),
            response_db=item['response_db'].mean(axis=0)[valid].tolist())
    left, right = (groups.get((position, side)) for side in ('left','right'))
    lr = None
    if left and right and left.get('normal_hash') and left['normal_hash'] == right.get('normal_hash'):
        lr = difference(left['response_db'].mean(axis=0), right['response_db'].mean(axis=0),
                        left['measured_band'] & right['measured_band'])
    # Test a constant side attenuation using earlier repeats. Never use it
    # to infer 'all', since the path-relative phase is not established.
    balance = None
    if lr and len(left['response_db'])>=2 and left['response_db'].shape==right['response_db'].shape:
        common = left['measured_band'] & right['measured_band']
        delta = (left['response_db']-right['response_db'])[:,common]
        offset = float(delta[:-1].mean())
        held = float(delta[-1].mean())
        if abs(held-offset)<abs(held):
            balance = dict(attenuate='left' if offset>0 else 'right',trim_db=-abs(offset),
                           before_db=held,predicted_db=held-offset,application_allowed=False)
    return dict(paths=paths, left_minus_right=lr, balance_review=balance,phase_verified=False,
                timing_decision='共通時間基準の独立検証まで遅延・極性を保留')


def read_position(root, config, position):
    from .input_design import read_group_measurements
    return group_review(read_group_measurements(root, config, [position], {}), position)


def stereo_pairs(rows):
    # Only unique mirrored routes of the same model and crossover are comparable.
    def key(row):
        return (row.get('model'), row.get('crossover'), row['protection_hz'], row['order'])
    for left in rows:
        if not left.get('model') or left['route'][1] or not left['route'][0]:
            continue
        peers = [r for r in rows if key(r) == key(left)]
        right = [r for r in peers if r['route'] == left['route'][::-1]]
        if len(right) == 1 and sum(r['route'] == left['route'] for r in peers) == 1:
            yield left['id'], right[0]['id']


def branch_review(rows, observations, config, corrections):
    """Compare corresponding individual drivers only. No acoustic summation."""
    results = []
    for left, right in stereo_pairs(rows):
        for position, (values, masks, gain) in observations.get(left, {}).items():
            other = observations.get(right, {}).get(position)
            if other is None or gain != other[2]:
                continue
            valid = repeat_mask(values, masks, config) & repeat_mask(other[0], other[1], config)
            for row in rows:
                if row['id'] in (left, right):
                    lo, hi = row['correction_hz']
                    valid &= (core.GRID >= lo) & (core.GRID <= hi)
            if not valid.any():
                continue
            metrics = {name:difference(values[-1]+eq[left], other[0][-1]+eq[right], valid)
                       for name,eq in corrections.items()}
            results.append(dict(position=position, left=left, right=right, metrics=metrics))
    return results
