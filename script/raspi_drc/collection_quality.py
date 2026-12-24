"""Shared requirements for development acquisition and offline design."""
import numpy as np

from . import crossover
from .measurement import output_plan, ranges
from .numerics import core


def required_band(config):
    masks=[]
    for plan in crossover.search_plans(config,output_plan(config)):
        lo,hi=crossover.evaluation_band(plan)
        masks.append((core.GRID>=lo)&(core.GRID<=hi))
    return np.logical_or.reduce(masks)


def requirements(config):
    from scipy.ndimage import gaussian_filter1d
    mask=required_band(config)
    short={}
    for row in output_plan(config):
        lo,hi=row['measurement_hz']
        # Even with perfect SNR the analysis discards the smoothed band edges.
        support=gaussian_filter1d(((core.GRID>=lo)&(core.GRID<=hi)).astype(float),
                                  120/6/2.355,mode='nearest')>.98
        if np.any(mask&~support):
            short[row['id']]=ranges(mask&~support)
    return dict(joint_ranges_hz=ranges(mask),unsupported_ranges_hz=short)


def gaps(config,coherent,evidence,position):
    from .alignment import octave_bins
    mask=required_band(config)
    anchor=(core.GRID>=500)&(core.GRID<=2000)
    missing={}
    for name in ('left','right','all'):
        g=coherent.get((position,name),{})
        measured=np.isin(core.GRID,evidence['paths'].get(name,{}).get('frequency_hz',[]))
        anchor &= measured
        phase=np.asarray(g.get('phase_verified',False),bool)&np.asarray(g.get('valid',False),bool)
        if not g.get('independent_phase_verified'):
            phase=np.zeros_like(mask)
        missing[name]=dict(amplitude=ranges(mask&~measured),phase=ranges(mask&~phase))
    return dict(missing_ranges_hz=missing,anchor_bins=len(octave_bins(core.GRID,anchor)))


def phase_noise_gap(config,phase,archive):
    """Retry only measured low SNR inside a required, actually excited band."""
    snr=np.asarray(archive.get('band_snr_db',[]),float)
    if snr.shape!=core.GRID.shape or 'band_snr_threshold_db' not in archive:
        return False
    mask=required_band(config)&~phase
    return bool(np.any(mask & np.isfinite(snr) & (snr>-300.) & (snr<archive['band_snr_threshold_db'])))


def retry_room(plan,remaining,wall_left,future,signal_cost,wall_cost):
    """Keep the remaining ordinary paths and microphone moves ahead of supplements."""
    signal,wall=future
    return remaining>=signal+signal_cost and wall_left>=wall+wall_cost+plan['move_reserve_seconds']


def forecast(plan,completed,wall_left,signal_left):
    left=len(plan['positions'])-completed
    fraction=left/len(plan['positions'])
    wall=plan['estimated_seconds']*fraction+max(0,left)*plan['move_reserve_seconds']
    signal=plan['estimated_signal_seconds']*fraction
    return dict(remaining_positions=left,remaining_seconds=round(max(wall_left,0)),
                estimated_required_seconds=round(wall),margin_seconds=round(wall_left-wall),
                signal_margin_seconds=round(signal_left-signal,1),
                at_risk=wall_left<wall or signal_left<signal)
