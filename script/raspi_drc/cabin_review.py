"""Read-only crossover diagnostics. No device access, deployment or phase approval."""
from pathlib import Path
import numpy as np
from .measurement import ranges
from .numerics import core
from . import crossover


def phase_pair(h, valid, magnitude, limit):
    """Circular mean only where both repeats agree. Never interpolate a gap."""
    h=np.asarray(h)
    if h.shape!=(2,len(core.GRID)) or valid.shape!=h.shape or magnitude.shape!=h.shape:
        raise ValueError('共通基準の反復形式不正')
    reliable=valid & np.isfinite(h) & (abs(h)>1e-12) & np.isfinite(magnitude)
    unit=np.divide(h,abs(h),out=np.zeros(h.shape,complex),where=reliable)
    delta=abs(np.angle(unit[0]*unit[1].conj(),deg=True))
    ok=reliable.all(axis=0) & (delta<=15) & (np.ptp(magnitude,axis=0)<=limit)
    return ok,np.where(ok,np.angle(unit.sum(axis=0),deg=True),np.nan),delta


def review_phase(root, config, options):
    plan=options['fixed_crossover_plan']
    lo,hi=crossover.evaluation_band(plan)
    freq=core.GRID
    band=(freq>=lo)&(freq<=hi)
    center=int(np.argmin(abs(freq-plan['trials'][0]['frequency_hz'])))
    targets=options.get('phase_targets') or [r['id'] for r in config['outputs'] if r['enabled'] and not r['muted']]
    reference=options['reference_output']
    result=dict(outputs={},retry_targets=[],independent_phase_verified=False)
    for name in targets:
        if name not in {r['id'] for r in config['outputs'] if r['enabled'] and not r['muted']}:
            raise ValueError('測定出力不一致')
        data=[]
        for n in (1,2):
            path=Path(root)/name/f'A-{n}.npz'
            if not path.exists():
                continue
            with np.load(path,allow_pickle=False) as d:
                if (str(d['phase_reference'])!='common_reference' or str(d['reference_id'])!=reference
                        or not np.array_equal(d['frequency'],freq) or int(d['sample_rate'])!=core.FS):
                    raise ValueError('時間基準・周波数軸不一致')
                uncertainty=float(d['timing_uncertainty_samples'])
                ok=d['valid'] & d['phase_valid'] & (d['band_snr_db']>=config['quality']['band_snr_db'])
                ok &= (uncertainty>=0)&(360*freq*uncertainty/core.FS<=15)
                data.append((d['transfer_real']+1j*d['transfer_imag'],ok,d['magnitude']))
        row=dict(repeats=len(data),complete=False)
        if len(data)==2:
            h,v,m=(np.stack(x) for x in zip(*data))
            ok,angle,delta=phase_pair(h,v,m,config['quality']['repeat_rms_db'])
            row.update(complete=bool(ok[band].all()),valid_hz=ranges(ok&band),
                       missing_hz=ranges(band&~ok),weak_hz=ranges(band&~v.all(0)),
                       disagreement_hz=ranges(band&v.all(0)&~ok),
                       center_phase_deg=float(angle[center]) if ok[center] else None,
                       center_delta_deg=float(delta[center]) if v[:,center].all() and np.isfinite(delta[center]) else None)
        result['outputs'][name]=row
        if not row['complete']:
            result['retry_targets'].append(name)
    return result
