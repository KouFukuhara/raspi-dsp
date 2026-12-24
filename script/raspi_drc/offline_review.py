"""Additional offline diagnostics. These reports never change candidate selection."""
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve, sosfilt

from . import phase_study
from .measurement import ranges
from .numerics import core


def weight_sensitivity(candidates,policy):
    """Rank only training-eligible candidates, without consulting the final repeat."""
    results=[]
    for factor in (.5,1.,2.):
        weights={name:value*(factor if name in ('level','shape') else 1.)
                 for name,value in policy['weights'].items()}
        scores=[]
        for index,c in enumerate(candidates):
            if not c['eligible']:
                continue
            terms=c['training']['terms']
            score=sum(terms[k]*w for k,w in weights.items())/sum(weights.values())
            scores.append((score,index))
        if scores:
            score,i=min(scores)
            c=candidates[i]
            results.append(dict(balance_multiplier=factor,candidate_index=i,methods=c['methods'],
                                score=score,target_rms_db=c['training']['target_rms_db'],
                                worst_lr_db=max(c['training']['lr_rms_db'])))
    return results


def repeat_sensitivity(base,correction,positions,previous=None):
    """Freeze corrections and anchors. Evaluate repeated readings and a conservative error bound."""
    rows=[]
    # position x side x repeat x 1/24 octave. The envelope uses measured repeat differences,
    # with independent signs on each path. It is not a statistical confidence interval.
    for p,x in zip(positions,base):
        y=x+correction[:,None,:]
        if previous is not None:
            x=x+previous[:,None,:]
        radius=np.ptp(x,axis=1)
        old=x[:,-1]
        new=y[:,-1]
        def lr(z):
            return z[0]-z[1]
        gain=[float(core.rms(lr(x[:,i]))-core.rms(lr(y[:,i]))) for i in range(x.shape[1])]
        def lower(a,b,eps):
            # Minimum squared-error reduction for a common additive perturbation.
            return float(np.mean(a*a-b*b-2*abs(a-b)*eps))
        rows.append(dict(position=p,lr_improvement_db=gain,
            repeat_spread_rms_db=float(core.rms(radius)),
            min_target_reduction_db2=lower(old,new,radius),
            min_lr_reduction_db2=lower(lr(old),lr(new),radius.sum(axis=0))))
    return dict(points=rows,all_non_degraded=all(min(r['lr_improvement_db'])>=-1e-8 and
        min(r['min_target_reduction_db2'],r['min_lr_reduction_db2'])>=-1e-8 for r in rows),
        application_allowed=False)


def _response(x,origin,mask,main):
    fs=core.FS
    # Raw (uncalibrated) IR, same origin, no alignment to the new peak.
    h=np.fft.rfft(x)*np.exp(2j*np.pi*np.arange(fs//2+1)*origin/fs)
    f=np.arange(len(h),dtype=float)
    # Only keep full contiguous spans. Do not unwrap across a masked gap.
    usable=np.zeros(len(h),bool)
    for lo,hi in ranges(mask):
        usable |= (f>=lo)&(f<=hi)
    usable &= abs(h)>1e-9*max(abs(h).max(),1e-12)
    gd=phase_study.group_delay_ms(h,f,usable)
    vals=gd[np.isfinite(gd)]
    if not len(vals):
        raise ValueError('群遅延の連続有効帯域なし')
    metrics=phase_study.windows(x,origin)
    if 'direct_samples' not in metrics:
        raise ValueError('直接音を分離できません')
    peak=int(np.argmax(abs(x)))
    metrics.update(peak_ms=(peak-origin)*1000/fs,
                   pre_energy_db=phase_study.pre_energy(x,peak)['db'],
                   delay_p10_ms=float(np.percentile(vals,10)),delay_p90_ms=float(np.percentile(vals,90)))
    sensitivity=[]
    for ms in (10,30,80):
        length=int(ms*fs/1000)
        end=main+length
        window=np.zeros(len(x))
        window[:main]=1.
        window[main:end]=.5+.5*np.cos(np.linspace(0,np.pi,length))
        gated=np.fft.rfft(window*x)*np.exp(2j*np.pi*f*origin/fs)
        # At least two cycles, no near-null bins.
        keep=usable&(f>=2000/ms)&(abs(gated)>1e-9*abs(gated).max())
        if keep.any():
            sensitivity.append(dict(window_ms=ms,bins=int(keep.sum()),
                phase_change_rms_deg=float(core.rms(np.angle(gated[keep]*np.conj(h[keep]),deg=True))),
                magnitude_change_rms_db=float(core.rms(core.db(gated[keep])-core.db(h[keep])))))
    metrics['window_sensitivity']=sensitivity
    return metrics


def time_pair(item,eq):
    from .input_design import sos_for_peq
    x=item['ir']
    origin=item['origin']
    main=int(np.argmax(abs(x)))
    if abs(main-origin)>core.FS//40:
        raise ValueError('共通基準の主ピークが探索範囲外')
    y=sosfilt(sos_for_peq(eq.get('peq',[]),core.FS),x)
    if eq.get('fir') is not None:
        y=fftconvolve(y,eq['fir'])[:len(x)]
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError('インパルス応答の予測不正')
    # Peak envelope in 0.125 ms bins, common scale and time origin.
    scale=max(np.max(abs(x)),np.max(abs(y)))
    def trace(signal):
        section=signal[origin-core.FS//40:origin+core.FS//20]
        return np.round(np.max(abs(section.reshape(-1,core.FS//8000)),axis=1)/scale,5).tolist()
    return dict(before=_response(x,origin,item['valid'],main),predicted=_response(y,origin,item['valid'],main),
                phase_ranges_hz=ranges(item['valid']),
                envelope=dict(start_ms=-25.,step_ms=.125,before=trace(x),predicted=trace(y)))


def time_review(source,config,groups,positions,design):
    """Use independent group reference IRs, never a separate output's own sweep origin."""
    rows=[]
    selected=design.get('selected') or {}
    eq=selected.get('input_eq',{})
    repeat=config['measurement']['repeats']
    for pos in positions:
        for side in ('left','right'):
            g=groups.get((pos,side),{})
            row=dict(position=pos,side=side,corrected=bool(eq.get(side)))
            rows.append(row)
            if not g.get('independent_phase_verified'):
                row.update(reason='独立位相未確認')
                continue
            path=Path(source)/'initial-positions'/pos/'shared-reference'/'groups'/('combined-'+side)/f'phase-A-{repeat}.npz'
            item=phase_study.read_ir(path,g['reference'],g['phase_verified']&g['measured_band'])
            if item['mode']!='common_reference':
                row.update(reason=item['reason'])
                continue
            try:
                row.update(time_pair(item,eq.get(side,{})))
            except ValueError as exc:
                row.update(reason=str(exc))
    return dict(rows=rows,repeat=repeat,application_allowed=False,validation_passed=bool(selected.get('validation_passed')))
