"""Read-only 95 Hz center trial analysis. Never switches DSP settings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import freqz

from .filters import peak_coefficients, validate_filters
from .numerics import core


def suggest(f, error):
    """Fit up to two common cuts after measuring the delay stage."""
    choices=[]
    for center in range(90,156,2):
        for q in (1,1.4,2,2.4,2.8):
            for gain in range(2,13):
                band=dict(frequency_hz=center,q=q,gain_db=-gain/4)
                _,h=freqz(*peak_coefficients(band,core.FS),worN=f,fs=core.FS)
                choices.append((band,20*np.log10(abs(h))))
    response=np.stack([x[1] for x in choices])
    def cost(x):
        return np.mean(x*x,axis=-1)**.5+.2*np.mean(np.minimum(x,0)**2,axis=-1)**.5
    selected=[]
    for _ in range(2):
        scores=cost(error+response)
        k=int(scores.argmin())
        if cost(error)-scores[k]<.03:
            break
        selected.append(choices[k][0])
        error=error+response[k]
    return selected,error


def evaluate(f, a, b, restored, target, valid, quality):
    """All curves use the same fixed A reference. Keep the upper band separate."""
    masks=[(f>=67.66)&(f<=200), (f>=67.66)&(f<=135.33), (f>135.33)&(f<=200)]
    if not all(m.any() for m in masks) or not valid[masks[0]].all():
        raise ValueError('低域評価点不足')
    scores=[]
    for mask in masks:
        before,after,drift=[float(core.rms(x[mask])) for x in
            ((a+restored)/2-target,b-target,a-restored)]
        if not np.isfinite([before,after,drift]).all() or drift>quality['baseline_rms_db']:
            raise ValueError('基準の再現性不足')
        scores.append(dict(before=before,after=after,drift=drift,improvement=before-after))
    return dict(bands=dict(zip(('total','cross','upper'),scores)),
                center_pass=bool(scores[0]['improvement']>=max(quality['improvement_db'],scores[0]['drift'])
                    and all(x['improvement']>=-max(x['drift'],1e-8) for x in scores[1:])))


def review(root):
    root=Path(root)
    conditions=json.loads((root/'conditions.json').read_text())
    options=conditions['options']
    stage=options['center_stage']
    cfg=conditions['config']
    quality=cfg['quality']
    if not (options.get('center_v2') and options['position']=='driver_center'
            and json.loads((root/'resolution.json').read_text())['state']=='restored'
            and json.loads((root/'report.json').read_text())['complete']):
        raise ValueError('中央比較の復元・完了記録が必要です')
    p=root/'initial-positions/driver_center/combined-all'
    if (p/'A-configuration.json').read_bytes()!=(p/'A2-configuration.json').read_bytes():
        raise ValueError('復元経路不一致')
    f=core.GRID
    good=np.ones(len(f),bool)
    signals=set()
    curves=[]
    for label in ('A','B','A2'):
        pair=[]
        for n in (1,2):
            stem=f'{label}-{n}'
            signals.add(hashlib.sha256((p/(stem+'-signal.wav')).read_bytes()).digest())
            with np.load(p/(stem+'.npz'),allow_pickle=False) as d:
                if not np.array_equal(f,d['frequency']) or d['sample_rate']!=core.FS:
                    raise ValueError('周波数軸不一致')
                good &= d['valid'] & (d['band_snr_db']>=quality['band_snr_db'])
                pair.append(d['magnitude'])
        good &= abs(pair[0]-pair[1])<=quality['repeat_rms_db']
        curves.append(np.mean(pair,axis=0))
    if len(signals)!=1:
        raise ValueError('比較刺激不一致')
    a,b,r=curves
    anchor=(f>=500)&(f<=2000)
    if good[anchor].mean()<.9:
        raise ValueError('基準帯域不足')
    points=np.array(options['target_points'])
    t=np.interp(np.log(f),np.log(points[:,0]),points[:,1])+np.median(a[anchor&good])
    result=evaluate(f,a,b,r,t,good,quality)
    result.update(run=root.name,stage=stage,automatic_deployment=False)
    if not stage['peq']:
        m=(f>=67.66)&(f<=200)
        selected,e=suggest(f[m],(b-t)[m])
        for row in cfg['outputs']:
            if row['enabled'] and not row['muted']:
                validate_filters(cfg,row['id'],[dict(type='PK',**x) for x in selected])
        result.update(next_trial=dict(sub_samples=stage['sub_samples'],peq=selected),
                      predicted_rms_db=float(core.rms(e)))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    print(json.dumps(review(parser.parse_args().run),indent=2,allow_nan=False))
