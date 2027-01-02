"""Read-only response plots for the exact active path, never a DSP configuration."""
import numpy as np

from . import camilla, measurement_model, model, spatial
from .spatial import F, core


def electrical(native,inputs,frequency):
    """Isolate the named input EQ and output EQ stages. Keep the crossover out."""
    result=[]
    steps=camilla.input_steps(native)
    mixer=native['mixers']['routing']
    for route in mixer['mapping']:
        output=route['dest']+1
        if route.get('mute') or output>native['devices']['playback']['channels']:
            continue
        step=camilla.output_step(native,output-1)
        names=[] if step.get('bypassed') else [
            k for k in step['names'] if k.startswith((f'ch{output}_peq_',f'ch{output}_fir'))]
        for source in route['sources']:
            ch=source['channel']
            if source.get('mute') or ch+1 not in inputs:
                continue
            shared=[k for row in steps if ch in row['channels'] and not row.get('bypassed')
                    for k in row['names'] if native['filters'][k]['type'] in ('Conv','Biquad')]
            if not (shared or names):
                continue
            db=core.db(measurement_model._filter_response(native,shared+names,frequency))
            model.require(np.isfinite(db).all(),'補正量の計算結果が不正です')
            result.append(dict(input=ch+1,output=output,db=db.round(4).tolist()))
    return result


def cabin(cfg,native,data):
    h=spatial.response(native,cfg)
    before=data['ref'].mean(axis=1)
    after=np.mean([spatial.predict(data,h,i) for i in (0,1)],axis=0)
    def values(y,m):
        model.require(np.isfinite(y[m]).all(),'予測グラフ不正')
        return [round(float(v),5) if keep else None for v,keep in zip(y,m)]
    series=[dict(label=label,before=values(a,m),after=values(b,m))
            for label,a,b,m in zip(['左','右','左右合成'],before,after,data['masks'])]
    return dict(configuration_hash=model.fingerprint(native),frequency_hz=F.tolist(),
                groups=series,series=[dict(label='補正前実測',db=series[2]['before']),
                                      dict(label='補正後予測',db=series[2]['after'])],
                note='運転席中央・保護と基準クロスを含む補正前実測と、保存測定からの予測。2反復のdB平均。空白は評価対象外。')


def compatible(cfg,chart):
    info=spatial.catalog(cfg)
    return bool(info and info['key']==chart.get('measurement_key') and
                model.fingerprint(cfg)==chart.get('settings_hash'))


def current(cfg,native,digest):
    """No acoustic prediction for unregistered or mismatched measurement conditions."""
    from . import hat_profile as hp
    saved=hp.saved_candidate()
    if not (saved and saved['configuration_hash']==digest and
            saved['settings_hash']==model.fingerprint(cfg)):
        return None
    info=spatial.catalog(cfg)
    if not info:
        return None
    data=spatial.load(cfg,info['primary'],info['key'])
    return dict(cabin(cfg,native,data),settings_hash=model.fingerprint(cfg),measurement_key=info['key'])
