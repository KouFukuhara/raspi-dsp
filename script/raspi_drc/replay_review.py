"""Level-matched comparisons on the original target and second baseline repeat."""
import numpy as np

from . import baseline_review, filters, hat_profile
from .level_review import input_limiter
from .measurement import ranges
from .measurement_model import electrical_response
from .model import fingerprint, load
from .numerics import core
from .usb_level_check import require


def registered(cfg, rows, base, gain):
    """Check actual startup routing and native transfer before comparing PEQ curves."""
    saved = hat_profile.saved_candidate()
    current = load()
    native = hat_profile.read(hat_profile.startup_path())
    require(saved and fingerprint(native)==saved['configuration_hash']
            and fingerprint(current)==saved['settings_hash'], '常用登録・現在の構成不一致')
    manifest = hat_profile.read(hat_profile.directory(saved['id'])/'manifest.json')
    outputs = {o['id']:o for o in manifest['outputs'] if not o['muted']}
    require(set(outputs)=={r['id'] for r in rows} and current['sample_rate']==cfg['sample_rate']==core.FS,
            '常用出力・レート不一致')
    limits = input_limiter(native,[0.]*native['devices']['capture']['channels'],0.,True)
    if manifest.get('playback_gain_mode')=='unity_final_only':
        from .camilla import output_step
        peaks = []
        for item in outputs.values():
            step = output_step(native,item['physical_channel']-1)
            stages = [native['filters'][name] for name in step['names']]
            require(not step.get('bypassed') and stages[0]['type']=='Biquad'
                    and [s['type'] for s in stages].count('Limiter')==1
                    and stages[-1]['type']=='Limiter'
                    and stages[-1]['parameters']==dict(clip_limit=item['cap_dbfs'],soft_clip=False),
                    '常用最終リミッターを照合できません')
            peaks.append(item['linear_main_max_db'])
    else:
        require(len(limits)==len(rows),'常用前段リミッターを照合できません')
        peaks = [x['full_scale_main_db'] for x in limits]
    recorded_inputs = [1,2] if cfg['source']=='airplay' else cfg['input_channels']
    current_inputs = [1,2] if current['source']=='airplay' else current['input_channels']
    curves = {}
    for row in rows:
        k = row['id']
        item = outputs[k]
        require(all(item[key]==row[key] for key in ('route','physical_channel','protection_hz','cap_dbfs'))
                and item.get('crossover',[])==row.get('crossover',[])
                and item['headroom_gain_db']==0 and not item.get('delay_samples') and not item.get('fir_sha256'),
                '常用経路・保護・固定クロス不一致')
        curves[k] = filters.equalizer_response(item['peq'],core.FS,core.GRID)[1]
        for a,b in zip(recorded_inputs,current_inputs,strict=True):
            ref = electrical_response(base,row['physical_channel'],input_channel=a)
            actual = electrical_response(native,row['physical_channel'],input_channel=b)
            require(np.allclose(abs(actual)*10**(gain/20), abs(ref)*10**(curves[k]/20),
                                atol=1e-9,rtol=1e-6),'常用PEQとネイティブ経路応答の不一致')
    require(gain<=min(peaks),'測定ゲインが常用経路の線形範囲外')
    return curves, dict(id=saved['id'],configuration_hash=saved['configuration_hash'],
        source=current['source'],baseline_source=cfg['source'],matched_gain_db=gain,
        target='archived',target_changed=current['target_points']!=cfg['target_points'],
        manual=saved.get('manual_design'),linear_main_max_db=min(peaks),input_limits=limits,
        peq={k:o['peq'] for k,o in outputs.items()},measured_after=False)


def compare(rows, cfg, data, observations, proposals, current=None):
    curves = {'baseline':dict.fromkeys(proposals,0.),
              'proposal':{k:filters.equalizer_response(v,core.FS,core.GRID)[1] for k,v in proposals.items()}}
    if current is not None:
        curves['registered']=current
    results = []
    for row in rows:
        k = row['id']
        for pos,(values,masks,_) in observations.get(k,{}).items():
            lo,hi = row['correction_hz']
            valid = baseline_review.repeat_mask(values,masks,cfg) & (core.GRID>=lo) & (core.GRID<=hi)
            if not valid.any():
                continue
            # Diagnostic-only outputs with narrow data retain their actual bins.
            band = data[k]['mask'] if data[k] is not None else valid
            reference = float(np.median((values[0]-core.target(cfg))[band]))
            error = values[-1]-reference-core.target(cfg)
            scores = {name: core.rms((error+eq[k])[band]) for name,eq in curves.items()}
            results.append(dict(output=k,position=pos,repeat_ranges_hz=ranges(valid),
                scoring_ranges_hz=ranges(band),diagnostic_only=data[k] is None,
                anchor_db=reference,rms_db=scores,improvement_db=scores['baseline']-scores['proposal'],
                vs_registered_db=scores['registered']-scores['proposal'] if current is not None else None))
    return dict(positions=results, individual_stereo=baseline_review.branch_review(rows,observations,cfg,curves))


def screen_stereo(review, selection):
    for pair in review['individual_stereo']:
        metrics = pair['metrics']
        pair['worsened'] = metrics['proposal']['total_rms_db'] > metrics['baseline']['total_rms_db']+1e-8
    review['stereo_hold'] = any(pair['worsened'] for pair in review['individual_stereo'])
    if selection and review['stereo_hold']:
        # Only the complete, fixed proposal has been evaluated. A subset would
        # be a different design and must not inherit this proposal's scores.
        selection['amplitude_only'] = selection['selected']
        selection['selected'] = []
        selection['hold_reason'] = '同一地点の個別左右差RMSが悪化したため候補全体を保留'
