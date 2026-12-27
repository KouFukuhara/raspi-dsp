"""Opt-in four-branch PEQ/FIR search. No device access or adoption."""
from itertools import product
import numpy as np

from .camilla import protected_preview
from .input_design import filter_response
from .numerics import core


def validate_request(config, options):
    from .measurement import output_plan
    rows = output_plan(config)
    plan = options.get('fixed_crossover_plan') or {}
    ids = {r['id'] for r in rows}
    high, low = plan.get('high_outputs', []), plan.get('low_outputs', [])
    if not (len(rows) == 4 and len(high) == len(low) == 2 and set(high+low) == ids
            and len(plan.get('trials', [])) == 1
            and config['measurement']['repeats'] >= 2
            and all(r['measurement_max_dbfs'] <= -5 for r in rows)
            and set(config['hat_workflow']['combined_measurement_groups']) == {'left','right','all'}
            and all(options.get(k) is True for k in ('virtual_design','compare_filters','diagnostic_optimization','timing','fir'))
            and not any(options.get(k) for k in ('input_eq_only','measurement_only','crossover','fir_only','retry_from','manual_filters'))):
        raise ValueError('4ch独立設計には固定2ウェイ・4出力・測定上限−5 dBFS以下・共通基準・左右と全体の検証が必要です')


def group_data(config, coherent, positions):
    """Only use bins corroborated by a separately recorded group reference."""
    from .crossover import selected_sections
    freq = [s['frequency_hz'] for sections in selected_sections(config).values() for s in sections]
    if not freq or not coherent:
        return []
    band = (core.GRID >= min(freq)/2**.25) & (core.GRID <= max(freq)*2**.25)
    target = core.target(config)
    groups = []
    for pos, name in product(positions, ('left','right','all')):
        item = coherent.get((pos,name))
        if not item or not item.get('independent_phase_verified'):
            continue
        mask = band & item['valid'] & item['phase_verified']
        mask &= np.all(abs(item['predicted']) > 1e-10, axis=0)
        if mask.sum() < 10:
            continue
        active = item['active']
        branches = item['transfer'][active][:,:,mask]*item['electrical'][:,None,mask]
        residual = item['measured'][:,mask]-target[mask]
        residual -= np.median(residual[:-1])
        groups.append((pos,name,active,mask,branches,item['predicted'][:,mask],residual))
    return groups


def score_groups(groups, responses, test=False):
    scores = []
    part = slice(-1,None) if test else slice(None,-1)
    for pos,name,active,mask,branches,base,error in groups:
        h = responses[active][:,mask]
        changed = np.sum(branches[:,part]*h[:,None],axis=0)
        delta = core.db(changed)-core.db(base[part])
        if not np.isfinite(delta).all():
            return None
        gain = float(core.rms(error[part])-core.rms(error[part]+delta))
        if gain < -.5 or np.min(delta) < -6:
            return None
        scores.append(dict(position=pos,group=name,points=int(mask.sum()),gain_db=gain))
    return scores


def search(config, ids, positions, by_output, coherent):
    if len(ids)!=4 or len(set(ids))!=4 or set(ids)!=set(by_output):
        raise ValueError('4ch出力割当不一致')
    groups = group_data(config, coherent, positions)
    branches = []
    for key in ids:
        choices = [('off',None,np.ones(len(core.GRID),complex))]
        for kind in ('iir','fir','hybrid'):
            row = (by_output[key] or {}).get(kind)
            if row and row['training_eligible']:
                response = filter_response(row['filters'], row['fir'], config['sample_rate'])
                if np.isfinite(response).all():
                    choices.append((kind,row,response))
        branches.append(choices)
    # Freeze the training winner before inspecting the last sweep.
    best = None
    count = 0
    for combo in product(*branches):
        count += 1
        gain = sum(v['training_improvement_db'] for _,v,_ in combo if v)/4
        if not gain:
            continue
        responses = np.stack([h for _,_,h in combo])
        scores = score_groups(groups,responses)
        if scores is None:
            continue
        taps = sum(len(v['fir']) for _,v,_ in combo if v and v['fir'] is not None)
        score = gain + (np.mean([s['gain_db'] for s in scores]) if scores else 0)
        rank = (float(score),-taps)
        if score > 0 and (best is None or rank > best[0]):
            best = rank,combo,responses,taps
    result = dict(eligible=False,training_eligible=False,score_db=0.,training_score_db=0.,
        reason='改善候補なし',combinations=count,verified_groups=len(groups),required_groups=3*len(positions),
        outputs={},filters={},firs={},branch_modes={},estimated_taps=0,configuration_hash=None)
    if best is None:
        return result
    rank,combo,responses,taps = best
    scores = score_groups(groups,responses,test=True)
    passed = scores is not None
    for key,(kind,v,_) in zip(ids,combo):
        result['branch_modes'][key] = kind
        result['filters'][key] = v['filters'] if v else []
        if v:
            passed &= v['eligible']
            result['outputs'][key] = {k:x for k,x in v.items() if k not in ('filters','fir')}
            result['score_db'] += v['validation_improvement_db']/4
            if v['fir'] is not None:
                result['firs'][key] = v['fir']
    if scores:
        passed &= result['score_db'] + np.mean([s['gain_db'] for s in scores]) > 0
    hw = config['hat_workflow']
    capture = hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
    _, manifest = protected_preview(config,capture,hw['playback_device'],
        filters=result['filters'],firs=result['firs'])
    result.update(eligible=bool(passed),training_eligible=True,training_score_db=rank[0],
        estimated_taps=taps,configuration_hash=manifest['configuration_hash'],group_scores=scores,
        reason='個別・合成の実測確認待ち' if passed else '独立反復で候補を棄却')
    return result


def diagnostic_snr(options):
    # Noise alone must be below the THD+N limit. Reserve 4 dB for the
    # difference between the broadband probe and the individual tones.
    limit=float(options['maximum_thd_percent'])
    if not np.isfinite(limit) or not 0 < limit <= 20:
        raise ValueError('歪み上限不正')
    return max(options['minimum_tone_snr_db'],float(np.ceil(20*np.log10(100/limit)+4)))


def diagnostic_tones(options):
    # 63 Hz's second harmonic overlaps the recorded 125–126 Hz line.
    # Offset low-frequency probes, never notch the signal or its harmonics.
    # Preserve the original endpoints, count and all rejection thresholds.
    offsets={63:68,100:107}
    tones=[offsets.get(f,f) for f in options['frequencies_hz']]
    if tones!=sorted(set(tones)):
        return dict(options)
    return dict(options,frequencies_hz=tones)
