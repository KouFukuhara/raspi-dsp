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
            and (options.get('retry_from') is None or options.get('same_conditions_confirmed') is True)
            and not any(options.get(k) for k in ('input_eq_only','measurement_only','crossover','fir_only','manual_filters'))):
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


def complete_phase(config, groups, positions):
    """No delay or polarity search on a partial crossover or unverified phase."""
    if not positions or len(groups) != 3*len(positions):
        return False
    from .crossover import selected_sections
    frequencies={s['frequency_hz'] for v in selected_sections(config).values() for s in v}
    if len(frequencies)!=1:
        return False
    fc=next(iter(frequencies))
    required=(core.GRID>=fc/2**.25)&(core.GRID<=fc*2**.25)
    return bool(required.any() and all(mask[required].all() and len(active)==(4 if name=='all' else 2)
        and branches.shape[1]>=2 for _,name,active,mask,branches,_,_ in groups))


def align_candidate(config, groups, combo, base, gain):
    """Coordinate search on training sweeps only. Equalize FIR latency first."""
    fs=config['sample_rate']
    limit=round(config['hat_workflow']['advanced']['timing_max_ms']*fs/1000)
    latency=np.array([(len(row['fir'])-2)//2 if kind in ('fir_linear','fir_mixed') else 0
                      for kind,row,_ in combo])
    compensation=latency.max()-latency
    if compensation.max()>limit:
        return None
    # Fix the first output as the polarity reference. Explore both signs
    # for every other output and normalize delays to non-negative samples.
    phase=-2j*np.pi*core.GRID/fs
    best=None
    count=0
    def consider(offset,sign):
        nonlocal best,count
        d=compensation+offset
        d-=d.min()
        if d.max()>limit:
            return
        h=base*sign[:,None]*np.exp(phase*d[:,None])
        scores=score_groups(groups,h)
        count+=1
        if scores is None:
            return
        score=float(gain+np.mean([s['gain_db'] for s in scores]))
        rank=(score,-int((sign<0).sum()),-int(d.max()))
        if best is None or rank>best[0]:
            best=(rank,h,d,sign,offset)
    for tail in product((1,-1),repeat=3):
        consider(np.zeros(4,int),np.array((1,*tail)))
    if best is None:
        return None
    for step in (24,6,1):
        for i in range(4):
            _,_,_,sign,offset=best
            reach=limit if step==24 else 5*step
            for delta in range(-reach,reach+1,step):
                if delta:
                    trial=offset.copy()
                    trial[i]+=delta
                    consider(trial,sign)
            if i:
                flipped=best[3].copy()
                flipped[i]*=-1
                consider(best[4],flipped)
    return best[0][0],best[1],best[2],best[3],count


def timed_config(config, polarities):
    from copy import deepcopy
    updated=deepcopy(config)
    for row in updated['outputs']:
        if row['id'] in polarities:
            row['polarity']=polarities[row['id']]
    return updated



def search(config, ids, positions, by_output, coherent):
    if len(ids)!=4 or len(set(ids))!=4 or set(ids)!=set(by_output):
        raise ValueError('4ch出力割当不一致')
    groups = group_data(config, coherent, positions)
    joint=complete_phase(config,groups,positions)
    kinds=('iir','fir','hybrid') + (('fir_linear','fir_mixed') if joint else ())
    branches = []
    for key in ids:
        choices = [('off',None,np.ones(len(core.GRID),complex))]
        for kind in kinds:
            row = (by_output[key] or {}).get(kind)
            if row and row['training_eligible']:
                response = filter_response(row['filters'], row['fir'], config['sample_rate'])
                if np.isfinite(response).all():
                    choices.append((kind,row,response))
        branches.append(choices)
    # Freeze the training winner before inspecting the last sweep.
    best = None
    count = 0
    shortlist={}
    evaluations=0
    for combo in product(*branches):
        count += 1
        gain = sum(v['training_improvement_db'] for _,v,_ in combo if v)/4
        if not gain:
            continue
        responses = np.stack([h for _,_,h in combo])
        if joint:
            # Keep the strongest individual fit for each distribution of
            # linear/mixed latency and a small set of runners-up.
            family=tuple(k if k in ('fir_linear','fir_mixed') else 'base' for k,_,_ in combo)
            previous=shortlist.get(family)
            if previous is None or gain>previous[0]:
                shortlist[family]=(gain,combo,responses)
            if any(k.startswith('fir_') for k,_,_ in combo):
                continue
        scores = score_groups(groups,responses)
        if scores is None:
            continue
        taps = sum(len(v['fir']) for _,v,_ in combo if v and v['fir'] is not None)
        score = gain + (np.mean([s['gain_db'] for s in scores]) if scores else 0)
        rank = (float(score),-taps)
        if score > 0 and (best is None or rank > best[0]):
            best = rank,combo,responses,taps,None
    if joint:
        for gain,combo,responses in sorted(shortlist.values(),key=lambda v:-v[0])[:16]:
            aligned=align_candidate(config,groups,combo,responses,gain)
            if aligned is None:
                continue
            score,h,delays,signs,n=aligned
            evaluations+=n
            taps=sum(len(v['fir']) for _,v,_ in combo if v and v['fir'] is not None)
            # Demand a meaningful advantage over the unchanged timing path.
            if score>0 and (best is None or score>best[0][0]+(.05 if best[-1] is None else 1e-8)):
                best=(score,-taps),combo,h,taps,(delays,signs)

    result = dict(eligible=False,training_eligible=False,score_db=0.,training_score_db=0.,
        reason='改善候補なし',timing_search_ready=joint,timing_trials=evaluations,combinations=count,verified_groups=len(groups),required_groups=3*len(positions),
        outputs={},filters={},firs={},branch_modes={},estimated_taps=0,configuration_hash=None)
    if best is None:
        return result
    rank,combo,responses,taps,timing = best
    if timing is not None:
        delays,signs=timing
        originals={r['id']:r.get('polarity',1) for r in config['outputs']}
        polarities={k:originals[k]*int(sign) for k,sign in zip(ids,signs)}
        config=timed_config(config,polarities)
        result.update(delays=dict(zip(ids,map(int,delays))),polarities=polarities,
                      timing_verification_required=True)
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
    if timing is not None and scores:
        # A timing change cannot be justified by PEQ improvement alone.
        passed &= min(s['gain_db'] for s in scores)>=-1e-8
    if scores:
        passed &= result['score_db'] + np.mean([s['gain_db'] for s in scores]) > 0
    hw = config['hat_workflow']
    capture = hw['playback_device'] if config['source']=='rca' else config['airplay_capture_device']
    _, manifest = protected_preview(config,capture,hw['playback_device'],
        filters=result['filters'],firs=result['firs'],delays=result.get('delays'))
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


def interrupted_diagnostic(record):
    diagnostic=record.get('diagnostics',{}).get('A',{})
    return (diagnostic.get('reason')=='残りの測定時間不足・診断制約付き候補を保留'
            or any(t.get('status')=='sync_failed' for t in diagnostic.get('thd',[])))


def resumable_baseline(prior, options, reason):
    """Reuse four isolated sweeps only after a diagnostic interruption or timeout."""
    original=prior.get('options',{})
    if not (options.get('same_conditions_confirmed') is True
            and options.get('layout')=='single' and options.get('independent_outputs') is True
            and original.get('independent_outputs') is True and not original.get('retry_from')
            and prior.get('snr_mode')==options.get('snr_mode')
            and prior.get('feedback_transaction',{}).get('state')=='restored'
            and all(e.get('output') in ('combined-all','combined-left','combined-right')
                    for e in prior.get('skipped_baselines',[]))
            and len(prior.get('initial_positions',[]))==1):
        return False
    # The electrical check has already been performed and is verified again
    # by continuation_source. Keep every acoustic and design option identical.
    def acoustic(o):
        skip={'retry_from','electrical_source_run','electrical_diagnostics','same_conditions_confirmed'}
        return {k:v for k,v in o.items() if k not in skip and not (k=='crossover' and v is False)
                and not (k=='crossover_plan' and v is None)}
    if acoustic(original)!=acoustic(options):
        return False
    point=prior['initial_positions'][0]
    rows=point.get('outputs',[])
    if (point.get('position')!=options.get('position') or len(rows)!=4 or
            len({r['id'] for r in rows})!=4 or not any(interrupted_diagnostic(r) or r.get('diagnostics',{}).get('A',{}).get('accepted') for r in rows)):
        return False
    if reason=='独立反復で改善する仮想候補がありません':
        return any(interrupted_diagnostic(r) for r in rows)
    if reason=='マイク入力上限超過':
        # This flag is set only on a fresh, explicitly confirmed continuation.
        return not prior.get('outputs') and not prior.get('initial_outputs')
    if reason=='測定時間上限':
        return True
    return (reason=='4ch個別比較で不合格の補正があるため組み合わせを保留' and
            any(r.get('diagnostics',{}).get('B1',{}).get('reason')=='残りの測定時間不足・診断制約付き候補を保留'
                for r in prior.get('outputs',[])))
