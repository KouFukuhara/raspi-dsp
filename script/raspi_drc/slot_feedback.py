"""Attended A/B/A2 comparison of pinned stereo slots, with bounded residual search."""
from copy import deepcopy
from datetime import date
import json

import numpy as np

from . import combined, feedback, joint_refinement, hat_profile as hp, input_design, slot_refinement, slot_transfer, spatial
from .model import atomic_json, fingerprint, number, require
from .paths import CONFIG_DIR
from .spatial import F, core


def policy():
    p=hp.read(CONFIG_DIR/'slot_feedback.json')
    require(p['schema_version']==1 and type(p['max_iterations']) is int
            and p['max_iterations'] in (1,2),'実測反復上限不正')
    for k,minimum in [('min_level_bins',120),('min_bass_bins',30)]:
        require(type(p[k]) is int and minimum<=p[k]<=len(F),'必要な測定点数不正')
    steps=p['residual_steps_db']
    require(isinstance(steps,list) and 1<=len(steps)<=8,'残差候補数不正')
    for step in steps:
        number(step,.01,1,'残差調整量')
    number(p['minimum_predicted_db'],.001,1,'残差改善幅')
    return dict(p,combined_fir_cut_db=joint_refinement.combined_limit(),limits=slot_refinement.settings(),spatial=hp.read(spatial.POLICY))


def selection(config,options,request):
    """Freeze exactly the two saved entries and allowed changes before any probe."""
    require(isinstance(request,dict) and options.get('input_eq_only') is True
            and options.get('layout')=='multi' and options.get('virtual_design') is True
            and options.get('compare_filters') is True and options.get('timing') is True
            and options.get('diagnostic_optimization') is True and config['measurement']['repeats']>=2
            and not any(options.get(k) for k in ('input_eq_source','measurement_only','fixed_crossover_plan',
                'crossover','independent_outputs','development','retry_from','manual_filters','fir_only',
                'diagnostic_request','manual_delays','manual_output_adjustments','position')),
            'スロット比較には新規3点・左右と合成・診断付き測定が必要です')
    entries=hp.slots()
    indices=[request.get(k) for k in ('baseline','candidate')]
    require(all(type(i) is int and entries.get(str(i)) for i in indices)
            and indices[0]!=indices[1],'異なる登録済みスロットを選択してください')
    ids=[entries[str(i)]['id'] for i in indices]
    require(ids==request.get('ids') and ids[0]!=ids[1],'選択したスロットが変更されました')
    return dict(baseline=indices[0],candidate=indices[1],ids=ids,revision=fingerprint(entries),
                policy=fingerprint(policy()),settings=fingerprint(config))


def profiles(config,approval):
    entries=hp.slots()
    require(fingerprint(entries)==approval['revision'] and fingerprint(config)==approval['settings']
            and fingerprint(policy())==approval['policy'],'承認後に測定条件が変更されました')
    result=[]
    for key in ('baseline','candidate'):
        index=approval[key]
        saved=config
        if entries[str(index)]['settings_hash']!=fingerprint(config):
            saved=dict(config,source='airplay' if config['source']=='rca' else 'rca')
        require(entries[str(index)]['settings_hash']==fingerprint(saved),'スロットの保護・配線設定が異なります')
        item=slot_transfer.decode(slot_transfer.export_profile(saved,index)['content'],config)
        require(set(item['input_eq'])==set(input_design.SIDES),'左右の入力EQを持つスロットが必要です')
        result.append(item)
    require(hp.slots()==entries,'スロットが更新されました')
    return result


def paths(cfg,base,candidate):
    """Build measurement-only branches and verify their unity render against playback."""
    keys=[r['id'] for r in spatial.branches(cfg)]
    mapping={k:k for k in keys}
    pair=[]
    for item in (base,candidate):
        require(set(item['outputs'])==set(keys),'スロットの有効出力が異なります')
        for row in spatial.branches(cfg):
            branch=item['outputs'][row['id']]
            require(branch['route']==row['route'] and branch['band']==row['protection_hz']
                    and branch['cap']>=row['measurement_max_dbfs']
                    and (not row.get('crossover') or row['crossover']==branch['crossover']),
                    'スロットの測定上限・経路・クロス条件不一致')
        normal,_=slot_transfer.compile_profile(cfg,item,mapping)
        path=slot_transfer.compile_profile(cfg,item,mapping,measurement=True)
        restored,_=combined.unity_playback(*path)
        require(np.allclose(spatial.response(normal,cfg),spatial.response(restored,cfg),
                            atol=1e-9,rtol=1e-7),'測定経路が保存構成と異なります')
        pair.append(path)
    return combined.match_playback_paths(pair)


def residual(cfg,profile,result,p):
    """Change one existing common cut. Its dB delta is exact for L/R and their sum."""
    banks=[profile['input_eq'][s].get('peq',[]) for s in input_design.SIDES]
    if not banks[0] or banks[0]!=banks[1]:
        return None
    observations=[]
    for point in result['points']:
        for group in point['groups']:
            hz=np.asarray(group['frequency_hz'])
            idx=np.searchsorted(F,hz)
            require(len(hz)>0 and (idx<len(F)).all() and np.array_equal(hz,F[idx]),'測定周波数不一致')
            observations.append((idx,np.asarray(group['after'])-group['target']))
    best=p['minimum_predicted_db']
    winner=None
    for i,peak in enumerate(banks[0]):
        j=int(np.argmin(abs(F-peak['frequency_hz'])))
        if j<2 or j+2>=len(F) or not all(np.isin(np.arange(j-2,j+3),idx).all() for idx,_ in observations):
            continue
        for step in p['residual_steps_db']:
            for amount in (-step,step):
                gain=peak['gain_db']+amount
                if not -cfg['peq']['max_filter_cut_db']<=gain<0:
                    continue
                new=dict(peak,gain_db=gain)
                delta=core.db(input_design.filter_response([new],None,core.FS)/
                              input_design.filter_response([peak],None,core.FS))
                changes=[core.rms(y)-core.rms(y+delta[idx]) for idx,y in observations]
                if min(changes)<0 or np.mean(changes)<=best or abs(delta).max()>1+1e-7:
                    continue
                trial=deepcopy(profile)
                for side in input_design.SIDES:
                    trial['input_eq'][side]['peq'][i]=new
                try:
                    input_design.validate_input_eq(joint_refinement.slot_budget(cfg),trial['input_eq'],
                        {k:v['peq'] for k,v in trial['outputs'].items()},
                        {k:v['fir'] for k,v in trial['outputs'].items() if v['fir'] is not None})
                except ValueError:
                    continue
                best=float(np.mean(changes))
                stamp=date.today().isoformat()
                trial.update(created_date=stamp,name=stamp+' 3点実測・残差調整')
                winner=trial,dict(index=i,change_db=amount,predicted_db=best)
    return winner


def assess(config,result,positions,p,previous=None,*,crossovers=(),centers=()):
    """Never replace a measured best by averaging away a position or a lost band."""
    if not result.get('complete') or not result.get('decision',{}).get('accepted'):
        return False,result.get('reason') or '全地点の改善基準未達'
    if not result.get('accepted') or not result.get('diagnostics_verified'):
        return False,'診断または各地点の左右差の基準未達'
    if [pt['position'] for pt in result['points']]!=list(positions) or len(set(positions))!=3:
        return False,'測定地点不足'
    improvements=[]
    drifts=[]
    for i,point in enumerate(result['points']):
        balance=point.get('stereo_balance') or {}
        groups=point['groups']
        if not (point['accepted'] and balance.get('accepted') and balance.get('level_bins',0)>=p['min_level_bins']
                and len(groups)==3 and {g['id'] for g in groups}=={'all','left','right'}):
            return False,'全地点の左右差または合成品質不足'
        for group in groups:
            hz=np.asarray(group['frequency_hz'])
            before,after,restored=(np.asarray(group[key]) for key in ('before','after','restored'))
            if (not np.isfinite([before,after,restored,hz]).all() or group.get('missing_bins',1)
                    or group['baseline_id']!=group['restored_id']):
                return False,'比較経路または有効帯域不一致'
            if any(not np.isin(F[np.argmin(abs(F-center))],hz) for center in centers):
                return False,'変更したPEQ中心の実測品質不足'
            if group['id']=='all':
                lo,hi=p['spatial']['low_hz']
                band=(hz>=lo)&(hz<=hi)
                delta=(after-before)[band]
                if (len(delta)<p['min_bass_bins'] or abs(delta.mean())>p['limits']['max_mean_bass_change_db']
                        or abs(delta).max()>p['spatial']['max_bass_delta_db']):
                    return False,'低音の量感・局所変化または低域の有効点不足'
                for fc in crossovers:
                    near=abs(np.log2(hz/fc))<=p['limits']['crossover_half_octaves']
                    below=band & (hz<=fc)
                    if (not below.any() or not np.any(band & (hz>fc)) or not near.any() or
                            abs((after-before)[below].mean())>p['limits']['max_mean_bass_change_db'] or
                            after[near].min()-before[near].min() < -p['limits']['max_crossover_dip_loss_db']):
                        return False,'クロス付近の測定不足または谷・低域量の悪化'
            if previous:
                old=next(g for g in previous['points'][i]['groups'] if g['id']==group['id'])
                if any(group[k]!=old[k] for k in ('frequency_hz','target','input_dbfs','attenuation_db','baseline_id')):
                    return False,'反復間の基準経路・試験レベル・有効帯域不一致'
                shift=group['anchor_db']-old['anchor_db']
                target=np.asarray(old['target'])
                improvements.append(core.rms(np.asarray(old['after'])-target)-core.rms(after+shift-target))
                drifts.extend([group['baseline_drift_db'],old['baseline_drift_db'],
                               core.rms(before+shift-old['before'])])
        if previous and balance['after_db']>previous['points'][i]['stereo_balance']['after_db']+1e-8:
            return False,'前回候補より左右差が悪化'
    if previous:
        decision=feedback.acceptance(float(np.mean(improvements)),max(drifts),improvements,config)
        return decision['accepted'],decision['reason']
    return True,'3地点の測定と診断に合格'


def run(config,approval,positions,destination,measure,guard,save):
    """The outer HAT transaction owns exclusive access, monitoring and restoration."""
    p=policy()
    base,candidate=profiles(config,approval)
    log=dict(approval=approval,iterations=[],best_iteration=None,reason='測定中')
    best=None
    update=None
    for i in range(1,min(config['hat_workflow']['max_iterations'],p['max_iterations'])+1):
        guard()
        require(fingerprint(hp.slots())==approval['revision'] and fingerprint(policy())==approval['policy'],
                '承認後に候補または設定が変更されました')
        pair=paths(config,base,candidate)
        result=measure(i,pair,best)
        guard()
        require(fingerprint(hp.slots())==approval['revision'] and fingerprint(policy())==approval['policy'],
                '測定中に比較条件が変更されました')
        lo,hi=p['spatial']['low_hz']
        crossovers={section['frequency_hz'] for item in (base,candidate) for row in item['outputs'].values()
                    for section in row['crossover'] if lo<=section['frequency_hz']<=hi}
        centers=set()
        for a,b in [(base['input_eq'],candidate['input_eq']),(base['outputs'],candidate['outputs'])]:
            for key in a:
                for peak in b[key].get('peq',[]):
                    if peak not in a[key].get('peq',[]):
                        centers.add(peak['frequency_hz'])
        ok,reason=assess(config,result,positions,p,best,crossovers=crossovers,centers=centers)
        log['iterations'].append(dict(iteration=i,accepted=ok,reason=reason,change=update,
                                     profile_hash=fingerprint(candidate),result=result))
        log['reason']=reason
        if ok:
            best=result
            log['best_iteration']=i
            atomic_json(destination/'best-slot.json',dict(profile=candidate,sha256=fingerprint(candidate)))
        save(log)
        if not ok:
            break
        if i<min(config['hat_workflow']['max_iterations'],p['max_iterations']):
            proposal=residual(config,candidate,best,p)
            if not proposal:
                log['reason']='残差の改善候補なし・収束'
                break
            candidate,update=proposal
    return log


def download(folder,config):
    report=hp.read(folder/'report.json')
    state=report['slot_feedback']
    index=state['best_iteration']
    require(report.get('complete') is True and report.get('simulated') is False
            and report['feedback_transaction']['state']=='restored'
            and hp.read(folder/'resolution.json')['state']=='restored'
            and not (folder/'failure.json').exists()
            and type(index) is int and 1<=index<=len(state['iterations']),
            '実測の採否または復元が未確定です')
    entry=state['iterations'][index-1]
    package=hp.read(folder/'best-slot.json')
    require(entry['accepted'] is True and entry['iteration']==index
            and entry['profile_hash']==package['sha256'],'実測候補が変更されました')
    content=json.dumps(package,allow_nan=False,ensure_ascii=False,separators=(',',':'))
    profile=slot_transfer.decode(content,config)
    return content.encode(),f"raspi-dsp-{profile['created_date']}-verified-slot.json"
