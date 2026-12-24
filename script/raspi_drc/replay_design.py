"""Create cut-only, non-adoptable CamillaDSP previews from verified replay bins."""
import argparse
import csv
import re
import uuid
import numpy as np
from scipy.signal import sosfreqz

from . import camilla, combined, crossover, filters, partial_run_design as partial
from .model import atomic_json, fingerprint, number
from .measurement import ranges, output_plan
from .measurement_model import _digest, electrical_response, render_linear
from .multi_run_design import read, run_path
from .numerics import core
from .paths import RUNS_DIR, CONFIG_DIR
from .usb_level_check import require


def prepare(folder, summary, cfg, row, observations=None):
    k=row['id']
    records=[item for item in summary['records'] if item['output']==k and 'derived' in item]
    if not records:
        return None
    values=[]
    measurements=[]
    for entry in records:
        name=entry['derived']
        require(name==f"{entry['position']}-ch{row['physical_channel']}.npz" and
                re.fullmatch(r'[a-z][a-z0-9_-]{0,31}-ch[1-8]\.npz',name) and
                _digest(folder/name)==entry['sha256'],'再解析データ不一致')
        with np.load(folder/name,allow_pickle=False) as f:
            raw=f['values']
            valid=f['valid']
            require(np.array_equal(core.GRID,f['frequency']) and raw.shape==valid.shape==(2,len(core.GRID))
                    and valid.dtype==bool and np.isfinite(raw).all(),'再解析の周波数・反復不正')
            measurements.append((raw.mean(0),valid.all(0),np.ptp(raw,axis=0)))
            values.append(raw)
            if observations is not None:
                observations.setdefault(k,{})[entry['position']] = (raw,valid,summary['baseline_gain_db'])
    lo,hi=row['correction_hz']
    mask=partial.common_reliable_band((core.GRID>=lo)&(core.GRID<=hi),measurements,cfg)
    if not mask.any():
        return None
    require(ranges(mask)==summary['outputs'][k]['valid_ranges_hz'],'共通帯域不一致')
    train,held=np.stack(values,axis=1)
    error,ref=core.errors(train,mask,cfg)
    check,_=core.errors(held,mask,cfg,ref)
    # A second scoring curve prevents fitting the crossover roll-off as a room defect.
    sections=crossover.sections(row,core.FS)
    xo=filters.db(sosfreqz(sections,worN=core.GRID,fs=core.FS)[1]) if len(sections) else 0
    fixed=np.median((error-xo)[:,mask],axis=1)[:,None]
    return dict(positions=[r['position'] for r in records], mask=mask,
                raw=np.stack([train,held]), anchors=ref, scores=np.array(
                    [[error,error-xo-fixed],[check,check-xo-fixed]]))


def rms(x):
    return np.sqrt(np.mean(x*x,axis=-1))


def score(data,ids,correction,repeat,plan):
    gains=[]
    for k in ids:
        m=data[k]['mask']
        err=data[k]['scores'][repeat]
        protect=~m | (err.min((0,1))<plan['dip_db'])
        if correction[protect].min(initial=0)<-plan['spill_db']-1e-8:
            return -np.inf
        before=err[:,:,m]
        gains.append(float((rms(before)-rms(before+correction[m])).min()))
    return min(gains)


def search(cfg,data,ids,plan):
    """Single small shared cut. A2nd verifies the choice once, never ranks it."""
    if not ids or any(data.get(k) is None for k in ids) or cfg['peq']['max_filters']<1:
        return [],'反復不足または対象外'
    band=np.logical_and.reduce([data[k]['mask'] for k in ids])
    excess=np.minimum.reduce([data[k]['scores'][0].min((0,1)) for k in ids])
    cap=min(plan['max_cut_db'] if len(ids)>1 else plan['max_unpaired_cut_db'],
            cfg['peq']['max_filter_cut_db'],cfg['peq']['max_total_cut_db'])
    delta=plan['cut_step_db']
    best=None
    spans=ranges(band)
    for i in np.flatnonzero(band & (excess>=delta))[::plan['search_step_bins']]:
        f=float(core.GRID[i])
        if not any(lo*1.08<=f<=hi/1.08 for lo,hi in spans):
            continue
        for q in cfg['peq']['q_values']:
            for gain in np.arange(delta,min(cap,excess[i])+1e-9,delta):
                response=core.peak_response(f,q,-gain)
                value=score(data,ids,response,0,plan)
                if value>0 and (best is None or value>best[0]):
                    best=(value,dict(type='PK',frequency_hz=f,q=q,gain_db=-float(gain)),response)
    if best is None:
        return [],'全位置で改善するピークなし'
    if score(data,ids,best[2],1,plan)<=0:
        return [],'2回目で改善または帯域制約を満たさない'
    return [best[1]],'小幅改善の予測・実機未検証'


def verify(native,manifest,base,peq):
    require(fingerprint(native)==manifest['configuration_hash'],'候補構成不一致')
    ver=camilla.check_configuration(native)
    for filt in native['filters'].values():
        if filt['type']=='Biquad':
            p=filt['parameters']
            require(max(abs(np.roots([1,p['a1'],p['a2']])))<1,'不安定な係数')
    grid=np.geomspace(1,core.FS/2-1,16384)
    for detail in manifest['outputs']:
        ch=detail['physical_channel']
        if detail['muted']:
            slot=native['mixers']['routing']['mapping'][ch-1]
            require(slot['mute'] and not slot['sources'],'未使用出力')
            continue
        require(detail['predicted_peak_bound_dbfs']<=detail['cap_dbfs']-1+1e-7,'出力余裕不足')
        last=camilla.output_step(native,ch-1)['names'][-1]
        limiter=native['filters'][last]
        require(limiter['type']=='Limiter' and limiter['parameters']['clip_limit']==detail['cap_dbfs'],'最終制限不一致')
        eq=filters.equalizer_response(peq[detail['id']],core.FS,grid)[1]
        require(eq.max()<=1e-6,'補正増幅')
        for source in range(1,manifest['capture_channels']+1):
            ref=electrical_response(base,ch,grid,input_channel=source)
            observed=electrical_response(native,ch,grid,input_channel=source)
            require(np.allclose(abs(ref)*10**(eq/20),abs(observed),rtol=1e-6,atol=1e-9),'経路応答不一致')
    for i in range(manifest['capture_channels']):
        pulse=np.zeros((32768,manifest['capture_channels']))
        pulse[0,i]=1
        actual=render_linear(native,pulse)
        for ch,row in enumerate(manifest['outputs']):
            limit=0 if row['muted'] else 10**(row['cap_dbfs']/20)
            require(np.max(abs(actual[:,ch]))<=limit,'インパルス上限超過')
    return ver


def select_by_improvement(assessment, groups, start, policy):
    """Freeze all PEQs before relaxing only the prediction threshold."""
    from decimal import Decimal
    floor = number(policy['floor_db'], .01, start, '予測改善下限')
    step = number(policy['step_db'], .01, start, '予測改善刻み')
    count = policy['minimum_positions']
    require(type(count) is int and 2 <= count <= 8, '評価地点数不正')
    shared = [k for group in groups for k in group]
    require(len(shared) == len(set(shared)) and set(shared) <= set(assessment), '共有グループ不一致')
    units = groups + [[k] for k in assessment if k not in shared]
    scores = {}
    reasons = {}
    for ids in units:
        for k in ids:
            row = assessment[k]
            locations = row.get('positions', [])
            gains = row.get('improvement_db', [])
            if not row['peq']:
                reasons[k] = row['reason']
                break
            if len(set(locations)) < count or len(gains) != len(set(locations)) or not np.isfinite(gains).all():
                reasons[k] = '反復済み地点不足または評価値不正'
                break
            if min(gains) <= 0:
                reasons[k] = '評価地点で悪化または変化なし'
                break
        else:
            if all(assessment[k]['peq'] == assessment[ids[0]]['peq'] for k in ids):
                scores.update({k:float(min(assessment[k]['improvement_db'])) for k in ids})
                continue
            reasons[ids[0]] = '共有補正不一致'
        for k in ids:
            reasons.setdefault(k,'共有グループで条件未達')
    required = Decimal(str(start))
    lower = Decimal(str(floor))
    decrement = Decimal(str(step))
    trace = []
    while True:
        threshold = float(required)
        selected = [k for ids in units if all(k in scores and scores[k] >= threshold for k in ids)
                    for k in ids]
        trace.append(dict(threshold_db=threshold, selected=selected))
        if selected or required == lower:
            break
        required = max(lower, required-decrement)
    for key in scores:
        if key not in selected:
            reasons[key] = '最初に候補が成立した段階の基準未達'
    return dict(stage='offline_design', selected=selected, excluded=reasons,
                minimum_improvement_db=scores, initial_threshold_db=start, policy=policy,
                final_threshold_db=threshold, steps=trace, application_allowed=False)


def build(key, *, adaptive=False, compare_registered=False):
    require(re.fullmatch('[a-f0-9]{32}',key) and not (RUNS_DIR/'hat_measurement/active.json').exists(),
            '再解析ID不正または測定中')
    path=RUNS_DIR/'acoustic_replay'/key
    summary=read(path/'report.json')
    require(summary['input_hash']==fingerprint(summary['records']) and
            summary['application_allowed'] is False,'再解析記録の不一致')
    info,cfg,digest,_=partial.load_source(run_path(summary['source_runs'][0]))
    require(summary['settings_hash']==digest and summary['calibration_sha256']==info['calibration_sha256']
            and summary['target_points']==cfg['target_points'] and
            summary['baseline_crossovers']==info['baseline_crossovers'],'設定条件不一致')
    plan=read(CONFIG_DIR/'replay_design.json')
    require(plan['schema_version']==1 and type(plan['search_step_bins'])==int and
            1<=plan['search_step_bins']<=20,'探索設定不正')
    for field,lo,hi in [('cut_step_db',.1,1),('spill_db',0,.5),('dip_db',-2,0),
                        ('max_cut_db',0,1),('max_unpaired_cut_db',0,.5)]:
        number(plan[field],lo,hi,field)
    rows=output_plan(cfg)
    from . import replay_review
    observations={}
    data={r['id']:prepare(path,summary,cfg,r,observations) for r in rows}
    groups=plan['shared_output_groups']
    require(all(isinstance(g,list) and 2<=len(g)<=8 for g in groups),'共有出力設定不正')
    shared=[k for g in groups for k in g]
    require(len(set(shared))==len(shared) and set(shared)<=set(data),'共有出力の重複・不明')
    peq={}
    assessment={}
    for ids in groups+[[k] for k in data if k not in shared]:
        candidate,reason=search(cfg,data,ids,plan)
        missing=[k for k in ids if data[k] is None]
        if missing:
            reason='・'.join(k+(' の全地点共通帯域不足' if observations.get(k) else ' の反復不足') for k in missing)
        for k in ids:
            peq[k]=filters.validate_filters(cfg,k,candidate)
            value=dict(reason=reason,peq=peq[k])
            assessment[k]=value
            entry=data[k]
            if entry is None:
                continue
            response=filters.equalizer_response(peq[k],core.FS,core.GRID)[1]
            mask=entry['mask']
            err=entry['scores'][1,0][:,mask]
            before,after=rms(err),rms(err+response[mask])
            value.update(valid_ranges_hz=ranges(mask),positions=entry['positions'],
                fixed_reference_db=entry['anchors'].tolist(),before_db=before.tolist(),after_db=after.tolist(),
                improvement_db=(before-after).tolist(),spill_db=float(-response[~mask].min(initial=0)),
                threshold_met=bool(np.all(before-after>=cfg['quality']['improvement_db'])))
    playback=cfg['hat_workflow']['playback_device']
    capture=cfg['airplay_capture_device'] if cfg['source']=='airplay' else playback
    preview=RUNS_DIR/'replay_design'/uuid.uuid4().hex
    preview.mkdir(parents=True)
    variants={'shared':{k:peq[k] if k in shared else [] for k in data},'individual':peq}
    selection = None
    if adaptive:
        selection = select_by_improvement(assessment,groups,cfg['quality']['improvement_db'],plan['selection'])
        if selection['selected']:
            variants['selected'] = {k:peq[k] if k in selection['selected'] else [] for k in data}
    a=camilla.protected_preview(cfg,capture,playback)
    actual,profile=None,None
    if compare_registered:
        (reference,_),=combined.match_playback_paths([a],fixed_gain=summary['baseline_gain_db'])
        actual,profile=replay_review.registered(cfg,rows,reference,summary['baseline_gain_db'])
    proposal=variants.get('selected',dict.fromkeys(data,[])) if adaptive else peq
    review=replay_review.compare(rows,cfg,data,observations,proposal,actual)
    review.update(registered=profile,combined_evidence=summary.get('combined_evidence',{}),
                  timing_allowed=False, independent_validation=False)
    replay_review.screen_stereo(review,selection)
    if review['stereo_hold'] and 'selected' in variants:
        variants['amplitude_only']=variants.pop('selected')
    for name,filters_by_output in variants.items():
        b=camilla.protected_preview(cfg,capture,playback,filters=filters_by_output)
        (base,_),(native,manifest)=combined.match_playback_paths([a,b],fixed_gain=summary['baseline_gain_db'])
        native['description']='OFFLINE REVIEW ONLY / '+name+' / '+key
        manifest.update(configuration_hash=fingerprint(native),replay_id=key,application_allowed=False,
                        provisional=True,source_runs=summary['source_runs'])
        if name in ('selected','amplitude_only'):
            manifest.update(design_selection=selection,adopted_for_design=name=='selected')
        manifest['checked_with']=verify(native,manifest,base,filters_by_output)
        atomic_json(preview/(name+'.yml'),native)
        atomic_json(preview/(name+'.manifest.json'),manifest)
    report=dict(schema_version=1,source_runs=summary['source_runs'],replay_id=key,review=review,
                replay_sha256=_digest(path/'report.json'),applied=False,application_allowed=False,
                method='cut_only_prediction',provisional=True,plan=plan,outputs=assessment,
                threshold_db=cfg['quality']['improvement_db'],recovery_policy=summary['policy'],
                checks={name:read(preview/(name+'.manifest.json'))['checked_with'] for name in variants})
    if selection is not None:
        report['selection'] = selection
        if selection['selected']:
            report['selected_configuration_hash'] = read(preview/'selected.manifest.json')['configuration_hash']
    with (preview/'response.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['output','position','Hz','target_db','A_repeat2_db',*[name+'_prediction_db' for name in variants]])
        for k,entry in data.items():
            if entry is None:
                continue
            curves=[filters.equalizer_response(v[k],core.FS,core.GRID)[1] for v in variants.values()]
            target=core.target(cfg)
            for index,pos in enumerate(entry['positions']):
                values=entry['raw'][1,index]-entry['anchors'][index]
                for i in np.flatnonzero(entry['mask']):
                    writer.writerow([k,pos,*np.round([core.GRID[i],target[i],values[i],
                                    *(values[i]+x[i] for x in curves)],6)])
    atomic_json(preview/'report.json',report)
    return preview,assessment


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay',required=True)
    cli.add_argument('--adaptive',action='store_true',help='改善幅だけを段階的に緩和して設計を選定')
    cli.add_argument('--compare-registered',action='store_true',help='Piの現用登録と固定ゲインで比較')
    args=cli.parse_args()
    dest,assessment=build(args.replay,adaptive=args.adaptive,compare_registered=args.compare_registered)
    if args.adaptive:
        result=read(dest/'report.json')['selection']
        print('選定結果',result['final_threshold_db'],result['selected'])
    print(dest)
    for k,v in assessment.items():
        print(k,v['peq'],np.round(v.get('improvement_db',[]),4))
