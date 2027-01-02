"""Refine a pinned playback slot against the compatible stereo-pair archive."""
from copy import deepcopy
from datetime import date
from itertools import product
import time

import numpy as np
from scipy.signal import freqz

from . import advanced, joint_refinement, hat_profile as hp, input_design, model, optimization, slot_transfer, spatial, stereo_refinement, response_quality as rq
from .model import fingerprint, require
from .paths import CONFIG_DIR
from .spatial import F, core

POLICY = CONFIG_DIR/'slot_refinement.json'


def settings():
    p = hp.read(POLICY)
    require(p['schema_version']==1, '改善設定の版が不正です')
    for key in ('max_mean_bass_change_db','max_crossover_dip_loss_db','max_fir_magnitude_change_db'):
        model.number(p[key], 0, .5, key)
    for key,lo,hi in [('widths_hz',10,200),('delay_weights',0,10),('strengths',.001,1)]:
        require(isinstance(p[key],list) and 1<=len(p[key])<=8,'探索数が不正です')
        for value in p[key]:
            model.number(value,lo,hi,key)
    for quality in ('quick','normal','deep'):
        n = p['width_count'][quality]
        require(type(n) is int and 1<=n<=len(p['widths_hz']), '探索幅の数が不正です')
    model.number(p['regularization'],.001,10,'正則化')
    model.number(p['crossover_half_octaves'],.05,.5,'クロス評価幅')
    model.number(p['max_seconds'],1,600,'探索時間')
    return p


def design_config(cfg):
    """An offline render may reproduce the archive's source, never write it to the Pi."""
    if spatial.catalog(cfg):
        return cfg
    other = dict(cfg,source='rca' if cfg['source']=='airplay' else 'airplay')
    return model.validate(other) if spatial.catalog(other) else cfg


def reference(cfg, slot, joint=False, extra=False):
    entries = hp.slots()
    require(type(slot) is int and 1<=slot<=hp.SLOT_COUNT and entries.get(str(slot)), '基準スロットを確認してください')
    entry = entries[str(slot)]
    # An input switch must not invalidate the saved output calibration.
    saved = cfg
    if entry['settings_hash']!=fingerprint(cfg):
        saved = model.validate(dict(cfg,source='airplay' if cfg['source']=='rca' else 'rca'))
        require(entry['settings_hash']==fingerprint(saved), '基準スロットの設定が異なります')
    folder = hp.directory(entry['id'])
    _,native = hp.slot_candidate(folder,entry,saved)
    manifest = hp.read(folder/'manifest.json')
    hp.check_slot_path(saved,manifest,native)
    require(fingerprint(native)==manifest['configuration_hash'], '基準フィルターの照合失敗')
    if saved is not cfg:
        profile = slot_transfer.decode(slot_transfer.export_profile(saved,slot)['content'],cfg)
        keys = [r['id'] for r in spatial.branches(cfg)]
        original,_ = slot_transfer.compile_profile(saved,profile,{k:k for k in keys})
        require(stages(original)==stages(native),'保存入力の経路を再現できません')
        rebound,_ = slot_transfer.compile_profile(cfg,profile,{k:k for k in keys})
        require(np.allclose(spatial.response(native,saved),spatial.response(rebound,cfg),
                            atol=1e-9,rtol=1e-7),'入力変更で応答が変わりました')
        native = rebound
    pin = dict(slot=slot, name=entry['name'], id=entry['id'], entry_hash=fingerprint(entry),
                native_hash=manifest['configuration_hash'], policy_hash=fingerprint(settings()),
                combined_fir_cut_db=joint_refinement.combined_limit())
    if joint:
        pin['joint_hash'] = fingerprint(joint_refinement.settings(cfg))
    if extra:
        require(joint,'追加PEQは連携探索専用です')
        pin['extra_hash'] = fingerprint(joint_refinement.extension())
    return pin,native


def check_reference(cfg, request):
    ref = request['reference']
    pin,native = reference(cfg,ref['slot'],'joint_hash' in ref,'extra_hash' in ref)
    require(pin==ref,'基準スロットまたは改善設定が変更されました')
    info = spatial.catalog(cfg)
    require(info and info['primary']==request['id'] and info['key']==request['spatial'],
            '基準測定または統合索引が変更されました')
    return native


def stages(native):
    # Filter names include the creation date. Compare actual routing and values.
    return [dict(step, names=[native['filters'][k] for k in step['names']])
            if step['type']=='Filter' else dict(step, name=native['mixers'][step['name']])
            for step in native['pipeline']]


def baseline(cfg, request):
    native = check_reference(cfg,request)
    entry=hp.slots()[str(request['reference']['slot'])]
    saved=cfg if entry['settings_hash']==fingerprint(cfg) else dict(cfg,source='airplay' if cfg['source']=='rca' else 'rca')
    raw = slot_transfer.export_profile(saved,request['reference']['slot'])
    profile = slot_transfer.decode(raw['content'],cfg)
    rows = spatial.branches(cfg)
    keys = [r['id'] for r in rows]
    items = [profile['outputs'][k] for k in keys[:4]]
    require(all(len(o['crossover'])==1 for o in items) and
            [o['crossover'][0]['type'] for o in items]==['highpass']*2+['lowpass']*2 and
            len({o['crossover'][0]['frequency_hz'] for o in items})==1, '共通クロスの設定が必要です')
    rebuilt,_ = slot_transfer.compile_profile(cfg,profile,{k:k for k in keys})
    require(native['devices']==rebuilt['devices'] and stages(native)==stages(rebuilt),
            '基準スロットの経路を正確に再現できません')
    return native,profile,rows,items[0]['crossover'][0]['frequency_hz']


def assess(base, trial, low_hz, crossover, policy, limits):
    """All three positions and both centre sessions can independently veto a change."""
    delta = trial[2]-base[2]
    below = low_hz<=crossover
    near = abs(np.log2(low_hz/crossover))<=limits['crossover_half_octaves']
    require(below.any() and (~below).any() and near.any() and
            all(np.isfinite(a).all() for a in (*base,*trial)), 'クロス付近の有効な測定が不足しています')
    avg = delta.mean(axis=1)
    lower = delta[:,below].mean(axis=1)
    dip = trial[2][:,near].min(axis=1)-base[2][:,near].min(axis=1)
    peak = abs(delta).max(axis=1)
    score = spatial.improvement(base,trial,policy)
    reason = None
    if np.any(peak>policy['max_bass_delta_db']):
        reason = '低域の局所変化'
    elif max(abs(avg).max(),abs(lower).max())>limits['max_mean_bass_change_db']:
        reason = '低域量の変化'
    elif np.any(dip < -limits['max_crossover_dip_loss_db']):
        reason = 'クロス付近の谷が悪化'
    elif np.any(trial[1]>base[1]+1e-7):
        reason = '収録別または地点別の位相・群遅延が悪化'
    elif not np.isfinite(score):
        reason = '合成応答または左右差が悪化'
    elif score<=policy['min_improvement']:
        reason = '改善量不足'
    return dict(before=base[0].tolist(),after=trial[0].tolist(),detail_before=base[1].tolist(),
                detail_after=trial[1].tolist(),mean_db=avg.tolist(),lower_db=lower.tolist(),
                dip_db=dip.tolist(),max_db=peak.tolist(),reason=reason,
                score=float(score) if reason is None else None)


def phase_curves(data,h,limits,quality):
    """Fit phase and its 20-bin finite difference on repeat zero only."""
    mask = data['mask']
    starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask,21).all(axis=1))
    require(starts.size>0, '左右位相の有効窓が不足しています')
    ends = starts+20
    scale = 1000/(2*np.pi*(F[ends]-F[starts]))
    phase = np.angle(data['relative'][:,0]*h[0]*h[1].conj())
    unwrapped = np.unwrap(np.where(mask,phase,0),axis=-1)
    slope = (unwrapped[:,ends]-unwrapped[:,starts])*scale
    for width in limits['widths_hz'][:limits['width_count'][quality]]:
        columns = []
        for lo,hi in spatial.ranges(mask):
            if hi-lo<2*width or np.count_nonzero((F>=lo)&(F<=hi))<21:
                continue
            taper = np.clip(np.minimum(F-lo,hi-F)/width,0,1)
            for center in np.arange(lo+width/2,hi,width):
                columns.append(np.exp(-.5*((F-center)/width)**2)*taper)
        if not columns:
            continue
        basis = np.column_stack(columns)
        derivative = (basis[ends]-basis[starts])*scale[:,None]
        for weight in limits['delay_weights']:
            lhs = basis.T@basis+weight*derivative.T@derivative+limits['regularization']*np.eye(len(columns))
            rhs = basis[mask].T@phase[:,mask].mean(0)+weight*derivative.T@slope.mean(0)
            yield width,weight,-basis@np.linalg.solve(lhs,rhs)


def variants(cfg,rows,profile,data,h,limits,quality):
    yield {},h,dict(phase_strength=0)
    doors = rows[:2]
    outputs = profile['outputs']
    taps = [outputs[r['id']]['fir'] for r in doors]
    if not all(t and len(t)//4<=np.argmax(np.abs(t))<3*len(t)//4 for t in taps):
        return
    nfft = 65536
    spectra = [np.fft.rfft(t,nfft) for t in taps]
    original = [freqz(t,worN=F,fs=core.FS)[1] for t in taps]
    grid = np.fft.rfftfreq(nfft,1/core.FS)
    pre_limit = optimization.settings()['fir']['max_pre_energy_db']
    for width,weight,curve in phase_curves(data,h,limits,quality):
        phase = np.interp(grid,F,curve,left=0,right=0)
        for strength,release in product(limits['strengths'],limits.get('release_db',[0.])):
            changed = h.copy()
            firs,pre,errors = {},[],[]
            for j,row in enumerate(doors):
                key = row['id']
                # Preserve tap count and common latency, then test the truncated result.
                spectrum=spectra[j]*np.exp((1-2*j)*.5j*strength*phase)
                if release:
                    cut=np.maximum(0.,-core.db(spectra[j]))
                    spectrum*=10**(release*np.minimum(cut/limits['full_cut_db'],1.)/20)
                a = np.fft.irfft(spectrum)[:len(taps[j])]
                a /= max(1.,abs(np.fft.rfft(a,nfft)).max())
                error = abs(core.db(np.fft.rfft(a,nfft))-core.db(spectra[j])).max()
                if error>limits['max_fir_magnitude_change_db']:
                    break
                peq = outputs[key]['peq']
                try:
                    advanced.validate_fir(cfg,row,a,peq)
                except ValueError:
                    break
                energy = advanced.impulse_metrics(a,peq,F,core.FS)['pre_energy_db']
                if not np.isfinite(energy) or energy>pre_limit:
                    break
                firs[key] = a.tolist()
                pre.append(float(energy))
                errors.append(float(error))
                changed[j] *= freqz(a,worN=F,fs=core.FS)[1]/original[j]
            else:
                yield firs,changed,dict(phase_strength=strength,fir_release_db=release,width_hz=width,delay_weight=weight,
                                        pre_energy_db=pre,max_fir_delta_db=max(errors))


def search(cfg,rows,profile,data,h,target,crossover,quality,stage):
    limits = settings()
    policy = hp.read(spatial.POLICY)
    low_hz = F[data['lmask']]
    original = spatial.metrics(data,h,target,0,policy)
    best, families, rejected = None, {}, {}
    count = 0
    invalid_eq = 0
    end = time.monotonic()+limits['max_seconds']
    radius = policy['delay_samples'][quality]
    subs = [profile['outputs'][r['id']]['delay'] for r in rows[2:4]]
    maximum = cfg['hat_workflow']['advanced']['timing_max_ms']*core.FS/1000
    outputs = profile['outputs']
    peqs = {k:v['peq'] for k,v in outputs.items()}
    fixed = {k:v['fir'] for k,v in outputs.items() if v['fir'] is not None}
    for firs,changed,params in variants(cfg,rows,profile,data,h,limits,quality):
        # Check the entire cascade before any acoustic ranking or holdout access.
        try:
            input_design.validate_input_eq(cfg,profile['input_eq'],peqs,fixed|firs)
        except ValueError:
            invalid_eq += 1
            continue
        stage(f'基準スロットと比較中 · {count} 案')
        for shift in range(max(-min(subs),-radius),radius+1):
            require(time.monotonic()<end,'探索時間上限に達したため現行を維持')
            if max(subs)+shift>maximum or not (shift or firs):
                continue
            trial = changed.copy()
            trial[2:4] *= np.exp(-2j*np.pi*F*shift/core.FS)
            metrics = spatial.metrics(data,trial,target,0,policy)
            result = assess(original,metrics,low_hz,crossover,policy,limits)
            count += 1
            if result['reason']:
                why = result['reason']
                rejected[why] = rejected.get(why,0)+1
                continue
            family = ('both' if shift else 'phase') if firs else 'delay'
            record = dict(result,**params,sub_samples=shift,family=family)
            if family not in families or record['score']>families[family]['score']:
                families[family] = record
            if best is None or record['score']>best[0]['score']:
                best = record,firs,trial
    summary = dict(trials=count,invalid_eq=invalid_eq,families=families,rejected=rejected,crossover_hz=crossover,
                   limits=limits,baseline=original[0].tolist(),timing_result='no_gain')
    return best, summary


def design(cfg,request,data,stage):
    require(data is not None, '基準改善には3地点の統合測定が必要です')
    native,profile,rows,crossover = baseline(cfg,request)
    keys = [row['id'] for row in rows]
    h = spatial.response(native,cfg)
    target = core.target(dict(cfg,target_points=request['target']))
    design_cfg=joint_refinement.slot_budget(cfg,request['reference'].get('combined_fir_cut_db'))
    best,summary = search(design_cfg,rows,profile,data,h,target,crossover,request['quality'],stage)
    if 'joint_hash' in request['reference']:
        params = joint_refinement.settings(cfg)
        require(fingerprint(params)==request['reference']['joint_hash'],'連携探索条件が変更されました')
        if 'extra_hash' in request['reference']:
            params['extension'] = joint_refinement.extension()
            require(fingerprint(params['extension'])==request['reference']['extra_hash'],'追加PEQ条件が変更されました')
        best = joint_refinement.expand(design_cfg,rows,profile,data,h,target,crossover,request['quality'],
                                       stage,best,summary,params)
    summary.update(reference=request['reference'],sources=spatial.catalog(cfg),spatial=request['spatial'])
    if not best:
        return None,summary
    record,firs,expected = best
    stage('探索結果を固定し、生成した構成を確認用の反復で検証')
    result = deepcopy(profile)
    result['created_date'] = date.today().isoformat()
    items = result['outputs']
    for key,a in firs.items():
        items[key]['fir'] = a
    joint_refinement.apply_changes(result,record)
    shifts=record.get('sub_pair',[record['sub_samples']]*len(keys[2:4]))
    for key,shift in zip(keys[2:4],shifts,strict=True):
        items[key]['delay'] += shift
    if 'extra_peak' in record:
        design_cfg=joint_refinement.design_budget(design_cfg,params['extension'])
    candidate,manifest = slot_transfer.compile_profile(design_cfg,result,{k:k for k in keys})
    actual = spatial.response(candidate,cfg)
    require(np.allclose(actual,expected,rtol=1e-6,atol=1e-8),'予測と再生成した候補の応答が異なります')
    policy = hp.read(spatial.POLICY)
    def evaluate(repeat):
        base = spatial.metrics(data,h,target,repeat,policy)
        trial = spatial.metrics(data,actual,target,repeat,policy)
        def at(x):
            return assess(base,trial,F[data['lmask']],x,policy,summary['limits'])
        score = at(crossover)
        if 'sections' in record:
            score['candidate_crossover'] = at(record['frequency_hz'])
            score['reason'] = score['reason'] or score['candidate_crossover']['reason']
        if 'joint' in summary and np.any(trial[0][:2]>base[0][:2]+1e-7):
            score['reason'] = '目標誤差または左右差の悪化'
        if 'joint' in summary:
            tuning=params['stereo_search']
            a=stereo_refinement.shape(data,h,target,repeat,tuning)
            b=stereo_refinement.shape(data,actual,target,repeat,tuning)
            score.update(sum_spread_before_db=float(a[0]),sum_spread_after_db=float(b[0]),
                         sum_tail_before_db=float(a[1]),sum_tail_after_db=float(b[1]))
            if np.any(b>a+1e-7):
                score['reason']=score['reason'] or '音量差を除いた合成の凹凸または谷が悪化'
            p=params['response_quality']
            score.update(rq.Reference(data,h,target,repeat,p).compare(actual))
            score['quality_gain']=rq.gains(score,p,policy)
            score['shape_gain_db']=float(a[0]-b[0])
            if score['weighted_after_db']>score['weighted_before_db']+1e-7:
                score['reason']=score['reason'] or '帯域別の合成誤差が悪化'
        return score
    training=evaluate(0)
    require(training['reason'] is None, '再生成後に改善条件が不一致')
    confirmation = evaluate(1)
    cuts=joint_refinement.check_path_cuts(profile,result,rows,design_cfg)
    summary['path_cuts']=cuts
    if cuts['exceeded']:
        confirmation['reason']=confirmation['reason'] or '音色調整を含む合算減衰が上限を超えて増加'
    if 'joint' in summary:
        confirmation['repeat_issue']=rq.agreement(training,confirmation,params['response_quality'])
        confirmation['reason']=confirmation['reason'] or confirmation['repeat_issue']
        stage('全出力の主ピーク前後のエネルギーを確認')
        energy=rq.impulse_check(native,candidate,cfg,params['response_quality']['impulse'])
        summary['joint']['impulse']=energy
        if not energy['passed']:
            confirmation['reason']=confirmation['reason'] or '主ピーク前後のエネルギー増加'
    summary.update(selected=record,confirmation=confirmation,timing_result='holdout')
    if confirmation['reason']:
        return None,summary
    if 'joint' in summary:
        summary['joint']['actual_fir_cut_db']=joint_refinement.cascade_cut(result,rows)
        summary['joint']['electrical'] = spatial.electrical_summary(candidate,cfg)
        summary['joint']['taps'] = {k:len(v['fir'] or []) for k,v in items.items()}
        summary['joint']['input_taps'] = {k:len(v.get('fir') or []) for k,v in result['input_eq'].items()}
        summary['joint']['chunk'] = candidate['devices']['chunksize']
    summary.update(timing_result='confirmed',outputs=keys,mixed_phase=bool(firs),
                   delays={k:v['delay'] for k,v in items.items()})
    report = dict(selected_filters={k:v['peq'] for k,v in items.items()},selected_delays=summary['delays'],
                  selected_firs={k:v['fir'] for k,v in items.items() if v['fir'] is not None},
                  selected_input_eq=result['input_eq'],selected_crossovers={k:v['crossover'] for k,v in items.items()},
                  target_points=request['target'],source_run=request['id'],provisional=True,complete=False,
                  manual_design=True,reference=request['reference'])
    return (candidate,manifest,report),summary
