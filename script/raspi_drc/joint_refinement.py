"""Bounded second pass on a frozen phase/delay seed. Never read the check repeat here."""
from itertools import product
import time

import numpy as np
from scipy.signal import freqz, sosfreqz

from . import advanced, crossover, filters, input_design, model, optimization, spatial, stereo_refinement, response_quality as rq
from .model import require
from . import continuous_refinement
from .paths import CONFIG_DIR
from .spatial import F, core, hp

POLICY = CONFIG_DIR/'joint_refinement.json'


def combined_limit():
    return model.number(hp.read(POLICY)['combined_fir_cut_db'],3,4,'スロットのFIR合算上限')


def slot_budget(cfg,limit=None):
    # Only the sum changes. Per-stage, PEQ+FIR and output limits stay local.
    hw=cfg['hat_workflow']
    adv=hw.get('advanced',{})
    if adv.get('fir_max_cut_db')!=3:
        return cfg
    cap=combined_limit() if limit is None else model.number(limit,3,4,'FIR合算上限')
    return dict(cfg,hat_workflow=dict(hw,advanced=dict(adv,combined_fir_cut_db=cap)))


def sum_shape(data,h,target,repeat):
    """Remove one constant offset only for this additional veto, never for scoring A/B."""
    residual=(spatial.predict(data,h,repeat)[2]-target)[data['masks'][2]]
    require(len(residual)>0 and np.isfinite(residual).all(),'合成有効帯域不足')
    return float(residual.std())


def cascade_cut(profile,rows):
    def response(item):
        return core.db(np.fft.rfft(item['fir'],65536)) if item.get('fir') else 0.
    inputs=[response(profile['input_eq'].get(s,{})) for s in input_design.SIDES]
    return max(float(-np.min(inputs[row['route'].index(1)]+response(profile['outputs'][row['id']])))
               for row in rows)


def path_cuts(profile,rows,rate):
    """Evaluate the complete EQ at each frequency, excluding protection and crossover."""
    grid=np.fft.rfftfreq(65536,1/rate)
    tone=np.zeros_like(grid)
    for b0,b1,b2,a1,a2 in profile.get('shelves',[]):
        tone+=core.db(freqz([b0,b1,b2],[1,a1,a2],worN=grid,fs=rate)[1])

    def eq(item):
        return input_design.realized_eq(item.get('peq',[]),item.get('fir'),rate,grid)

    inputs=[eq(profile.get('input_eq',{}).get(side,{})) for side in input_design.SIDES]
    result={}
    for row in rows:
        key=row['id']
        ip,ih=inputs[row['route'].index(1)]
        op,oh=eq(profile['outputs'][key])
        total=tone+ip+ih+op+oh
        require(np.isfinite(total).all(),'経路別の合算減衰が不正です')
        i=total.argmin()
        result[key]=dict(cut_db=float(-total[i]),hz=float(grid[i]),tone_db=float(tone[i]),
                         peq_db=float(ip[i]+op[i]),fir_db=float(ih[i]+oh[i]))
    return result


def check_path_cuts(before,after,rows,cfg):
    # Preserve existing voicing, but don't use it to deepen an already large cut.
    limit=cfg['hat_workflow']['advanced']['fir_max_total_cut_db']
    a,b=[path_cuts(profile,rows,cfg['sample_rate']) for profile in (before,after)]
    exceeded=[key for key in a if b[key]['cut_db']>max(limit,a[key]['cut_db'])+1e-5]
    return dict(before=a,after=b,limit_db=limit,exceeded=exceeded)


def settings(cfg):
    p = hp.read(POLICY)
    require(p['schema_version']==1,'連携探索の設定版不正')
    rows = model.active_outputs(cfg)
    plan = crossover.search_plans(cfg,rows)[0]
    extra = p['extra_crossovers']
    require(isinstance(extra,list) and 1<=len(extra)<=4,'クロス候補数不正')
    crossover.search_options(cfg,rows,dict(plan,trials=extra))
    steps = p['peq_steps_db']
    require(isinstance(steps,list) and 1<=len(steps)<=4 and steps[0]==0,'PEQ探索範囲不正')
    for v in steps:
        model.number(v,0,1,'PEQ変化幅')
    model.number(p['max_path_change_db'],0,1,'経路の振幅変化')
    model.number(p['max_outer_change_db'],0,.25,'評価帯域外の変化')
    model.number(p['max_seconds'],1,180,'連携探索時間')
    model.number(p['stereo_strength'],.01,1,'左右FIR強度')
    model.number(p['stereo_span'],.001,.1,'中心周波数の調整幅')
    model.number(p['combined_fir_cut_db'],3,4,'FIR合算上限')
    model.number(p['release_full_cut_db'],.1,3,'既存カットの調整基準')
    release=p['fir_release_db']
    require(isinstance(release,list) and 1<=len(release)<=3,'FIR調整数不正')
    for v in release:
        model.number(v,0,.1,'FIR調整幅')
    stereo_refinement.validate(p['stereo_search'])
    rq.validate(p['response_quality'])
    continuous_refinement.validate(p['response_quality']['continuous'])
    edges = p['coverage_edges_hz']
    require(isinstance(edges,list) and 2<=len(edges)<=32 and edges==sorted(set(edges)),'評価帯域不正')
    for v in edges:
        model.number(v,1,24000,'評価周波数')
    return dict(p,plan=plan,fir=optimization.settings()['fir'])


def extension():
    p = hp.read(CONFIG_DIR/'joint_peq.json')
    require(p['schema_version']==1 and type(p['max_filters']) is int and 1<=p['max_filters']<=4,
            '追加PEQの上限不正')
    require(type(p['center_count']) is int and 1<=p['center_count']<=12,'追加PEQ探索数不正')
    for key,lo,hi in [('cuts_db',-1,-.01),('offsets_hz',-1,1)]:
        require(isinstance(p[key],list) and 1<=len(p[key])<=4,'連携探索数不正')
        for value in p[key]:
            model.number(value,lo,hi,key)
    return p


def design_budget(cfg,extra):
    # Keep the stored settings and all gain, Q, headroom and protection limits intact.
    return dict(cfg,peq=dict(cfg['peq'],max_filters=min(cfg['peq']['max_filters']+1,extra['max_filters'])))


def new_peaks(cfg,data,trial,extra):
    # Small cuts on the louder side only. Require a contiguous, reliable neighbourhood.
    l,r,total = data['masks']
    supported = l&r&total&data['mask']
    idx = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(supported,5).all(axis=1))+2
    if not len(idx):
        return
    left,right,_ = spatial.predict(data,trial,0)
    for i in idx[np.linspace(0,len(idx)-1,min(len(idx),extra['center_count']),dtype=int)]:
        gap = np.median((left-right)[i-2:i+3])
        for gain in extra['cuts_db']:
            if abs(gap)>=abs(gain):
                yield int(gap<0),dict(type='PK',gain_db=gain,frequency_hz=float(F[i]),q=max(cfg['peq']['q_values']))


def coverage(data, edges):
    left,right,total = data['masks']
    masks = [total,left&right,data['mask'],data['lmask']]
    return [dict(hz=[lo,hi],counts=[int((m&(F>=lo)&(F<hi)).sum()) for m in masks])
            for lo,hi in zip(edges,edges[1:])]


def eq_options(profile, keys, data, p, cfg):
    """Only retune existing cuts. Move both input sides together."""
    supported = data['masks'][0]&data['masks'][1]
    lo,hi = F[data['mask']][[0,-1]]
    def choices(bank):
        yield bank,0
        for i,peak in enumerate(bank):
            f = peak['frequency_hz']
            if not lo<=f<=hi or not supported[np.argmin(abs(F-f))]:
                continue
            for step in p['peq_steps_db'][1:]:
                for change in (step,-step):
                    gain = peak['gain_db']+change
                    if -cfg['peq']['max_filter_cut_db']<=gain<=0:
                        yield bank[:i]+[dict(peak,gain_db=gain)]+bank[i+1:],change
            break
    inputs = profile['input_eq']
    outputs = profile['outputs']
    sides = input_design.SIDES
    common = [inputs.get(s,{}).get('peq',[]) for s in sides]
    shared = list(choices(common[0])) if common[0]==common[1] else [(None,0)]
    doors = [outputs[k]['peq'] for k in keys[:2]]
    def ratio(bank,old):
        return (input_design.filter_response(bank,None,core.FS)/
                input_design.filter_response(old,None,core.FS))
    for (bank,a),(left,b),(right,c) in product(shared,*(choices(v) for v in doors)):
        if not (a or b or c):
            continue
        eq = {s:dict(v,peq=bank) for s,v in inputs.items()} if a else inputs
        peqs = dict(zip(keys[:2],(left,right)))
        change = np.ones((len(keys),len(F)),complex)
        if a:
            change *= ratio(bank,common[0])
        for j,k in enumerate(keys[:2]):
            change[j] *= ratio(peqs[k],doors[j])
        yield eq,peqs,change,[a,b,c]


def stereo_options(profile,keys,data,h,params,cfg):
    """Retune one existing peak per side, using only repeat 0 and contiguous support."""
    left,right,_=spatial.predict(data,h,0)
    mask=data['mask'] & data['masks'][0] & data['masks'][1]
    banks=[]
    for side,k in enumerate(keys[:2]):
        old=profile['outputs'][k]['peq']
        choices=[(old,1.)]
        for i in range(len(old)-1,-1,-1):
            peak=old[i]
            if peak.get('type')!='PK':
                continue
            eligible=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask,5).all(axis=1))+2
            center=peak['frequency_hz']
            eligible=eligible[data['masks'][2,eligible] & (abs(F[eligible]/center-1)<=params['stereo_span'])]
            if not len(eligible):
                continue
            for j in np.unique(eligible[[0,len(eligible)//2,-1]]):
                f=float(F[j])
                gap=(left-right)[j-2:j+3]*(1-2*side)
                if not (np.all(gap>0) or np.all(gap<0)):
                    continue
                for step in params['peq_steps_db'][:3]:
                    if f==center and not step:
                        continue
                    gain=peak['gain_db']-float(np.sign(gap[2]))*min(step,float(abs(gap).min()))
                    if not -cfg['peq']['max_filter_cut_db']<=gain<0:
                        continue
                    bank=old.copy()
                    bank[i]=dict(peak,frequency_hz=f,gain_db=gain)
                    choices.append((bank,input_design.filter_response([bank[i]],None,core.FS)/
                                    input_design.filter_response([peak],None,core.FS)))
            if len(choices)>1:
                break
        banks.append(choices)
    for (l,a),(r,b) in product(*banks):
        if l==profile["outputs"][keys[0]]["peq"] and r==profile["outputs"][keys[1]]["peq"]:
            continue
        ratio=np.ones_like(h,dtype=complex)
        ratio[0],ratio[1]=a,b
        yield {keys[0]:l,keys[1]:r},ratio


def apply_changes(profile, record):
    for key,bank in record.get('allpass',{}).items():
        profile['outputs'][key]['phase']=bank
    for k,bank in record.get('peqs',{}).items():
        profile['outputs'][k]['peq'] = bank
    for side,bank in record.get('input_peqs',{}).items():
        profile['input_eq'][side]['peq'] = bank
    for k,sections in record.get('sections',{}).items():
        profile['outputs'][k]['crossover'] = sections


def crossover_ratio(rows,profile,spec):
    changes = np.ones((len(rows),len(F)),complex)
    sections = {}
    for i,row in enumerate(rows[:4]):
        key = row['id']
        old = profile['outputs'][key]['crossover']
        new = [dict(spec,type=old[0]['type'])]
        require(not row.get('crossover') or row['crossover']==new,'設定固定のクロス')
        def response(bank):
            sos = crossover.sections(dict(row,crossover=bank),core.FS)
            return sosfreqz(sos,worN=F,fs=core.FS)[1]
        changes[i] = response(new)/response(old)
        sections[key] = new
    return changes,sections


def fir_alternatives(taps,lengths):
    """Keep the main sample aligned. Compare a shorter window and delayed minimum phase."""
    n = 65536
    peak = int(np.argmax(np.abs(taps)))
    spectrum = np.fft.rfft(taps,n)
    cep = np.fft.irfft(np.log(np.maximum(abs(spectrum),1e-12)))
    cep[1:n//2] *= 2
    cep[n//2+1:] = 0
    minimum = np.fft.irfft(np.exp(np.fft.rfft(cep)))
    for size in sorted(set(lengths+[len(taps)])):
        if peak>=size or size>len(taps):
            continue
        for kind in ('minimum','mixed'):
            if kind=='mixed' and size==len(taps):
                continue
            v = np.r_[np.zeros(peak),minimum[:size-peak]] if kind=='minimum' else np.asarray(taps[:size])
            v = v/max(1.,abs(np.fft.rfft(v,n)).max())
            error = float(abs(core.db(np.fft.rfft(v,n))-core.db(spectrum)).max())
            yield (kind,size),v,error


def expand(cfg,rows,profile,data,h,target,base_x,quality,stage,best,summary,params):
    from .slot_refinement import assess
    policy = hp.read(spatial.POLICY)
    limits = summary['limits']
    keys = [r['id'] for r in rows]
    outputs = profile['outputs']
    low = F[data['lmask']]
    base = spatial.metrics(data,h,target,0,policy)
    deadline = time.monotonic()+params['max_seconds']
    info = dict(coverage=coverage(data,params['coverage_edges_hz']),crossovers=[],fir=[],trials=0,
                profiles={},rejected={},seed=best[0] if best else None)
    summary['joint'] = info
    # A joint change may work even if timing alone never passed.
    neutral = dict(family='baseline',sub_samples=0,after=base[0].tolist(),score=0.)
    if not best:
        best = neutral,{},h
    seed,firs,seed_h = best
    fixed = {k:v['fir'] for k,v in outputs.items() if v['fir'] is not None}
    seed_bank = fixed|firs
    envelope = (F<low.min())|(F>F[data['mask']].max())
    def reject(why):
        counts = info['rejected']
        counts[why] = counts.get(why,0)+1
        return why

    # A preliminary winner can seed the next pass even when its summed shape
    # deteriorates. Only a candidate passing both tests may leave this search.
    tuning=params['stereo_search']
    front=stereo_refinement.Frontier(tuning['front_size'])
    quality_policy=params['response_quality']
    ref=rq.Reference(data,h,target,0,quality_policy)
    reference_shape=None
    def retain(item,bank,trial):
        nonlocal reference_shape
        if reference_shape is None:
            reference_shape=stereo_refinement.shape(data,h,target,0,tuning)
        shape=stereo_refinement.shape(data,trial,target,0,tuning)
        if np.any(shape>reference_shape+1e-7):
            return reject('音量差を除いた合成の凹凸または谷')
        item.update(ref.compare(trial))
        if item['weighted_after_db']>ref.spread+1e-7:
            return reject('帯域別の合成誤差')
        item['shape_gain_db']=float(reference_shape[0]-shape[0])
        item['quality_gain']=rq.gains(item,quality_policy,policy)
        # Reward the weakest normalized gain so a narrowly passing axis
        # does not win a near tie solely through a large change on another.
        gains=(base[0]-np.asarray(item['after']))/policy['scales']
        margin=max(0.,float(min(gains[1:].min(),(reference_shape-shape).min())))
        gain=float(np.dot(reference_shape-shape,tuning['sum_weights']))+tuning['balance_weight']*margin
        item.update(sum_spread_before_db=float(reference_shape[0]),sum_spread_after_db=float(shape[0]),
                    sum_tail_before_db=float(reference_shape[1]),sum_tail_after_db=float(shape[1]),
                    joint_score=item['quality_gain']+gain)
        front.include(item,bank,trial)
        rank(item)
        return None

    def consider(record,bank,trial,eq,peqs,ratio,design=cfg):
        nonlocal best
        require(time.monotonic()<deadline,'連携探索時間上限のため中断')
        info['trials'] += 1
        delta = abs(core.db(ratio))
        if not np.isfinite(delta).all() or delta.max()>params['max_path_change_db']+1e-7:
            return reject('経路の振幅変化')
        if delta[:,envelope].max()>params['max_outer_change_db']+1e-7:
            return reject('評価帯域外の変化')
        measured = spatial.metrics(data,trial,target,0,policy)
        score = assess(base,measured,low,base_x,policy,limits)
        if score['reason']:
            return reject(score['reason'])
        if record.get('sections'):
            x = record['sections'][keys[0]][0]['frequency_hz']
            check = assess(base,measured,low,x,policy,limits)
            if check['reason']:
                return reject(check['reason'])
        if np.any(measured[0][:2]>base[0][:2]+1e-7):
            return reject('目標誤差または左右差の悪化')
        if eq is not None:
            try:
                full = {k:peqs.get(k,outputs[k]['peq']) for k in keys}
                for row in rows[:2]:
                    k = row['id']
                    filters.validate_filters(design,k,full[k])
                    if k in bank:
                        advanced.validate_fir(cfg,row,bank[k],full[k])
                        impulse = advanced.impulse_metrics(bank[k],full[k],F,core.FS)
                        if impulse['pre_energy_db']>params['fir']['max_pre_energy_db']:
                            return reject('FIR先行エネルギー')
                input_design.validate_input_eq(design,eq,full,bank)
            except ValueError:
                return reject('入力・出力EQ制約')
        item = dict(record,**score)
        item['max_outer_db'] = float(delta[:,envelope].max())
        reason = retain(item,bank,trial)
        if item['score']>best[0]['score']+policy['min_improvement']:
            best = item,bank,trial
        return reason

    def rank(item):
        a,b,c,d,e = item['after']
        for name,value in [('overall',-item['joint_score']),('image',b+c/30+d),('bass',e),('tone',a)]:
            if name not in info['profiles'] or value<info['profiles'][name]['loss']:
                info['profiles'][name] = dict(loss=value,after=item['after'],family=item['family'],
                                              shift=item['sub_samples'],peq_db=item.get('peq_db',[0,0,0]),
                                              hz=item.get('frequency_hz',base_x))
    if seed is not neutral and np.all(np.asarray(seed['after'][:2])<=base[0][:2]+1e-7):
        retain(seed,seed_bank,seed_h)
    stage('左右差に合わせて既存PEQとFIR位相を同時に比較')
    from .slot_refinement import variants
    stereo = list(stereo_options(profile,keys,data,h,params,cfg))
    info['stereo'] = dict(pairs=len(stereo),tested=0,passed=0)
    if stereo:
        # Re-evaluate even FIRs that would fail without the EQ's phase response.
        phase = dict(limits, strengths=[params['stereo_strength']],
                     delay_weights=limits['delay_weights'][:1])
        for changed,signal,meta in variants(cfg,rows,profile,data,h,phase,quality):
            for peqs,ratio in stereo:
                trial=signal*ratio
                item=dict(meta,sub_samples=0,peqs=peqs,family='joint',stereo=True)
                info['stereo']['tested']+=1
                if not consider(item,fixed|changed,trial,profile['input_eq'],peqs,trial/h):
                    info['stereo']['passed']+=1
    stage('共通入力と左右出力のPEQを比較')
    for eq,peqs,ratio,steps in eq_options(profile,keys,data,params,cfg):
        record = dict(seed,family='joint',peq_db=steps,peqs=peqs,
                      input_peqs={k:v['peq'] for k,v in eq.items() if 'peq' in v})
        consider(record,seed_bank,seed_h*ratio,eq,peqs,seed_h*ratio/h)
    stage('FIRの位相方式と長さを比較')
    winner,bank,trial = best
    eq = {s:dict(v,peq=winner.get('input_peqs',{}).get(s,v.get('peq',[])))
          for s,v in profile['input_eq'].items()}
    peqs = winner.get('peqs',{})
    if all(k in bank for k in keys[:2]):
        choices = [dict((key,(a,err)) for key,a,err in fir_alternatives(bank[k],params['fir']['lengths']))
                   for k in keys[:2]]
        for kind,size in sorted(choices[0].keys()&choices[1].keys()):
            pair = [v[kind,size] for v in choices]
            err = max(x[1] for x in pair)
            row = dict(kind=kind,taps=size,error_db=err)
            info['fir'].append(row)
            if err+winner.get('max_fir_delta_db',0)>limits['max_fir_magnitude_change_db']:
                row['reason'] = 'FIR振幅変化'
                continue
            ratio = trial/h
            changed = bank.copy()
            for i,k in enumerate(keys[:2]):
                changed[k] = pair[i][0].tolist()
                ratio[i] *= (input_design.filter_response([],changed[k],core.FS)/
                             input_design.filter_response([],bank[k],core.FS))
            record = dict(winner,family='joint',fir_type=kind,taps=size,
                          max_fir_delta_db=err+winner.get('max_fir_delta_db',0))
            row['reason'] = consider(record,changed,h*ratio,eq,peqs,ratio)
    stage('クロスとサブの遅延を比較')
    radius = policy['delay_samples'][quality]
    cap = cfg['hat_workflow']['advanced']['timing_max_ms']*core.FS/1000
    delays = [outputs[k]['delay'] for k in keys[2:4]]
    anchor = best
    extra = params.get('extension')
    specs = params['plan']['trials']+params['extra_crossovers']
    if extra:
        current = outputs[keys[0]]['crossover'][0]
        specs += [dict(frequency_hz=base_x+v,family=current['family'],order=current['order'])
                  for v in extra['offsets_hz']]
    for spec in specs:
        x = spec['frequency_hz']
        row = dict(spec,passed=0,tested=0)
        info['crossovers'].append(row)
        span = 2**limits['crossover_half_octaves']
        if not low.min()<=x/span<x*span<=low.max():
            row['reason'] = 'クロス両側の低域測定不足'
            continue
        try:
            change,sections = crossover_ratio(rows,profile,spec)
        except ValueError as exc:
            row['reason'] = str(exc)
            continue
        for current,b,signal in ([anchor] if anchor[0] is seed else [anchor,(seed,seed_bank,seed_h)]):
            for shift in range(max(-min(delays),-radius),radius+1):
                if max(delays)+shift>cap:
                    continue
                ratio = change*(signal/h)
                ratio[2:4] *= np.exp(-2j*np.pi*F*(shift-current['sub_samples'])/core.FS)
                record = dict(current,family='joint',sub_samples=shift,sections=sections,frequency_hz=x)
                row['tested'] += 1
                reason = consider(record,b,h*ratio,None,None,ratio)
                if reason:
                    row['reason'] = reason
                else:
                    row['passed'] += 1
        if row['passed']:
            row.pop('reason',None)
    if extra and cfg['peq']['max_filters']<extra['max_filters']:
        stage('追加PEQの効果を従来の本数と比較')
        design = design_budget(cfg,extra)
        current,bank,signal = best
        eq = {s:dict(v,peq=current.get('input_peqs',{}).get(s,v.get('peq',[])))
              for s,v in profile['input_eq'].items()}
        test = dict(limit=design['peq']['max_filters'],before=current['after'],tested=0,passed=0)
        info['additional'] = test
        for j,peak in new_peaks(cfg,data,signal,extra):
            k = keys[j]
            peqs = current.get('peqs',{}).copy()
            peqs[k] = peqs.get(k,outputs[k]['peq'])+[peak]
            side = input_design.SIDES[j]
            if len(peqs[k])+len(eq.get(side,{}).get('peq',[]))!=test['limit']:
                continue
            ratio = signal/h
            ratio[j] *= input_design.filter_response([peak],None,core.FS)
            record = dict(current,family='joint',peqs=peqs,extra_peak=dict(output=k,**peak))
            test['tested'] += 1
            reason = consider(record,bank,h*ratio,eq,peqs,ratio,design)
            if not reason:
                test['passed'] += 1
    # Combine a bounded phase edit with the selected crossover and delay.
    # Keep the PEQs of the reference too, to avoid using gain alone to win.
    stage('合成の凹凸と入出力FIRの合算減衰を確認')
    choice=best[0]
    x=choice.get('frequency_hz',base_x)
    sections=choice.get('sections',{})
    change=np.ones_like(h)
    if sections:
        spec=sections[keys[0]][0]
        change,_=crossover_ratio(rows,profile,{k:v for k,v in spec.items() if k!='type'})
    change[2:4]*=np.exp(-2j*np.pi*F*choice['sub_samples']/core.FS)
    design=slot_budget(cfg,params['combined_fir_cut_db'])
    info['combined_fir_cut_db']=design['hat_workflow']['advanced'].get('combined_fir_cut_db',
        design['hat_workflow']['advanced']['fir_max_cut_db'])
    if all(k in fixed for k in keys[:2]):
        phase=dict(limits,delay_weights=limits['delay_weights'][:1],
                   release_db=[0.,*params['fir_release_db']],full_cut_db=params['release_full_cut_db'])
        options=[(profile['input_eq'],np.ones_like(h),0.)]
        for inputs,_,ratio,steps in eq_options(profile,keys,data,params,cfg):
            if not any(steps[1:]) and steps[0]>0:
                options.append((inputs,ratio,steps[0]))
        for changed,signal,meta in variants(cfg,rows,profile,data,h,phase,quality):
            if not changed:
                continue
            for inputs,ratio,step in options:
                trial=signal*ratio*change
                item=dict(meta,family='joint',sub_samples=choice['sub_samples'],frequency_hz=x,
                          sections=sections,peq_db=[step,0,0],
                          input_peqs={k:v['peq'] for k,v in inputs.items() if 'peq' in v})
                consider(item,fixed|changed,trial,inputs,{},trial/h,design)
    stereo_refinement.explore(cfg,rows,profile,data,h,target,base,base_x,policy,limits,
                              params,quality,deadline,consider,info,stage)
    # Refine several different compromises, always relative to the original PEQs.
    # This prevents an early gain choice from blocking a better phase solution.
    stage('複数候補の合成応答と左右バランスを再評価')
    initial=[row for row in front.entries if 'sub_pair' in row[1]][:tuning['refine_count']]
    fine=dict(params,peq_steps_db=[0,*tuning['fine_peq_db']])
    info['fine_peq_trials']=0
    if initial:
        for eq,peqs,ratio,steps in eq_options(profile,keys,data,fine,cfg):
            if steps[0]<0 or (0<steps[0]<max(tuning['fine_peq_db'])):
                continue
            for _,record,bank,signal in initial:
                trial=signal*ratio
                candidate=dict(record,peq_db=steps,peqs=peqs,
                               input_peqs={k:v['peq'] for k,v in eq.items() if 'peq' in v})
                info['fine_peq_trials']+=1
                consider(candidate,fixed|bank,trial,eq,peqs,trial/h)
    continuous_refinement.explore(cfg,rows,profile,data,h,target,base_x,policy,limits,params,
                                  quality,deadline,consider,info,stage,ref)
    info['frontier']=front.summary()
    best=front.best()
    if 'additional' in info:
        info['additional']['used']=bool(best and 'extra_peak' in best[0])
    summary['trials'] += info['trials']
    if best is None:
        return None
    if best[0]['family']=='joint':
        summary['families']['joint'] = best[0]
    return best
