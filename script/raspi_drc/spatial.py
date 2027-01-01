"""Compile compatible archived sessions locally. No device access, no interpolation."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from . import (crossover, development_baseline, group_search, hat_profile as hp, input_design,
               measurement_model as mm, model, robust_search)
from .measurement import output_plan, ranges
from .numerics import core
from .paths import CONFIG_DIR, RUNS_DIR

F = core.GRID
INDEX = RUNS_DIR/'references'/'spatial-index.json'
SEATS = ('center', 'left', 'right')
POLICY = CONFIG_DIR/'spatial_search.json'


def check(ok, message='測定条件・共通時間基準を照合できません'):
    if not ok:
        raise ValueError(message)


def branches(cfg):
    """Canonical archive order: main L/R, bass L/R, then other L/R pairs."""
    rows = model.active_outputs(cfg)
    plan = crossover.search_plans(cfg,rows)[0]
    def pair(ids):
        selected = [r for r in rows if r['id'] in ids]
        selected.sort(key=lambda r:r['route'][1])
        check([r['route'] for r in selected]==[[1,0],[0,1]],'クロス対象の左右割当不一致')
        return selected
    order = pair(plan['high_outputs'])+pair(plan['low_outputs'])
    remaining = [r for r in rows if r not in order]
    left,right = [[r for r in remaining if r['route']==side] for side in ([1,0],[0,1])]
    check(len(left)==len(right) and len(left)+len(right)==len(remaining),'追加出力の左右割当不一致')
    return order+[r for lr in zip(left,right) for r in lr]


def groups(count):
    check(4<=count<=8 and count%2==0,'左右ペアの出力数不正')
    return list(range(0,count,2)),list(range(1,count,2)),list(range(count))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def compatible(cfg, saved):
    # Source switching and a tighter final ceiling are allowed. De-embed
    # the measured linear electrical path independently on every branch.
    def normalized(c):
        return [{k:v for k,v in row.items() if k!='cap_dbfs'} for row in c['outputs']]
    check(cfg['sample_rate']==saved['sample_rate']==core.FS and normalized(cfg)==normalized(saved))
    check({k:v for k,v in saved.items() if k not in ('outputs','source')}==
          {k:v for k,v in cfg.items() if k not in ('outputs','source')})


def pair(files, policy, registered=None, reference='out1'):
    signals, masks = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z['frequency'], F) and z['sample_rate']==core.FS
                  and str(z['phase_reference'])=='common_reference' and str(z['reference_id'])==reference)
            e = z['electrical_real']+1j*z['electrical_imag']
            h = z['transfer_real']+1j*z['transfer_imag']
            mask = (z['valid'] & z['phase_valid'] & (abs(e)>1e-5)
                    & (z['band_snr_db'] >= max(policy['min_snr_db'],float(z['band_snr_threshold_db'])))
                    & (360*F*z['timing_uncertainty_samples']/core.FS<=policy['max_phase_repeat_deg']))
            check(np.isfinite(h).all() and np.isfinite(e).all())
            signals.append(np.divide(h,e,out=np.zeros_like(h),where=mask))
            masks.append(mask)
    if registered is not None:
        signals = registered
    a,b = signals
    ok = (masks[0]&masks[1] & (abs(np.angle(a*b.conj(),deg=True))<=policy['max_phase_repeat_deg'])
          & (abs(core.db(a)-core.db(b))<=policy['max_repeat_db']))
    return np.array(signals),ok


def low_archive(path, cfg, policy):
    signals, sources = [], []
    lo,hi = policy['low_hz']
    mask = (F>=lo)&(F<=hi)
    with zipfile.ZipFile(path) as z:
        index = json.loads(z.read('index.json'))
        rows = branches(cfg)
        check(len(index)==len(SEATS)*len(rows))
        for seat in SEATS:
            for row in rows:
                key = row['id']
                item, = [v for v in index if v['position']==seat and v['output']==key]
                check(item['speaker']==row['name'])
                source = item['run']
                saved = json.loads(z.read('conditions/'+source+'.json'))
                check(saved['settings_hash']==item['settings_hash']==model.fingerprint(saved['config']))
                compatible(cfg,saved['config'])
                sources.append(source)
                a,m = pair([io.BytesIO(z.read(f'{seat}/{key}/A-{i}.npz')) for i in (1,2)],policy,reference=rows[0]['id'])
                signals.append(a)
                mask &= m
    check(mask.sum()>=30,'3点の共通低域が不足しています')
    return np.array(signals).reshape(len(SEATS),len(rows),2,-1)[...,mask],mask,sorted(set(sources))


def compile_library(primary, center, doors, archive, expected):
    """Opt-in local import of independently identified recordings, never a Web path."""
    cfg = model.load()
    p = hp.read(POLICY)
    check(sha(archive)==expected,'低域アーカイブの照合失敗')
    baseline, source, door = map(hp.directory,(primary,center,doors))
    design = development_baseline.offline_config(cfg,baseline)
    rows = branches(design)
    ids_ordered = [r['id'] for r in rows]
    check(ids_ordered==[r['id'] for r in branches(cfg)])
    for folder in (source,door,baseline):
        conditions = hp.read(folder/'conditions.json')
        check(model.fingerprint(conditions['config'])==conditions['settings_hash'])
        compatible(cfg,conditions['config'])
        check(hp.read(folder/'report.json').get('simulated') is False)
    low,lmask,ids = low_archive(archive,cfg,p)
    _,h,groups,_,_ = group_search.model(source,design,hp.read(source/'report.json'),branch_ids=ids_ordered)
    direct = input_design.read_group_measurements(source,design,['driver_center'],{})
    ref = np.array([direct['driver_center',k]['response_db'] for k in group_search.NAMES])
    root = source/'initial-positions/driver_center/shared-reference'
    e = np.array([mm.electrical_response(hp.read(root/r['id']/'configuration.json'),r['physical_channel'])
                  for r in rows])
    transfer = np.divide(h,e[:,None],out=np.zeros_like(h),where=abs(e[:,None])>1e-5)
    masks = np.array([g[1] for g in groups])
    mid = (F>=500)&(F<=2000)
    check(all((m&mid).sum()>10 for m in masks))
    anchors = np.array([np.median(y[0,m&mid]) for y,m in zip(ref,masks)])
    anchors[:2] = anchors[:2].mean()
    lo,hi = p['doors_hz']
    mask = (F>=lo)&(F<=hi)
    extra = []
    for j,row in enumerate(rows[:2]):
        for folder in (door,source):
            branch = folder/'initial-positions/driver_center/shared-reference'/row['id']
            a,m = pair([branch/f'A-{i}.npz' for i in (1,2)],p, transfer[j] if folder==source else None,rows[0]['id'])
            mask &= m
            if folder==door:
                extra.append(a)
    relative = np.array([extra[0]*extra[1].conj(),transfer[0]*transfer[1].conj()])
    mask &= np.all(abs(relative)>0,axis=(0,1))
    robust_search.phase_errors(F,relative,mask,(lo,hi),10)
    INDEX.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(dir=INDEX.parent, suffix='.npz') as tmp:
        np.savez_compressed(tmp, branch_ids=ids_ordered,low=low,lmask=lmask,transfer=transfer,e=e,
            ref=ref-anchors[:,None,None],masks=masks,relative=relative,mask=mask)
        tmp.flush()
        key = sha(Path(tmp.name))
        Path(tmp.name).replace(INDEX.parent/(key+'.npz'))
    info = dict(primary=primary, center=center, doors=doors, low_sources=ids, archive=expected,
                revision=model.fingerprint(cfg),policy=sha(POLICY),key=key,
                low_ranges=ranges(lmask),low_count=int(lmask.sum()),door_ranges=ranges(mask),
                door_count=int(mask.sum()),sum_ranges=ranges(masks[2]))
    model.atomic_json(INDEX,info)
    return info


def catalog(cfg):
    if INDEX.is_file():
        info = hp.read(INDEX)
        if (info['revision']==model.fingerprint(cfg) and info['policy']==sha(POLICY)
                and (INDEX.parent/(info['key']+'.npz')).is_file()):
            return info
    return None


def load(cfg, source, key):
    info = catalog(cfg)
    check(info and info['primary']==source and info['key']==key, '統合データまたは設定が変わりました')
    path = INDEX.parent/(info['key']+'.npz')
    check(sha(path)==key,'統合データの整合性不良')
    with np.load(path,allow_pickle=False) as z:
        data = dict(z)
    rows = branches(cfg)
    if 'branch_ids' in data:
        check(data['branch_ids'].tolist()==[r['id'] for r in rows],'測定出力の順序が不一致です')
    else:
        check(rows==output_plan(cfg) and [r['physical_channel'] for r in rows]==[1,2,3,4],
              '旧測定の出力割当が異なります')
    check(data['transfer'].shape==(len(rows),2,len(F)) and
          data['low'].shape==(len(SEATS),len(rows),2,int(data['lmask'].sum())),'測定経路数不一致')
    return data


def response(native, cfg):
    inputs = cfg['input_channels'] if cfg['source']=='rca' else [1,2]
    paths = [mm.pipeline_responses(native,i,F) for i in inputs]
    h = np.array([paths[i%2][r['physical_channel']-1] for i,r in enumerate(branches(cfg))])
    check(np.isfinite(h).all() and np.all(abs(h).max(axis=1)>0),'比較対象の入力経路が異なります')
    return h


def predict(data, h, repeat):
    raw = data['transfer'][:,repeat]
    values = []
    for group,ids in enumerate(groups(len(h))):
        def summed(t):
            return core.db((raw[ids]*t[ids]).sum(axis=0))
        values.append(data['ref'][group,repeat]+summed(h)-summed(data['e']))
    return np.array(values)


def metrics(data,h,target,repeat,policy):
    left,right,total = predict(data,h,repeat)
    l,r,both = data['masks']
    phase,delay = robust_search.phase_errors(F,data['relative'][:,repeat]*h[0]*h[1].conj(),
                                            data['mask'],policy['doors_hz'],10)
    low = data['low'][:,:,repeat]*h[:,data['lmask']]
    sides = (low[:,:2]*low[:,2:4].conj())
    bass = core.db(low.sum(axis=1))
    # Never average complex responses across different microphone positions.
    angle = np.sqrt(np.mean(np.angle(sides,deg=True)**2,axis=(1,2)))
    score = np.array([core.rms((total-target)[both]),core.rms((left-right)[l&r]),
                      phase.mean(),delay.mean(),angle.mean()])
    return score, np.r_[phase,delay,angle],bass


def improvement(base,new,p):
    a,t,b = base
    x,v,y = new
    # Both independent centre recordings and each seat must agree.
    if (np.any(v>t+1e-7) or np.any(x[:2]>a[:2]+p['max_sum_regression_db'])
            or np.max(abs(y-b))>p['max_bass_delta_db']):
        return -np.inf
    return float(np.dot((a-x)/p['scales'],p['weights']))


def search(data, cfg, candidates, delays, quality):
    """Rank using repeat one; allow only the frozen winner to see repeat two."""
    p = hp.read(POLICY)
    target = core.target(cfg)
    original = candidates[0][1]
    base = metrics(data,original,target,0,p)
    winner = None
    best = p['min_improvement']
    radius = p['delay_samples'][quality]
    maximum = cfg['hat_workflow']['advanced']['timing_max_ms']*core.FS/1000
    keys = [r['id'] for r in branches(cfg)]
    count = 0
    for option,h in candidates:
        for i in range(-radius,radius+1):
            # Includes a common shift of the subs relative to the door pair.
            for sub in sorted({(0,0),(i,i),(0,i),(-radius,-radius),(radius,radius),(1,i+1),(-1,i-1)}):
                added = np.array([0,i,*sub]+[0]*(len(keys)-4))
                added -= added.min()
                trial = {k:int(delays.get(k,0)+n) for k,n in zip(keys,added)}
                if max(trial.values())>maximum:
                    continue
                changed = h*np.exp(-2j*np.pi*F*added[:,None]/core.FS)
                score = improvement(base,metrics(data,changed,target,0,p),p)
                count += 1
                if score>best:
                    winner = option,trial,changed
                    best = score
    if winner:
        opt,d,h = winner
        gain = improvement(metrics(data,original,target,1,p),metrics(data,h,target,1,p),p)
        if gain>p['min_improvement']:
            return opt,d,h,count,'confirmed'
        reason = 'holdout'
    else:
        reason = 'no_gain'
    return candidates[0][0],delays,original,count,reason


def electrical_summary(native,cfg):
    """Full routed linear impulse, including all latency, without limiter action."""
    x = np.zeros((core.FS//2,native['devices']['capture']['channels']))
    inputs = cfg['input_channels'] if cfg['source']=='rca' else [1,2]
    x[0,np.array(inputs)-1] = 1
    ir = mm.render_linear(native,x)[:,[r['physical_channel']-1 for r in branches(cfg)]]
    check(np.isfinite(ir).all() and (abs(ir).max(axis=0)>0).all())
    return dict(peak_ms=(np.argmax(abs(ir),axis=0)*1000/core.FS).tolist(),
                linear_bound_db=core.db(abs(ir).sum(axis=0)).tolist())


def compare(data,cfg,native,slots):
    p = hp.read(POLICY)
    target = core.target(cfg)
    mask = data['masks'][2]
    def curve(y):
        return [round(float(v),3) if ok else None for v,ok in zip(y,mask)]
    def row(label,h):
        score,details,_ = metrics(data,h,target,1,p)
        total = predict(data,h,1)[2]
        residual = (total-target)[mask]
        return dict(label=label,values=score.tolist(),seat_phase=details[-3:].tolist(),
                    mean_db=float(residual.mean()),spread_db=float(residual.std()),db=curve(total))
    base = row('補正前・実測',data['e'])
    items = [base,row('新候補・予測',response(native,cfg))]
    items[1]['electrical'] = electrical_summary(native,cfg)
    skipped = []
    for key,entry in slots.items():
        if not entry:
            continue
        try:
            folder = hp.directory(entry['id'])
            manifest = hp.read(folder/'manifest.json')
            if manifest.get('source')!=cfg['source']:
                from .slot_refinement import reference
                pin,n = reference(cfg,int(key))
                check(pin['entry_hash']==model.fingerprint(entry),'保存スロットが変更されました')
            else:
                _,n = hp.slot_candidate(folder,entry,cfg)
                hp.check_slot_path(cfg,manifest,n)
            item = row('スロット '+key+'・予測',response(n,cfg))
            item.update(name=entry['name'],entry=entry['id'],electrical=electrical_summary(n,cfg))
            items.append(item)
        except (KeyError,ValueError,OSError,IndexError):
            skipped.append(key)
    return dict(frequency=F.tolist(),target=target.tolist(),items=items,skipped=skipped,
                common_points=int(mask.sum()),above_2k=int((mask&(F>=2000)).sum()))


def phase_bank(data,cfg,filters,firs,h):
    """Symmetric opposite phase adjustments, only within supported intervals."""
    from scipy.ndimage import gaussian_filter1d
    from . import advanced, optimization
    rows = branches(cfg)
    if not all(r['id'] in firs and len(firs[r['id']])<=1024 for r in rows):
        return
    grid = np.fft.rfftfreq(65536,1/core.FS)
    u = data['relative'][:,0]*h[0]*h[1].conj()
    consensus = np.exp(1j*np.angle(u)).sum(axis=0)
    support = data['mask'] & (abs(consensus)>1)
    for width in (0,3,8,-1,-2):
        phase = np.zeros_like(grid)
        for lo,hi in ranges(support):
            keep = (F>=lo)&(F<=hi)
            if keep.sum()<21:
                continue
            phi = np.unwrap(np.angle(consensus[keep]))
            phi -= 2*np.pi*round(np.median(phi)/(2*np.pi))
            if width<0:
                # Penalize phase slopes over the same window used by phase_errors.
                slope = phi[20:]-phi[:-20]
                grad = np.zeros_like(phi)
                grad[20:] += slope
                grad[:-20] -= slope
                phi = gaussian_filter1d(np.sin(phi)+grad*(-width)*.15,2)
            else:
                phi = gaussian_filter1d(phi,width) if width else gaussian_filter1d(np.sin(phi),2)
            ramp = np.minimum(1,np.minimum(np.arange(len(phi)),np.arange(len(phi))[::-1])/10)
            phase += np.interp(grid,F[keep],phi*np.sin(np.pi*ramp/2)**2,left=0,right=0)
        if not phase.any():
            continue
        for amount in (0.08,0.2,0.4,0.6):
            latency = 960
            taps = {}
            for j,row in enumerate(rows):
                k = row['id']
                if j<2:
                    spectrum = np.fft.rfft(firs[k],65536)*np.exp((2*j-1)*.5j*phase*amount)
                    a = np.roll(np.fft.irfft(spectrum),latency)[:2048]
                    w = np.sin(np.linspace(0,np.pi/2,128))**2
                    a[:128] *= w
                    a[-128:] *= w[::-1]
                    a /= max(1,abs(np.fft.rfft(a,65536)).max())
                else:
                    a = np.pad(firs[k],(latency,2048-latency-len(firs[k])))
                try:
                    advanced.validate_fir(cfg,row,a,filters[k])
                except ValueError:
                    break
                stats = advanced.impulse_metrics(a,filters[k],F,core.FS)
                if stats['pre_energy_db']>optimization.settings()['fir']['max_pre_energy_db']:
                    break
                taps[k] = a.tolist()
            else:
                yield taps


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    for field in ('primary','center','doors','archive','sha256'):
        parser.add_argument(field)
    args = parser.parse_args()
    print(compile_library(args.primary,args.center,args.doors,Path(args.archive),args.sha256))
