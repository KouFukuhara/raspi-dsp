"""Saved measurements -> robust refinement -> file-only electrical verification."""
from copy import deepcopy
from datetime import date
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

import numpy as np
from scipy.io import wavfile

from . import (advanced, camilla, combined, development_baseline, diagnostics, four_branch,
               hat_profile as hp, input_design, measurement_model as mm, model, optimization,
               parallel_input, robust_search, spatial, crossover, virtual_design)
from .measurement import output_plan
from .numerics import core
from .paths import RUNS_DIR

ROOT = RUNS_DIR/'web_design'
read, write, digest = hp.read, model.atomic_json, model.fingerprint


def require(ok, message):
    if not ok:
        raise ValueError(message)


def refine(config, measured, mode, coherent, batches=24, progress=None):
    """Joint PEQ/FIR depth search on the training repeats with a single held-out check."""
    rows = output_plan(config)
    ids = measured.outputs
    freq = core.GRID
    outputs = mode['outputs']
    groups = four_branch.group_data(config, coherent, measured.positions)
    valid = np.all(measured.valid, axis=2)
    errors = []
    for j, row in enumerate(rows):
        key = row['id']
        if key in outputs:
            valid[:, j] &= np.isin(freq, outputs[key]['frequency_hz'])
        else:
            lo, hi = row['correction_hz']
            valid[:, j] &= (freq >= lo) & (freq <= hi)
        require(np.all(valid[:, j].sum(axis=1) > 0), '有効な帯域が不足しています')
        data = measured.magnitude[:, j]
        anchor = np.array([core.errors(y[:-1].mean(axis=0)[None], mask, config)[1][0]
                           for y, mask in zip(data, valid[:, j])])
        errors.append(data-anchor[:, None, None]-core.target(config))
    errors = np.stack(errors, axis=1)
    pairs = [(j, k, valid[:, j] & valid[:, k]) for j, a in enumerate(rows)
             for k, b in enumerate(rows) if a['route']==[1,0] and b['route']==[0,1]
             and a['protection_hz']==b['protection_hz'] and (valid[:, j]&valid[:, k]).any(axis=1).all()]
    def rms(v, mask):
        return np.sqrt(np.sum(np.where(mask, v*v, 0), axis=-1)/mask.sum(axis=-1))

    def metrics(response, test):
        db = core.db(response)
        data = errors[:, :, -1] if test else errors[:, :, :-1].mean(axis=2)
        corrected = data + db
        terms = list(rms(corrected, valid).T)
        for j, k, mask in pairs:
            # A shared level reference is necessary for actual left/right balance.
            raw = measured.magnitude
            diff = raw[:, j]-raw[:, k]
            diff = diff[:, -1] if test else diff[:, :-1].mean(axis=1)
            terms.append(rms(diff+db[j]-db[k], mask))
        return np.array(terms).T

    params = [(key, i) for key in ids for i in range(len(mode['filters'][key]))]
    # Linear/mixed phase taps have explicit latency compensation. Never blend
    # them with a zero-delay impulse. Cache FIR responses across proposals.
    blend = [k for k in mode['firs'] if mode['branch_modes'][k] in ('fir', 'hybrid')]
    fixed = {k:input_design.filter_response([], fir, config['sample_rate'])
             for k, fir in mode['firs'].items()}
    dimensions = len(params)+len(blend)

    def candidate(v):
        filters = deepcopy(mode['filters'])
        for (key, i), value in zip(params, v):
            eq = filters[key][i]
            eq['gain_db'] *= 1-.4*abs(float(value))
        h = np.stack([input_design.filter_response(filters[k], None, config['sample_rate'])
                      for k in ids])
        mix = dict(zip(blend, .4*np.abs(v[len(params):])))
        for j, row in enumerate(rows):
            key = row['id']
            if key in fixed:
                amount = mix.get(key, 0.)
                h[j] *= (1-amount)*fixed[key]+amount
            h[j] *= np.exp(-2j*np.pi*freq*mode.get('delays', {}).get(key, 0)/config['sample_rate'])
            if mode.get('polarities', {}).get(key, row.get('polarity', 1)) != row.get('polarity', 1):
                h[j] *= -1
        return filters, h, mix

    original = candidate(np.zeros(dimensions))[1]
    policy = optimization.settings()['joint']
    def scorer(test):
        base = metrics(original, test)
        weights = [1.]*len(ids)+[2.]*len(pairs)
        limits = [.035]*len(ids)+[.01]*len(pairs)
        def evaluate(batch):
            result = []
            for v in batch:
                _, h, _ = candidate(v)
                scores = four_branch.score_groups(groups, h, test)
                values = metrics(h, test)
                if scores is None or any(s['gain_db'] < 0 for s in scores) or any(
                    np.mean(outputs[k]['validation_before_db']-values[:, j]) < config['quality']['improvement_db']
                    for j, k in enumerate(ids) if test and k in outputs):
                    result.append(np.inf)
                else:
                    result.append(robust_search.loss(values[None], base, weights, np.ones(len(weights)),
                                                     limits, policy['worst_position_weight'])[0])
            return np.array(result)
        return evaluate
    final, filters, firs = original, mode['filters'], deepcopy(mode['firs'])
    if dimensions:
        train = scorer(False)
        trials = []
        for seed in (3,17):
            trials.append(robust_search.refine(train, dimensions, seed=seed, batches=batches, batch_size=12))
            if progress:
                progress(len(trials)*batches*12,2*batches*12)
        winner = min(trials,key=lambda trial:trial.loss)
        confirmed = robust_search.confirm(winner, scorer(True))
        filters, final, mix = candidate(confirmed.parameters)
        for k, amount in mix.items():
            taps = np.asarray(firs[k])*(1-amount)
            taps[0] += amount
            firs[k] = taps.tolist()
    for j, row in enumerate(rows):
        key = row['id']
        if key in firs:
            advanced.validate_fir(config, row, firs[key], filters[key])
            stats = advanced.impulse_metrics(firs[key], filters[key], freq, config['sample_rate'])
            require(stats['pre_energy_db'] <= optimization.settings()['fir']['max_pre_energy_db'],
                    'FIRの先行エネルギーが上限を超えました')
    before = metrics(np.ones_like(final), True)
    after = metrics(final, True)
    return filters, firs, dict(positions=measured.positions, phase=bool(mode.get('timing_verification_required')),
                         modes=mode.get('branch_modes', {}), trials=batches*24 if dimensions else 0,
                         refined=filters != mode['filters'] or digest(firs)!=digest(mode['firs']), outputs=ids,
                         before=before[:, :len(ids)].mean(axis=0).tolist(),
                         after=after[:, :len(ids)].mean(axis=0).tolist())


def line_recordings():
    found = {}
    for summary in sorted((RUNS_DIR/'hat_measurement').glob('*/diagnostic-summary.json'),
                          key=lambda p:p.stat().st_mtime, reverse=True):
        item = read(summary)
        key = item.get('output')
        if item.get('mode')!='loopback' or key not in diagnostics.LOOPBACK_PORTS or key in found:
            continue
        folder = hp.directory(summary.parent.name)
        report = read(folder/'report.json')
        diag = report.get('diagnostics', {})
        port = diagnostics.LOOPBACK_PORTS[key]
        if not (report.get('complete') and report.get('diagnostic_only') and diag.get('output')==key
                and diag.get('input_channel')==port and diag.get('mode')=='loopback'
                and diag.get('levels') and diag['levels'][0].get('valid')):
            continue
        wav = folder/'level-response-1-1-recording.wav'
        if not wav.is_file():
            continue
        route = read(folder/'diagnostic-configuration.json')['mixers']['routing']['mapping']
        if [r['dest']+1 for r in route if not r['mute']] != [port]:
            continue
        found[key] = (port, wav)
    require(len(found)==2, '有効な保存電気測定（OUT 7・8 → IN 7・8）が必要です')
    return sorted(found.values())


def verify(config, native, manifest):
    hp.check_slot_path(config, manifest, native)
    camilla.check_configuration(native)
    devices = native['devices']
    channels = devices['capture']['channels']
    signals = []
    lines = line_recordings()
    for port, path in lines:
        fs, data = wavfile.read(path, mmap=True)
        require(fs==config['sample_rate'] and data.ndim==2 and data.shape[1]>=port and
                data.dtype==np.int32 and 0<len(data)<=fs*30, '電気測定波形の形式不一致')
        signal = data[:, port-1].astype(float)/2**31
        require(0<np.max(abs(signal))<.999 and
                np.argmax(np.mean(data[::16].astype(float)**2, axis=0))==port-1, '電気測定入力不正')
        signals.append(signal)
    frames = max(map(len, signals))+fs//2
    size = devices['chunksize']
    frames = ((frames+size-1)//size)*size
    rows = [r for r in manifest['outputs'] if not r['muted']]
    active = [r['physical_channel']-1 for r in rows]
    limits = 10**(np.array([r['cap_dbfs'] for r in rows])/20)
    results = []
    with tempfile.TemporaryDirectory(dir='/dev/shm') as folder:
        folder = Path(folder)
        test = deepcopy(native)
        test['devices'].update(enable_rate_adjust=False,
            capture=dict(type='RawFile', channels=channels, filename=str(folder/'in'), format='F64_LE'),
            playback=dict(type='File', channels=config['physical_outputs'], filename=str(folder/'out'), format='F64_LE'))
        write(folder/'config.json', test)
        inputs = [config['input_channels'] if config['source']=='rca' else [1,2]]
        if 'parallel_rca' in manifest:
            inputs.append(manifest['parallel_rca']['profile']['inputs'])
        for pair in inputs+[None]:
            x = np.zeros((frames if pair else 64*size, channels))
            if pair:
                for ch, signal in zip(pair, signals):
                    x[:len(signal),ch-1] = signal
            else:
                x[:,np.array(inputs).flatten()-1] = np.random.default_rng(45).uniform(-.99,.99,(len(x),2*len(inputs)))
            x.astype('<f8').tofile(folder/'in')
            subprocess.run(['camilladsp','-l','error','-g','0',str(folder/'config.json')],
                           check=True, timeout=45, cwd=folder)
            y = np.fromfile(folder/'out', dtype='<f8').reshape(len(x), config['physical_outputs'])
            peak = np.max(abs(y[:, active]), axis=0)
            require(np.all(np.isfinite(y)) and not np.delete(y, active, axis=1).any()
                    and np.all(peak<=limits+1e-7), '電気検証で上限または未使用出力が不正です')
            if pair:
                error = float(abs(mm.render_linear(native, x)-y).max())
                require(error<1e-8 and np.all(peak>0), '電気検証で信号経路が一致しません')
                results.append(error)
    return dict(lines=[p.parent.name for _,p in lines], max_error=max(results), stress=True)


def refine_slot(folder, request, original, data, stage):
    from . import slot_refinement
    stage('基準スロットと保存測定を照合')
    result, summary = slot_refinement.design(original,request,data,stage)
    if result is None:
        reason = summary.get('confirmation',{}).get('reason') or '改善条件を満たす候補なし'
        stage('現行維持 · '+reason, retained=True, summary=summary)
        return
    native,manifest,report = result
    stage('保存電気波形でCamillaDSPを検証')
    summary['electrical'] = verify(original,native,manifest)
    slot_refinement.check_reference(original,request)
    comparison = spatial.compare(data,dict(original,target_points=request['target']),native,hp.slots())
    comparison['reference_id'] = request['reference']['id']
    write(folder/'comparison.json',comparison)
    summary['comparison_hash'] = digest(comparison)
    report['verification'] = summary
    files = dict(candidate=native,manifest=manifest,report=report)
    for name,value in files.items():
        write(folder/(name+'.json'),value)
    stage('基準比較・電気検証合格・未適用',verified=True,summary=summary,hash=digest(files))


def run(folder):
    request = read(folder/'request.json')
    started = time.time()
    def stage(text, **data):
        write(folder/'status.json', dict(stage=text, started=started,elapsed=round(time.time()-started), **data))
    try:
        with hp.hardware_lock(), tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
            original = model.load()
            if request.get('reference'):
                from . import slot_refinement
                original = slot_refinement.design_config(original)
            require(digest(original)==request['revision'], '設定が変更されました')
            source = hp.directory(request['id'])
            require(read(source/'report.json').get('simulated') is False, '実測データが必要です')
            if request.get('reference'):
                require(not hp.pending() and not (RUNS_DIR/'usb_filter_trials'/'active.json').exists(),
                        '試聴中の候補を先に復元してください')
                data = spatial.load(original,source.name,request['spatial'])
                return refine_slot(folder,request,original,data,stage)
            cfg = development_baseline.offline_config(original, source)
            cfg['target_points'] = request['target']
            quality = request.get('quality','normal')
            supplement = request.get('spatial')
            data = spatial.load(original, source.name, supplement) if supplement else None
            stage('保存測定の解析・独立フィルター探索')
            result = virtual_design.from_run(source,cfg,settings_hash=digest(original),
                                             independent=True,destination=Path(tmp)/'analysis')
            require(result['selected']=='independent','独立反復で合格する候補がありません')
            mode = result['modes']['independent']
            stage('左右差と反復誤差の最適化')
            measured = mm.load_model(source,cfg,settings_hash=digest(original))
            filters, firs, summary = refine(cfg, measured, mode, mm.validate_coherent_model(source,cfg,measured.positions),
                hp.read(spatial.POLICY)['batches'][quality],lambda done,total: stage(f'PEQ・FIR 探索 {done} / {total} 案'))
            cfg = four_branch.timed_config(cfg, mode.get('polarities',{}))
            for row in output_plan(cfg):
                row['cap_dbfs'] = min(row['cap_dbfs'], -5)
            device = cfg['hat_workflow']['playback_device']
            capture = device if cfg['source']=='rca' else cfg['hat_workflow']['airplay_capture_device']
            delays = mode.get('delays') or {}
            def render(option,d,taps):
                n,m = combined.unity_playback(*camilla.protected_preview(option,capture,device,
                    filters=filters,firs=taps,delays=d))
                m.update(settings_hash=digest(original),provisional=True)
                return parallel_input.playback(original,n,m)
            native,manifest = render(cfg,delays,firs)
            summary['quality'] = quality
            if data is not None:
                stage('3地点の低域と中央の位相・群遅延を照合')
                choices = [((cfg,firs),spatial.response(native,cfg))]
                opts = crossover.search_options(cfg,output_plan(cfg))
                for trial in opts['trials']:
                    if trial['family']!='linkwitz_riley' or trial['order']!=4 or not 68<=trial['frequency_hz']<=135:
                        continue
                    alt = crossover.candidate_config(cfg,trial,opts)
                    if alt!=cfg:
                        try:
                            candidate,_ = render(alt,delays,firs)
                        except ValueError:
                            continue
                        choices.append(((alt,firs),spatial.response(candidate,alt)))
                if quality!='quick':
                    for bank in spatial.phase_bank(data,cfg,filters,firs,choices[0][1]):
                        try:
                            variant,_ = render(cfg,delays,bank)
                        except ValueError:
                            continue
                        choices.append(((cfg,bank),spatial.response(variant,cfg)))
                stage(f'位相・遅延・クロスオーバーの探索（{len(choices)} 構成）')
                (cfg,selected),delays,expected,count,reason = spatial.search(data,cfg,choices,delays,quality)
                summary['mixed_phase'] = selected is not firs
                firs = selected
                native,manifest = render(cfg,delays,firs)
                require(np.allclose(spatial.response(native,cfg),expected,rtol=1e-6,atol=1e-8),'探索と実装の伝達関数が異なります')
                comparison = spatial.compare(data,original | {'target_points':request['target']},native,hp.slots())
                write(folder/'comparison.json',comparison)
                summary['sources'] = spatial.catalog(original)
                summary.update(comparison_hash=digest(comparison),spatial=supplement,timing_trials=count,
                    timing_result=reason,delays=delays,phase=summary['phase'] or reason=='confirmed',
                    crossover=manifest['outputs'][0]['crossover'])
            stage('保存電気波形でCamillaDSPを検証')
            summary['electrical'] = verify(original,native,manifest)
            report = dict(selected_filters=filters,selected_firs=firs,selected_delays=delays,
                          target_points=cfg['target_points'],positions=measured.positions,source_run=source.name,
                          provisional=True,complete=False,manual_design=True,verification=summary)
            files = dict(candidate=native,manifest=manifest,report=report)
            for name,value in files.items():
                write(folder/(name+'.json'),value)
            stage('電気検証合格・未適用',verified=True,summary=summary,hash=digest(files))
    except Exception as exc:
        stage(str(exc) if isinstance(exc,ValueError) else '設計・検証失敗 '+type(exc).__name__,failed=True)
        raise


def register(folder, slot, revision):
    with hp.hardware_lock():
        config = model.load()
        require(not hp.pending() and digest(config)==read(folder/'request.json')['revision'], '設定または試聴状態を確認してください')
        state = read(folder/'status.json')
        files = {k:read(folder/(k+'.json')) for k in ('candidate','manifest','report')}
        require(state.get('verified') and state['hash']==digest(files),'検証結果が一致しません')
        entries = hp.slots()
        require(type(slot) is int and str(slot) in entries and revision==digest(entries),'スロットを再確認してください')
        if files['report'].get('reference'):
            from . import slot_refinement
            request = read(folder/'request.json')
            require(files['report']['reference']==request.get('reference') and
                    slot!=request['reference']['slot'], '基準スロットを上書きできません')
            slot_refinement.check_reference(config,request)
        dest = RUNS_DIR/'hat_measurement'/uuid.uuid4().hex
        dest.mkdir(parents=True)
        for key,value in files.items():
            write(dest/(key+'.json'),value)
        if files['report'].get('reference'):
            # A new snapshot date would rename the verified comparison filters.
            name = f"{files['manifest']['created_date']} スロット{request['reference']['slot']}改善 {folder.name[:6]}"
            entry = hp.store_snapshot(dest,name,config,files['candidate'],files['manifest'],files['report'])
        else:
            entry = hp.snapshot_entry(dest,str(date.today())+' 総合最適化 '+folder.name[:6],config)
        require(read(hp.directory(entry['id'])/'candidate.json')==files['candidate'],'検証構成が変更されました')
        backup_slot(entries[str(slot)])
        entries[str(slot)] = entry
        write(RUNS_DIR/'hardware_check/filter_slots.json',entries)
        state.update(slot=slot,entry=entry['id'],stage='登録済み')
        write(folder/'status.json',state)


if __name__=='__main__':
    os.nice(10)
    run(ROOT/sys.argv[1])


def latest():
    return max(ROOT.glob('*/request.json'),key=lambda p:p.stat().st_mtime_ns,default=None)


def status(server):
    request = latest()
    if not request:
        return {}
    folder = request.parent
    state = read(folder/'status.json')
    slots = hp.slots()
    active = (server.job_kind=='optimization' and server.destination==folder and server.job.poll() is None)
    if active and state.get('started'):
        state['elapsed'] = max(0,int(time.time()-state['started']))
    if not active and not state.get('verified') and not state.get('failed') and not state.get('retained'):
        state.update(failed=True,stage='中断しました。再実行してください')
    if state.get('entry'):
        current = slots.get(str(state['slot']))
        if not current or current['id'] != state['entry']:
            state.pop('entry')
            state['stage'] = '登録先が変更されました'
    request_data = read(request)
    if request_data.get('reference'):
        ref = request_data['reference']
        state['compatible'] = (request_data['revision']==digest(model.load()) and
                               digest(slots.get(str(ref['slot'])))==ref['entry_hash'])
    state.update(reference=request_data.get('reference'),id=folder.name,source=request_data['id'],targets=request_data.get('targets'),running=active,
                 spatial=request_data.get('spatial'),quality=request_data.get('quality','normal'),revision=digest(slots),
                 slots={k:v['name'] if v else '空き' for k,v in slots.items()})
    return state


def command(server, body):
    from .server import hat_design_options, hat_target_selection
    require(body.get('confirmed') is True and not hp.pending(),'操作の確認が必要です')
    require(not (RUNS_DIR/'usb_filter_trials'/'active.json').exists(), '試聴中の候補を先に復元してください')
    if body.get('action')=='start':
        config = model.load()
        available = hat_design_options(config)
        require(body['revision']==digest(config) and body['target_revision']==available['revision'],'設定を再確認してください')
        source = hp.directory(body['id'])
        target = hat_target_selection(body['targets'],available)
        key = body.get('spatial')
        quality = body.get('quality','normal')
        require(quality in ('quick','normal','deep'), '探索精度が不正です')
        joint = body.get('joint',False)
        require(type(joint) is bool and (not joint or body.get('reference_slot') is not None),'連携探索には基準スロットが必要です')
        reference = None
        if body.get('reference_slot') is not None:
            from . import slot_refinement
            require(key and body.get('slot_revision')==digest(hp.slots()),'統合測定とスロットを再確認してください')
            config = slot_refinement.design_config(config)
            reference,_ = slot_refinement.reference(config,body['reference_slot'],joint,joint)
        if key is not None:
            spatial.load(config,source.name,key)
        folder = ROOT/uuid.uuid4().hex
        folder.mkdir(parents=True)
        write(folder/'status.json',dict(stage='準備中'))
        write(folder/'request.json',dict(id=source.name,target=target['target_points'],targets=body['targets'],
            revision=digest(config),spatial=key,quality=quality,reference=reference))
        server.job = subprocess.Popen([sys.executable,'-m','script.raspi_drc.web_design',folder.name],
            cwd=Path(__file__).resolve().parents[2],env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        server.destination,server.job_kind=folder,'optimization'
    else:
        state=status(server)
        require(state.get('verified') and not state['running'] and state['id']==body['id'],'検証済み候補を再確認してください')
        folder=ROOT/state['id']
        if body['action']=='register':
            register(folder,body['slot'],body['revision'])
        elif body['action']=='apply':
            require(state.get('entry'), '検証済み候補を登録してください')
            slot=state['slot']
            entry=hp.slots()[str(slot)]
            require(entry and entry['id']==state['entry']==body['entry'] and
                    entry['settings_hash']==digest(model.load()),'スロットまたは設定が変更されました')
            pinned = hp.directory(entry['id'])
            verified = {k:read(folder/(k+'.json')) for k in ('candidate','manifest','report')}
            require(digest(verified)==state['hash'] and read(pinned/'candidate.json')==verified['candidate']
                    and verified['manifest'].get('parallel_rca',{}).get('profile')==
                    parallel_input.profile(model.load(),verified['manifest']), '電気検証後に構成が変更されました')
            if verified['report'].get('reference'):
                from . import slot_refinement
                request = read(folder/'request.json')
                require(verified['report']['reference']==request.get('reference') and
                        slot!=request['reference']['slot'], '基準スロットが不一致です')
                slot_refinement.check_reference(model.load(),request)
            hp.activate_slot(slot,model.load(),client_factory=hp.CamillaControl)
            server.hat_audition_token=None
            write(folder/'status.json',dict(read(folder/'status.json'),stage='適用操作完了（適用時はミュート）'))
        else:
            raise ValueError('操作不正')
    return status(server)


def archive_folder(key):
    import re
    require(isinstance(key,str) and re.fullmatch('[0-9a-f]{32}',key) and
            (ROOT/key).is_dir() and not (ROOT/key).is_symlink(),'履歴が見つかりません')
    return ROOT/key


def library():
    """Only read compact indices. Never traverse raw recording arrays for a list."""
    config = model.load()
    slots = hp.slots()
    revision = digest(config)
    rows = []
    for path in ROOT.glob('*/request.json'):
        try:
            folder = archive_folder(path.parent.name)
            state = read(folder/'status.json')
            req = read(path)
            item = dict(id=folder.name,created=path.stat().st_mtime,source=req['id'],
                        targets=req.get('targets',[]),quality=req.get('quality','normal'),
                        spatial=bool(req.get('spatial')),stage=state['stage'],
                        verified=bool(state.get('verified')),compatible=req.get('revision')==revision,
                        favorite=(folder/'favorite.json').is_file(),
                        comparison=bool(state.get('summary',{}).get('comparison_hash')))
            if req.get('reference'):
                ref = req['reference']
                item['compatible'] &= digest(slots.get(str(ref['slot'])))==ref['entry_hash']
            rows.append(item)
        except (OSError,ValueError,KeyError,TypeError):
            continue
    supplements = []
    for path in (RUNS_DIR/'hat_measurement').glob('*/initial-positions'):
        try:
            folder = hp.directory(path.parent.name)
            points = [d for d in path.glob('driver_*') if d.is_dir()]
            shared = [d.name for d in points if (d/'shared-reference/report.json').is_file()]
            if shared or (folder/'failure.json').is_file():
                supplements.append(dict(id=folder.name,created=path.stat().st_mtime,
                    positions=shared or [d.name for d in points],reference=bool(shared),
                    interrupted=(folder/'failure.json').is_file()))
        except (ValueError,OSError):
            continue
    backups = []
    for path in (ROOT/'backups').glob('*.json'):
        try:
            entry = read(path)
            if digest(entry)==path.stem:
                backups.append(dict(name=entry['name'],id=path.stem,created=path.stat().st_mtime))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    from . import slot_refinement
    archived = slot_refinement.design_config(config)
    return dict(joint_supported=True,reference_spatial=spatial.catalog(archived),reference_source=archived['source'],
                backups=sorted(backups,key=lambda r:r['created'],reverse=True),
                occupied=[k for k,v in slots.items() if v],spatial=spatial.catalog(config),slots={k:v['name'] if v else '空き' for k,v in slots.items()},
                revision=digest(slots),designs=sorted(rows,key=lambda r:r['created'],reverse=True),
                supplements=sorted(supplements,key=lambda r:r['created'],reverse=True))


def archive_detail(key):
    folder = archive_folder(key)
    state = read(folder/'status.json')
    req = read(folder/'request.json')
    summary = state.get('summary',{})
    data = dict(id=key,source=req['id'],targets=req.get('targets',[]),summary=summary,stage=state['stage'])
    if state.get('verified') and summary.get('comparison_hash'):
        plot = read(folder/'comparison.json')
        require(digest(plot)==summary['comparison_hash'],'保存グラフの照合失敗')
        data['comparison'] = plot
    return data


def archive_command(body):
    require(body.get('confirmed') is True,'操作を確認してください')
    action = body.get('action')
    if action in ('rename','copy','clear','backup'):
        edit_slot(body)
        return library()
    folder = archive_folder(body.get('id'))
    if action=='favorite':
        path = folder/'favorite.json'
        require(type(body.get('value')) is bool,'お気に入り指定不正')
        if body['value']:
            write(path,True)
        else:
            path.unlink(missing_ok=True)
    elif action=='restore':
        require(not (RUNS_DIR/'usb_filter_trials'/'active.json').exists(),'試聴中の候補を先に復元してください')
        register(folder,body.get('slot'),body.get('revision'))
    else:
        raise ValueError('履歴操作不正')
    return library()


def backup_slot(entry):
    if entry:
        write(ROOT/'backups'/(digest(entry)+'.json'),entry)


def edit_slot(body):
    # Metadata operations only. No startup changes, recall or live DSP commands.
    with hp.hardware_lock():
        slots = hp.slots()
        require(body.get('revision')==digest(slots) and not hp.pending() and
                not (RUNS_DIR/'usb_filter_trials'/'active.json').exists(),'スロットと試聴状態を再確認してください')
        cfg = model.load()
        action = body['action']
        key = str(body.get('slot'))
        require(key in slots and type(body['slot']) is int,'スロット番号不正')
        dest = key
        if action=='backup':
            import re
            value = body.get('id')
            require(isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value),'バックアップ指定不正')
            entry = read(ROOT/'backups'/(value+'.json'))
            require(digest(entry)==value,'バックアップ不一致')
            _,native = hp.slot_candidate(hp.directory(entry['id']),entry,cfg)
            hp.check_slot_path(cfg,read(hp.directory(entry['id'])/'manifest.json'),native)
            camilla.check_configuration(native)
            require(entry['settings_hash']==digest(cfg),'設定が変わりました')
        else:
            entry = slots[key]
            require(entry,'空きスロットです')
            if action=='rename':
                name = body.get('name')
                require(isinstance(name,str) and 1<=len(name.strip())<=40,'名前は1〜40文字で指定してください')
                entry = dict(entry,name=name.strip())
            elif action=='clear':
                entry = None
            elif action=='copy':
                dest = str(body.get('destination'))
                require(type(body.get('destination')) is int and dest in slots and dest!=key,'複製先不正')
                entry = hp.snapshot_entry(hp.directory(entry['id']),entry['name'],cfg)
            else:
                raise ValueError('操作不正')
        backup_slot(slots[dest])
        slots[dest] = entry
        write(RUNS_DIR/'hardware_check/filter_slots.json',slots)
