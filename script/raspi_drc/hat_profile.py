"""Adopt or discard a measured HAT candidate while the DAC stays muted."""
import fcntl
import hashlib
import json
import re
import tempfile
import uuid
from copy import deepcopy
from pathlib import Path

import numpy as np

from .backend import active_outputs
from . import parallel_input
from .camilla import check_configuration, muted_preview, protected_preview
from .model import atomic_json, fingerprint
from .measurement import output_plan
from .paths import CONFIG_DIR, RUNS_DIR
from .usb_level_check import require
from .usb_trial import CamillaControl, TrialTransition

PROVISIONAL_INPUT_IDLE_MAX_DBFS = -80.0


def directory(run_id):
    require(isinstance(run_id, str) and re.fullmatch(r'[0-9a-f]{32}', run_id),
            '車載測定ID不正')
    path = RUNS_DIR/'hat_measurement'/run_id
    require(path.is_dir() and path.resolve().parent == (RUNS_DIR/'hat_measurement').resolve(),
            '車載測定がありません')
    return path


def read(path):
    return json.loads(path.read_text())


def pending():
    marker = RUNS_DIR/'hat_measurement'/'active.json'
    return directory(read(marker)['id']) if marker.exists() else None


def startup_path():
    # The installed HAT service reads this file with --mute --gain=-60.
    return CONFIG_DIR/'raspiaudio_muted.yml'


def saved_candidate():
    """The atomic startup file is authoritative, including after a power cut."""
    path = startup_path()
    if not path.is_file():
        return None
    startup_hash = fingerprint(read(path))
    for record in (RUNS_DIR/'hat_measurement').glob('*/adoption.json'):
        try:
            adoption = read(record)
            if adoption['startup_hash'] == startup_hash:
                return dict(adoption, id=directory(record.parent.name).name)
        except (OSError, ValueError, KeyError):
            continue
    return None


def registered_caps(config, manifest):
    """Physical output limits for an already validated registered configuration."""
    active = {row['physical_channel']: row for row in active_outputs(config)}
    require(bool(active), '承認済み出力がありません')
    count = config['physical_outputs']
    require(sorted(row['physical_channel'] for row in manifest['outputs']) == list(range(1, count+1)),
            '登録済み物理出力数が不正です')
    caps = [-100.] * count
    for row in manifest['outputs']:
        channel = row['physical_channel']
        require(row['muted'] == (channel not in active), '登録済み出力割当不一致')
        if not row['muted']:
            require(row['id'] == active[channel]['id'] and np.isfinite(row['cap_dbfs'])
                    and row['cap_dbfs'] <= active[channel]['cap_dbfs'], '登録済み出力上限不一致')
            caps[channel-1] = row['cap_dbfs']
    return caps


def history():
    """List only compact manifests; response arrays are fetched one run at a time."""
    entries = []
    for path in (RUNS_DIR/'hat_measurement').glob('*/manifest.json'):
        try:
            destination = directory(path.parent.name)
            manifest = read(path)
            entries.append(dict(id=destination.name, created_date=manifest['created_date'],
                                outputs=sum(not row['muted'] for row in manifest['outputs']),
                                provisional=bool(manifest.get('provisional')),
                                created_at=path.stat().st_mtime))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for path in (RUNS_DIR/'hat_measurement').glob('*/multipoint-rejected.json'):
        try:
            destination = directory(path.parent.name)
            entries.append(dict(id=destination.name, outputs=read(path)['outputs'],
                                created_at=path.stat().st_mtime, rejected=True))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for path in (RUNS_DIR/'hat_measurement').glob('*/feedback-rejected.json'):
        try:
            summary=read(path)
            entries.append(dict(id=directory(path.parent.name).name,created_date=summary['created_date'],
                                outputs=summary['outputs'],created_at=path.stat().st_mtime,rejected=True))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    for path in (RUNS_DIR/'hat_measurement').glob('*/virtual-run-summary.json'):
        try:
            destination=directory(path.parent.name)
            if (destination/'manifest.json').is_file() or (destination/'multipoint-rejected.json').is_file():
                continue
            summary=read(path)
            entries.append(dict(id=destination.name,created_date=summary['created_date'],outputs=summary['outputs'],
                                partial=summary.get('partial',False),retry_positions=summary.get('retry_positions',[]),
                                slot_feedback=summary.get('slot_feedback',False),
                                rejected=not (summary.get('measurement_only') or summary.get('verified')),
                                virtual=True,measurement_only=summary.get('measurement_only',False),created_at=path.stat().st_mtime))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    for path in (RUNS_DIR/'hat_measurement').glob('*/diagnostic-summary.json'):
        try:
            summary=read(path)
            entries.append(dict(id=directory(path.parent.name).name,created_date=summary['created_date'],outputs=1,
                                diagnostic=summary['mode'],created_at=path.stat().st_mtime))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    # Older partial jobs have only small per-position checkpoints. Do not index
    # large response arrays or modify those archives when opening history.
    indexed = {entry['id'] for entry in entries}
    for path in (RUNS_DIR/'hat_measurement').glob('*/initial-positions'):
        if path.parent.name in indexed:
            continue
        try:
            root = directory(path.parent.name)
            if not (root/'report.json').is_file() or read(root/'resolution.json')['state']!='restored':
                continue
            points = [read(p) for p in path.glob('*/checkpoint.json')]
            missing = [p['position'] for p in points if p.get('skipped')]
            if not missing:
                continue
            conditions = read(root/'conditions.json')
            only = conditions['options'].get('measurement_only') is True
            entries.append(dict(id=root.name, outputs=len(active_outputs(conditions['config'])),
                partial=True, measurement_only=only, retry_positions=missing if only else [],
                created_at=(root/'report.json').stat().st_mtime))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return sorted(entries, key=lambda row: row['created_at'], reverse=True)


def measured_candidate(destination, config):
    report = read(destination/'report.json')
    manifest = read(destination/'manifest.json')
    candidate = read(destination/'candidate.json')
    settings_hash = fingerprint(config)
    require(report.get('complete') is True and report.get('simulated') is False
            and report['settings_hash'] == manifest['settings_hash'] == settings_hash,
            '測定未完了または設定変更のため採用できません')
    require(manifest['configuration_hash'] == fingerprint(candidate), '候補構成の完全性不良')
    require([row['id'] for row in report['outputs']] ==
            [row['id'] for row in output_plan(config)], '測定出力が一致しません')
    if report.get('options', {}).get('layout') == 'multi':
        comparison = report.get('multipoint', {})
        points = comparison.get('points', [])
        require(comparison.get('complete') is True and comparison.get('accepted') is True
                and [point['position'] for point in points] == config['measurement']['positions']
                and len(points) > 1 and all(point['accepted'] is True for point in points),
                '全測定位置の合格が必要です')
    transaction=report.get('feedback_transaction')
    if transaction is not None:
        require(transaction.get('state')=='candidate_muted' and transaction.get('accepted') is True
                and transaction.get('candidate_id')==manifest['configuration_hash']==transaction.get('best_measured_candidate_id'),
                '実測採用判定または候補IDが不正です')
        if 'measured_path_id' in transaction:
            from .combined import unity_playback, legacy_unity_playback
            path=destination/'best-measured.json'
            require(path.is_file(),'最良実測経路の記録がありません')
            measured=read(path)
            require(measured.get('iteration')==transaction.get('best_iteration')
                    and fingerprint(measured['candidate'])==measured['manifest']['configuration_hash']==transaction['measured_path_id'],
                    '最良実測経路の試行番号または構成IDが不正です')
            convert = legacy_unity_playback if manifest.get('playback_gain_mode')=='unity_with_input_limit' else unity_playback
            playback,converted=convert(measured['candidate'],measured['manifest'])
            if manifest.get('parallel_rca'):
                playback,_=parallel_input.playback(config,playback,converted)
            require(playback==candidate,'最良実測経路から変換した通常再生候補と一致しません')
    if len(report['outputs']) > 1 and config['hat_workflow'].get('combined_measurement_groups'):
        require(report.get('combined', {}).get('complete') is True and report['combined'].get('accepted') is True,
                '合成応答測定が未完了または不合格です')
        require(report.get('selected_filters') == {row['id']: row['peq'] for row in manifest['outputs'] if not row['muted']},
                '合成応答の採否と保存するPEQが一致しません')
    require({row['id']:row['crossover'] for row in manifest['outputs'] if row.get('crossover')} ==
            report.get('selected_crossovers', {}), '選択クロスオーバーの完全性不良')
    require({row['id']:row['trim_db'] for row in manifest['outputs'] if row.get('trim_db')} == report.get('selected_trims_db',{}) and
            {row['id']:row['polarity'] for row in manifest['outputs'] if row.get('polarity',1)!=1} == report.get('selected_polarities',{}),
            '選択ゲイン・極性の完全性不良')
    input_eq=manifest.get('input_eq',{})
    if input_eq:
        comparison=report.get('input_eq_comparison',{})
        require(report.get('selected_input_eq')==input_eq and manifest.get('input_eq_hash')==fingerprint(input_eq)
                and report.get('input_eq_adoption_allowed') is True and comparison.get('complete') is True
                and comparison.get('accepted') is True and len(comparison.get('points',[]))==3,
                '入力EQの独立3地点検証または完全性不足')
        if report.get('options',{}).get('diagnostic_optimization'):
            require(report.get('input_eq_diagnostics_verified') is True and all(
                {g.get('id') for g in point.get('groups',[])}=={'left','right','all'} and all(
                    g.get('input_eq_diagnostics',{}).get(stage,{}).get('accepted') is True
                    for g in point['groups'] for stage in ('A','B'))
                for point in comparison['points']),'入力EQ候補の歪み・音量別検証不足')
    selected_firs = report.get('selected_firs', {})
    selected_delays = report.get('selected_delays', {})
    if report.get('options',{}).get('diagnostic_optimization'):
        pure=report.get('pure_fir_comparison',{}).get('selected')=='fir'
        for row in report['outputs']:
            output=row['id']
            data=row.get('diagnostics',{})
            peq=report.get('selected_filters',{}).get(output,[])
            if peq:
                passed=any(event.get('accepted') and event.get('filters')==peq and
                           data.get(f"B{event['iteration']}",{}).get('accepted') is True for event in row.get('iterations',[]))
                require(passed,'歪み・音量別応答のPEQ検証記録が一致しません')
            if output in selected_firs:
                label='FIR-ONLY-B' if pure else 'FIR-B'
                require(data.get(label,{}).get('accepted') is True,'歪み・音量別応答のFIR検証記録がありません')

    require({row['id']:row['fir_sha256'] for row in manifest['outputs'] if 'fir_sha256' in row} ==
            {output:fingerprint(coefficients) for output,coefficients in selected_firs.items()}, '選択FIRの完全性不良')
    require({row['id']:row['delay_samples'] for row in manifest['outputs'] if row.get('delay_samples')} ==
            {output:delay for output,delay in selected_delays.items() if delay}, '選択時間補正の完全性不良')
    return report, candidate


def hardware_lock():
    path = RUNS_DIR/'hardware_check'/'.usb-level.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    return lock


def provisional_source(destination, config):
    """Return a source whose individual measurements are complete and restored."""
    if destination is None:
        return None
    try:
        report = read(destination/'report.json')
        if report.get('provisional') is True:
            destination = directory(report['source_run'])
            report = read(destination/'report.json')
        if (report.get('simulated') is False and report.get('complete') is False
                and not report.get('provisional') and not report.get('diagnostic_only') and not report.get('options',{}).get('crossover') and not report.get('options',{}).get('diagnostic_optimization') and report['settings_hash'] == fingerprint(config)
                and len(report['positions']) == 1
                and [row['id'] for row in report['outputs']] == [row['id'] for row in output_plan(config)]
                and read(destination/'resolution.json')['state'] == 'restored'
                and read(destination/'failure.json')['reason'] in ('測定時間上限', '停止要求', '測定レベル上限に到達してもSNR不足',
                                                                  '合成比較の有効帯域不足・個別検証結果を保存')):
            return destination.name
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def apply_provisional(source, config, client_factory=CamillaControl):
    """Install the measured individual candidate muted, without committing boot."""
    from .hat_workflow import resume_individual
    from .combined import matched_playback
    require(provisional_source(source, config) == source.name, '暫定適用に必要な個別測定結果がありません')
    report = deepcopy(read(source/'report.json'))
    design = deepcopy(config)
    design['target_points'] = report['target_points']
    design['quality']['snr_mode'] = report['snr_mode']
    if report.get('options', {}).get('fir_only'):
        design['peq']['max_filters'] = 0
    rows = output_plan(design)
    completed, best, firs, _ = resume_individual(design, rows, report, source.name, allow_quality_stop=True)
    require(len(completed) == len(rows) and (any(best.values()) or bool(firs)), '個別検証済みの補正候補がありません')
    delays = report.get('timing', {}).get('delay_samples', {}) if report.get('timing', {}).get('accepted') is True else {}
    hw = config['hat_workflow']
    capture = hw['playback_device'] if config['source'] == 'rca' else config['airplay_capture_device']
    _, (candidate, manifest) = matched_playback(design, capture, hw['playback_device'], best, firs, delays)
    candidate,manifest=parallel_input.playback(config,candidate,manifest)
    manifest.update(settings_hash=fingerprint(config), provisional=True, source_run=source.name,
                    audition_input_idle_max_dbfs=PROVISIONAL_INPUT_IDLE_MAX_DBFS)
    check_configuration(candidate)
    with hardware_lock():
        require(pending() is None, '試験候補を保存または復元してください')
        client = client_factory()
        destination = None
        transition = None
        original_volume = None
        try:
            original = json.loads(client.command('GetConfigJson'))
            devices = original['devices']
            require(client.command('GetState') == 'Running' and client.command('GetMute') is True
                    and client.command('GetClippedSamples') == 0
                    and devices['capture']['device'] == capture
                    and devices['playback']['device'] == hw['playback_device']
                    and devices['playback']['channels'] == config['physical_outputs'], '暫定適用前のDSP状態が不正です')
            original_volume = client.command('GetVolume')
            destination = RUNS_DIR/'hat_measurement'/uuid.uuid4().hex
            destination.mkdir()
            report.update(provisional=True, source_run=source.name, complete=False,
                          selected_filters=best, selected_firs=firs, selected_delays=delays,
                          original_configuration_hash=fingerprint(original))
            atomic_json(destination/'report.json', report)
            atomic_json(destination/'original.json', original)
            atomic_json(destination/'original_volume.json', original_volume)
            atomic_json(destination/'candidate.json', candidate)
            atomic_json(destination/'manifest.json', manifest)
            atomic_json(RUNS_DIR/'hat_measurement'/'active.json', dict(id=destination.name))
            client.set_volume(0)
            transition = TrialTransition(client, destination, original)
            report['configuration_hash'] = transition.switch(candidate, 'provisional_muted')
            report['clipped_samples'] = client.command('GetClippedSamples')
            client.set_volume(-60)
            atomic_json(destination/'report.json', report)
            atomic_json(destination/'progress.json', dict(stage='暫定フィルター適用済み（ミュート）'))
            return dict(id=destination.name, configuration_hash=report['configuration_hash'], provisional=True)
        except BaseException:
            client.set_mute(True)
            if transition is not None:
                transition.restore()
            if original_volume is not None:
                client.set_volume(original_volume)
            if destination is not None and pending() == destination:
                atomic_json(destination/'resolution.json', dict(state='restored'))
                (RUNS_DIR/'hat_measurement'/'active.json').unlink()
            raise
        finally:
            client.close()


def protected_playback_path():
    return RUNS_DIR/'hardware_check'/'protected-playback.json'


def protected_playback_record():
    path = protected_playback_path()
    return read(path) if path.is_file() else None


def protected_playback(config, *, delta=None, client_factory=CamillaControl):
    """Start or adjust ordinary playback with the approved speaker protection."""
    require(active_outputs(config), '再生保護を承認した出力がありません')
    hw = config['hat_workflow']
    capture = hw['playback_device'] if config['source'] == 'rca' else config['airplay_capture_device']
    if delta is None:
        from .combined import unity_playback
        target, manifest = parallel_input.playback(config,*unity_playback(*protected_preview(config, capture, hw['playback_device'])))
        check_configuration(target)
    with hardware_lock():
        require(pending() is None, '試験候補を保存または復元してください')
        client = client_factory()
        try:
            current = json.loads(client.command('GetConfigJson'))
            devices = current['devices']
            require(client.command('GetState') == 'Running'
                    and devices['capture']['device'] == capture
                    and devices['playback']['device'] == hw['playback_device']
                    and devices['playback']['channels'] == config['physical_outputs'],
                    'HATの入力源または出力構成が一致しません')
            require(client.command('GetClippedSamples') == 0, 'DSPクリップを検出しました')
            record = protected_playback_record()
            matches = bool(record and record['settings_hash'] == fingerprint(config)
                           and record['configuration_hash'] == fingerprint(current))
            if delta is not None:
                require(matches, '再生保護構成が変更されました')
                require(client.command('GetMute') is False and type(delta) is int and delta in (-1, 1),
                        '音量変更条件不正')
                client.set_volume(max(-60, min(0, client.command('GetVolume')+delta)))
                return
            if matches and client.command('GetMute') is False:
                return
            require(client.command('GetMute') is True, '再生開始前にDSPをミュートしてください')
            original_volume = client.command('GetVolume')
            client.set_volume(0)
            with tempfile.TemporaryDirectory(dir=protected_playback_path().parent) as work:
                transition = TrialTransition(client, work, current)
                try:
                    transition.switch(target, 'protected_playback_muted')
                    transition.quiet_mute()
                    atomic_json(protected_playback_path(), dict(settings_hash=fingerprint(config),
                        configuration_hash=fingerprint(json.loads(client.command('GetConfigJson'))),
                        outputs=manifest['outputs']))
                    client.set_mute(False)
                except BaseException:
                    protected_playback_path().unlink(missing_ok=True)
                    try:
                        transition.restore()
                    finally:
                        client.set_volume(original_volume)
                    raise
        except BaseException:
            client.set_mute(True)
            raise
        finally:
            client.close()


def verified_provisional(destination, config):
    """Verify an individually measured candidate for explicit everyday registration."""
    from .hat_workflow import resume_individual
    report = read(destination/'report.json')
    manifest = read(destination/'manifest.json')
    candidate = read(destination/'candidate.json')
    require(report.get('provisional') is True and report.get('complete') is False
            and report.get('simulated') is False and manifest.get('provisional') is True
            and report['settings_hash'] == manifest['settings_hash'] == fingerprint(config)
            and manifest['configuration_hash'] == fingerprint(candidate)
            and manifest['source_run'] == report['source_run'], '常用登録する個別候補の整合性不良')
    source = directory(report['source_run'])
    source_report = read(source/'report.json')
    require(provisional_source(source, config) == source.name, '個別測定の登録条件が変わりました')
    design = deepcopy(config)
    design['target_points'] = source_report['target_points']
    design['quality']['snr_mode'] = source_report['snr_mode']
    if source_report.get('options', {}).get('fir_only'):
        design['peq']['max_filters'] = 0
    rows = output_plan(design)
    completed, best, firs, _ = resume_individual(design, rows, source_report, source.name, allow_quality_stop=True)
    delays = source_report.get('timing', {}).get('delay_samples', {}) if source_report.get('timing', {}).get('accepted') is True else {}
    require(len(completed) == len(rows) and report['outputs'] == completed
            and report['selected_filters'] == best and report['selected_firs'] == firs and report['selected_delays'] == delays,
            '個別実測結果と登録候補が一致しません')
    return report, candidate


def adopt(destination, config, client_factory=CamillaControl, *, register_provisional=False):
    """Publish a verified candidate atomically only after explicit approval."""
    with hardware_lock():
        require(pending() == destination, '採用待ちの候補ではありません')
        report, candidate = (verified_provisional(destination, config) if register_provisional
                             else measured_candidate(destination, config))
        check_configuration(candidate)
        client = client_factory()
        try:
            current = json.loads(client.command('GetConfigJson'))
            peaks = client.command('GetPlaybackSignalPeak')
            require(client.command('GetState') == 'Running' and client.command('GetMute') is True
                    and len(peaks) == 8 and np.isfinite(peaks).all() and max(peaks) < -100,
                    '採用前にDSPをミュートしてください')
            require(fingerprint(current) == report['configuration_hash']
                    and fingerprint(client.validate_config(candidate)) == report['configuration_hash'],
                    '稼働構成と測定候補が一致しません')
            require(client.command('GetClippedSamples') == report['clipped_samples'], 'クリップ発生のため採用できません')
            boot = startup_path()
            require(boot.is_file(), 'HAT起動構成が見つかりません')
            transaction=report.get('feedback_transaction',{})
            if transaction.get('conditions_hash') is not None:
                require(fingerprint(read(destination/'conditions.json'))==transaction['conditions_hash'],
                        '測定開始時の承認条件が変更されています')
                require(hashlib.sha256(boot.read_bytes()).hexdigest()==transaction.get('startup_file_sha256'),
                        '測定開始時の起動構成が変更されています')
            backup = destination/'previous_startup.json'
            if not backup.exists():
                atomic_json(backup, read(boot))
            # CamillaDSP's file parser and its JSON API can round the last bit of
            # coefficients differently. Persist the verified native configuration.
            startup = current
            check_configuration(startup)
            record = dict(startup_hash=fingerprint(startup), configuration_hash=report['configuration_hash'],
                          settings_hash=report['settings_hash'])
            if register_provisional:
                record.update(provisional=True, combined_verified=False, registered_by_user=True)
            # Write the record before the atomic commit. On a restart the boot file
            # determines if the commit reached disk.
            atomic_json(destination/'adoption.json', record)
            atomic_json(boot, startup)
            atomic_json(destination/'resolution.json',dict(state='adopted',startup_hash=record['startup_hash'],
                        configuration_hash=record['configuration_hash'],provisional=bool(register_provisional)))
            (RUNS_DIR/'hat_measurement'/'active.json').unlink(missing_ok=True)
            return dict(record, id=destination.name)
        finally:
            client.close()


def restore_source(client, target, saved):
    """Avoid a second FIR rounding pass when restoring a registered playback path."""
    expected = fingerprint(target)
    if not saved or saved.get('configuration_hash') != expected:
        return target
    # An old registration may no longer have its source. Retain the normal
    # recovery path unless the DSP validates the exact original configuration.
    try:
        folder = directory(saved['id'])
        manifest = read(folder/'manifest.json')
        source = read(folder/'candidate.json')
        if (fingerprint(source)==manifest['configuration_hash'] and
                fingerprint(client.validate_config(source))==expected):
            return source
    except (KeyError, OSError, ValueError, TypeError):
        pass
    return target


def restore(destination, *, startup=False, client_factory=CamillaControl):
    """Mute first, then restore the original or the durable committed boot."""
    with hardware_lock():
        require(pending() == destination, '復元待ちの候補ではありません')
        client=client_factory()
        try:
            client.set_mute(True)
            require(client.command('GetMute') is True,'復元開始時にミュートできません')
            original_path=destination/'original.json'
            saved=saved_candidate()
            startup=startup or not original_path.is_file() or (saved is not None and saved['id']==destination.name)
            target=read(startup_path()) if startup else read(original_path)
            if not startup:
                report=read(destination/'report.json')
                require(report.get('original_configuration_hash')==fingerprint(target),'復元元構成の完全性不良')
            client.set_volume(0)
            current=json.loads(client.command('GetConfigJson'))
            recovery=destination/'recovery'
            transition=TrialTransition(client,recovery,current,persist_original=False)
            source=restore_source(client,target,saved)
            restored=transition.switch(source,'restored',check_monitor=False,check_clips=False)
            if source is not target:
                require(restored==fingerprint(target),'登録構成と復元結果が一致しません')
            client.set_volume(-60 if startup else read(destination/'original_volume.json'))
            require(client.command('GetMute') is True,'復元後のミュート状態不正')
            atomic_json(destination/'resolution.json',dict(state='restored',configuration_hash=fingerprint(target),startup=startup))
            (RUNS_DIR/'hat_measurement'/'active.json').unlink(missing_ok=True)
        except BaseException:
            client.set_mute(True)
            raise
        finally:
            client.close()


def invalidate_startup(config, client_factory=CamillaControl):
    """A changed wiring/protection/source must invalidate a previous adopted boot."""
    boot = startup_path()
    has_boot_filters = boot.is_file() and bool(read(boot).get('filters'))
    if not has_boot_filters and not protected_playback_path().is_file():
        return
    hw = config['hat_workflow']
    capture = hw['playback_device'] if config['source'] == 'rca' else config['airplay_capture_device']
    muted = muted_preview(config, capture, hw['playback_device'], monitor_inputs=True)
    check_configuration(muted)
    with hardware_lock():
        client = client_factory()
        try:
            client.set_mute(True)
            require(client.command('GetMute') is True, '設定変更前のミュート確認に失敗しました')
            if has_boot_filters:
                atomic_json(boot, muted)
            protected_playback_path().unlink(missing_ok=True)
        finally:
            client.close()


def switch_input(previous, selected, client_factory=CamillaControl):
    """Switch capture devices, preserving the registered correction and protection."""
    from .power_sequence import start

    hw = selected['hat_workflow']
    capture = hw['playback_device'] if selected['source'] == 'rca' else selected['airplay_capture_device']
    target = muted_preview(selected, capture, hw['playback_device'], monitor_inputs=True)
    with hardware_lock():
        require(pending() is None, '試験候補を保存または復元してください')
        boot = startup_path()
        original_startup = read(boot)
        saved = saved_candidate()
        registered = saved is not None and saved['settings_hash'] == fingerprint(previous)
        profile = None
        reusable = None
        if registered and previous == selected:
            client = client_factory()
            try:
                if (client.command('GetState') == 'Running' and client.command('GetMute') is False
                        and client.command('GetVolume') == 0 and client.command('GetClippedSamples') == 0
                        and fingerprint(json.loads(client.command('GetConfigJson'))) == saved['configuration_hash']):
                    return
            finally:
                client.close()
        if registered:
            require({**previous, 'source': selected['source']} == selected, '入力切替以外の設定変更はできません')
            prior = directory(saved['id'])
            report = deepcopy(read(prior/'report.json'))
            manifest = deepcopy(read(prior/'manifest.json'))
            target = deepcopy(read(prior/'candidate.json'))
            require(manifest['configuration_hash'] == fingerprint(target)
                    and report['configuration_hash'] == saved['configuration_hash']
                    and manifest['settings_hash'] == report['settings_hash'] == saved['settings_hash'],
                    '登録済み補正構成の整合性不良')
            target, manifest = parallel_input.primary(target,manifest)
            # Change only the logical stereo input mapping and ALSA clock/device.
            device = muted_preview(selected, capture, hw['playback_device'])['devices']
            old_indices = [0, 1] if previous['source'] == 'airplay' else [ch-1 for ch in previous['input_channels']]
            new_indices = [0, 1] if selected['source'] == 'airplay' else [ch-1 for ch in selected['input_channels']]
            if manifest.get('comparison_inputs'):
                require(selected['source']=='rca','通常スロットに戻してから音源を切り替えてください')
                old_indices=new_indices=slot_inputs(selected,manifest)
            channel_map = dict(zip(old_indices, new_indices))
            target['devices']['capture'] = device['capture']
            target['devices']['enable_rate_adjust'] = device['enable_rate_adjust']
            from .camilla import rebind_inputs
            rebind_inputs(target,channel_map,device['capture']['channels'])
            target['description'] = 'raspi-drc source transfer '+fingerprint(selected)
            manifest.update(source=selected['source'], capture_channels=device['capture']['channels'],
                            settings_hash=fingerprint(selected), configuration_hash=fingerprint(target))
            target, manifest = parallel_input.playback(selected,target,manifest)
            report.update(settings_hash=fingerprint(selected), source_transfer=dict(
                from_profile=prior.name, from_source=previous['source'], to_source=selected['source'],
                measurement_profile=report.get('source_transfer', {}).get('measurement_profile', prior.name)))
            if report.get('feedback_transaction') is not None:
                report['feedback_transaction'].update(candidate_id=manifest['configuration_hash'],
                    best_measured_candidate_id=manifest['configuration_hash'],conditions_hash=None,settings_hash=fingerprint(selected),
                    source_transfer_from=prior.name)
            caps = registered_caps(selected, manifest)
            # Reuse an identical approved playback configuration on repeat switches.
            for record_path in (RUNS_DIR/'hat_measurement').glob('*/adoption.json'):
                try:
                    record = read(record_path)
                    if record['settings_hash'] != fingerprint(selected):
                        continue
                    stored = read(record_path.parent/'candidate.json')
                    if {**stored, 'description': target['description']} != target:
                        continue
                    stored_manifest = read(record_path.parent/'manifest.json')
                    if (stored_manifest['configuration_hash'] != fingerprint(stored)
                            or registered_caps(selected, stored_manifest) != caps):
                        continue
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                reusable = record
                target = stored
                break
        check_configuration(target)
        destination = RUNS_DIR/'hardware_check'/('source_'+uuid.uuid4().hex)
        destination.mkdir(parents=True)
        atomic_json(destination/'previous_startup.json', original_startup)
        atomic_json(destination/'previous_settings.json', previous)
        client = client_factory()
        transition = None
        volume = None
        try:
            original = json.loads(client.command('GetConfigJson'))
            require(original['devices']['playback']['device'] == hw['playback_device'] and
                    original['devices']['playback']['channels'] == selected['physical_outputs'] and
                    client.command('GetState') == 'Running', 'HATの稼働構成不一致')
            volume = client.command('GetVolume')
            client.set_mute(True)
            require(client.command('GetMute') is True, '入力切替前のミュート失敗')
            client.set_volume(0)
            transition = TrialTransition(client, destination, original)
            transition.switch(target, 'source_muted')
            transition.quiet_mute()
            client.set_volume(-60)
            if registered:
                current = json.loads(client.command('GetConfigJson'))
                configuration_hash = fingerprint(current)
                if reusable is not None:
                    require(configuration_hash == reusable['configuration_hash'], '保存済み切替構成を再現できません')
                else:
                    report.update(configuration_hash=configuration_hash, clipped_samples=client.command('GetClippedSamples'))
                    profile = RUNS_DIR/'hat_measurement'/uuid.uuid4().hex
                    profile.mkdir()
                    atomic_json(profile/'previous_startup.json', original_startup)
                    atomic_json(profile/'report.json', report)
                    atomic_json(profile/'manifest.json', manifest)
                    atomic_json(profile/'candidate.json', target)
                    if 'selected_filters' in report:
                        atomic_json(profile/('filters-'+manifest['created_date']+'.json'), report['selected_filters'])
                    record = {k: v for k, v in saved.items() if k != 'id'}
                    record.update(startup_hash=configuration_hash, configuration_hash=configuration_hash,
                                  settings_hash=fingerprint(selected))
                    atomic_json(profile/'adoption.json', record)
                start(client, expected_hash=configuration_hash, caps=caps)
                atomic_json(boot, current)
            else:
                atomic_json(boot, target)
            atomic_json(CONFIG_DIR/'settings.json', selected)
            protected_playback_path().unlink(missing_ok=True)
        except BaseException:
            try:
                if transition is not None:
                    transition.restore(resume=False)
            finally:
                if volume is not None:
                    client.set_volume(volume)
                atomic_json(boot, original_startup)
                atomic_json(CONFIG_DIR/'settings.json', previous)
                if profile is not None:
                    (profile/'adoption.json').unlink(missing_ok=True)
            raise
        finally:
            try:
                if volume is not None and not registered:
                    client.set_mute(True)
            finally:
                client.close()


SLOT_COUNT = 4


def slots():
    path = RUNS_DIR/'hardware_check'/'filter_slots.json'
    return read(path) if path.is_file() else {str(index):None for index in range(1,SLOT_COUNT+1)}


def save_slot(index, run_id, name, config):
    require(type(index) is int and 1<=index<=SLOT_COUNT, 'スロット番号不正')
    require(isinstance(name,str) and 1<=len(name.strip())<=40, 'スロット名は1〜40文字')
    with hardware_lock():
        entries=slots()
        entries[str(index)]=snapshot_entry(directory(run_id),name.strip(),config)
        atomic_json(RUNS_DIR/'hardware_check'/'filter_slots.json',entries)
        return entries


def slot_inputs(config, manifest):
    if manifest.get('comparison_inputs') is not None:
        require(config['source']=='rca' and manifest['comparison_inputs']==[3,4]
                and config['physical_inputs']>=4 and not set(config['input_channels']) & {3,4},
                'IN 3・4 比較用スロットはRCA入力で選択してください')
        return [2,3]
    return [0,1] if config['source']=='airplay' else [v-1 for v in config['input_channels']]


def check_slot_path(config, manifest, native):
    """Bind a replayable path to the current physical speaker protections."""
    from .filters import protection_sos
    from .camilla import output_step, routing_step
    registered_caps(config,manifest)
    if 'parallel_rca' in manifest:
        primary,details=parallel_input.primary(native,manifest)
        expected,_=parallel_input.playback(config,primary,details)
        require(expected==native, '比較入力の経路・保護または合成後の制限が不正です')
        native=primary
    hw=config['hat_workflow']
    devices=native['devices']
    require(devices['samplerate']==config['sample_rate'] and
            devices['playback']['device']==hw['playback_device'] and
            devices['playback']['channels']==config['physical_outputs']
            and devices.get('volume_limit',0)==0, 'スロットの出力機器またはレートが不一致です')
    active={r['physical_channel']:r for r in active_outputs(config)}
    mixer=routing_step(native)
    require(not mixer.get('bypassed') and sum(step['type']=='Mixer' for step in native['pipeline'])==1,
            '出力ミキサー構成不正')
    channels=slot_inputs(config,manifest)
    mapping=native['mixers']['routing']['mapping']
    require(sorted(m['dest'] for m in mapping)==list(range(config['physical_outputs'])), '物理出力経路不一致')
    for route in mapping:
        channel=route['dest']+1
        if channel not in active:
            require(route.get('mute') and not route['sources'], '未使用出力に信号があります')
            continue
        row=active[channel]
        item=next(m for m in manifest['outputs'] if m['physical_channel']==channel)
        require(all(row[k]==item[k] for k in ('route','order','protection_hz')), 'スピーカー配線または保護帯域が異なります')
        expected=[dict(channel=ch,gain=abs(v),inverted=v<0,scale='linear')
                  for ch,v in zip(channels,row['route']) if v]
        require(not route.get('mute') and route['sources']==expected,'入力配線とスロットの割当が異なります')
        stage=output_step(native,channel-1)
        require(not stage.get('bypassed'), '出力保護が無効です')
        chain=[native['filters'][n] for n in stage['names']]
        limit=chain[-1]
        require(limit['type']=='Limiter' and limit['parameters']==dict(soft_clip=False,clip_limit=item['cap_dbfs']),
                '最終出力リミッターが登録値と異なります')
        protection=[v for n,v in zip(stage['names'],chain) if '_protect_' in n]
        sos=protection_sos(row,config['sample_rate'])
        require(len(protection)==len(sos),'保護段数が異なります')
        for stage,(b0,b1,b2,a0,a1,a2) in zip(protection,sos):
            params=stage['parameters']
            require(stage['type']=='Biquad' and params['type']=='Free' and
                    np.allclose([params[k] for k in ('b0','b1','b2','a1','a2')],
                                np.array([b0,b1,b2,a1,a2])/a0,rtol=0,atol=1e-10),'保護係数が異なります')


def snapshot_entry(source,name,config,client_factory=None):
    """Copy the compiled playback path, independent of measurement workflow and history."""
    from .camilla import rebind_inputs
    manifest=read(source/'manifest.json')
    candidate=read(source/'candidate.json')
    require(manifest['configuration_hash']==fingerprint(candidate),'保存フィルターが破損しています')
    require(manifest['source'] in ('rca','airplay'),'測定専用経路は再生できません')
    candidate,manifest=parallel_input.primary(candidate,manifest)
    hw=config['hat_workflow']
    capture=hw['playback_device'] if config['source']=='rca' else hw['airplay_capture_device']
    devices=muted_preview(config,capture,hw['playback_device'])['devices']
    old=[0,1] if manifest['source']=='airplay' else [v-1 for v in config['input_channels']]
    new=slot_inputs(config,manifest)
    if manifest.get('comparison_inputs'):
        old=new
    require(candidate['devices']['capture']['channels']==manifest['capture_channels'],
            '入力チャンネル数が保存した構成と異なります')
    candidate['devices']['capture']=devices['capture']
    candidate['devices']['enable_rate_adjust']=devices['enable_rate_adjust']
    rebind_inputs(candidate,dict(zip(old,new)),devices['capture']['channels'])
    from datetime import datetime
    now=datetime.now().astimezone()
    manifest.update(source=config['source'],capture_channels=devices['capture']['channels'],
                    configuration_hash=fingerprint(candidate),created_date=now.date().isoformat())
    candidate,manifest=parallel_input.playback(config,candidate,manifest)
    original=read(source/'report.json') if (source/'report.json').is_file() else {}
    return store_snapshot(source, name, config, candidate, manifest, original, client_factory)


def store_snapshot(source, name, config, candidate, manifest, original, client_factory=None):
    """Pin a locally compiled playback configuration without applying it."""
    from datetime import datetime
    now=datetime.now().astimezone()
    check_slot_path(config,manifest,candidate)
    check_configuration(candidate)
    client=(client_factory or CamillaControl)()
    try:
        native_hash=fingerprint(client.validate_config(candidate))
    finally:
        client.close()
    key=uuid.uuid4().hex
    path=source.parent/key
    path.mkdir()
    settings=fingerprint(config)
    manifest.update(settings_hash=settings,provisional=True)
    report={k:original[k] for k in ('selected_filters','selected_delays','selected_firs','selected_crossovers',
            'selected_input_eq','target_points','position','positions','outputs','door_allpass_hz','door_allpass_q',
            'playback_prediction') if k in original}
    report.update(manual_design=True,provisional=True,registered_by_user=True,complete=False,simulated=original.get("simulated",False),
                  confirmation_measurement_skipped=True,individual_verified=False,combined_verified=False,
                  center_verified=False,manual_source_id=source.name,registered_at=now.isoformat(),
                  source_run=source.name,configuration_hash=native_hash,settings_hash=settings)
    entry=dict(id=key,name=name,configuration_hash=native_hash,settings_hash=settings,manual_snapshot=True)
    for title,data in [('report',report),('manifest',manifest),('candidate',candidate)]:
        atomic_json(path/(title+'.json'),data)
    atomic_json(RUNS_DIR/'hardware_check'/'manual_slots'/f'{key}.json',
                dict(entry,manifest_hash=fingerprint(manifest),candidate_hash=fingerprint(candidate),
                     report_hash=fingerprint(report)))
    slot_candidate(path,entry,config)
    return entry


def slot_candidate(destination, entry, config):
    if entry.get('manual_snapshot') is not True:
        return measured_candidate(destination, config)
    pin = read(RUNS_DIR/'hardware_check'/'manual_slots'/f'{destination.name}.json')
    report = read(destination/'report.json')
    manifest = read(destination/'manifest.json')
    candidate = read(destination/'candidate.json')
    require(pin['id']==entry['id']==destination.name and pin['manifest_hash']==fingerprint(manifest)
            and pin['candidate_hash']==fingerprint(candidate)==manifest['configuration_hash']
            and pin['configuration_hash']==entry['configuration_hash']==report['configuration_hash'],
            'スロットの保存構成が変更されています。元の候補から再登録してください')
    registered_caps(config,manifest)
    return report,candidate


def activate_slot(index, config, client_factory=CamillaControl):
    """Recall the saved filters on the currently selected input while muted."""
    require(type(index) is int and 1<=index<=SLOT_COUNT, 'スロット番号不正')
    entries=slots()
    entry=entries.get(str(index))
    require(entry is not None, '未登録のスロットです')
    destination=directory(entry['id'])
    stored=read(destination/'manifest.json')
    refresh=stored.get('parallel_rca',{}).get('profile')!=parallel_input.profile(config,stored)
    if entry['settings_hash']!=fingerprint(config) or not entry.get('manual_snapshot') or refresh:
        if entry.get('manual_snapshot'):
            slot_candidate(destination,entry,config)
        entry=snapshot_entry(destination,entry['name'],config,client_factory)
        destination=directory(entry['id'])
    report,candidate=slot_candidate(destination,entry,config)
    require(entry['configuration_hash']==report['configuration_hash'],'スロットの構成IDが一致しません')
    check_slot_path(config,read(destination/'manifest.json'),candidate)
    check_configuration(candidate)
    with hardware_lock():
        require(slots()==entries,'スロットが更新されました。再読込してください')
        require(pending() is None and not (RUNS_DIR/'usb_filter_trials'/'active.json').exists(),'試験候補を保存または復元してください')
        client=client_factory()
        transition=None
        volume=None
        boot=startup_path()
        previous=read(boot)
        folder=RUNS_DIR/'hardware_check'/('slot_'+uuid.uuid4().hex)
        folder.mkdir(parents=True)
        try:
            require(client.command('GetMute') is True and client.command('GetState')=='Running', 'スロット切替前にミュートしてください')
            current=json.loads(client.command('GetConfigJson'))
            volume=client.command('GetVolume')
            require(fingerprint(client.validate_config(candidate)) == entry['configuration_hash']
                    and client.command('GetClippedSamples') == 0,
                    'スロット構成またはクリップ状態が不正です')
            client.set_volume(0)
            transition=TrialTransition(client,folder,current)
            atomic_json(folder/'previous_startup.json',previous)
            configuration_hash=transition.switch(candidate,'slot_muted')
            require(configuration_hash==report['configuration_hash'],'保存測定構成との不一致')
            transition.quiet_mute()
            native=json.loads(client.command('GetConfigJson'))
            registered_caps(config,read(destination/'manifest.json'))
            check_configuration(native)
            record=dict(startup_hash=fingerprint(native),configuration_hash=configuration_hash,settings_hash=fingerprint(config))
            record.update({key:report.get(key,False) for key in (
                    'manual_design','provisional','registered_by_user','individual_verified',
                    'combined_verified','center_verified','confirmation_measurement_skipped',
                    'manual_source_id','registered_at')})
            client.set_volume(-60)
            atomic_json(destination/'adoption.json',record)
            atomic_json(boot,native)
            if entry!=entries[str(index)]:
                entries[str(index)]=entry
                atomic_json(RUNS_DIR/'hardware_check'/'filter_slots.json',entries)
            return dict(record,id=destination.name,slot=index)
        except BaseException:
            try:
                if transition:
                    transition.restore()
            finally:
                if boot.is_file() and fingerprint(read(boot))!=fingerprint(previous):
                    atomic_json(boot,previous)
                if volume is not None: client.set_volume(volume)
            raise
        finally:
            client.close()
