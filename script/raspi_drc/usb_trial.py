"""Verified A/B test configuration preparation and reversible DSP transitions."""
import argparse
from copy import deepcopy
from datetime import date
import fcntl
import json
import re
import signal
import socket
from pathlib import Path
import time

import numpy as np

from .camilla import check_configuration, impulse_l1_bound
from .camilla_readonly import Camilla
from .filters import peak_coefficients
from .model import atomic_json, fingerprint, number
from .paths import RUNS_DIR
from .usb_filter_profile import validate_profile
from .usb_level_check import UsbProbe, require, FS
from .usb_measurement import settings, Monitor


class CamillaControl(Camilla):
    """Restricted write commands for an explicitly authorized trial controller."""
    def processing_load(self):
        return float(self.command('GetProcessingLoad'))

    def set_mute(self, muted):
        require(type(muted) is bool, 'ミュート指定不正')
        self._request('SetMute', {'SetMute': muted})

    def set_volume(self, gain):
        number(gain, -90, 0, 'DSPメイン音量')
        self._request('SetVolume', {'SetVolume': gain})

    def set_config(self, config):
        self._request('SetConfigJson', {'SetConfigJson': json.dumps(config, allow_nan=False)})


def compile_trial(baseline, firs, profile, cap_dbfs):
    """Construct level-matched A and B for a verified linear stereo baseline.

    FIR coefficients passed here include the verified baseline gain. Both A/B
    share attenuation and a final measurement cap; B alone adds the PEQ.
    """
    profile = validate_profile(profile)
    number(cap_dbfs, -90, 0, '試験出力上限')
    require(len(firs) == 2 and baseline['devices']['playback']['channels'] == 2, '2ch試験構成が必要')
    require(not any(name.startswith('raspi_trial_') for name in baseline.get('filters', {})), '試験構成が既に存在します')
    a, b = deepcopy(baseline), deepcopy(baseline)
    created_date = date.today().isoformat()
    details = []
    sections = []
    peak_bounds = []
    for index, row in enumerate(profile['outputs']):
        h = np.asarray(firs[index], dtype=float)
        require(h.ndim == 1 and np.isfinite(h).all() and np.any(h), '基準FIR係数不正')
        sos = []
        for filt in row['filters']:
            numerator, denominator = peak_coefficients(filt, FS)
            sos.append([value/denominator[0] for value in [*numerator, *denominator]])
        baseline_bound = float(np.sum(np.abs(h)))
        corrected_bound = impulse_l1_bound(np.asarray(sos), fir=h) if sos else baseline_bound
        peak_bounds.append(max(baseline_bound, corrected_bound))
        sections.append(sos)
    # Match both channels and A/B using the largest verified cascade peak.
    gain = float(min(0., cap_dbfs-1-20*np.log10(max(peak_bounds))))
    for index, row in enumerate(profile['outputs']):
        sos = sections[index]
        peak_bound = peak_bounds[index]
        headroom = f'raspi_trial_{index+1}_headroom_{created_date}'
        limiter = f'raspi_trial_{index+1}_limit_{created_date}'
        for configuration, corrected in ((a, False), (b, True)):
            configuration['devices']['volume_limit'] = 0.
            configuration['filters'][headroom] = dict(type='Gain', parameters=dict(gain=gain))
            configuration['filters'][limiter] = dict(type='Limiter', parameters=dict(clip_limit=cap_dbfs, soft_clip=False))
            names = [headroom]
            if corrected:
                for filter_index, section in enumerate(sos, 1):
                    b0,b1,b2,a0,a1,a2 = map(float, section)
                    name = f'raspi_trial_{index+1}_peq{filter_index}_{created_date}'
                    configuration['filters'][name] = dict(type='Biquad', parameters=dict(type='Free',
                        b0=b0/a0,b1=b1/a0,b2=b2/a0,a1=a1/a0,a2=a2/a0))
                    names.append(name)
            names.append(limiter)
            configuration['pipeline'].append(dict(type='Filter', channels=[index], names=names))
        details.append(dict(channel=index+1, headroom_gain_db=gain, cap_dbfs=cap_dbfs,
                            peak_bound_dbfs=float(gain+20*np.log10(peak_bound)), filters=row['filters']))
    return a, b, details


def prepare_trial(profile, destination, expected_route=None):
    """Read the current USB baseline and save parser-verified A/B configurations."""
    config = settings()
    config['output_limit_dbfs'] = config['filter_trial_output_limit_dbfs']
    probe = UsbProbe(config, destination, 0)
    try:
        if expected_route is not None:
            require(probe.route_fingerprint() == expected_route,
                    '設計用測定からDSP・出力経路が変わりました。再測定してください')
        original = json.loads(probe.live_config)
        a,b,details = compile_trial(original, probe.firs, profile, config['output_limit_dbfs'])
        version = check_configuration(a)
        check_configuration(b)
        probe.check_unchanged()
        normalized_a, normalized_b = probe.cam.validate_config(a), probe.cam.validate_config(b)
        manifest = dict(schema_version=1, applied=False, state='validated', camilladsp_version=version,
                        profile_hash=fingerprint(validate_profile(profile)), baseline_hash=fingerprint(original),
                        baseline_dsp_fingerprint=probe.route_fingerprint(),
                        a_hash=fingerprint(normalized_a), b_hash=fingerprint(normalized_b), channels=details,
                        trial_seconds=config['filter_trial_seconds'], cap_dbfs=config['output_limit_dbfs'])
        target_id = profile.get('source', {}).get('target_profile_id')
        if target_id:
            manifest['target_profile_id'] = target_id
        for name, data in (('original.json',original),('A.json',normalized_a),('B.json',normalized_b),('manifest.json',manifest)):
            atomic_json(Path(destination)/name,data)
        return manifest
    finally:
        probe.cam.close()


class TrialTransition:
    """Reversible configuration changes for an authorized, exclusive trial job.

    Caller must hold the hardware lock and monitor. The durable original is
    written before any change; failure restores it while remaining muted.
    """
    def __init__(self, client, directory, expected_original, monitor=lambda: None, *, persist_original=True):
        self.client = client
        self.directory = Path(directory)
        self.monitor = monitor
        self.original = json.loads(client.command('GetConfigJson'))
        require(fingerprint(self.original) == fingerprint(expected_original), '基準DSP構成が変化しました')
        require(client.command('GetState') == 'Running' and client.command('GetVolume') == 0, 'DSP状態が試験条件と異なります')
        self.was_muted = client.command('GetMute')
        self.clips = client.command('GetClippedSamples')
        if persist_original:
            atomic_json(self.directory/'original.json', self.original)
            self.record('ready')

    def record(self, state, **extra):
        atomic_json(self.directory/'trial_state.json', dict(state=state, **extra))

    def quiet_mute(self, check_monitor=True):
        self.client.set_mute(True)
        deadline = time.monotonic()+4
        while time.monotonic() < deadline:
            if check_monitor:
                self.monitor()
            peaks = self.client.command('GetPlaybackSignalPeak')
            channels = self.original.get('devices', {}).get('playback', {}).get('channels')
            if (self.client.command('GetMute') is True and len(peaks) > 0
                    and (channels is None or len(peaks) == channels)
                    and np.isfinite(peaks).all() and max(peaks) < -100):
                return
            time.sleep(.05)
        raise ValueError('DSP出力のミュートを確認できません')

    def switch(self, target, phase, check_monitor=True, check_clips=True):
        self.quiet_mute(check_monitor)
        normalized = self.client.validate_config(target)
        if check_monitor:
            self.record('switching_muted',requested_state=phase,configuration_hash=fingerprint(normalized))
        # Send the same input that was validated. Re-parsing the normalized
        # JSON can change the last bit of a floating-point FIR coefficient.
        self.client.set_config(target)
        deadline = time.monotonic()+4
        while time.monotonic() < deadline:
            if check_monitor:
                self.monitor()
            if (self.client.command('GetState') == 'Running' and self.client.command('GetMute') is True
                    and fingerprint(json.loads(self.client.command('GetConfigJson'))) == fingerprint(normalized)):
                if check_clips:
                    require(self.client.command('GetClippedSamples') == self.clips, '試験中にDSPクリップ')
                configuration_hash = fingerprint(normalized)
                self.record(phase, configuration_hash=configuration_hash)
                return configuration_hash
            time.sleep(.05)
        raise ValueError('DSP構成反映を確認できません')

    def restore(self, resume=False):
        try:
            configuration_hash = self.switch(self.original, 'restored', check_monitor=False, check_clips=False)
            if resume and not self.was_muted:
                self.monitor()
                require(self.client.command('GetVolume') == 0, '復元時のDSP音量が変化しました')
                if max(self.client.command('GetCaptureSignalPeak')) < -100:
                    self.client.set_mute(False)
                else:
                    self.record('restored_muted', reason='音源が再生中のため復元後もミュート', configuration_hash=configuration_hash)
            elif not self.was_muted:
                self.record('restored_muted', reason='中断後の安全復元', configuration_hash=configuration_hash)
            return configuration_hash
        except BaseException as error:
            try:
                self.client.set_mute(True)
            finally:
                self.record('restore_failed', reason=str(error))
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.restore(resume=exc_type is None)
        return False


def trial_directory(trial_id):
    require(isinstance(trial_id, str) and re.fullmatch(r'[0-9a-f]{32}', trial_id), '試験ID不正')
    root = (RUNS_DIR/'usb_filter_trials').resolve()
    directory = (root/trial_id).resolve()
    require(directory.parent == root and directory.is_dir(), '試験構成がありません')
    return directory


def latest_trial(directory=None):
    if directory is None:
        marker = RUNS_DIR/'usb_filter_trials'/'active.json'
        if marker.is_file():
            directory = trial_directory(json.loads(marker.read_text())['id'])
    manifest_path = (Path(directory)/'manifest.json' if directory else
        max((RUNS_DIR/'usb_filter_trials').glob('*/manifest.json'), key=lambda path:path.stat().st_mtime_ns, default=None))
    if manifest_path is None:
        return None
    manifest = json.loads(manifest_path.read_text())
    state_path = manifest_path.parent/'trial_state.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {'state':'validated'}
    return dict(id=manifest_path.parent.name, manifest=manifest, revision=fingerprint(manifest), status=state)


def run_trial(directory, monitor):
    """Apply a validated configuration under supervision, with reversible state."""
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    approval = json.loads((directory/'approval.json').read_text())
    profile = validate_profile(json.loads((directory/'profile.json').read_text()))
    original, b = [json.loads((directory/name).read_text()) for name in ('original.json','B.json')]
    current = settings()
    current['output_limit_dbfs'] = current['filter_trial_output_limit_dbfs']
    require(approval.get('confirmed') is True and approval.get('manifest_hash') == fingerprint(manifest), '試験適用の承認がありません')
    mode = approval.get('mode', 'trial')
    require(mode in ('trial', 'playback'), '適用方法が不正です')
    require(manifest['profile_hash'] == fingerprint(profile) and manifest['baseline_hash'] == fingerprint(original)
            and manifest['b_hash'] == fingerprint(b) and any(row['filters'] for row in profile['outputs']), '試験構成の整合性不良')
    require(manifest['cap_dbfs'] == current['output_limit_dbfs'] and manifest['trial_seconds'] == current['filter_trial_seconds'], '試験条件が変更されました')
    with (RUNS_DIR/'hardware_check'/'.usb-level.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = RUNS_DIR/'usb_filter_trials'/'active.json'
        require(marker.is_file() and json.loads(marker.read_text())['id'] == directory.name, '試験監視セッションが終了しました')
        monitor()
        probe = UsbProbe(current, directory, 0, monitor)
        try:
            require(probe.route_fingerprint() == manifest['baseline_dsp_fingerprint'], '基準DSP構成・FIRが変化しました')
        finally:
            probe.cam.close()
        with_control = CamillaControl()
        transition = None
        try:
            transition = TrialTransition(with_control,directory,original,monitor)
            try:
                transition.switch(b,'B_muted')
                monitor()
                if mode == 'playback':
                    capture = with_control.command('GetCaptureSignalPeak')
                    require(len(capture) == 2 and np.isfinite(capture).all() and max(capture) < -100,
                            '通常再生への切替前に音源を停止してください')
                transition.record('trial_active', configuration_hash=manifest['b_hash'], trial_seconds=manifest['trial_seconds'],
                                  mode=mode)
                monitor()
                with_control.set_mute(False)
                require(with_control.command('GetMute') is False, '試験音声の復帰を確認できません')
                deadline = time.monotonic()+(manifest['trial_seconds'] if mode == 'trial' else 1.)
                while time.monotonic() < deadline:
                    monitor()
                    require(with_control.command('GetState') == 'Running' and with_control.command('GetVolume') == 0
                            and with_control.command('GetMute') is False, 'DSP状態または音量が変化しました')
                    require(with_control.command('GetClippedSamples') == transition.clips, 'DSPクリップ')
                    peaks = with_control.command('GetPlaybackSignalPeak')
                    require(len(peaks)==2 and np.isfinite(peaks).all() and max(peaks) <= manifest['cap_dbfs']+.001, '試験出力上限超過')
                    require(fingerprint(json.loads(with_control.command('GetConfigJson'))) == manifest['b_hash'], '試験中にDSP構成変更')
                    time.sleep(.15)
                monitor()
                if mode == 'playback':
                    transition.record('playback_active', configuration_hash=manifest['b_hash'])
            except BaseException:
                try:
                    transition.restore(resume=False)
                except (OSError, ConnectionError, ValueError):
                    # Recover a lost control connection using the durable original.
                    recovery = CamillaControl()
                    try:
                        transition.client = recovery
                        transition.restore(resume=False)
                    finally:
                        recovery.close()
                raise
            else:
                if mode == 'trial':
                    transition.restore(resume=True)
        finally:
            with_control.close()


def recover_trial(directory):
    """Independent recovery after an approved worker exits unexpectedly."""
    directory = Path(directory)
    state_path = directory/'trial_state.json'
    with (RUNS_DIR/'hardware_check'/'.usb-level.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(state_path.read_text()) if state_path.is_file() else {'state':'validated'}
        if state['state'] in ('restored','restored_muted','validated','failed'):
            return
        original = json.loads((directory/'original.json').read_text())
        manifest = json.loads((directory/'manifest.json').read_text())
        require(fingerprint(original) == manifest['baseline_hash'], '復元構成の完全性不良')
        client = CamillaControl()
        try:
            current = fingerprint(json.loads(client.command('GetConfigJson')))
            if current == manifest['baseline_hash']:
                require(client.command('GetState') == 'Running', '基準DSP構成の稼働を確認できません')
                atomic_json(state_path, dict(state='restored_muted' if client.command('GetMute') else 'restored',reason='基準構成を確認'))
                return
            client.set_mute(True)
            deadline = time.monotonic()+4
            while time.monotonic()<deadline:
                peaks = client.command('GetPlaybackSignalPeak')
                if client.command('GetMute') is True and len(peaks) == 2 and np.isfinite(peaks).all() and max(peaks)<-100:
                    break
                time.sleep(.05)
            else:
                raise ValueError('異常終了後の出力ミュートを確認できません')
            require(current in (manifest['a_hash'],manifest['b_hash']), '想定外のDSP構成のためミュートして停止')
            client.set_config(client.validate_config(original))
            deadline=time.monotonic()+4
            while time.monotonic()<deadline:
                if (fingerprint(json.loads(client.command('GetConfigJson')))==manifest['baseline_hash']
                        and client.command('GetMute') is True and client.command('GetState')=='Running'):
                    atomic_json(state_path,dict(state='restored_muted',reason='基準構成へ復元'))
                    return
                time.sleep(.05)
            raise ValueError('異常終了後の基準構成を確認できません')
        except BaseException as error:
            atomic_json(state_path,dict(state='restore_failed',reason=str(error)))
            raise
        finally:
            client.close()


def resume_restored(directory):
    """Explicit user action after a verified, quiet rollback."""
    directory = Path(directory)
    state = json.loads((directory/'trial_state.json').read_text())
    require(state['state'] == 'restored_muted', '復元後のミュート状態ではありません')
    original = json.loads((directory/'original.json').read_text())
    with (RUNS_DIR/'hardware_check'/'.usb-level.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = CamillaControl()
        try:
            require(fingerprint(json.loads(client.command('GetConfigJson'))) == fingerprint(original)
                    and client.command('GetState') == 'Running' and client.command('GetMute') is True
                    and client.command('GetVolume') == 0 and max(client.command('GetCaptureSignalPeak')) < -100,
                    '基準構成・音量・音源停止を確認してください')
            client.set_mute(False)
            require(client.command('GetMute') is False, 'ミュート解除を確認できません')
            atomic_json(directory/'trial_state.json', dict(state='restored', resumed=True))
        finally:
            client.close()


def main():
    parser = argparse.ArgumentParser(description='承認済みの監視付きUSBフィルター試験')
    parser.add_argument('--id', required=True)
    parser.add_argument('--monitor-fd', type=int, required=True)
    args = parser.parse_args()
    directory = trial_directory(args.id)
    connection = socket.socket(fileno=args.monitor_fd)
    settings_now = settings()
    heartbeat = Monitor(connection, settings_now['monitor_timeout_s'], settings_now['max_job_seconds'])
    stopped = False
    def stop(_signum, _frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    def monitor():
        if stopped:
            raise KeyboardInterrupt('停止要求')
        heartbeat()
    try:
        run_trial(directory, monitor)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        state_path = directory/'trial_state.json'
        prior = json.loads(state_path.read_text()) if state_path.is_file() else {'state':'failed'}
        atomic_json(state_path, dict(prior, reason=str(error)))
        return 1
    finally:
        connection.close()


if __name__ == '__main__':
    raise SystemExit(main())
