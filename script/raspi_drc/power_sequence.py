"""Attenuated startup and muted shutdown for CamillaDSP."""
import argparse
import json
import signal
import threading
import time
from pathlib import Path

import numpy as np

from .model import atomic_json, fingerprint, load, select_source
from .paths import RUNS_DIR
from .usb_trial import CamillaControl
from .usb_level_check import require

START_GAIN = -60
NORMAL_GAIN = 0


def boot_seconds():
    return round(time.clock_gettime(getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC)), 3)


def quiet(client, channels=2):
    peaks = client.command('GetPlaybackSignalPeak')
    return (client.command('GetMute') is True and len(peaks) == channels
            and np.isfinite(peaks).all() and max(peaks) < -100)


def start(client, pause=time.sleep, *, expected_hash=None, caps=(0, 0), checkpoint=lambda: None, progress=lambda _: None):
    """Wait for stable muted playback, then return to the existing 0 dB gain."""
    try:
        checkpoint()
        initial = fingerprint(json.loads(client.command('GetConfigJson')))
        require(expected_hash is None or initial == expected_hash, '起動時の保存構成不一致')
        def check(muted, gain):
            checkpoint()
            peaks = client.command('GetPlaybackSignalPeak')
            require(client.command('GetState') == 'Running'
                    and client.command('GetMute') is muted
                    and abs(client.command('GetVolume')-gain) < .01
                    and client.command('GetClippedSamples') == 0
                    and len(peaks) == len(caps) and np.isfinite(peaks).all()
                    and np.all(np.asarray(peaks) <= np.asarray(caps)+.0001)
                    and fingerprint(json.loads(client.command('GetConfigJson'))) == initial,
                    '起動時のDSP状態が不正')
        for _ in range(8):
            check(True, START_GAIN)
            require(quiet(client, len(caps)), '起動時の無音を確認できません')
            pause(.25)
        progress('mute_verified')
        checkpoint()
        client.set_mute(False)
        check(False, START_GAIN)
        progress('unmuted')
        for gain in range(START_GAIN+5, NORMAL_GAIN+1, 5):
            checkpoint()
            client.set_volume(gain)
            pause(.25)
            check(False, gain)
        pause(.4)
        check(False, NORMAL_GAIN)
        progress('normal_gain_verified')
    except BaseException:
        client.set_mute(True)
        raise


def stop(client, pause=time.sleep):
    client.set_mute(True)
    channels = len(client.command('GetPlaybackSignalPeak'))
    require(channels > 0, '停止時のDSP出力チャンネル取得失敗')
    pause(.5)
    for _ in range(20):
        if quiet(client, channels):
            return
        pause(.1)
    raise ValueError('停止前のミュートを確認できません')


def hat_boot(client_factory=CamillaControl, pause=time.sleep, *, marker=None, boot_id=None, cancel=None):
    """Resume a registered HAT configuration once per OS boot, never on a Web restart."""
    from . import hat_profile
    from .camilla import check_configuration

    marker = marker or RUNS_DIR/'hardware_check'/'hat_boot.json'
    boot_id = boot_id or Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    with hat_profile.hardware_lock():
        previous = hat_profile.read(marker) if marker.exists() else {}
        if previous.get('boot_id') == boot_id:
            if previous.get('state') != 'checking':
                return
            # A stopped Web process must never restart an interrupted ramp.
            client = client_factory()
            try:
                client.set_mute(True)
                client.set_volume(START_GAIN)
                require(client.command('GetMute') is True, '中断した起動のミュート確認失敗')
                previous.update(state='muted', reason='中断した起動を安全に停止しました')
                atomic_json(marker, previous)
            finally:
                client.close()
            return
        record = dict(boot_id=boot_id, state='checking', timing={'started_s':boot_seconds()})
        def progress(phase):
            record['timing'][phase+'_s'] = boot_seconds()
        def checkpoint():
            require(cancel is None or not cancel.is_set(), '起動時の再生復帰を中止しました')
        def wait(seconds):
            if cancel is None:
                pause(seconds)
            else:
                cancel.wait(seconds)
                checkpoint()
        atomic_json(marker, record)
        progress('marker_saved')
        client = None
        try:
            checkpoint()
            saved = hat_profile.saved_candidate()
            config = load()
            require(saved, '起動時の登録済み構成がありません')
            require(hat_profile.pending() is None, '中断した測定の復元が必要です')
            destination = hat_profile.directory(saved['id'])
            report = hat_profile.read(destination/'report.json')
            manifest = hat_profile.read(destination/'manifest.json')
            candidate = hat_profile.read(destination/'candidate.json')
            require(report['configuration_hash'] == saved['configuration_hash']
                    and report['settings_hash'] == manifest['settings_hash'] == saved['settings_hash']
                    and manifest['configuration_hash'] == fingerprint(candidate), '起動時の登録ファイル不一致')
            if saved['settings_hash'] != fingerprint(config):
                # A power cut between the two atomic source-switch writes may
                # leave only the source field out of sync. The boot file decides.
                config = select_source(config, manifest['source'], preserve_output_settings=True)
                require(fingerprint(config) == saved['settings_hash'], '起動時の設定ハッシュ不一致')
                atomic_json(hat_profile.CONFIG_DIR/'settings.json', config)
            caps = hat_profile.registered_caps(config, manifest)
            progress('registration_verified')
            deadline = time.monotonic()+45
            while client is None:
                checkpoint()
                try:
                    client = client_factory()
                except (OSError, ConnectionError):
                    require(time.monotonic() < deadline, 'DSP起動待機タイムアウト')
                    wait(.25)
            progress('dsp_connected')
            while client.command('GetState') != 'Running':
                require(time.monotonic() < deadline, 'DSP起動待機タイムアウト')
                wait(.25)
            progress('dsp_running')
            require(client.command('GetMute') is True and client.command('GetVolume') == START_GAIN
                    and client.command('GetClippedSamples') == 0, '起動時のミュート状態が不正')
            if fingerprint(json.loads(client.command('GetConfigJson'))) != saved['configuration_hash']:
                # The file and WebSocket parsers can round FIR coefficients differently.
                check_configuration(candidate)
                require(fingerprint(client.validate_config(candidate)) == saved['configuration_hash'],
                        '起動時の登録構成を再現できません')
                require(quiet(client, len(caps)), '起動時の無音を確認できません')
                checkpoint()
                client.set_config(candidate)
                deadline = time.monotonic()+5
                while fingerprint(json.loads(client.command('GetConfigJson'))) != saved['configuration_hash']:
                    require(time.monotonic() < deadline, '起動時の構成反映タイムアウト')
                    wait(.1)
            progress('configuration_verified')
            start(client, wait, expected_hash=saved['configuration_hash'], caps=caps, checkpoint=checkpoint, progress=progress)
            checkpoint()
            progress('music_ready')
            record.update(state='playing', id=saved['id'], configuration_hash=saved['configuration_hash'], volume_db=0)
        except BaseException as error:
            if client is not None:
                client.set_mute(True)
                client.set_volume(START_GAIN)
            record.update(state='muted', reason=str(error))
            progress('failed')
            raise
        finally:
            atomic_json(marker, record)
            print('DSP起動計測 '+json.dumps(record['timing'],ensure_ascii=False),flush=True)
            if client is not None:
                client.close()


def main():
    parser = argparse.ArgumentParser(description='OpenDRCの起動・停止時ミュート制御')
    parser.add_argument('phase', choices=('start', 'stop', 'hat-boot'))
    args = parser.parse_args()
    if args.phase == 'hat-boot':
        cancel = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: cancel.set())
        hat_boot(cancel=cancel)
        return
    client = None
    deadline = time.monotonic()+20
    while client is None:
        try:
            client = CamillaControl()
        except (OSError, ConnectionError):
            if args.phase == 'stop' or time.monotonic() >= deadline:
                raise
            time.sleep(.25)
    try:
        if args.phase == 'start':
            while client.command('GetState') != 'Running':
                require(time.monotonic() < deadline, 'DSP起動待機タイムアウト')
                time.sleep(.25)
            start(client)
        else:
            stop(client)
    finally:
        client.close()


if __name__ == '__main__':
    main()
