"""Verified measurement route preparation and muted switching.

The controller accepts an injected DSP client. Until the ALSA measurement
path is verified, only the muted route transition is exercised with a mock.
"""
import fcntl
import json
from pathlib import Path

from .camilla import check_configuration, protected_preview
from .model import atomic_json, fingerprint
from .paths import RUNS_DIR
from .usb_trial import TrialTransition
from .usb_level_check import require


def prepare(config, source_capture, measurement_capture, playback, output, directory):
    """Generate and parser-validate both configurations before approval."""
    require(source_capture != measurement_capture, '通常入力と測定入力を分離してください')
    baseline, normal = protected_preview(config, source_capture, playback)
    measurement, isolated = protected_preview(config, measurement_capture, playback,
                                               measurement_output=output)
    version = check_configuration(baseline)
    check_configuration(measurement)
    manifest = dict(schema_version=1, applied=False, settings_hash=fingerprint(config),
                    camilladsp_version=version, baseline=normal, measurement=isolated)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    atomic_json(directory/'baseline.json', baseline)
    atomic_json(directory/'measurement.json', measurement)
    atomic_json(directory/'manifest.json', manifest)
    return manifest


def verify_muted_route(client, target, clips):
    require(client.command('GetState') == 'Running' and client.command('GetMute') is True
            and client.command('GetVolume') == 0, '測定構成の動作・ミュート状態が不正')
    require(client.command('GetClippedSamples') == clips, '測定構成でDSPクリップを検出')
    require(fingerprint(json.loads(client.command('GetConfigJson'))) == fingerprint(target),
            '測定構成が変化しました')


def run_muted_switch(client, config, directory, approval, monitor):
    """Switch only while muted; restore the verified baseline even on failure.

    Measurement playback and resuming normal audio require their own supervised
    workflow. The caller supplies a mock client during offline development.
    """
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    baseline = json.loads((directory/'baseline.json').read_text())
    measurement = json.loads((directory/'measurement.json').read_text())
    require(approval.get('confirmed') is True and approval.get('manifest_hash') == fingerprint(manifest),
            '測定構成切替の承認がありません')
    require(manifest['settings_hash'] == fingerprint(config)
            and manifest['baseline']['configuration_hash'] == fingerprint(baseline)
            and manifest['measurement']['configuration_hash'] == fingerprint(measurement),
            '測定構成または設定の整合性不良')
    lock_path = RUNS_DIR/'hardware_check'/'.usb-level.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor()
        normalized_baseline = client.validate_config(baseline)
        normalized_measurement = client.validate_config(measurement)
        atomic_json(directory/'approval.json', approval)
        transition = TrialTransition(client, directory, normalized_baseline, monitor)
        try:
            transition.switch(normalized_measurement, 'measurement_muted')
            monitor()
            verify_muted_route(client, normalized_measurement, transition.clips)
            transition.quiet_mute()
            transition.record('measurement_verified', configuration_hash=fingerprint(normalized_measurement))
        finally:
            transition.restore(resume=False)
        return json.loads((directory/'trial_state.json').read_text())
