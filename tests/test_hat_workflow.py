"""Offline HAT worker tests with the production signal analysis and DSP compiler."""
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np
from scipy.signal import lfilter

from script.raspi_drc import hat_workflow as hat
from script.raspi_drc import hat_profile
from script.raspi_drc.camilla import muted_preview, check_configuration
from script.raspi_drc.filters import peak_coefficients
from script.raspi_drc.model import atomic_json, fingerprint, load
from script.raspi_drc.paths import CONFIG_DIR


class FakeCamilla:
    def __init__(self, config):
        self.config = config
        self.muted = True
        self.volume = -60
        self.closed = False

    def command(self, name):
        return {
            'GetConfigJson': json.dumps(self.config),
            'GetState': 'Running',
            'GetMute': self.muted,
            'GetVolume': self.volume,
            'GetClippedSamples': 0,
            'GetPlaybackSignalPeak': [-1000.] * 8,
        }[name]

    def processing_load(self):
        return 10.

    def validate_config(self, config):
        return config

    def set_config(self, config):
        assert self.muted
        self.config = config

    def set_mute(self, muted):
        self.muted = muted

    def set_volume(self, volume):
        self.volume = volume

    def close(self):
        self.closed = True


class HatWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.config = load(CONFIG_DIR/'mock_settings.json')
        self.config['hat_workflow'] = load()['hat_workflow']
        self.config['measurement'].update(duration_s=2)
        self.config['measurement']['level_search']['step_db'] = 1
        for row in self.config['outputs']:
            if row['physical_channel'] not in (1, 3):
                row.update(enabled=False, muted=True)
        self.hw = self.config['hat_workflow']
        self.original = muted_preview(self.config, self.hw['playback_device'], self.hw['playback_device'])
        self.client = FakeCamilla(self.original)
        self.captures = []
        self.rng = np.random.default_rng(42)
        self.acoustic_peak_hz = 800

    def test_protected_playback_without_measurement_stays_within_approved_routes(self):
        row = self.config['outputs'][0]
        for key in ('measurement_hz', 'correction_hz', 'initial_dbfs', 'measurement_max_dbfs'):
            row[key] = None
        self.config['outputs'][2].update(approved=False, muted=True)
        with self.assertRaisesRegex(ValueError, '測定条件'):
            hat.prepared_config(self.config)
        with tempfile.TemporaryDirectory() as folder, patch.object(hat_profile, 'RUNS_DIR', Path(folder)):
            volume_at_unmute = []
            set_mute = self.client.set_mute

            def observe_mute(muted):
                if not muted:
                    volume_at_unmute.append(self.client.volume)
                set_mute(muted)

            with patch.object(self.client, 'set_mute', side_effect=observe_mute):
                hat_profile.protected_playback(self.config, client_factory=lambda: self.client)
            self.assertFalse(self.client.muted)
            self.assertEqual(volume_at_unmute, [0])
            self.assertEqual(self.client.volume, 0)
            mapping = self.client.config['mixers']['routing']['mapping']
            self.assertFalse(mapping[0]['mute'])
            self.assertTrue(all(output['mute'] and not output['sources'] for output in mapping[1:]))
            record = hat_profile.protected_playback_record()
            self.assertEqual(record['outputs'][0]['cap_dbfs'], row['cap_dbfs'])
            self.assertEqual(record['outputs'][0]['headroom_gain_db'], 0.)
            self.assertFalse(record['outputs'][0]['peq'])
            names = self.client.config['pipeline'][1]['names']
            stages = [self.client.config['filters'][name]['type'] for name in names]
            self.assertNotIn('input_limit_dbfs',record['outputs'][0])
            self.assertTrue(stages[:-1] and all(stage == 'Biquad' for stage in stages[:-1]))
            self.assertEqual(stages[-1], 'Limiter')
            self.assertFalse(any(path.name == 'hat_measurement' for path in Path(folder).iterdir()))
            hat_profile.protected_playback(self.config, delta=-1, client_factory=lambda: self.client)
            self.assertEqual(self.client.volume, -1)
            self.client.config = self.original
            with self.assertRaisesRegex(ValueError, '構成が変更'):
                hat_profile.protected_playback(self.config, delta=1, client_factory=lambda: self.client)
            self.assertTrue(self.client.muted)

    def test_source_switch_keeps_outputs_muted_and_updates_live_input(self):
        from script.raspi_drc.model import select_source
        self.config['airplay_capture_device'] = load()['airplay_capture_device']
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(hat_profile, 'CONFIG_DIR', root), patch.object(hat_profile, 'RUNS_DIR', root):
                atomic_json(hat_profile.startup_path(), self.original)
                atomic_json(root/'settings.json', self.config)
                selected = select_source(self.config, 'airplay')
                hat_profile.switch_input(self.config, selected, lambda: self.client)
                self.assertTrue(self.client.muted)
                self.assertEqual(self.client.volume, -60)
                self.assertEqual(self.client.config['devices']['capture']['device'], selected['airplay_capture_device'])
                self.assertEqual(self.client.config['devices']['capture']['channels'], 2)
                self.assertEqual(self.client.config['mixers']['silence']['mapping'][0]['sources'], [
                    dict(channel=0, gain=0., scale='linear'), dict(channel=1, gain=0., scale='linear')])
                self.assertEqual(load(root/'settings.json'), selected)
                self.assertEqual(hat_profile.read(hat_profile.startup_path()), self.client.config)
                current = deepcopy(self.client.config)
                next_source = select_source(selected, 'rca')
                set_config = self.client.set_config
                def fail_rca(config):
                    if config['devices']['capture']['device'] == self.hw['playback_device']:
                        raise ValueError('切替失敗')
                    set_config(config)
                with patch.object(self.client, 'set_config', side_effect=fail_rca):
                    with self.assertRaisesRegex(ValueError, '切替失敗'):
                        hat_profile.switch_input(selected, next_source, lambda: self.client)
                self.assertEqual(self.client.config, current)
                self.assertTrue(self.client.muted)
                self.assertEqual(load(root/'settings.json'), selected)
                self.assertEqual(hat_profile.read(hat_profile.startup_path()), current)

    def test_registered_source_switch_and_boot_preserve_correction(self):
        from script.raspi_drc import combined, power_sequence
        from script.raspi_drc.model import select_source

        self.config['airplay_capture_device'] = load()['airplay_capture_device']
        best = {'out1': [dict(type='PK', frequency_hz=1000, q=1, gain_db=-2)]}
        _, pair = combined.matched_playback(self.config, self.hw['playback_device'], self.hw['playback_device'], best)
        candidate, manifest = combined.unity_playback(*pair)
        self.client.config = candidate
        config_hash = fingerprint(candidate)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(hat_profile, 'CONFIG_DIR', root), patch.object(hat_profile, 'RUNS_DIR', root), \
                    patch.object(power_sequence, 'load', side_effect=lambda: load(root/'settings.json')):
                profile = root/'hat_measurement'/('a'*32)
                profile.mkdir(parents=True)
                atomic_json(root/'settings.json', self.config)
                atomic_json(hat_profile.startup_path(), candidate)
                atomic_json(profile/'candidate.json', candidate)
                atomic_json(profile/'manifest.json', manifest)
                atomic_json(profile/'report.json', dict(configuration_hash=config_hash, settings_hash=fingerprint(self.config), complete=True))
                atomic_json(profile/'adoption.json', dict(startup_hash=config_hash, configuration_hash=config_hash, settings_hash=fingerprint(self.config)))

                marker = root/'boot.json'
                power_sequence.hat_boot(lambda: self.client, lambda _: None, marker=marker, boot_id='boot1')
                self.assertFalse(self.client.muted)
                self.assertEqual(self.client.volume, 0)
                timing=hat_profile.read(marker)['timing']
                self.assertLessEqual(timing['started_s'],timing['music_ready_s'])
                self.assertIn('configuration_verified_s',timing)
                self.client.set_mute(True)
                power_sequence.hat_boot(lambda: self.client, lambda _: None, marker=marker, boot_id='boot1')
                self.assertTrue(self.client.muted)

                previous = self.config
                start = power_sequence.start
                with patch.object(power_sequence, 'start', side_effect=lambda client, **kw: start(client, pause=lambda _: None, **kw)):
                    for source in ('airplay', 'rca'):
                        selected = select_source(previous, source, preserve_output_settings=True)
                        hat_profile.switch_input(previous, selected, lambda: self.client)
                        self.assertEqual(self.client.config['filters'], candidate['filters'])
                        self.assertEqual(self.client.config['devices']['capture']['channels'], 2 if source == 'airplay' else 8)
                        self.assertFalse(self.client.muted)
                        self.assertEqual(self.client.volume, 0)
                        self.assertEqual(hat_profile.saved_candidate()['configuration_hash'], fingerprint(self.client.config))
                        previous = selected
                self.client.set_mute(True)
                self.client.set_volume(-60)
                power_sequence.hat_boot(lambda: self.client, lambda _: None, marker=marker, boot_id='boot2')
                self.assertFalse(self.client.muted)
                self.assertEqual(self.client.volume, 0)
                self.client.set_mute(True)
                self.client.set_volume(-60)
                atomic_json(root/'settings.json', select_source(previous, 'airplay', preserve_output_settings=True))
                power_sequence.hat_boot(lambda: self.client, lambda _: None, marker=marker, boot_id='boot3')
                self.assertEqual(load(root/'settings.json'), previous)
                self.assertEqual(self.client.volume, 0)

                self.client.set_mute(True)
                self.client.set_volume(-60)
                command = self.client.command
                def unexpected_output(name):
                    if name == 'GetPlaybackSignalPeak' and not self.client.muted:
                        return [-1000.] * 4 + [-50.] + [-1000.] * 3
                    return command(name)
                with patch.object(self.client, 'command', side_effect=unexpected_output):
                    with self.assertRaisesRegex(ValueError, '起動時'):
                        power_sequence.hat_boot(lambda: self.client, lambda _: None, marker=marker, boot_id='boot4')
                self.assertTrue(self.client.muted)
                self.assertEqual(self.client.volume, -60)

    def test_live_muted_input_with_null_filter_map(self):
        from script.raspi_drc.server import live_dsp
        client = self.client
        client.config.update(title=None, filters=None)
        command = client.command
        def values(name):
            if name == 'GetCaptureSignalPeak':
                return [-20., -25.] + [-1000.] * 6
            return command(name)
        with patch('script.raspi_drc.server.Camilla', return_value=client), \
                patch.object(client, 'command', side_effect=values):
            live = live_dsp()
        self.assertTrue(live['available'])
        self.assertEqual(live['filters'], [])
        self.assertEqual(live['input_peak_dbfs'][:2], [-20., -25.])

    def capture(self, probe, waveform, stem, lo, hi, *, peak_gains=None):
        probe.check_unchanged()
        mapping = self.client.config['mixers']['routing']['mapping']
        active = [entry['dest'] for entry in mapping if not entry['mute']]
        self.assertEqual(active, sorted(probe.channels) if waveform.ndim==2 else probe.channels)
        for channel in probe.channels:
            source = mapping[channel]['sources'][0]['channel']
            if waveform.ndim == 2:
                self.assertIn(source, range(waveform.shape[1]))
            else:
                self.assertEqual(source, 0)
        predicted = probe.predicted_peak(waveform)
        self.assertLessEqual(predicted, probe.cap-3)
        probe.begin_playback()
        try:
            self.captures.extend((channel, stem.name, predicted) for channel in probe.channels)
            # A reproducible acoustic peak is corrected using the actual PEQ
            # compiled into the active route. Record at an independent time origin.
            outputs = probe.channel_responses(waveform)
            response = np.zeros_like(outputs[0])
            for channel, signal in zip(probe.channels, outputs):
                gain = peak_gains[channel] if peak_gains else getattr(self,'acoustic_peak_gain_db',9)
                b, a = peak_coefficients(dict(frequency_hz=self.acoustic_peak_hz, q=1.4, gain_db=gain), hat.FS)
                response += lfilter(b, a, signal)
            recorded = np.pad(response, (hat.FS, 3*hat.FS))
            recorded += self.rng.normal(0, 1e-9, len(recorded))
            peaks = [-1000.] * 8
            for channel, waveform_out in zip(probe.channels, outputs):
                peaks[channel] = float(hat.core.db(np.max(abs(waveform_out))))
            return np.column_stack((recorded, recorded)), peaks, predicted, (0, hat.FS//2), hat.FS
        finally:
            probe.end_playback()

    def run_worker(self, root, monitor, capture, **kwargs):
        destination = root/'job'
        destination.mkdir()
        with patch.object(hat, 'RUNS_DIR', root), patch.object(hat, 'check_microphone', return_value={}), \
             patch.object(hat.HatProbe, 'capture_signal', capture):
            hat.run(self.config, destination, monitor, lambda: self.client, **kwargs)
        return destination

    def test_resume_individual_preserves_completed_output_and_checks_conditions(self):
        rows = hat.output_plan(self.config)
        result = dict(id=rows[0]['id'], best_filters=[], fir_trial={'accepted': False})
        report = dict(simulated=False, complete=False, positions=['driver_center'], outputs=[result],
                      settings_hash=fingerprint(self.config), options={}, calibration_sha256='cal',
                      microphone={'card': 'mock'}, original_configuration_hash='original')
        first, second = '1'*32, '2'*32
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for run_id in (first, second):
                path = root/'hat_measurement'/run_id
                path.mkdir(parents=True)
                details = dict(report)
                if run_id == second:
                    details['resumed_from'] = first
                atomic_json(path/'report.json', details)
                atomic_json(path/'conditions.json', {'config': self.config})
                atomic_json(path/'failure.json', {'reason': '停止要求' if run_id == second else '測定時間上限'})
                atomic_json(path/'resolution.json', {'state': 'restored'})
            channel = root/'hat_measurement'/first/f'ch{rows[0]["physical_channel"]}'
            channel.mkdir()
            for repeat in range(1, self.config['measurement']['repeats']+1):
                atomic_json(channel/f'A-{repeat}.json', {'output_peak_dbfs': -45})
                np.savez(channel/f'A-{repeat}.npz', valid=np.ones(2, dtype=bool))
            with patch.object(hat, 'RUNS_DIR', root):
                completed, best, firs, peaks = hat.resume_individual(self.config, rows, report, second)
                self.assertEqual(completed, [result])
                self.assertEqual(best, {rows[0]['id']: []})
                self.assertEqual(firs, {})
                self.assertEqual(peaks, {rows[0]['id']: -45})
                with self.assertRaisesRegex(ValueError, '条件が一致'):
                    hat.resume_individual(self.config, rows, dict(report, calibration_sha256='changed'), second)
                adjusted = deepcopy(self.config)
                adjusted['hat_workflow']['monitor_timeout_s'] = 5 if self.hw['monitor_timeout_s'] == 4 else 4
                adjusted_report = dict(report, settings_hash=fingerprint(adjusted))
                self.assertEqual(hat.resume_individual(adjusted, rows, adjusted_report, second)[0], [result])
                adjusted['measurement']['duration_s'] += 1
                with self.assertRaisesRegex(ValueError, '条件が一致'):
                    hat.resume_individual(adjusted, rows, dict(report, settings_hash=fingerprint(adjusted)), second)

    def test_provisional_individual_candidate_can_apply_and_restore_but_not_adopt(self):
        rows = hat.output_plan(self.config)
        outputs = [dict(id=row['id'], best_filters=[], fir_trial={'accepted': False}) for row in rows]
        outputs[0]['best_filters'] = [dict(type='PK', frequency_hz=800, gain_db=-2, q=1)]
        report = dict(simulated=False, complete=False, positions=['driver_center'], outputs=outputs,
                      settings_hash=fingerprint(self.config), options={}, target_points=self.config['target_points'],
                      snr_mode=self.config['quality']['snr_mode'], calibration_sha256='cal', microphone={'card':'mock'},
                      original_configuration_hash=fingerprint(self.original))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'hat_measurement'/('4'*32)
            source.mkdir(parents=True)
            atomic_json(source/'report.json', report)
            atomic_json(source/'failure.json', {'reason':'測定レベル上限に到達してもSNR不足'})
            atomic_json(source/'resolution.json', {'state':'restored'})
            for row in rows:
                channel = source/f'ch{row["physical_channel"]}'
                channel.mkdir()
                for repeat in range(1, self.config['measurement']['repeats']+1):
                    atomic_json(channel/f'A-{repeat}.json', {'output_peak_dbfs':-45})
                    np.savez(channel/f'A-{repeat}.npz', valid=np.ones(2, dtype=bool))
            boot = root/'startup.json'
            atomic_json(boot, self.original)
            with patch.object(hat, 'RUNS_DIR', root), patch.object(hat_profile, 'RUNS_DIR', root), \
                 patch.object(hat_profile, 'startup_path', return_value=boot):
                applied = hat_profile.apply_provisional(source, self.config, lambda:self.client)
                destination = hat_profile.directory(applied['id'])
                self.assertEqual(hat_profile.pending(), destination)
                self.assertTrue(self.client.muted)
                self.assertEqual(self.client.volume, -60)
                self.assertEqual(fingerprint(self.client.config), applied['configuration_hash'])
                self.assertTrue(hat_profile.read(destination/'report.json')['provisional'])
                with self.assertRaisesRegex(ValueError, '測定未完了'):
                    hat_profile.adopt(destination, self.config, lambda:self.client)
                self.assertEqual(hat_profile.read(boot), self.original)
                hat_profile.restore(destination, client_factory=lambda:self.client)
                self.assertIsNone(hat_profile.pending())
                self.assertTrue(self.client.muted)
                self.assertEqual(self.client.config, self.original)
                applied = hat_profile.apply_provisional(source, self.config, lambda:self.client)
                destination = hat_profile.directory(applied['id'])
                record = hat_profile.adopt(destination, self.config, lambda:self.client, register_provisional=True)
                self.assertTrue(record['provisional'])
                self.assertFalse(record['combined_verified'])
                self.assertEqual(hat_profile.saved_candidate(), record)
                self.assertEqual(hat_profile.read(boot), self.client.config)
                self.assertIsNone(hat_profile.pending())
                self.assertTrue(self.client.muted)

    def test_multipoint_measured_candidate_waits_muted_for_each_position(self):
        self.config['outputs'][2].update(enabled=False, muted=True)
        positions = ['driver_center', 'driver_left', 'driver_right']
        self.config['measurement']['positions'] = positions
        self.hw['max_iterations'] = 1
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root/'job'
            paused = []

            def confirm_position():
                self.assertTrue(self.client.muted)
                self.assertEqual(self.client.config, self.original)
                self.assertEqual(self.client.volume, -60)
                request = hat_profile.read(destination/'progress.json')
                paused.append(request['position'])
                atomic_json(destination/'position-confirmation.json', request)

            self.run_worker(root, lambda: None, lambda probe, *args: self.capture(probe, *args), options={'layout': 'multi'},
                            wait_monitor=confirm_position, current_settings=lambda: self.config)
            report = hat_profile.read(destination/'report.json')
            self.assertTrue(report['complete'])
            self.assertTrue(report['multipoint']['accepted'])
            self.assertEqual(paused, positions[1:])
            points = report['multipoint']['points']
            self.assertEqual([point['position'] for point in points], positions)
            self.assertTrue(all(point['accepted'] for point in points))
            grids = [point['groups'][0]['frequency_hz'] for point in points]
            self.assertTrue(all(grid == grids[0] for grid in grids))
            self.assertTrue(self.client.muted)
            for position in positions:
                for label in ('A', 'B', 'A2'):
                    self.assertTrue((destination/'positions'/position/'combined-all'/f'{label}-1.npz').exists())

    def test_multipoint_mode_comparison_measures_all_positions_before_design(self):
        self.config['outputs'][2].update(enabled=False, muted=True)
        self.config['measurement']['positions'] = ['driver_center', 'driver_left']
        self.hw['max_iterations'] = 1
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root/'job'
            visited = []

            def move():
                self.assertTrue(self.client.muted)
                request = hat_profile.read(destination/'progress.json')
                visited.append(request['position'])
                atomic_json(destination/'position-confirmation.json', request)

            def electrical(config, request, *args, **kwargs):
                self.assertFalse(self.captures)
                return dict(mode='loopback',output=request['output'],input_channel=request['input_channel'])

            with patch.object(hat.diagnostics,'run',side_effect=electrical) as measure_electrical:
                self.run_worker(root, lambda: None, lambda probe, *args: self.capture(probe, *args),
                                options={'layout':'multi', 'fir':True, 'compare_filters':True,'electrical_diagnostics':True},
                                wait_monitor=move, current_settings=lambda: self.config)
            self.assertEqual(measure_electrical.call_count,2)
            report = hat_profile.read(destination/'report.json')
            self.assertEqual([(entry['output'],entry['input_channel']) for entry in report['electrical_diagnostics']],
                             [('out7',7),('out8',8)])
            self.assertEqual([item['position'] for item in report['initial_positions']], ['driver_center','driver_left'])
            self.assertEqual(set(report['multipoint_modes']), {'iir','fir','hybrid'})
            self.assertTrue(report['multipoint']['accepted'])
            self.assertIn(report['filter_comparison']['selected'], ('iir','fir','hybrid'))
            self.assertEqual(visited, ['driver_left','driver_center','driver_left'])
            for position in ['driver_center','driver_left']:
                for label in ('A','A2'):
                    self.assertTrue((destination/'positions'/position/'combined-all'/f'{label}-1.npz').exists())
            self.assertTrue(self.client.muted)

    def test_partial_baseline_skips_sync_and_preserves_safety_gates(self):
        from script.raspi_drc import partial_run_design

        self.config['measurement']['positions'] = ['driver_center', 'driver_left', 'driver_right']
        self.assertFalse(hat.skippable_baseline_quality(hat.core.QualityError('録音クリップ')))
        self.assertFalse(hat.skippable_baseline_quality(ValueError('監視接続が途絶しました')))
        self.hw['combined_measurement_groups'] = ['left', 'right', 'all']
        self.config['outputs'][2]['route'] = [0,1]
        analyze = hat.core.analyze
        calls = 0
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root/'job'
            visited = []

            failed_second = False

            def capture(probe, waveform, stem, lo, hi):
                nonlocal failed_second
                failed_second = stem.parts[-3:] == ('driver_left','ch1','A-2')
                return self.capture(probe, waveform, stem, lo, hi)

            def analyze_once(*args, **kwargs):
                nonlocal calls
                calls += 1
                if failed_second:
                    raise hat.core.QualityError('SNR不足 11 dB')
                if calls == 1:
                    raise hat.core.QualityError('同期不良: テスト')
                return analyze(*args, **kwargs)

            def move():
                self.assertTrue(self.client.muted)
                request = hat_profile.read(destination/'progress.json')
                self.assertEqual(request['stage'], 'マイク位置の移動待ち')
                visited.append(request['position'])
                atomic_json(destination/'position-confirmation.json', request)

            def write_partial(source):
                self.assertTrue(self.client.muted)
                self.assertEqual(self.client.config, self.original)
                self.assertTrue(hat_profile.read(source/'report.json')['baseline_collection_complete'])
                return root/'partial'/'report.json', {'application_allowed': False}

            with patch.object(hat.core, 'analyze', side_effect=analyze_once), \
                 patch.object(partial_run_design, 'write_design', side_effect=write_partial):
                self.run_worker(root, lambda: None, capture,
                                options={'layout':'multi', 'compare_filters':True, 'virtual_design':True,
                                         'input_eq_only':True, 'timing':True},
                                wait_monitor=move, current_settings=lambda: self.config)

            report = hat_profile.read(destination/'report.json')
            self.assertEqual(visited, ['driver_left','driver_right'])
            self.assertEqual(len(report['skipped_baselines']), 2)
            decisions = report['combined_baseline_decisions']['driver_left']
            self.assertEqual(decisions['all']['group_only_outputs'], ['out1'])
            self.assertEqual(decisions['right']['group_only_outputs'], [])
            self.assertEqual(decisions['all']['status'], 'recorded')
            group = destination/'initial-positions/driver_left/shared-reference/groups/combined-all'
            self.assertEqual(hat_profile.read(group/'measurement-manifest.json')['level_ceiling_method'], 'confirmed')
            self.assertLessEqual(decisions['all']['cap_dbfs'],report['skipped_baselines'][1]['group_only_peak_dbfs']-6.)
            for pos in self.config['measurement']['positions']:
                self.assertTrue((destination/'initial-positions'/pos/'checkpoint.json').exists())
            self.assertEqual(report['combined_baseline_paths']['driver_center'],['right'],report['combined_baseline_decisions']['driver_center'])
            self.assertEqual(report['combined_baseline_decisions']['driver_center']['all']['missing_peaks'],['out1'])
            self.assertEqual(report['combined_baseline_decisions']['driver_center']['left']['status'],'skipped')
            self.assertTrue((destination/'initial-positions/driver_center/shared-reference/groups/combined-right/A-2.npz').exists())
            self.assertFalse((destination/'initial-positions/driver_center/shared-reference/groups/combined-all').exists())
            self.assertFalse(report['virtual_references']['driver_center']['group_baseline_measured'])
            self.assertTrue(report['virtual_references']['driver_right']['group_baseline_measured'])
            evidence = report['combined_evidence']['driver_right']
            self.assertTrue(evidence['paths']['all']['recorded'])
            self.assertIsNotNone(evidence['left_minus_right'])
            self.assertFalse(evidence['phase_verified'])
            self.assertTrue(report['virtual_references']['driver_right']['outputs'])
            self.assertFalse(report['virtual_references']['driver_right']['accepted'])
            for pos in ('driver_center','driver_left'):
                self.assertNotIn('outputs',report['virtual_references'][pos])
            self.assertFalse(report['complete'])
            self.assertFalse(report['partial_design']['application_allowed'])
            self.assertTrue((destination/'initial-positions'/'driver_right'/'ch3'/'A-2.npz').exists())
            self.assertFalse((destination/'candidate.json').exists())

    def test_group_baseline_precedes_optional_diagnostics(self):
        events=[]
        def groups(*args,**kwargs):
            self.assertTrue(kwargs.get('baseline_only'))
            name=kwargs['paths'][0][0]
            zero=np.zeros_like(hat.core.GRID)
            kwargs['captured_groups'][name]=([(zero,zero==0,zero,[])],dict(cap_dbfs=-45))
            events.append('group')
        def reference(*args,**kwargs):
            events.append('phase')
            return dict(outputs=[],accepted=False)
        def diagnostics(*args,**kwargs):
            events.append('diagnostic')
            return dict(accepted=False,valid_frequency_hz=[],reason='mock')
        self.hw.update(max_total_signal_seconds=300,max_job_seconds=1200)
        with tempfile.TemporaryDirectory() as tmp, patch.object(hat,'measure_combined',side_effect=groups), \
                patch.object(hat,'measure_virtual_reference',side_effect=reference), \
                patch.object(hat.diagnostics,'optimizer_diagnostics',side_effect=diagnostics), \
                patch.object(hat.diagnostics,'mic_signature',return_value={'checked':True}), \
                patch.object(hat.diagnostics,'read_spl_reference',side_effect=ValueError('mock')):
            dest=self.run_worker(Path(tmp),lambda:None,lambda probe,*args:self.capture(probe,*args),
                options=dict(layout='single',fir=True,timing=True,compare_filters=True,
                             virtual_design=True,measurement_only=True,diagnostic_optimization=True))
            self.assertEqual(events,['group']*len(hat.verification_paths(self.config,hat.output_plan(self.config)))+
                             ['phase','diagnostic','diagnostic'])
            report=hat_profile.read(dest/'report.json')
            self.assertTrue(report['complete'])
            self.assertTrue(self.client.muted)
            self.assertEqual(self.client.config,self.original)
            for output in report['initial_positions'][0]['outputs']:
                self.assertEqual(output['diagnostics']['A']['reason'],'mock')

    def test_virtual_position_quality_weights_locations_and_absolute_goal(self):
        from script.raspi_drc.virtual_design import position_quality
        observations = {
            'center': {'individual': [(5.,4.), (3.,3.)], 'combined': [(4.,3.), (4.,3.)]},
            'left': {'individual': [(4.,4.5)]},
            'right': {'combined': [(5.,4.)]},
        }
        result = position_quality(observations)
        self.assertTrue(result['within_degradation_limit'])
        self.assertAlmostEqual(result['mean_improvement_db'], (0.75 - 0.5 + 1.) / 3)
        self.assertTrue(result['positions']['right']['target_goal_achieved'])
        self.assertFalse(result['positions']['left']['target_goal_achieved'])
        observations['left']['individual'] = [(4.,4.51)]
        self.assertFalse(position_quality(observations)['within_degradation_limit'])

    def test_virtual_design_expands_to_tweeters_and_distinct_crossover_domains(self):
        from script.raspi_drc import crossover, virtual_design
        from script.raspi_drc.measurement_model import MeasurementModel
        for count in (4,6,8):
            config=deepcopy(self.config)
            for index,row in enumerate(config['outputs']):
                if index<count:
                    physical=row['physical_channel']
                    row.update(deepcopy(config['outputs'][0]),id=f'out{physical}',physical_channel=physical,
                        enabled=True,muted=False,route=[1,0] if physical%2 else [0,1])
                    if physical>4:
                        row.update(protection_hz=[1000,20000],measurement_hz=[2000,16000],correction_hz=[2500,12000])
                else:
                    row.update(enabled=False,muted=True)
            rows=hat.output_plan(config)
            shape=(3,count,2,len(hat.core.GRID))
            mag=np.broadcast_to(hat.core.target(config),shape).copy()
            valid=np.ones(shape,dtype=bool)
            model=MeasurementModel(['center','left','right'],[r['id'] for r in rows],mag,valid,
                np.zeros(shape,dtype=complex),np.zeros(shape,dtype=bool),np.ones((3,count,shape[-1]),complex),[],fingerprint(config))
            result=virtual_design.design(config,model)
            self.assertEqual(len(result['outputs']),count)
            self.assertIsNone(result['selected'])
            if count==6:
                low=dict(enabled_default=True,high_outputs=['out1','out2'],low_outputs=['out3','out4'],
                    trials=[dict(frequency_hz=800,order=4,family='linkwitz_riley')],evaluation_octaves=.25,phase_step_ms=.5,trial_duration_s=3)
                high=dict(low, high_outputs=['out5','out6'],low_outputs=['out1','out2'],
                          trials=[dict(frequency_hz=3000,order=4,family='linkwitz_riley')])
                config['hat_workflow']['crossover_searches']=[low,high]
                self.assertEqual(len(crossover.search_plans(config,rows)),2)
                config['hat_workflow']['crossover_searches']=[low,low]
                with self.assertRaises(ValueError):
                    crossover.search_plans(config,rows)

    def test_fixed_left_reference_measurement_restores_without_candidate(self):
        self.config['measurement']['positions']=['driver_center','driver_left','driver_right']
        self.config['outputs'][2].update(enabled=False,muted=True)
        with tempfile.TemporaryDirectory() as folder, patch.object(hat,'measure_virtual_reference',
                return_value=dict(accepted=False,outputs=[],reason='mock reference')) as reference:
            # One logical output cannot request the multi-output reference, but
            # the position and measurement-only restore path must still work.
            destination=self.run_worker(Path(folder),lambda:None,
                lambda probe,*args:self.capture(probe,*args),
                options=dict(layout='single',position='driver_left',fir=True,timing=True,
                             compare_filters=True,virtual_design=True,measurement_only=True))
            report=hat_profile.read(destination/'report.json')
            baseline = destination/'initial-positions'/'driver_left'/'ch1'
            route = hat_profile.read(baseline/'A-configuration.json')
            self.assertEqual([x['parameters']['gain'] for x in route['filters'].values() if x['type']=='Gain'], [0.])
            self.assertLessEqual(hat_profile.read(baseline/'level.json')['final_state']['output_peak_dbfs'],
                                 self.config['outputs'][0]['measurement_max_dbfs'])
            self.assertEqual(report['positions'],['driver_left'])
            self.assertTrue(report['complete'])
            self.assertTrue(report['measurement_only'])
            self.assertTrue((destination/'initial-positions'/'driver_left'/'ch1'/'A-1.npz').exists())
            self.assertFalse((destination/'candidate.json').exists())
            self.assertEqual(fingerprint(self.client.config),fingerprint(self.original))
            self.assertTrue(self.client.muted)
            reference.assert_not_called()
        with self.assertRaises(ValueError):
            hat.selected_positions(self.config,'single','invalid')

    def test_virtual_reference_precedes_optional_candidate_budget(self):
        self.hw['max_iterations'] = 1
        self.hw['max_total_signal_seconds'] = 100
        with tempfile.TemporaryDirectory() as folder, patch.object(hat, 'measure_virtual_reference',
                side_effect=ValueError('reference priority reached')) as reference:
            with self.assertRaisesRegex(ValueError, 'reference priority reached'):
                self.run_worker(Path(folder), lambda: None, lambda probe,*args:self.capture(probe,*args),
                    options=dict(layout='single', fir=True, timing=True, compare_filters=True, virtual_design=True))
            reference.assert_called_once()
            self.assertTrue(self.client.muted)
            self.assertEqual(fingerprint(self.client.config), fingerprint(self.original))

    def test_virtual_design_accepts_new_reference_for_saved_baseline(self):
        from types import SimpleNamespace
        from script.raspi_drc import virtual_design
        model=SimpleNamespace(positions=['driver_center'], outputs=['out1','out3'], records=[])
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'old-baseline').mkdir()
            atomic_json(root/'old-baseline'/'report.json',dict(initial_positions=[],options={}))
            with patch.object(virtual_design,'load_model',return_value=model) as load_data, \
                    patch.object(virtual_design,'design',return_value={}), \
                    patch.object(virtual_design,'validate_coherent_model',return_value={}) as validate, \
                    patch.object(virtual_design,'save_model'), patch.object(virtual_design,'atomic_json'):
                result=virtual_design.from_run(root/'old-baseline',self.config,destination=root/'prediction',
                                               coherent_source=root/'new-reference')
            self.assertEqual(load_data.call_args.args[0],root/'old-baseline')
            validate.assert_called_once_with(root/'new-reference',self.config,model.positions)
            self.assertEqual(result['source_run'],'old-baseline')
            self.assertEqual(result['coherent_source_run'],'new-reference')

    def test_virtual_reference_reuses_matching_recordings(self):
        self.config['outputs'][2].update(enabled=False, muted=True)
        rows=hat.output_plan(self.config)
        route,_=hat.protected_preview(self.config,self.hw['measurement_capture_device'],self.hw['playback_device'],measurement_output='out1')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            baseline=root/'baseline';(baseline/'ch1').mkdir(parents=True)
            atomic_json(baseline/'ch1'/'A-configuration.json',route)
            atomic_json(baseline/'ch1'/'level.json',dict(input_dbfs=-20))
            previous=root/'prior-reference';(previous/'out1').mkdir(parents=True)
            low=max(rows[0]['measurement_hz'][0]*1.1,1000)
            high=min(rows[0]['measurement_hz'][1]/1.1,8000)
            atomic_json(previous/'report.json',dict(reference='out1',band_hz=[low,high]))
            for step in route['pipeline'][1:]:
                route['filters'][step['names'][-1]]['parameters']['clip_limit']=float(rows[0]['measurement_max_dbfs'])
            atomic_json(previous/'out1'/'configuration.json',route)
            mask=np.ones(len(hat.core.GRID),dtype=bool)
            for repeat in (1,2):
                stem=previous/'out1'/f'A-{repeat}'
                atomic_json(stem.with_suffix('.json'),dict(common_reference=dict(reference_rematch_correlation=.95,drift_ppm=0)))
                np.savez_compressed(stem.with_suffix('.npz'),frequency=hat.core.GRID,valid=mask,phase_valid=mask,
                    phase_reference='common_reference',reference_id='out1',transfer_real=mask.astype(float),transfer_imag=np.zeros(len(mask)))
            with patch.object(hat,'RUNS_DIR',root), patch.object(hat,'check_configuration'), patch.object(hat,'check_microphone'), \
                    patch.object(hat,'HatProbe') as probe:
                from unittest.mock import Mock
                transition=Mock();spend=Mock();destination=root/'new-reference'
                result=hat.measure_virtual_reference(self.config,rows,{'out1':-20},destination,None,transition,lambda:None,
                    None,spend,lambda *a,**k:None,baseline_root=baseline,reuse_roots=[previous])
            probe.assert_not_called();transition.switch.assert_not_called();spend.assert_not_called()
            self.assertEqual(len(result['outputs'][0]['trials']),2)
            self.assertTrue(all('reused_from' in trial for trial in result['outputs'][0]['trials']))
            self.assertTrue((destination/'out1'/'A-2.npz').is_file())

    def test_virtual_design_measures_only_ranked_family(self):
        self.config['outputs'][2].update(enabled=False, muted=True)
        self.hw['max_iterations'] = 1
        with tempfile.TemporaryDirectory() as folder:
            destination=self.run_worker(Path(folder),lambda:None,
                lambda probe,*args:self.capture(probe,*args),
                options=dict(layout='single',fir=True,compare_filters=True,virtual_design=True))
            report=hat_profile.read(destination/'report.json')
            self.assertTrue(report['virtual_design']['predicted'])
            self.assertTrue(report['complete'])
            measured=[kind for kind,row in report['multipoint_modes'].items() if row.get('complete')]
            self.assertEqual(len(measured),1)
            self.assertEqual(measured[0],report['virtual_design']['selected'])
            self.assertTrue(self.client.muted)
            self.assertTrue((destination/'virtual-design'/'model.npz').is_file())

    def test_two_virtual_candidates_through_real_comparison(self):
        from script.raspi_drc import virtual_design
        self.config['outputs'][2].update(enabled=False,muted=True)
        self.hw['max_iterations']=2
        self.config['target_points']=[[f,0.] for f,_ in self.config['target_points']]
        self.acoustic_peak_gain_db=15
        def proposed(gain):
            peak=dict(type='PK',frequency_hz=800,q=1.,gain_db=gain)
            return dict(selected='iir',modes={'iir':dict(filters={'out1':[peak]},firs={})})
        def residual(*args,**kwargs):
            args[5].mkdir()
            return proposed(-2.2)
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(virtual_design,'from_run',return_value=proposed(-1.2)), \
             patch.object(virtual_design,'residual_feedback',side_effect=residual):
            dest=self.run_worker(Path(folder),lambda:None,lambda probe,*args:self.capture(probe,*args),
                options=dict(layout='single',fir=True,compare_filters=True,virtual_design=True))
            report=hat_profile.read(dest/'report.json')
            event=report['multipoint_feedback'][-1]
            self.assertEqual(event['iteration'],2)
            self.assertTrue(event['accepted'],event.get('decision',event['reason']))
            self.assertEqual(report['feedback_transaction']['best_iteration'],2)
            self.assertEqual(report['selected_filters'],proposed(-2.2)['modes']['iir']['filters'])
            hat_profile.measured_candidate(dest,self.config)
            self.assertTrue(self.client.muted)

    def test_virtual_feedback_keeps_best_on_convergence(self):
        self.config['outputs'][2].update(enabled=False,muted=True)
        self.hw['max_iterations']=2
        with tempfile.TemporaryDirectory() as folder:
            destination=self.run_worker(Path(folder),lambda:None,lambda probe,*args:self.capture(probe,*args),
                options=dict(layout='single',fir=True,compare_filters=True,virtual_design=True))
            report=hat_profile.read(destination/'report.json')
            tx=report['feedback_transaction']
            best=hat_profile.read(destination/'best-measured.json')
            event=report['multipoint_feedback'][-1]
            self.assertTrue(report['complete'])
            self.assertFalse(event['accepted'])
            self.assertIn('収束',event['reason'])
            self.assertEqual(tx['termination'],event['reason'])
            self.assertEqual(tx['best_iteration'],1)
            self.assertEqual(best['iteration'],1)
            self.assertEqual(best['mode'],report['filter_comparison']['selected'])
            self.assertEqual(best['manifest']['configuration_hash'],tx['measured_path_id'])
            converted,_=hat.combined.unity_playback(best['candidate'],best['manifest'])
            self.assertEqual(fingerprint(converted),tx['best_measured_candidate_id'])
            self.assertTrue(report['virtual_design']['fir_comparisons'])
            hat_profile.measured_candidate(destination,self.config)
            best['iteration']=2
            atomic_json(destination/'best-measured.json',best)
            with self.assertRaisesRegex(ValueError,'最良実測経路'):
                hat_profile.measured_candidate(destination,self.config)
            self.assertTrue(self.client.muted)

    def test_multipoint_mode_ranking_and_legacy_grid(self):
        frequencies=hat.core.GRID[(hat.core.GRID>=200)&(hat.core.GRID<=2000)]
        def result(after):
            group=dict(id='all',frequency_hz=frequencies.tolist(),before=[4.]*len(frequencies),
                       after=[after]*len(frequencies),target=[0.]*len(frequencies),baseline_drift_db=.1,
                       anchor_db=2.,attenuation_db=-1.)
            return dict(accepted=True,points=[dict(position=position,groups=[group]) for position in ('center','left')])
        selection=hat.rank_multipoint_modes({'iir':result(3.),'fir':result(1.),'hybrid':result(2.)}, self.config)
        self.assertEqual(selection['selected'],'fir')
        targets=hat.search_target_curves(self.config,result(1.)['points'])
        self.assertEqual(len(targets),7)
        self.assertEqual(targets[0]['score'],min(row['score'] for row in targets))
        means=hat.multipoint_mean_groups(result(1.)['points'])
        self.assertEqual(means[0]['anchor_db'],3.)
        self.assertEqual(means[0]['after'],[1.]*len(frequencies))
        values,valid=hat.core.expand_measurement_grid(hat.core.LEGACY_GRID,
            np.zeros(len(hat.core.LEGACY_GRID)),np.ones(len(hat.core.LEGACY_GRID),dtype=bool))
        self.assertGreater(hat.core.GRID[-1],19000)
        self.assertFalse(valid[hat.core.GRID>16000].any())
        self.assertEqual(values.shape,hat.core.GRID.shape)
        budget=hat.multipoint_comparison_settings()
        self.assertEqual(hat.measurement_budget(self.config,dict(layout='multi',compare_filters=True,multipoint_budget=budget))['max_job_seconds'],budget['max_job_seconds'])
        with self.assertRaises(ValueError):
            hat.measurement_budget(self.config,dict(layout='single',compare_filters=True,multipoint_budget=budget))

    def test_continuation_budget_counts_prior_and_retry_signals(self):
        import wave
        with tempfile.TemporaryDirectory() as temporary, patch.object(hat,'RUNS_DIR',Path(temporary)):
            root=Path(temporary)/'hat_measurement'
            run_id='a'*32
            prior=root/run_id
            retry=root/('b'*32)
            prior.mkdir(parents=True)
            retry.mkdir()
            options=dict(retry_from=run_id,layout='single',snr_mode='quiet',
                         target_points=self.config['target_points'])
            atomic_json(prior/'report.json',dict(complete=False,simulated=False,
                settings_hash=fingerprint(self.config),positions=hat.measurement_positions(self.config)[:1],
                snr_mode='quiet',target_points=options['target_points'],
                electrical_diagnostics=[dict(output=output,input_channel=adc,
                    levels=[dict(valid=True),dict(valid=True)],thd=[dict(valid=True)])
                    for output,adc in hat.diagnostics.LOOPBACK_PORTS.items()]))
            atomic_json(prior/'resolution.json',dict(state='restored'))
            atomic_json(prior/'failure.json',dict(reason='補正設計に使用できる実測帯域がありません'))
            atomic_json(retry/'conditions.json',dict(options=options))
            for folder,seconds in [(prior,3),(retry,2)]:
                with wave.open(str(folder/'test-signal.wav'),'wb') as stream:
                    stream.setparams((1,2,8000,0,'NONE','not compressed'))
                    stream.writeframes(b'\x00'*(seconds*8000*2))
            budget=hat.measurement_budget(self.config,options)
            self.assertEqual(budget['max_total_signal_seconds'],
                             self.config['hat_workflow']['max_total_signal_seconds']-5)
            self.assertEqual(hat.measurement_budget(self.config,dict(options,snr_mode='engine_running'))['max_total_signal_seconds'],
                             self.config['hat_workflow']['max_total_signal_seconds']-5)
            atomic_json(prior/'resolution.json',dict(state='pending'))
            with self.assertRaises(ValueError):
                hat.measurement_budget(self.config,options)

    def test_multipoint_rejects_a_candidate_that_regresses_at_one_point(self):
        row = self.config['outputs'][0]
        frequency = 800.
        response = hat.core.peak_response(frequency, 5, 6)
        target = hat.core.target(self.config)
        valid = (hat.core.GRID >= 300) & (hat.core.GRID <= 2000)
        spread = np.zeros_like(response)
        baseline = (target+response, valid, spread)
        captures = {'center': {'all': ([baseline, (target, valid, spread), baseline], {'id': 'all'})},
                    'left': {'all': ([baseline, (target+2*response, valid, spread), baseline], {'id': 'all'})}}
        result = hat.compare_positions(self.config, [row], [('all', {row['id']: 1.})],
                                       captures, {row['id']: [{'frequency_hz': frequency}]}, {})
        self.assertTrue(result['points'][0]['accepted'])
        self.assertFalse(result['points'][1]['accepted'])
        self.assertFalse(result['accepted'])

    def test_position_wait_allows_stale_heartbeat_but_resume_requires_fresh_heartbeat(self):
        receiver = Mock()
        now = time.monotonic()
        receiver.recv.side_effect = [struct.pack('d', now-5), BlockingIOError(), BlockingIOError(),
                                     struct.pack('d', now), BlockingIOError(), BlockingIOError()]
        monitor = hat.Monitor(receiver, 4, 30)
        monitor(allow_stale=True)
        with self.assertRaisesRegex(ValueError, '監視接続'):
            monitor()
        monitor()
        monitor.start -= 31
        with self.assertRaisesRegex(ValueError, '測定時間上限'):
            monitor(allow_stale=True)

    def test_position_confirmation_revalidates_settings_before_resuming(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            self.client.set_volume(0)
            transition = hat.TrialTransition(self.client, destination, self.original)

            def confirm():
                request = hat_profile.read(destination/'progress.json')
                atomic_json(destination/'position-confirmation.json', request)

            def changed_settings():
                raise ValueError('設定変更')

            with self.assertRaisesRegex(ValueError, '設定変更'):
                hat.wait_for_position('driver_left', destination, transition, lambda: None, confirm, changed_settings)
            self.assertTrue(self.client.muted)
            self.assertEqual(self.client.volume, -60)
            self.assertEqual(self.client.config, self.original)

    def test_quality_failure_resumes_only_failed_repeat(self):
        self.config['outputs'][2].update(enabled=False, muted=True)
        self.hw['max_iterations'] = 1
        analyze = hat.core.analyze
        analyses = 0
        def analyze_with_failure(*args, **kwargs):
            nonlocal analyses
            analyses += 1
            if analyses == 2:
                raise hat.core.QualityError('SNR不足 12.0 dB', snr_db=12.)
            magnitude, valid, quality = analyze(*args, **kwargs)
            if analyses == 4:
                valid[:] = False
            return magnitude, valid, quality

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root/'job'
            paused = []
            def confirm():
                self.assertTrue(self.client.muted)
                self.assertEqual(self.client.volume, -60)
                request = hat_profile.read(destination/'progress.json')
                self.assertEqual(request['stage'], '測定の再試行待ち')
                paused.append((request['measurement_stage'], request['repeat']))
                atomic_json(destination/'position-confirmation.json', request)

            with patch.object(hat.core, 'analyze', side_effect=analyze_with_failure):
                self.run_worker(root, lambda: None, lambda probe, *args: self.capture(probe, *args),
                                wait_monitor=confirm, current_settings=lambda: self.config)
            self.assertTrue(hat_profile.read(destination/'report.json')['complete'])
            self.assertEqual(paused, [('A', 2), ('B1', 1)])
            measurements = [label for _, label, _ in self.captures]
            self.assertEqual(measurements.count('A-1'), 1)
            self.assertEqual(measurements.count('A-2'), 1)
            self.assertEqual(measurements.count('A-2-retry-1'), 1)
            self.assertEqual(measurements.count('B1-1'), 1)
            self.assertEqual(measurements.count('B1-1-retry-1'), 1)
            self.assertFalse(hat_profile.read(destination/'ch1'/'A-2.json')['passed'])
            self.assertTrue((destination/'ch1'/'A-2-retry-1.npz').exists())

    def test_persistent_band_failure_retains_valid_recording_after_one_retry(self):
        from script.raspi_drc.measurement import measure_repeats
        quality = dict(self.config['quality'], partial_band_retries=1)
        grid = hat.core.GRID
        required = (grid >= 100) & (grid <= 4000)
        valid = required & (grid >= 500)
        retries = []
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(hat.core, 'analyze', return_value=(np.zeros(len(grid)), valid, {})):
                _, mask, _, records = measure_repeats(folder, 'B', None, None, 0, 0, [20, 16000],
                    2, None, quality, 2, lambda repeat, stem: (np.zeros(1), {}),
                    retry=lambda repeat, error: retries.append(repeat) or True, required_band=required)
            self.assertEqual(retries, [1, 2])
            np.testing.assert_array_equal(mask, valid)
            self.assertTrue(all(record['partial_band_after_retry'] for record in records))
            self.assertTrue((Path(folder)/'B-1-retry-1.npz').exists())

    def test_combined_snr_exhaustion_continues_remaining_paths(self):
        self.config['quality']['partial_band_retries'] = 1
        self.config['outputs'][2]['route'] = [0, 1]
        rows = hat.output_plan(self.config)
        best = {row['id']: [] for row in rows}
        pair = hat.combined.matched_playback(self.config, self.hw['playback_device'], self.hw['playback_device'], best)
        transitions = Mock()
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(hat, 'check_configuration'), patch.object(hat, 'check_microphone'), \
                    patch.object(hat, 'HatProbe') as probe, \
                    patch.object(hat, 'search_level', side_effect=ValueError('測定レベル上限に到達してもSNR不足')):
                probe.return_value.max_input.return_value = 0.
                result = hat.measure_combined(self.config, rows, pair, best, {row['id']: -45 for row in rows},
                    Path(folder), self.client, transitions, lambda: None, None, lambda _: None,
                    lambda *args, **kwargs: None, lambda _: None)
        self.assertEqual([row['id'] for row in result], ['all', 'left', 'right'])
        self.assertTrue(all(row['deferred'] for row in result))
        self.assertEqual(transitions.quiet_mute.call_count, 3)
        self.assertFalse(hat.combined.accept_groups(result, self.config))

    def test_measured_candidate_and_isolated_outputs(self):
        self.config['outputs'][2]['route'] = [0, 1]
        # Different resonances make the change in stereo balance measurable.
        # Use the same acoustic paths for individual and combined captures.
        def capture(probe, *args):
            return self.capture(probe,*args,peak_gains={0:9,2:5})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            destination = self.run_worker(root, lambda: None, capture)
            report = json.loads((destination/'report.json').read_text())
            self.assertTrue(report['complete'])
            self.assertTrue(report['combined']['complete'])
            self.assertEqual([row['id'] for row in report['combined']['groups']], ['all','left','right'])
            self.assertTrue(report['combined']['accepted'], report['combined']['reason'])
            balance = report['combined']['stereo_balance']
            self.assertTrue(balance['accepted'])
            self.assertGreater(balance['improvement_db'],balance['baseline_drift_db'])
            self.assertEqual([row['id'] for row in report['outputs']], ['out1', 'out3'])
            group = report['combined']['groups'][0]
            folder = destination/'combined-all'
            level = hat_profile.read(folder/'level.json')
            weights = level['weights']
            details = {key:value for key,value in level.items() if key not in ('input_dbfs','weights')}
            routes = [hat_profile.read(folder/f'{label}-configuration.json') for label in ('A','B')]
            best = {row['id']: row['best_filters'] for row in report['outputs']}
            self.assertEqual(hat.resume_combined_group(self.config, folder, routes, details, weights,
                                                        hat.output_plan(self.config), best, group), group)
            with self.assertRaisesRegex(ValueError, '採否結果'):
                hat.resume_combined_group(self.config, folder, routes, details, weights,
                                          hat.output_plan(self.config), best, dict(group, accepted=False))
            for result in report['outputs']:
                self.assertTrue(result['accepted'], result['reason'])
                self.assertGreater(result['improvement_db'], 0)
                self.assertTrue(result['iterations'])
            for channel in (0, 2):
                self.assertTrue(any(ch == channel and label.startswith('B1') for ch, label, _ in self.captures))
                self.assertTrue(any(ch == channel and label.startswith('A2-1') for ch, label, _ in self.captures))
            self.assertEqual(self.client.config, json.loads((destination/'candidate.json').read_text()))
            self.assertTrue(self.client.muted)
            self.assertEqual(self.client.volume, -60)
            self.assertTrue(self.client.closed)
            # The same measured candidate goes through persistence and recovery.
            trial = root/'hat_measurement'/('a'*32)
            trial.parent.mkdir()
            destination.rename(trial)
            candidate = self.client.config
            marker = trial.parent/'active.json'
            boot = root/'raspiaudio_muted.yml'
            atomic_json(boot, self.original)
            atomic_json(marker, {'id':trial.name})
            factory = lambda: self.client
            with patch.object(hat_profile, 'RUNS_DIR', root), patch.object(hat_profile, 'CONFIG_DIR', root):
                self.assertIsNone(hat_profile.saved_candidate())
                self.client.set_mute(False)
                with self.assertRaisesRegex(ValueError, 'ミュート'):
                    hat_profile.adopt(trial, self.config, factory)
                self.client.set_mute(True)
                with self.assertRaisesRegex(ValueError, '設定変更'):
                    changed = dict(self.config, source='airplay')
                    hat_profile.adopt(trial, changed, factory)
                self.assertEqual(hat_profile.read(boot), self.original)
                self.assertEqual(hat_profile.pending(), trial)

                def interrupted_write(path, data):
                    if path == boot:
                        raise OSError('simulated power loss before commit')
                    atomic_json(path, data)
                with patch.object(hat_profile, 'atomic_json', interrupted_write):
                    with self.assertRaises(OSError):
                        hat_profile.adopt(trial, self.config, factory)
                self.assertEqual(hat_profile.read(boot), self.original)
                self.assertIsNone(hat_profile.saved_candidate())
                hat_profile.restore(trial, client_factory=factory)
                self.assertEqual(self.client.config, self.original)
                self.assertTrue(self.client.muted)
                self.assertIsNone(hat_profile.pending())

                # Repeat the approved candidate installation and commit.
                self.client.set_config(candidate)
                atomic_json(marker, {'id':trial.name})
                saved = hat_profile.adopt(trial, self.config, factory)
                self.assertEqual(saved['id'], trial.name)
                self.assertEqual(hat_profile.read(boot), candidate)
                self.assertEqual(hat_profile.read(trial/'previous_startup.json'), self.original)
                self.assertEqual(hat_profile.saved_candidate(), saved)
                self.assertIsNone(hat_profile.pending())
                self.assertEqual(hat_profile.history()[0]['id'], trial.name)
                self.assertEqual(hat_profile.history()[0]['outputs'], 2)
                with self.assertRaises(ValueError):
                    hat_profile.directory('../'+trial.name)
                # Simulate a power cut after commit, before marker cleanup.
                atomic_json(marker, {'id':trial.name})
                hat_profile.restore(trial, startup=True, client_factory=factory)
                self.assertEqual(self.client.config, candidate)
                self.assertEqual(self.client.volume, -60)
                self.assertTrue(self.client.muted)
                self.assertEqual(hat_profile.saved_candidate(), saved)
                # A protection/settings change must remove the old boot filters.
                hat_profile.invalidate_startup(self.config, factory)
                self.assertIsNone(hat_profile.saved_candidate())
                self.assertFalse(hat_profile.read(boot).get('filters'))
                self.assertTrue(self.client.muted)

    def test_narrow_subwoofer_band(self):
        self.config['outputs'][0].update(enabled=False, muted=True)
        self.config['outputs'][2].update(protection_hz=[25, 180], measurement_hz=[30, 160],
                                         correction_hz=[40, 120])
        self.acoustic_peak_hz = 80
        with tempfile.TemporaryDirectory() as folder:
            destination = self.run_worker(Path(folder), lambda: None, lambda probe, *args: self.capture(probe, *args))
            report = json.loads((destination/'report.json').read_text())
            self.assertTrue(report['complete'])
            result = report['outputs'][0]
            self.assertEqual(result['id'], 'out3')
            self.assertTrue(result['valid_ranges_hz'])
            self.assertTrue(all(40 <= lo < hi <= 120 for lo, hi in result['valid_ranges_hz']))
            self.assertTrue(self.client.muted)

    def test_monitor_loss_after_candidate_switch_restores_original(self):
        def monitor():
            if any(label.startswith('B1') for _, label, _ in self.captures):
                raise ValueError('監視接続途絶')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, '監視接続途絶'):
                self.run_worker(root, monitor, lambda probe, *args: self.capture(probe, *args))
            self.assertEqual(self.client.config, self.original)
            self.assertTrue(self.client.muted)
            self.assertEqual(self.client.volume, -60)
            self.assertTrue(self.client.closed)
            self.assertFalse(json.loads((root/'job'/'report.json').read_text())['complete'])
            self.assertIn('監視接続途絶', (root/'job'/'failure.json').read_text())

    def test_unconfirmed_response_does_not_increase_level(self):
        def capture(probe, waveform, stem, lo, hi):
            self.captures.append(stem.name)
            noise = self.rng.normal(0, 1e-8, (4*hat.FS, 2))
            peaks = [-1000.] * 8
            peaks[probe.channel] = probe.predicted_peak(waveform)
            return noise, peaks, peaks[probe.channel], (0, hat.FS//2), hat.FS
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, '音響反応'):
                self.run_worker(Path(folder), lambda: None, capture)
            self.assertEqual(self.captures, ['level-01'])
            self.assertEqual(self.client.config, self.original)
            self.assertTrue(self.client.muted)

    def test_pending_audition_watchdog_mutes_on_disconnect(self):
        from script.raspi_drc import server
        self.client.set_mute(False)
        state = SimpleNamespace(lock=threading.Lock(), hat_audition_token='test', hat_audition_deadline=0)
        report = dict(configuration_hash=fingerprint(self.original), clipped_samples=0)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(hat_profile, 'RUNS_DIR', root), \
                 patch.object(server, 'CamillaControl', return_value=self.client), \
                 patch.object(server.time, 'sleep'):
                server.watch_hat_audition(state, 'test', root, report, [-100]*8)
            self.assertTrue(self.client.muted)
            self.assertIsNone(state.hat_audition_token)
            self.assertIn('監視接続', (root/'progress.json').read_text())

    def test_combined_routes_match_gain_and_limit_4_6_8_outputs(self):
        from script.raspi_drc import combined
        for count in (4, 6, 8):
            config = deepcopy(self.config)
            for index, row in enumerate(config['outputs']):
                if index < count:
                    physical = row['physical_channel']
                    row.update(deepcopy(config['outputs'][0]), id=f'out{physical}', physical_channel=physical,
                               enabled=True, muted=False, route=[1,0] if physical%2 else [0,1])
                    if physical > 4:
                        row.update(protection_hz=[1000,20000],measurement_hz=[2000,16000],correction_hz=[2500,12000])
                else:
                    row.update(enabled=False, muted=True)
            rows = hat.output_plan(config)
            best = {row['id']: [dict(type='PK',frequency_hz=800 if row['physical_channel']<=4 else 4000,q=1,gain_db=-3)] for row in rows}
            pair = combined.matched_playback(config, self.hw['playback_device'], self.hw['playback_device'], best)
            self.assertNotIn('target_level', pair[0][0]['devices'])
            from script.raspi_drc.camilla import protected_preview
            isolated, _ = protected_preview(config, self.hw['measurement_capture_device'],
                                            self.hw['playback_device'], measurement_output=rows[0]['id'])
            self.assertEqual(isolated['devices']['target_level'], self.hw['measurement_target_level'])
            check_configuration(isolated)
            self.assertEqual([row.get('headroom_gain_db') for row in pair[0][1]['outputs']],
                             [row.get('headroom_gain_db') for row in pair[1][1]['outputs']])
            self.assertEqual(len({row['headroom_gain_db'] for row in pair[1][1]['outputs'] if not row['muted']}), 1)
            name, weights = combined.groups(rows, ['all','left','right'])[0]
            self.assertEqual(name, 'all')
            routes, details = combined.measurement_pair(config, pair, weights, rows, {row['id']:-45 for row in rows})
            self.assertAlmostEqual(details['cap_dbfs'], -45-20*np.log10(count))
            self.assertEqual(len(details['guarded_outputs']), count)
            for route in routes:
                self.assertEqual(route['devices']['target_level'], self.hw['measurement_target_level'])
                check_configuration(route)
                mapping = route['mixers']['routing']['mapping']
                self.assertEqual([m['dest'] for m in mapping if not m['mute']], list(range(count)))
                client = FakeCamilla(route)
                client.set_volume(0)
                probe = hat.HatProbe(dict(output_limit_dbfs=details['cap_dbfs']), rows, Path('.'), client, lambda:None)
                waveform = np.random.default_rng(42).uniform(-1,1,hat.FS)
                self.assertLessEqual(probe.predicted_peak(waveform), details['cap_dbfs']-3+1e-8)
            self.assertEqual([f['parameters']['gain'] for f in routes[0]['filters'].values() if f['type']=='Gain'],
                             [f['parameters']['gain'] for f in routes[1]['filters'].values() if f['type']=='Gain'])

    def test_adaptive_comparison_no_fixed_loss(self):
        from script.raspi_drc import combined
        rows=hat.output_plan(self.config)
        weights=combined.groups(rows,['all'])[0][1]
        pair=combined.matched_playback(self.config,self.hw['playback_device'],self.hw['playback_device'],
            {row['id']:[] for row in rows},delays={rows[0]['id']:9})
        routes,info=combined.measurement_pair(self.config,pair,weights,rows,
            {r['id']:-35 for r in rows},use_sweep_peak=True,use_approved_cap=True,adaptive_stimulus=True)
        records=info['path_records']
        self.assertEqual(len(records),2)
        self.assertEqual(records[0]['input_ceiling_dbfs'],records[1]['input_ceiling_dbfs'])
        for route,record in zip(routes,records):
            check_configuration(route)
            for out in record['outputs']:
                self.assertEqual(out['headroom_gain_db'],0.)
                self.assertLessEqual(out['peak_bound_before_group_dbfs']+record['input_ceiling_dbfs'],info['cap_dbfs']-3)
            for f in route['filters'].values():
                if f['type']=='Gain':
                    self.assertEqual(f['parameters']['gain'],0.)
                if f['type']=='Limiter':
                    self.assertEqual(f['parameters']['clip_limit'],info['cap_dbfs'])

    def test_adaptive_baseline_preserves_route_and_output_cap(self):
        from script.raspi_drc import combined
        rows = hat.output_plan(self.config)
        weights = combined.groups(rows, ['all'])[0][1]
        pair = combined.matched_playback(self.config, self.hw['playback_device'],
            self.hw['playback_device'], {row['id']: [] for row in rows})
        peaks = {row['id']: -45 for row in rows}
        routes, info = combined.measurement_pair(self.config, pair[:1], weights, rows, peaks,
            use_sweep_peak=True, adaptive_stimulus=True)
        route = routes[0]
        check_configuration(route)
        self.assertEqual(info['attenuation_db'], 0.)
        self.assertLessEqual(info['cap_dbfs'], min(row['measurement_max_dbfs'] for row in rows))
        for filt in route['filters'].values():
            if filt['type']=='Gain':
                self.assertEqual(filt['parameters']['gain'], 0.)
            if filt['type']=='Limiter':
                self.assertEqual(filt['parameters']['clip_limit'], info['cap_dbfs'])
        settings = dict(output_limit_dbfs=info['cap_dbfs'], measurement_hz=info['measurement_hz'],
                        signal_seconds=self.hw['signal_seconds'], duration_s=self.config['measurement']['duration_s'])
        client = FakeCamilla(route)
        client.set_volume(0)
        probe = hat.HatProbe(settings, rows, Path('.'), client, lambda: None)
        maximum = probe.max_input()
        sweep = hat.core.make_signal(*info['measurement_hz'], settings['duration_s'], maximum)[0]
        self.assertLessEqual(probe.predicted_peak(sweep), info['cap_dbfs']-3+1e-6)

    def test_adaptive_start_respects_both_bounds_and_generator_floor(self):
        rows = hat.output_plan(self.config)
        weights = hat.combined.groups(rows,['all'])[0][1]
        pair = hat.combined.matched_playback(self.config,self.hw['playback_device'],
            self.hw['playback_device'],{row['id']:[] for row in rows})
        gain = pair[0][1]['common_safety_db']
        for peak,approved in [(-55,True),(-55,False),(-82,False)]:
            with self.subTest(peak=peak,approved=approved):
                _,info = hat.combined.measurement_pair(self.config,pair,weights,rows,
                    {r['id']:peak for r in rows},use_sweep_peak=True,
                    use_approved_cap=approved,adaptive_stimulus=True)
                paths = info['path_records']
                bound = max(o['peak_bound_before_group_dbfs'] for p in paths for o in p['outputs'])
                ceiling = info['cap_dbfs']-3-bound-.05
                initial = paths[0]['initial_input_ceiling_dbfs']
                self.assertEqual(initial,paths[1]['initial_input_ceiling_dbfs'])
                self.assertLessEqual(initial,gain+info['initial_dbfs']-info['cap_dbfs']+1e-9)
                self.assertLessEqual(initial+bound,info['initial_dbfs']-3.05+1e-9)
                if approved:
                    self.assertEqual(initial,gain+ceiling+info['initial_dbfs']-info['cap_dbfs'])
                elif peak == -55:
                    self.assertEqual(initial,-90)
                else:
                    # Even the lowest supported stimulus would exceed the limit.
                    self.assertLess(initial,-90)
                    with patch.object(hat,'search_level') as search, patch.object(hat,'check_microphone'), \
                            patch.object(hat,'HatProbe') as probe, tempfile.TemporaryDirectory() as tmp:
                        probe.return_value.max_input.return_value = 0.
                        with self.assertRaisesRegex(ValueError,'初期入力レベル'):
                            hat.measure_combined(self.config,rows,pair[:1],{},
                                {r['id']:peak for r in rows},Path(tmp),self.client,Mock(),
                                lambda:None,None,Mock(),Mock(),Mock(),baseline_only=True,
                                captured_groups={},limit_to_confirmed=True)
                        search.assert_not_called()

    def test_combined_sweep_peak_uses_available_level_without_raising_cap(self):
        from script.raspi_drc import combined
        config = self.config
        rows = hat.output_plan(config)
        best = {row['id']: [] for row in rows}
        selected = combined.groups(rows, ['all'])[0][1]
        pair = combined.matched_playback(config, self.hw['playback_device'], self.hw['playback_device'], best)
        peaks = {row['id']: -45 for row in rows}
        _, conservative = combined.measurement_pair(config, pair, selected, rows, peaks)
        routes, details = combined.measurement_pair(config, pair, selected, rows, peaks, use_sweep_peak=True)
        self.assertEqual(details['cap_dbfs'], conservative['cap_dbfs'])
        self.assertGreater(details['attenuation_db'], conservative['attenuation_db'])
        settings = dict(output_limit_dbfs=details['cap_dbfs'], measurement_hz=details['measurement_hz'],
                        signal_seconds=self.hw['signal_seconds'], duration_s=config['measurement']['duration_s'])
        for route in routes:
            check_configuration(route)
            client = FakeCamilla(route)
            client.set_volume(0)
            probe = hat.HatProbe(settings, rows, Path('.'), client, lambda: None)
            self.assertAlmostEqual(probe.max_input(), 0.)
            tone = np.pad(probe.level_tone(0), (hat.FS//4, hat.FS//4))
            sweep = hat.core.make_signal(*details['measurement_hz'], settings['duration_s'], 0)[0]
            maximum = max(probe.predicted_peak(tone), probe.predicted_peak(sweep))
            self.assertLessEqual(maximum, details['cap_dbfs']-3)
            self.assertGreater(maximum, details['cap_dbfs']-3.1)

    def test_combined_approved_ceiling_preserves_initial_and_per_channel_limits(self):
        from script.raspi_drc import combined
        config = deepcopy(self.config)
        for row in config['outputs'][:4]:
            row.update(deepcopy(config['outputs'][0]), id=f'out{row["physical_channel"]}',
                       physical_channel=row['physical_channel'], enabled=True, muted=False,
                       route=[1,0] if row['physical_channel']%2 else [0,1])
        rows = hat.output_plan(config)
        pair = combined.matched_playback(config, self.hw['playback_device'], self.hw['playback_device'],
                                         {row['id']: [] for row in rows})
        peaks = {row['id']: -45 for row in rows}
        for name, weights in combined.groups(rows, ['all','left','right']):
            selected = [row for row in rows if row['id'] in weights]
            routes, details = combined.measurement_pair(config, pair, weights, rows, peaks,
                                                       use_sweep_peak=True, use_approved_cap=True)
            reduction = 20*np.log10(len(selected))
            self.assertAlmostEqual(details['cap_dbfs'], min(row['measurement_max_dbfs'] for row in selected)-reduction)
            self.assertAlmostEqual(details['initial_dbfs'], min(row['initial_dbfs'] for row in selected)-reduction)
            self.assertEqual(details['level_ceiling_method'], 'approved')
            settings = dict(output_limit_dbfs=details['cap_dbfs'], measurement_hz=details['measurement_hz'],
                            signal_seconds=self.hw['signal_seconds'], duration_s=config['measurement']['duration_s'])
            for route in routes:
                check_configuration(route)
                client = FakeCamilla(route)
                client.set_volume(0)
                probe = hat.HatProbe(settings, selected, Path('.'), client, lambda: None)
                maximum = probe.max_input()
                initial = min(maximum, maximum+details['initial_dbfs']-details['cap_dbfs'])
                for level, cap in ((initial, details['initial_dbfs']), (maximum, details['cap_dbfs'])):
                    tone = np.pad(probe.level_tone(level), (hat.FS//4, hat.FS//4))
                    sweep = hat.core.make_signal(*details['measurement_hz'], settings['duration_s'], level)[0]
                    self.assertLessEqual(max(probe.predicted_peak(tone), probe.predicted_peak(sweep)), cap+1e-8)
            with self.assertRaises(ValueError):
                combined.measurement_pair(config, pair, weights, rows, dict(peaks, **{selected[0]['id']: 0.}),
                                          use_sweep_peak=True, use_approved_cap=True)

    def test_unity_playback_keeps_final_limit_without_input_clipping(self):
        from script.raspi_drc import combined
        config = deepcopy(self.config)
        config['outputs'][0]['route'] = [0.5, 0.]
        rows = hat.output_plan(config)
        pair = combined.matched_playback(config, self.hw['playback_device'], self.hw['playback_device'],
                                         {row['id']: [] for row in rows})
        original, old = pair[1]
        native, manifest = combined.unity_playback(original, old)
        check_configuration(native)
        self.assertEqual(manifest['configuration_hash'], fingerprint(native))
        self.assertFalse(any(filt['type']=='Gain' for filt in native['filters'].values()))
        for old_row, row in zip(old['outputs'], manifest['outputs']):
            if row['muted']:
                continue
            self.assertEqual(row['headroom_gain_db'], 0.)
            self.assertNotIn('input_limit_dbfs',row)
            self.assertLessEqual(row['predicted_peak_bound_dbfs'],row['cap_dbfs'])
            self.assertAlmostEqual(row['pre_final_peak_bound_dbfs'],
                old_row['predicted_peak_bound_dbfs']-old_row['headroom_gain_db'])
            step=combined.output_step(native,row['physical_channel']-1)
            self.assertEqual([native['filters'][n]['type'] for n in step['names']].count('Limiter'),1)
            self.assertEqual(native['filters'][step['names'][-1]]['parameters'],
                             dict(clip_limit=row['cap_dbfs'],soft_clip=False))
        archived=combined.legacy_unity_playback(original,old)
        self.assertEqual(combined.unity_playback(*archived),(native,manifest))
        self.assertTrue(any('_input_limit_' in n for n in archived[0]['filters']))
        step=combined.output_step(original,0)
        original['filters'][step['names'][-1]]['parameters']['clip_limit']=0.
        old['configuration_hash']=fingerprint(original)
        with self.assertRaisesRegex(ValueError,'最終上限'):
            combined.unity_playback(original,old)

    def test_balanced_peq_uses_measured_common_band_and_cut_only(self):
        from script.raspi_drc import combined
        self.config['outputs'][2]['route'] = [0, 1]
        rows = hat.output_plan(self.config)
        grid = hat.core.GRID
        band = (grid >= 300) & (grid <= 4500)
        target = hat.core.target(self.config)[band]
        excess = -hat.core.peak_response(1280, 2.8, -7)[band]
        groups = []
        for name, response in (('all', target+excess*.5), ('left', target+excess), ('right', target)):
            groups.append(dict(id=name, frequency_hz=grid[band].tolist(), before=response.tolist(),
                               after=response.tolist(), target=target.tolist(), anchor_db=0.,
                               attenuation_db=0., baseline_drift_db=.1))
        previous = {row['id']: [] for row in rows}
        individual = [dict(id=row['id'], frequency_hz=grid[band].tolist()) for row in rows]
        best, prediction = combined.design_balanced_peq(self.config, rows, individual, previous, groups)
        self.assertTrue(best[rows[0]['id']])
        self.assertFalse(best[rows[1]['id']])
        self.assertLess(prediction['predicted_stereo_db'], prediction['baseline_stereo_db'])
        self.assertLess(prediction['predicted_error_db']['all'], prediction['baseline_error_db']['all'])
        self.assertTrue(all(f['gain_db'] <= 0 and 300 <= f['frequency_hz'] <= 4500
                            for filters in best.values() for f in filters))

    def test_combined_regression_leaves_baseline(self):
        # A candidate that helps isolated speakers can worsen their acoustic sum.
        # Make only the simultaneous B sweep worse and verify the actual selected
        # configuration and export data both revert to protected baseline A.
        def capture(probe, waveform, stem, lo, hi):
            recorded, peaks, predicted, noise, trigger = self.capture(probe, waveform, stem, lo, hi)
            if len(probe.channels)>1 and stem.name.startswith('B-'):
                b,a = peak_coefficients(dict(frequency_hz=800,q=1.4,gain_db=12), hat.FS)
                recorded = lfilter(b,a,recorded,axis=0)
            return recorded, peaks, predicted, noise, trigger
        with tempfile.TemporaryDirectory() as folder:
            destination = self.run_worker(Path(folder), lambda: None, capture)
            report = json.loads((destination/'report.json').read_text())
            self.assertTrue(report['complete'])
            self.assertFalse(report['combined']['accepted'])
            self.assertTrue(any(row['accepted'] for row in report['outputs']))
            self.assertTrue(all(not filters for filters in report['selected_filters'].values()))
            self.assertEqual(self.client.config,self.original)
            self.assertFalse((destination/'candidate.json').exists())
            self.assertEqual(hat_profile.read(destination/'resolution.json')['state'],'restored')
            self.assertTrue(self.client.muted)
