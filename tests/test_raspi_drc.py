import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from script.raspi_drc.backend import MockBackend, active_outputs
from script.raspi_drc.model import load, validate
from script.raspi_drc.paths import CONFIG_DIR
from script.raspi_drc.workflow import run


class RaspiDrcTest(unittest.TestCase):
    def setUp(self):
        self.config = load(CONFIG_DIR/'mock_settings.json')

    def test_measurement_heartbeat_does_not_wait_for_api_lock(self):
        import json
        from io import BytesIO
        from unittest.mock import MagicMock, Mock
        from script.raspi_drc.server import Handler

        job = Mock()
        job.poll.return_value = None
        sender = Mock()
        lock = MagicMock()
        lock.__enter__.side_effect = AssertionError('heartbeat acquired the API lock')
        for token, allowed in (('owner', True), ('old-token', False)):
            request = Handler.__new__(Handler)
            request.allowed_origin = Mock(return_value='http://127.0.0.1:8765')
            body = json.dumps({'token': token}).encode()
            request.headers = {'Origin': 'http://127.0.0.1:8765', 'Content-Type': 'application/json',
                               'Content-Length': str(len(body))}
            request.rfile = BytesIO(body)
            request.path = '/api/measurement/heartbeat'
            request.server = Mock(monitor_session=(job, 'owner', sender), lock=lock)
            request.json = Mock()
            request.do_POST()
            if allowed:
                request.json.assert_called_once_with({'ok': True})
            else:
                self.assertEqual(request.json.call_args.args[1], 400)
        sender.send.assert_called_once()
        lock.__enter__.assert_not_called()

    @unittest.skipUnless(Path('/dev/shm').is_dir(), 'Linux tmpfs required')
    def test_measurement_playback_uses_ram_and_archives_after_capture(self):
        import os
        from unittest.mock import Mock, patch
        from scipy.io import wavfile
        from script.raspi_drc.usb_level_check import UsbProbe

        probe = UsbProbe.__new__(UsbProbe)
        probe.config = {'output_limit_dbfs': -5}
        probe.input_channel = 0
        probe.check_unchanged = Mock()
        probe.predicted_peak = Mock(return_value=-30)
        probe.max_input = Mock(return_value=-10)
        waveform = np.linspace(-.01, .01, 4800)
        expected = np.column_stack((np.rint(waveform*2**31), np.zeros(len(waveform)))).astype(np.int32)

        def capture(playback, stem, *args):
            self.assertTrue(os.readlink(f'/proc/self/fd/{playback.fileno()}').startswith('/dev/shm/'))
            self.assertFalse(stem.with_name(stem.name+'-signal.wav').exists())
            rate, samples = wavfile.read(playback)
            self.assertEqual(rate, 48000)
            np.testing.assert_array_equal(samples, expected)
            if stem.name == 'failed':
                raise ValueError('capture interrupted')
            return 'captured'

        with tempfile.TemporaryDirectory() as folder, patch.object(probe, '_capture_pcm', side_effect=capture):
            root = Path(folder)
            self.assertEqual(probe.capture_signal(waveform, root/'success', 100, 2000), 'captured')
            with self.assertRaisesRegex(ValueError, 'capture interrupted'):
                probe.capture_signal(waveform, root/'failed', 100, 2000)
            for stem in ('success', 'failed'):
                rate, samples = wavfile.read(root/f'{stem}-signal.wav')
                self.assertEqual(rate, 48000)
                np.testing.assert_array_equal(samples, expected)

    def test_alsa_inventory_recognizes_usb_output_and_capture(self):
        from script.raspi_drc.devices import inventory
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'cards').write_text(' 3 [Audio ]: USB-Audio - Bravo-X USB Audio\n 7 [Mic ]: USB-Audio - UMIK-1\n')
            (root/'pcm').write_text('03-00: USB Audio : USB Audio : playback 1\n07-00: USB Audio : USB Audio : capture 1\n')
            for card, direction, suffix in ((3, 'Playback', 'p'), (7, 'Capture', 'c')):
                sub = root/f'card{card}'/f'pcm0{suffix}'/'sub0'
                sub.mkdir(parents=True)
                (sub/'status').write_text('state: RUNNING\n' if card == 3 else 'closed\n')
                (sub/'hw_params').write_text('channels: 2\nrate: 48000\nformat: S24_3LE\n' if card == 3 else 'closed\n')
                (root/f'card{card}'/'stream0').write_text(
                    f'{direction}:\n  Interface 1\n    Altset 1\n    Format: S24_3LE\n    Channels: 2\n    Rates: 48000\n')
            result = inventory(root, root/'dev')
            self.assertTrue(result['available'])
            output, mic = result['devices']
            self.assertEqual(output['address'], 'hw:CARD=Audio,DEV=0')
            self.assertEqual(output['substreams'][0]['state'], 'RUNNING')
            self.assertEqual(output['formats'][0]['channels'], '2')
            self.assertEqual(mic['direction'], 'capture')
            self.assertEqual(mic['substreams'][0]['state'], 'closed')
            self.assertFalse(mic['device_node_visible'])
            self.assertFalse(inventory(root/'missing')['available'])

    def test_usb_unfiltered_baseline_and_legacy_measurement_gate(self):
        import json
        from script.raspi_drc.usb_level_check import UsbProbe
        from script.raspi_drc.usb_measurement import settings
        from script.raspi_drc.usb_design import matches_baseline
        config = settings()
        probe = UsbProbe.__new__(UsbProbe)
        probe.config = config
        baseline = dict(title=config['dsp_title'], devices=dict(samplerate=48000,
            capture=dict(device=config['dsp_capture_device'], channels=2, format='S32_LE'),
            playback=dict(device=config['dsp_output_device'], channels=2, format='S32_LE')),
            filters={'safety_gain':dict(type='Gain',parameters=dict(gain=-6))},
            pipeline=[dict(type='Filter',channels=[0,1],names=['safety_gain'])])
        probe.live_config = json.dumps(baseline)
        np.testing.assert_allclose(probe.check_config(), [[10**(-6/20)]]*2)
        baseline['filters']['room_fir_left'] = dict(type='Conv',parameters={})
        probe.live_config = json.dumps(baseline)
        with self.assertRaisesRegex(ValueError,'意図しないフィルター'):
            probe.check_config()
        self.assertTrue(matches_baseline(config, config))
        legacy = dict(config, dsp_title='OpenDRC - Room Music FIR V3.2', dsp_fir_enabled=True)
        self.assertFalse(matches_baseline(legacy, config))

    def test_real_measurement_conditions_and_monitor_timeout(self):
        import struct
        import time
        from unittest.mock import Mock
        from script.raspi_drc.usb_measurement import settings, conditions, Monitor
        config = settings()
        self.assertEqual(conditions(config, [1,2], 'listening_center')['channels'], [1,2])
        for position in ('listening_left', 'listening_right'):
            self.assertEqual(conditions(config, [1,2], position)['channels'], [1,2])
        with self.assertRaises(ValueError):
            conditions(config, [1,2], 'near_left')
        with self.assertRaises(ValueError):
            conditions(config, [9], 'listening_center')
        self.assertEqual(config['output_limit_options_dbfs'], [-30,-25,-20,-15,-10,-5,0])
        self.assertEqual(conditions(config, [1,2], 'listening_center', -25)['output_limit_dbfs'], -25)
        self.assertEqual(conditions(config, [1,2], 'listening_center')['output_limit_dbfs'], 0)
        self.assertEqual(conditions(config, [1,2], 'listening_center', 0)['output_limit_dbfs'], 0)
        with self.assertRaises(ValueError):
            conditions(config, [1,2], 'listening_center', -7)
        with self.assertRaises(ValueError):
            conditions(config, [1,2], 'listening_center', 1)
        receiver = Mock()
        receiver.recv.side_effect = [struct.pack('d', time.monotonic()-5), BlockingIOError(),
                                     struct.pack('d', time.monotonic()), BlockingIOError()]
        monitor = Monitor(receiver, 4, 60)
        with self.assertRaisesRegex(ValueError, '監視接続'):
            monitor()
        monitor()

    def test_real_measurement_reserves_sweep_budget_before_probe(self):
        from unittest.mock import patch
        from script.raspi_drc import usb_measurement as measurement
        config = measurement.conditions(measurement.settings(), [1, 2], 'listening_center')
        config['max_total_signal_seconds'] = 30
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'hardware_check').mkdir()
            destination = root/'measurement'
            destination.mkdir()
            with patch.object(measurement, 'RUNS_DIR', root), patch.object(measurement, 'UsbProbe') as probe:
                self.assertEqual(measurement.run(destination, config, lambda: None), 1)
                probe.assert_not_called()
            self.assertIn('累積音出し時間上限', (destination/'failure.json').read_text())

    def test_real_measurement_worker_with_synthetic_capture(self):
        from unittest.mock import Mock, patch
        from script.raspi_drc import usb_measurement as measurement
        from script.raspi_drc.usb_level_check import UsbProbe
        config = measurement.conditions(measurement.settings(), [1], 'near_left')
        config.update(duration_s=2, measurement_hz=[500, 2000])
        rng = np.random.default_rng(123)
        probe = Mock()
        probe.config = config
        probe.cap = -30
        probe.route_fingerprint.return_value = "synthetic"
        probe.max_input.return_value = -31
        probe.guard.side_effect = lambda x: UsbProbe.guard(probe, x)
        probe.probe.return_value = dict(output_peak_dbfs=-72, peak_dbfs=-66,
            response_dbfs=-70, noise_rms_dbfs=-110, snr_db=40, response_confirmed=True)
        def capture(x, stem, lo, hi):
            reference = probe.guard(x)
            recorded = np.pad(reference * .5, (2400, 48000))
            recorded += rng.normal(0, 1e-9, len(recorded))
            return np.column_stack((recorded, recorded)), [-72, -1000], -72, (0, 0), 0
        probe.capture_signal.side_effect = capture
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'hardware_check').mkdir()
            destination = root/'measurement'
            destination.mkdir()
            with patch.object(measurement, 'RUNS_DIR', root), patch.object(measurement, 'UsbProbe', return_value=probe):
                self.assertEqual(measurement.run(destination, config, lambda: None), 0,
                    (destination/'failure.json').read_text() if (destination/'failure.json').exists() else '')
            import json
            report = json.loads((destination/'report.json').read_text())
            self.assertTrue(report['complete'])
            probe.probe.assert_called_once_with(-31)
            self.assertEqual(len(report['channels'][0]['quality']), 2)
            self.assertTrue(report['channels'][0]['valid_ranges_hz'])

    def test_real_measurement_stops_before_hardware_on_monitor_loss(self):
        from unittest.mock import patch
        from script.raspi_drc.usb_measurement import settings, conditions, run as real_run
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'hardware_check').mkdir()
            destination = root/'job'
            destination.mkdir()
            config = conditions(settings(), [1,2], 'listening_center')
            def lost():
                raise ValueError('監視接続が途絶しました')
            with patch('script.raspi_drc.usb_measurement.RUNS_DIR', root), \
                 patch('script.raspi_drc.usb_measurement.UsbProbe') as probe:
                self.assertEqual(real_run(destination, config, lost), 1)
                probe.assert_not_called()
            self.assertIn('監視接続', (destination/'failure.json').read_text())

    def test_usb_design_common_band_and_fixed_reference(self):
        from script.raspi_drc import usb_design
        from script.raspi_drc.model import atomic_json, fingerprint
        from script.raspi_drc.numerics import core
        config = load()
        conditions = dict(position='listening_center', channels=[1,2], repeats=2, quality=config['quality'])
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)/'center'
            destination.mkdir()
            atomic_json(destination/'conditions.json', conditions)
            metadata = dict(complete=True, simulated=False, settings_hash=fingerprint(conditions),
                            dsp_fingerprint='a'*64, calibration_sha256='b'*64)
            atomic_json(destination/'run.json', metadata)
            report = dict(complete=True, simulated=False, position='listening_center', frequency_hz=core.GRID.tolist(), channels=[])
            for channel, high in ((1, 4000), (2, 2000)):
                directory = destination/f'ch{channel}'
                directory.mkdir()
                mask = (core.GRID >= 300) & (core.GRID <= high) & ((core.GRID <= 700) | (core.GRID >= 900))
                value = 3*np.exp(-np.log(core.GRID/500)**2/.08) - 40
                for repeat in (1,2):
                    np.savez(directory/f'sweep-{repeat}.npz', frequency=core.GRID, magnitude=value, valid=mask)
                report['channels'].append(dict(channel=channel, quality=[{'snr_db':30}]*2,
                    magnitude_db=[float(v) if ok else None for v,ok in zip(value,mask)]))
            atomic_json(destination/'report.json', report)
            profiles = usb_design.load_target_profiles()
            result = usb_design.design(destination, config, profiles=profiles)
            variants = usb_design.candidate_variants(destination)
            self.assertEqual([row['target_profile']['id'] for row in variants],
                             [profile['id'] for profile in profiles])
            self.assertTrue(all(row['reference_db'] == result['reference_db'] for row in variants))
            self.assertTrue(all(row['evaluation_ranges_hz'] == result['evaluation_ranges_hz'] for row in variants))
            self.assertTrue(any(row['target_db'] != result['target_db'] for row in variants[1:]))
            for variant, option in zip(variants, usb_design.candidate_options(variants)):
                self.assertEqual(usb_design.select_candidate(destination, variant['target_profile']['id'], option['revision']), variant)
                self.assertTrue(all(f['gain_db'] <= 0 for row in variant['channels'] for f in row['filters']))
            with self.assertRaises(ValueError):
                usb_design.select_candidate(destination, profiles[-1]['id'], 'stale')
            self.assertLessEqual(result['evaluation_hz'][1], 2000)
            self.assertEqual(len(result['evaluation_ranges_hz']), 2)
            self.assertFalse(any(700 < hz < 900 for hz in result['frequency_hz']))
            self.assertFalse(result['applied'])
            self.assertFalse(result['accepted'])
            for row in result['channels']:
                self.assertTrue(all(f['gain_db'] <= 0 for f in row['filters']))
                self.assertTrue(all(not 700 < f['frequency_hz'] < 900 for f in row['filters']))
                self.assertLessEqual(row['predicted_error_db'], row['before_error_db'])
            import shutil
            additional = []
            for position in ('listening_left', 'listening_right'):
                path = Path(folder)/position
                shutil.copytree(destination, path)
                atomic_json(path/'conditions.json', dict(conditions, position=position))
                atomic_json(path/'report.json', dict(report, position=position))
                atomic_json(path/'run.json', dict(metadata, settings_hash=fingerprint(dict(conditions, position=position))))
                additional.append(path)
            multi = usb_design.design(destination, config, additional)
            self.assertEqual(len(multi['measurement_ids']), 3)
            self.assertEqual(len(multi['position_metrics']), 3)
            self.assertLessEqual(multi['evaluation_hz'][1], 2000)
            for metrics in multi['position_metrics']:
                self.assertLessEqual(metrics['predicted_db'], metrics['before_db'])
            atomic_json(additional[-1]/'run.json', dict(metadata,
                settings_hash=fingerprint(dict(conditions, position='listening_right')), dsp_fingerprint='c'*64))
            with self.assertRaisesRegex(ValueError, 'DSPまたは校正'):
                usb_design.design(destination, config, additional)
            report['complete'] = False
            atomic_json(destination/'report.json', report)
            with self.assertRaises(ValueError):
                usb_design.design(destination, config)

    def test_manual_target_curve_validation_and_design_profile(self):
        from unittest.mock import patch
        import shutil
        from script.raspi_drc import usb_design
        from script.raspi_drc.numerics import core
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copy2(CONFIG_DIR/'target_profiles.json', root/'target_profiles.json')
            with patch.object(usb_design, 'CONFIG_DIR', root):
                state = usb_design.target_editor_state()
                self.assertIsNone(state['custom'])
                points = [[20, 3], [250, 1], [1000, 0], [20000, -3]]
                saved = usb_design.save_custom_target(points, state['revision'])
                self.assertEqual(saved['custom']['target_points'], points)
                self.assertEqual(usb_design.target_editor_state(), saved)

                custom = usb_design.load_target_profiles()[-1]
                self.assertEqual(custom['id'], 'custom')
                modified = usb_design.target_configuration(load(), custom)
                np.testing.assert_allclose(core.target(modified), np.interp(np.log(core.GRID),
                    np.log(np.asarray(points)[:, 0]), np.asarray(points)[:, 1]))
                for invalid in ([[20,0],[20,1]], [[20,0],[1000,100]], [[0,0],[1000,1]]):
                    with self.assertRaises(ValueError):
                        usb_design.save_custom_target(invalid, saved['revision'])
                with self.assertRaises(ValueError):
                    usb_design.save_custom_target(points, None)
                self.assertEqual(usb_design.target_editor_state(), saved)

    def test_hat_target_combination(self):
        from script.raspi_drc.server import hat_design_options, hat_target_selection
        from script.raspi_drc.numerics import core
        config = load()
        available = hat_design_options(config)
        ids = ['standard','bass','clarity','depth']
        combined = hat_target_selection(ids, available)
        self.assertEqual(combined['ids'], ids)
        curves = {row['id']: core.target(dict(config,target_points=row['target_points'])) for row in available['targets']}
        np.testing.assert_allclose(core.target(dict(config,target_points=combined['target_points'])),
                                   curves['bass']+curves['clarity']+curves['depth']-2*curves['standard'], atol=1e-10)
        for invalid in ([], ['bass','bass'], ['unknown'], ['standard','custom'], 'bass'):
            with self.assertRaises(ValueError):
                hat_target_selection(invalid, available)
        restricted = copy.deepcopy(available)
        restricted['target_limits']['gain_db'] = [-1, 1]
        with self.assertRaises(ValueError):
            hat_target_selection(ids, restricted)

    def test_usb_measurement_history_distinguishes_partial_and_comparable_runs(self):
        from unittest.mock import patch
        from script.raspi_drc import usb_design
        from script.raspi_drc.model import atomic_json
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root/'usb_measurement'
            directory.mkdir()
            for index, position, channels, completed, complete in (
                    (1, 'listening_center', [1,2], [1], False),
                    (2, 'listening_center', [2], [2], True),
                    (3, 'listening_left', [1,2], [1,2], True),
                    (4, 'near_right', [2], [2], True)):
                destination = directory/f'{index:032x}'
                destination.mkdir()
                metadata = dict(position=position, channels=channels, complete=complete, simulated=False,
                                dsp_fingerprint='a'*64, calibration_sha256='b'*64)
                atomic_json(destination/'conditions.json', dict(position=position, channels=channels))
                atomic_json(destination/'run.json', metadata)
                atomic_json(destination/'report.json', dict(channels=[dict(channel=ch) for ch in completed]))
                if not complete:
                    atomic_json(destination/'failure.json', {'reason':'停止要求'})
            with patch.object(usb_design, 'RUNS_DIR', root):
                history = {int(row['id'],16):row for row in usb_design.measurement_history()}
            self.assertEqual(history[1]['completed_channels'], [1])
            self.assertEqual(history[1]['status'], 'failed')
            self.assertFalse(history[1]['comparable'])
            self.assertEqual(history[2]['completed_channels'], [2])
            self.assertFalse(history[2]['comparable'])
            self.assertTrue(history[3]['comparable'])
            self.assertEqual(history[4]['position'], 'near_right')
            self.assertFalse(history[4]['comparable'])

    def test_portable_usb_peq_profile_validation_and_roundtrip(self):
        from unittest.mock import patch
        from script.raspi_drc import usb_filter_profile as profiles
        profile = dict(format=profiles.FORMAT, schema_version=1, sample_rate=48000,
                       outputs=[dict(channel=1,filters=[dict(type='PK',frequency_hz=800,q=1.4,gain_db=-2)]),dict(channel=2,filters=[])])
        with tempfile.TemporaryDirectory() as folder, patch.object(profiles,'RUNS_DIR',Path(folder)):
            imported = profiles.import_profile(profile)
            self.assertEqual(imported, profiles.imported_profile())
            self.assertEqual(imported['profile'], profile)
            for key,value in (('gain_db',2),('frequency_hz',25000),('q',100)):
                invalid = copy.deepcopy(profile);invalid['outputs'][0]['filters'][0][key]=value
                with self.assertRaises(ValueError):profiles.import_profile(invalid)
            self.assertEqual(profiles.imported_profile(),imported)
            dated = dict(profile, created_date='2026-12-21')
            self.assertEqual(profiles.import_profile(dated)['profile'], dated)
            self.assertEqual(profiles.imported_profile()['profile'], dated)
            with self.assertRaises(ValueError):
                profiles.import_profile(dict(profile, created_date='2026-02-30'))

    def test_manual_usb_profile_save_and_compile(self):
        from datetime import date
        from unittest.mock import patch
        from script.raspi_drc import usb_filter_profile as profiles
        from script.raspi_drc.usb_trial import compile_trial
        with tempfile.TemporaryDirectory() as folder, patch.object(profiles, 'RUNS_DIR', Path(folder)):
            initial = profiles.manual_profile()
            outputs = copy.deepcopy(initial['profile']['outputs'])
            outputs[0]['filters'] = [dict(type='PK', frequency_hz=800, q=1.4, gain_db=-2)]
            saved = profiles.save_manual_profile(outputs, initial['revision'])
            self.assertEqual(saved, profiles.manual_profile())
            self.assertEqual(saved['profile']['created_date'], date.today().isoformat())
            with self.assertRaises(ValueError):
                profiles.save_manual_profile(outputs, initial['revision'])
            invalid = copy.deepcopy(outputs)
            invalid[0]['filters'][0]['gain_db'] = 2
            with self.assertRaises(ValueError):
                profiles.save_manual_profile(invalid, saved['revision'])
            self.assertEqual(saved, profiles.manual_profile())
            original = dict(devices=dict(playback=dict(channels=2)), filters={}, pipeline=[])
            _, corrected, details = compile_trial(original, [np.ones(1), np.ones(1)], saved['profile'], -8)
            self.assertEqual(details[0]['filters'], outputs[0]['filters'])
            self.assertTrue(any(name.startswith('raspi_trial_1_peq') for name in corrected['filters']))
            self.assertFalse(any(name.startswith('raspi_trial_2_peq') for name in corrected['filters']))
            cleared = profiles.save_manual_profile(initial['profile']['outputs'], saved['revision'])
            self.assertFalse(any(row['filters'] for row in cleared['profile']['outputs']))

    def test_trial_compilation_and_feedback_fixed_reference(self):
        from datetime import date
        from script.raspi_drc.usb_trial import compile_trial
        from script.raspi_drc.usb_filter_profile import FORMAT
        from script.raspi_drc.feedback import evaluate, residual_candidate
        from script.raspi_drc.numerics import core
        baseline = dict(devices=dict(playback=dict(channels=2)),filters={},pipeline=[])
        profile = dict(format=FORMAT,schema_version=1,sample_rate=48000,
                       outputs=[dict(channel=1,filters=[dict(type='PK',frequency_hz=800,q=1.4,gain_db=-2)]),dict(channel=2,filters=[])])
        a,b,details = compile_trial(baseline,[np.array([1.]),np.array([1.])],profile,-8)
        stamp = date.today().isoformat()
        self.assertEqual(a['filters'][f'raspi_trial_1_headroom_{stamp}'],b['filters'][f'raspi_trial_1_headroom_{stamp}'])
        self.assertNotIn(f'raspi_trial_1_peq1_{stamp}',a['filters'])
        self.assertIn(f'raspi_trial_1_peq1_{stamp}',b['filters'])
        from scipy.signal import sosfilt
        from script.raspi_drc.filters import peak_coefficients
        from script.raspi_drc.camilla import impulse_l1_bound
        fir = np.array([.45, .2, -.1, .05])
        numerator, denominator = peak_coefficients(profile['outputs'][0]['filters'][0], 48000)
        sos = np.asarray([[*numerator, *denominator]])/denominator[0]
        response = sosfilt(sos, np.r_[fir, np.zeros(16384)])
        self.assertGreaterEqual(impulse_l1_bound(sos, fir), np.sum(abs(response))-1e-10)
        self.assertLessEqual(impulse_l1_bound(sos, fir), np.sum(abs(fir))*impulse_l1_bound(sos)+1e-10)
        _, _, playback = compile_trial(baseline, [fir, fir], profile, 0)
        self.assertEqual(playback[0]['headroom_gain_db'], playback[1]['headroom_gain_db'])
        self.assertTrue(all(row['peak_bound_dbfs']<=-1+1e-9 for row in playback))
        self.assertTrue(all(row['peak_bound_dbfs'] <= -8.99 for row in details))
        config=load();band=(core.GRID>=300)&(core.GRID<=2000);target=core.target(config)
        before=target+2;after=target+1
        result=evaluate(before,after,before,band,config,np.array([0.]),profile['outputs'][0]['filters'])
        self.assertTrue(result['accepted']);self.assertAlmostEqual(result['improvement_db'],1)
        self.assertFalse(evaluate(before,after,before+2,band,config,np.array([0.]),profile['outputs'][0]['filters'])['accepted'])
        current = profile['outputs'][0]['filters']
        next_candidate = residual_candidate(after,band,config,np.array([0.]),current)
        self.assertIn('eligible',next_candidate)
        self.assertLessEqual(len(next_candidate['filters']),config['peq']['max_filters'])

    def test_trial_transition_restores_on_monitor_failure(self):
        import json
        from script.raspi_drc.usb_trial import TrialTransition
        class FakeClient:
            def __init__(self):
                self.config={'title':'A'};self.muted=False;self.clips=0
            def command(self,name):
                return {'GetConfigJson':json.dumps(self.config),'GetState':'Running','GetVolume':0.,'GetMute':self.muted,
                        'GetClippedSamples':self.clips,'GetPlaybackSignalPeak':[-1000.,-1000.],
                        'GetCaptureSignalPeak':[-1000.,-1000.]}[name]
            def validate_config(self,config):return config
            def set_mute(self,muted):self.muted=muted
            def set_config(self,config):self.config=config
        client=FakeClient()
        with tempfile.TemporaryDirectory() as folder:
            with TrialTransition(client,Path(folder),{'title':'A'}) as trial:
                trial.switch({'title':'B'},'B_muted')
                self.assertEqual(client.config,{'title':'B'})
            self.assertEqual(client.config,{'title':'A'});self.assertFalse(client.muted)
            with self.assertRaisesRegex(ValueError,'監視'):
                with TrialTransition(client,Path(folder),{'title':'A'}) as trial:
                    trial.switch({'title':'B'},'B_muted')
                    client.clips=1
                    raise ValueError('監視途絶')
            self.assertEqual(client.config,{'title':'A'});self.assertTrue(client.muted)
            self.assertEqual(json.loads((Path(folder)/'trial_state.json').read_text())['state'],'restored_muted')

    def test_trial_transition_sends_validated_original_input(self):
        import json
        from unittest.mock import Mock
        from script.raspi_drc.model import fingerprint
        from script.raspi_drc.usb_trial import TrialTransition
        original = {'title': 'A'}
        target = {'title': 'B', 'filters': {'fir': {'type': 'Conv', 'parameters': {'type': 'Values', 'values': [1.0, 1e-8]}}}}
        normalized = copy.deepcopy(target)
        normalized['filters']['fir']['parameters']['values'][1] = float(np.nextafter(1e-8, 0))
        current = original
        client = Mock()
        client.command.side_effect = lambda name: {
            'GetConfigJson': json.dumps(current), 'GetState': 'Running', 'GetVolume': 0,
            'GetMute': True, 'GetClippedSamples': 0, 'GetPlaybackSignalPeak': [-1000.]*2,
        }[name]
        def normalize(config):
            return normalized if config == target else target if config == normalized else config
        def apply(config):
            nonlocal current
            current = normalize(config)
        client.validate_config.side_effect = normalize
        client.set_config.side_effect = apply
        with tempfile.TemporaryDirectory() as folder:
            transition = TrialTransition(client, Path(folder), original)
            transition.switch(target, 'candidate_muted')
            client.set_config.assert_called_once_with(target)
            self.assertEqual(fingerprint(current), fingerprint(normalized))
            transition.restore()
            self.assertEqual(current, original)

    def test_trial_worker_and_independent_recovery_mute_on_failure(self):
        import json
        from unittest.mock import Mock, patch
        from script.raspi_drc import usb_trial
        from script.raspi_drc.model import atomic_json, fingerprint
        from script.raspi_drc.usb_filter_profile import FORMAT
        class FakeClient:
            def __init__(self):self.config={'title':'original'};self.muted=False
            def command(self,name):
                return {'GetConfigJson':json.dumps(self.config),'GetState':'Running','GetVolume':0.,'GetMute':self.muted,
                        'GetClippedSamples':0,'GetCaptureSignalPeak':[-1000.,-1000.],
                        'GetPlaybackSignalPeak':[-1000.,-1000.]}[name]
            def validate_config(self,config):return config
            def set_mute(self,muted):self.muted=muted
            def set_config(self,config):self.config=config
            def close(self):pass
        client=FakeClient()
        original=client.config.copy(); b={'title':'B'}
        profile=dict(format=FORMAT,schema_version=1,sample_rate=48000,
                     outputs=[dict(channel=1,filters=[dict(type='PK',frequency_hz=800,q=1.4,gain_db=-2)]),dict(channel=2,filters=[])])
        profile=usb_trial.validate_profile(profile); settings=usb_trial.settings()
        manifest=dict(profile_hash=fingerprint(profile),baseline_hash=fingerprint(original),b_hash=fingerprint(b),
                      a_hash=fingerprint(original),baseline_dsp_fingerprint='test',cap_dbfs=settings['filter_trial_output_limit_dbfs'],trial_seconds=settings['filter_trial_seconds'])
        probe=Mock();probe.route_fingerprint.return_value='test'
        def monitor():
            if client.config == b and not client.muted:raise ValueError('監視途絶')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'hardware_check').mkdir();directory=root/'trial';directory.mkdir()
            atomic_json(root/'usb_filter_trials'/'active.json',dict(id=directory.name))
            for name,data in [('original.json',original),('B.json',b),('profile.json',profile),('manifest.json',manifest),
                              ('approval.json',dict(confirmed=True,manifest_hash=fingerprint(manifest)))]:atomic_json(directory/name,data)
            with patch.object(usb_trial,'RUNS_DIR',root),patch.object(usb_trial,'CamillaControl',return_value=client),patch.object(usb_trial,'UsbProbe',return_value=probe):
                with self.assertRaisesRegex(ValueError,'監視途絶'):
                    usb_trial.run_trial(directory,monitor)
                self.assertEqual(client.config,original);self.assertTrue(client.muted)
                client.config=b;client.muted=False
                atomic_json(directory/'trial_state.json',dict(state='trial_active'))
                usb_trial.recover_trial(directory)
                self.assertEqual(client.config,original);self.assertTrue(client.muted)
                self.assertEqual(json.loads((directory/'trial_state.json').read_text())['state'],'restored_muted')
                # An explicitly approved listening application keeps B after the
                # monitored transition. The watcher preserves its rollback marker.
                from script.raspi_drc import server
                client.config=original;client.muted=False
                atomic_json(directory/'approval.json',dict(confirmed=True,manifest_hash=fingerprint(manifest),mode='playback'))
                usb_trial.run_trial(directory, lambda: None)
                self.assertEqual(client.config,b)
                self.assertFalse(client.muted)
                self.assertEqual(json.loads((directory/'trial_state.json').read_text())['state'],'playback_active')
                self.assertTrue((root/'usb_filter_trials'/'active.json').is_file())
                import threading
                mock_server=Mock(lock=threading.Lock(), trial_recovery=True)
                job=Mock(returncode=0)
                with patch.object(server,'RUNS_DIR',root):
                    server.watch_trial(mock_server,job,directory)
                self.assertFalse(mock_server.trial_recovery)
                self.assertEqual(client.config,b)
                self.assertTrue((root/'usb_filter_trials'/'active.json').is_file())
                usb_trial.recover_trial(directory)
                self.assertEqual(client.config,original)
                self.assertTrue(client.muted)
                usb_trial.resume_restored(directory)
                self.assertFalse(client.muted)
                # Losing supervision during a playback transition never leaves B.
                with self.assertRaisesRegex(ValueError,'監視途絶'):
                    usb_trial.run_trial(directory,monitor)
                self.assertEqual(client.config,original)
                self.assertTrue(client.muted)

    def test_candidate_route_rejects_stale_measurement(self):
        from unittest.mock import patch
        from script.raspi_drc import usb_design
        from script.raspi_drc.model import atomic_json, fingerprint
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root/'usb_measurement'/('a'*32)
            report = dict(complete=True, simulated=False)
            metadata = dict(complete=True, simulated=False, dsp_fingerprint='b'*64)
            atomic_json(directory/'report.json', report)
            atomic_json(directory/'run.json', metadata)
            candidate = dict(measurement_id=directory.name, measurement_hash=fingerprint(report))
            with patch.object(usb_design,'RUNS_DIR',root):
                self.assertEqual(usb_design.candidate_route(candidate),'b'*64)
                atomic_json(directory/'report.json',dict(report, changed=True))
                with self.assertRaisesRegex(ValueError,'設計元の測定が変更'):
                    usb_design.candidate_route(candidate)

    def test_unapproved_muted_settings_have_no_active_outputs(self):
        config = copy.deepcopy(self.config)
        for row in config['outputs']:
            row.update(approved=False, muted=True)
        self.assertEqual(active_outputs(validate(config)), [])

    def test_4_6_8_channel_mapping_and_unused_zero(self):
        for count in (4, 6, 8):
            config = copy.deepcopy(self.config)
            template = config['outputs'][0]
            for row in config['outputs'][4:count]:
                row.update({k: v for k, v in template.items() if k not in ('id', 'physical_channel', 'name')})
            backend = MockBackend(config)
            backend.muted = False
            t = np.arange(4800)/48000
            x = .001*np.sin(2*np.pi*1000*t)
            rendered = backend.render(np.column_stack((x,x)))
            self.assertEqual(rendered.shape, (len(x),8))
            self.assertTrue(np.all(np.max(abs(rendered[:,:count]), axis=0)>0))
            self.assertFalse(np.any(rendered[:,count:]))
            for row in active_outputs(config):
                isolated = backend.render(np.column_stack((x,x)), isolated=row['id'])
                channel = row['physical_channel']-1
                self.assertGreater(np.max(abs(isolated[:,channel])),0)
                self.assertFalse(np.any(np.delete(isolated,channel,axis=1)))
            backend.mute()
            self.assertFalse(np.any(backend.render(np.column_stack((x,x)))))

    def test_multi_output_plan_and_batch_respect_individual_bands(self):
        from unittest.mock import patch
        from script.raspi_drc import workflow
        from script.raspi_drc.measurement import output_plan
        for count in (4,6,8):
            config = copy.deepcopy(self.config)
            template = config['outputs'][0]
            for row in config['outputs'][4:count]:
                row.update({k:v for k,v in template.items() if k not in ('id','physical_channel','name')})
            # Synthetic woofer and mid/tweeter bands need not overlap.
            config['outputs'][2].update(protection_hz=[30,350], measurement_hz=[40,300], correction_hz=[60,200])
            config['outputs'][3].update(protection_hz=[30,350], measurement_hz=[40,300], correction_hz=[60,200])
            outputs = output_plan(config)
            self.assertEqual(len(outputs), count)
            self.assertEqual(outputs[2]['correction_hz'], [60,200])
            selected = [outputs[-1]['id'], outputs[0]['id']]
            self.assertEqual([row['id'] for row in output_plan(config, selected)], selected)
            with self.assertRaises(ValueError):
                output_plan(config, [selected[0],selected[0]])
            with self.assertRaises(ValueError):
                output_plan(config, ['unknown'])
            calls = []
            def per_output(cfg, output, destination, progress):
                calls.append((output, destination.name))
                return dict(accepted=True, before_db=2., after_db=1., improvement_db=1., baseline_drift_db=0., best_filters=[])
            with tempfile.TemporaryDirectory() as folder, patch.object(workflow, 'run', side_effect=per_output):
                batch = workflow.run_all(config, Path(folder)/'batch')
            self.assertTrue(batch['complete'])
            self.assertEqual(calls, [(row['id'],f"ch{row['physical_channel']}") for row in outputs])
            self.assertEqual(batch['outputs'][2]['correction_hz'], [60,200])
            self.assertEqual(len(batch['outputs']), count)

    def test_duplicate_mapping_and_unapproved_output(self):
        self.config['outputs'][1]['physical_channel'] = 1
        with self.assertRaises(ValueError):
            validate(self.config)
        self.config['outputs'][1]['physical_channel'] = 2
        self.config['outputs'][0]['approved'] = False
        with self.assertRaises(ValueError):
            validate(self.config)

    def test_measurement_band_and_cap(self):
        row = self.config['outputs'][0]
        row['measurement_hz'] = [20, 8000]
        with self.assertRaises(ValueError):
            validate(self.config)
        row['measurement_hz'] = [100, 8000]
        backend = MockBackend(self.config)
        backend.muted = False
        t = np.arange(4800)/48000
        x = np.sin(2*np.pi*1000*t)
        with self.assertRaisesRegex(ValueError, '上限'):
            backend.render(np.column_stack((x,x)))
        self.assertTrue(backend.muted)

    def test_mock_ab_a2(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)/'mock'
            result = run(self.config, 'out1', destination)
            self.assertTrue(result['simulated'])
            self.assertTrue(result['accepted'])
            self.assertGreaterEqual(result['improvement_db'], self.config['quality']['improvement_db'])
            self.assertTrue((destination/'A2-2.wav').exists())

    def test_level_search_increases_one_db_until_snr_target(self):
        from script.raspi_drc.level_search import search_level
        levels = []
        states = []
        def probe(level):
            levels.append(level)
            return dict(output_peak_dbfs=level-2, peak_dbfs=level-20,
                        response_dbfs=level-25, noise_rms_dbfs=-82,
                        snr_db=23+level+40, response_confirmed=True)
        selected = search_level(probe, -40, -30, -30, 25,
                                dict(self.config['measurement']['level_search'], step_db=1), .45, states.append)
        self.assertEqual(selected, -38)
        self.assertEqual(levels, [-40, -39, -38])
        self.assertEqual(states[-1]['state'], 'ready')

    def test_usb_level_search_five_db_steps_with_zero_cap(self):
        from script.raspi_drc.level_search import search_level
        from script.raspi_drc.usb_measurement import settings
        config = settings()
        levels = []
        def probe(level):
            levels.append(level)
            return dict(output_peak_dbfs=level-2, peak_dbfs=level-35,
                        response_dbfs=level-40, noise_rms_dbfs=-90,
                        snr_db=10, response_confirmed=True)
        self.assertEqual(config['initial_input_dbfs'], -30)
        self.assertEqual(config['level_search']['step_db'], 5)
        with self.assertRaisesRegex(ValueError, '測定レベル上限'):
            search_level(probe, config['initial_input_dbfs'], 0, max(config['output_limit_options_dbfs']),
                         config['target_snr_db'], config['level_search'], 1)
        self.assertEqual(levels, [-30, -25, -20, -15, -10, -5, 0])
        self.assertTrue(all(level-2 <= 0 for level in levels))

    def test_combined_reserve_level_search_prefers_target_and_bounds_fallback(self):
        from script.raspi_drc.level_search import search_level
        levels = []
        limits = dict(self.config['measurement']['level_search'], step_db=5, max_signal_seconds=3)
        def probe(level):
            levels.append(level)
            return dict(output_peak_dbfs=level-2, peak_dbfs=level-20,
                        response_dbfs=level-25, noise_rms_dbfs=-82,
                        snr_db=18+level+40, response_confirmed=True, band_snr_ready=True)
        selected = search_level(probe, -40, -20, -5, 28, limits, 1,
                                allow_band_snr=True, fallback_snr_db=18)
        self.assertEqual(selected, -30)
        self.assertEqual(levels, [-40, -35, -30])
        levels.clear()
        selected = search_level(probe, -40, -20, -5, 35, limits, 1,
                                allow_band_snr=True, fallback_snr_db=18)
        self.assertEqual(selected, -30)
        self.assertEqual(levels, [-40, -35, -30])
        def unconfirmed(level):
            return dict(probe(level), response_confirmed=False)
        levels.clear()
        with self.assertRaisesRegex(ValueError, '音響反応'):
            search_level(unconfirmed, -40, -20, -5, 35, limits, 1,
                         allow_band_snr=True, fallback_snr_db=18)
        self.assertEqual(levels, [-40])

    def test_usb_known_sweep_peak_bounds_allow_zero_only_when_safe(self):
        from script.raspi_drc.usb_level_check import UsbProbe, FS
        from script.raspi_drc.usb_measurement import settings
        from script.raspi_drc.numerics import core
        probe = UsbProbe.__new__(UsbProbe)
        probe.config = settings()
        probe.channel = 0
        probe.firs = [np.array([.5]), np.array([.5])]
        probe._maximum_input = None
        self.assertEqual(probe.max_input(), 0)
        probe.firs[0] = np.array([1.])
        probe._maximum_input = None
        maximum = probe.max_input()
        self.assertLess(maximum, 0)
        lo, hi = probe.config['measurement_hz']
        waveforms = [np.pad(probe.level_tone(maximum), (FS//4, FS//4)),
                     core.make_signal(lo, hi, probe.config['duration_s'], maximum)[0]]
        for waveform in waveforms:
            self.assertLessEqual(probe.predicted_peak(probe.guard(waveform)), probe.cap-3+1e-5)

    def test_level_search_requires_broadband_target_before_fallback(self):
        from script.raspi_drc.level_search import search_level, measurement_limits
        limits = dict(measurement_limits(self.config, []), step_db=5)
        calls, states = [], []
        def probe(level):
            calls.append(level)
            return dict(output_peak_dbfs=level, peak_dbfs=level-2, response_dbfs=level-24,
                        noise_rms_dbfs=-78, response_confirmed=True, band_snr_ready=True,
                        snr_db=9.29+level+45)
        def select(maximum, engine=False):
            calls.clear()
            return search_level(probe,-45,maximum,-5,18,limits,.45,states.append,
                                allow_band_snr=engine, fallback_snr_db=14)
        self.assertEqual(select(-20),-35)
        self.assertEqual(calls,[-45,-40,-35])
        self.assertTrue(states[-1]['target_met'])
        self.assertEqual(select(-40),-40)
        self.assertFalse(states[-1]['target_met'])
        with self.assertRaisesRegex(ValueError,'SNR不足'):
            select(-41)
        self.assertEqual(select(-41,True),-41)
        self.assertEqual(calls,[-45,-41])

    def test_level_search_respects_remaining_mic_margin(self):
        from script.raspi_drc.level_search import search_level
        levels=[]
        def probe(level):
            levels.append(level)
            return dict(output_peak_dbfs=level, peak_dbfs=level+32, response_dbfs=level-24,
                        noise_rms_dbfs=-78, response_confirmed=True, snr_db=6.)
        limits=dict(self.config['measurement']['level_search'],step_db=5,mic_peak_max_dbfs=-6)
        with self.assertRaisesRegex(ValueError,'SNR不足'):
            search_level(probe,-40,-10,-5,18,limits,.45)
        self.assertEqual(len(levels),2)
        self.assertAlmostEqual(levels[-1],-38.1)

    def test_probe_snr_uses_measurement_band_and_worse_background(self):
        from script.raspi_drc.numerics import core
        t = np.arange(core.FS*2)/core.FS
        x = .001*np.sin(2*np.pi*80*t) + .1*np.sin(2*np.pi*3000*t)*np.hanning(len(t))
        x[core.FS:] += .01*np.sin(2*np.pi*80*t[core.FS:])
        before, active = slice(0,core.FS//2), slice(core.FS,2*core.FS)
        post = .002*np.sin(2*np.pi*80*t[before])
        noise, signal, change = core.sweep_rms(x,active,[30,160],before,post)
        self.assertAlmostEqual(change,6.02,delta=.2)
        self.assertAlmostEqual(core.noise_subtracted_snr(noise,signal),14.66,delta=.6)

    def test_level_search_does_not_raise_with_unstable_post_noise(self):
        from script.raspi_drc.level_search import search_level
        calls=[]
        def probe(level):
            calls.append(level)
            return dict(output_peak_dbfs=level,peak_dbfs=-24,response_dbfs=-34,noise_rms_dbfs=-80,
                        snr_db=8,band_snr_ready=True,response_confirmed=True,noise_changed=True)
        with self.assertRaisesRegex(ValueError,'暗騒音'):
            search_level(probe,-45,-10,-5,18,self.config['measurement']['level_search'],.45,
                         allow_noise_recheck=True,fallback_snr_db=14)
        self.assertEqual(calls,[-45,-45])

    def test_bass_comparison_missing_and_drift(self):
        from script.raspi_drc.hat_workflow import trial_coverage
        from script.raspi_drc.numerics.core import GRID
        opts=dict(fixed_crossover_plan=dict(trials=[dict(frequency_hz=80)],evaluation_octaves=.25))
        states=[(np.zeros_like(GRID),np.ones_like(GRID,dtype=bool),np.zeros_like(GRID),[]) for _ in range(3)]
        self.assertTrue(trial_coverage(states,self.config,opts)['complete'])
        i=np.argmin(abs(GRID-80))
        states[1][1][i]=False
        self.assertFalse(trial_coverage(states,self.config,opts)['complete'])
        states[1][1][i]=True
        states[2][0][:]=2
        self.assertFalse(trial_coverage(states,self.config,opts)['complete'])

    def test_bass_span_and_smoothing_margin(self):
        from script.raspi_drc.baseline_retry import bass_span, band_deficit
        from script.raspi_drc.numerics import core
        plan = dict(trials=[dict(frequency_hz=80)], evaluation_octaves=.25)
        lo, hi = bass_span(dict(fixed_crossover_plan=plan))
        self.assertAlmostEqual(lo, 67.27, places=2)
        self.assertAlmostEqual(hi, 95.14, places=2)
        band = (core.GRID >= lo) & (core.GRID <= hi)
        snr = np.full(len(core.GRID), 25.)
        self.assertEqual(band_deficit(snr, band, 20), 0)
        snr[np.flatnonzero(band)[0]-1] = 17
        self.assertAlmostEqual(band_deficit(snr, band, 20), 3)
        snr[band] = 5
        self.assertEqual(band_deficit(snr, band, 20), 10)

    def test_bass_goal_requires_extra_gain_within_cap(self):
        from script.raspi_drc.level_search import search_level
        calls=[]
        states=[]
        def probe(level):
            calls.append(level)
            return dict(output_peak_dbfs=level,peak_dbfs=level-8,response_dbfs=level-20,
                        noise_rms_dbfs=-80,snr_db=20.,response_confirmed=True)
        def run(cap):
            return search_level(probe,-47,cap,-17,18,dict(self.config['measurement']['level_search'],
                step_db=5,max_signal_seconds=5),1,states.append,input_goal_dbfs=-36.2,fallback_snr_db=14)
        self.assertEqual(run(-22),-36.2)
        self.assertEqual(calls,[-47,-42,-37,-36.2])
        self.assertTrue(states[-1]['target_met'])
        calls.clear()
        self.assertEqual(run(-40),-40)
        self.assertEqual(calls,[-47,-42,-40])
        self.assertFalse(states[-1]['target_met'])

    def test_level_search_stops_when_unsafe(self):
        from script.raspi_drc.level_search import search_level
        limits = dict(self.config['measurement']['level_search'], step_db=1)
        for label, changes, failure, expected in (
            ('unconfirmed', {'response_confirmed': False}, '音響反応', 1),
            ('excess_output', {'output_peak_dbfs': -25}, '上限', 1),
            ('excess_mic', {'peak_dbfs': -1}, '上限', 1),
            ('invalid', {'snr_db': float('nan')}, '数値', 1),
            ('response_loss', {'response_confirmed': False}, '音響反応', 2),
            ('output_jump', {'output_peak_dbfs': -34}, 'DSP出力増分', 2),
            ('response_jump', {'response_dbfs': -50}, '音響応答の増分', 2),
            ('noise_change', {'noise_rms_dbfs': -70}, '暗騒音', 2),
        ):
            with self.subTest(label=label):
                levels = []
                def probe(level):
                    levels.append(level)
                    result = dict(output_peak_dbfs=level-2, peak_dbfs=level-20,
                                  response_dbfs=level-25, noise_rms_dbfs=-82,
                                  snr_db=10, response_confirmed=True)
                    if len(levels) == expected:
                        result.update(changes)
                    return result
                with self.assertRaisesRegex(ValueError, failure):
                    search_level(probe, -40, -30, -30, 25, limits, .45)
                self.assertEqual(len(levels), expected)

    def test_cabin_noise_requires_reliable_signal_and_stable_tail(self):
        from script.raspi_drc.level_search import search_level
        for tail,changes in [([-80,-78,-79],{}),([-80,-78,-79],dict(snr_db=12)),
                             ([-80,-78,-79],dict(noise_changed=True)),
                             ([-80,-65,-79],{}),([-80,-78,-79],dict(response_confirmed=False)),
                             ([-80,-78,-79],dict(peak_dbfs=0))]:
            calls=[]
            def probe(level):
                calls.append(level)
                row=dict(output_peak_dbfs=level,peak_dbfs=-30,response_dbfs=level-15,
                         response_confirmed=True,noise_rms_dbfs=-80,snr_db=10)
                if len(calls)>1:
                    row.update(noise_rms_dbfs=-69.8,snr_db=22,quiet_tail_dbfs=tail)
                    row.update(changes)
                return row
            limits=dict(self.config['measurement']['level_search'],max_attempts=2,step_db=5)
            def run():
                return search_level(probe,-40,-30,-5,18,limits,1,cabin_noise=True,allow_noise_recheck=True)
            if changes or max(tail)-min(tail)>3:
                with self.assertRaises(ValueError):run()
            else:
                self.assertEqual(run(),-35)
            self.assertEqual(calls,[-40,-35])

    def test_level_search_transient_tail_no_extra_gain(self):
        from script.raspi_drc.level_search import search_level
        from script.raspi_drc.usb_level_check import quiet_tail
        self.assertEqual(quiet_tail(np.zeros(48000),0,30,160),[])
        limits=dict(self.config['measurement']['level_search'],step_db=5,max_signal_seconds=5)
        for change in ({},dict(quiet_tail_dbfs=[-80,-70,-80]),dict(noise_changed=True),
                       dict(snr_db=16),dict(quiet_tail_dbfs=[]),dict(quiet_tail_dbfs=[-75]*3),
                       dict(peak_dbfs=0),dict(response_confirmed=False)):
            calls=[]
            def probe(level):
                calls.append(level)
                r=dict(output_peak_dbfs=level,peak_dbfs=-40,response_dbfs=level-20,
                       noise_rms_dbfs=-79,snr_db=10,response_confirmed=True)
                if len(calls)==5:
                    r.update(noise_rms_dbfs=-75,snr_db=18.1,quiet_tail_dbfs=[-80,-79,-80])
                    r.update(change)
                return r
            def run():
                return search_level(probe,-62,-30,-5,18,limits,1,allow_noise_recheck=True,
                                    input_goal_dbfs=-36,fallback_snr_db=14)
            if change:
                with self.assertRaises(ValueError):run()
            else:
                self.assertEqual(run(),-42)
            self.assertEqual(calls,[-62,-57,-52,-47,-42])

    def test_level_search_rechecks_noise_at_same_level(self):
        from script.raspi_drc.level_search import search_level
        limits = dict(self.config['measurement']['level_search'], step_db=5)
        for stable in (True,False):
            levels=[]
            def probe(level):
                levels.append(level)
                noise = [-78.,-84.,-84. if stable else -78.][len(levels)-1]
                return dict(output_peak_dbfs=level-2,peak_dbfs=level-20,response_dbfs=level-25,
                            noise_rms_dbfs=noise,snr_db=20. if len(levels)==1 else 30.,
                            response_confirmed=True)
            if stable:
                self.assertEqual(search_level(probe,-40,-20,-5,28,limits,1,
                                              allow_noise_recheck=True),-35)
            else:
                with self.assertRaisesRegex(ValueError,'暗騒音'):
                    search_level(probe,-40,-20,-5,28,limits,1,allow_noise_recheck=True)
            self.assertEqual(levels,[-40,-35,-35])

    def test_noise_recheck_is_per_distinct_level_and_budgeted(self):
        from script.raspi_drc.level_search import search_level
        limits=dict(self.config['measurement']['level_search'],step_db=5,max_signal_seconds=5)
        calls=[]
        def probe(level):
            noise = [-78.23,-74.64,-75.35,-78.91,-78.5][len(calls)]
            calls.append(level)
            return dict(output_peak_dbfs=level,peak_dbfs=level-5,response_dbfs=level-20,
                        noise_rms_dbfs=noise,snr_db=19 if len(calls)==5 else 10,response_confirmed=True)
        self.assertEqual(search_level(probe,-60,-20,-5,18,limits,1,allow_noise_recheck=True),-50)
        self.assertEqual(calls,[-60,-55,-55,-50,-50])

    def test_level_search_stops_at_approved_limit(self):
        from script.raspi_drc.level_search import search_level
        levels = []
        def probe(level):
            levels.append(level)
            return dict(output_peak_dbfs=level-2, peak_dbfs=level-20,
                        response_dbfs=level-25, noise_rms_dbfs=-82,
                        snr_db=10, response_confirmed=True)
        with self.assertRaisesRegex(ValueError, '測定レベル上限'):
            search_level(probe, -40, -32.5, -30, 25,
                         self.config['measurement']['level_search'], .45)
        self.assertEqual(levels, [-40, -34, -32.5])

    def test_silent_microphone_stops_before_capture(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(MockBackend, 'ambient', return_value=np.zeros(48000)), \
                    patch.object(MockBackend, 'capture') as capture:
                with self.assertRaisesRegex(ValueError, 'マイク入力異常'):
                    run(self.config, 'out1', Path(folder)/'failed')
                capture.assert_not_called()

    def test_camilla_preview_is_always_muted(self):
        from script.raspi_drc.camilla import muted_preview
        preview = muted_preview(self.config, 'hw:CARD=Mock,DEV=0', 'hw:CARD=Mock,DEV=0')
        mapping = preview['mixers']['silence']['mapping']
        self.assertEqual(len(mapping), 8)
        self.assertTrue(all(row['mute'] and not row['sources'] for row in mapping))
        self.config['input_channels'] = [1,2]
        monitored = muted_preview(self.config, 'hw:CARD=Mock,DEV=0', 'hw:CARD=Mock,DEV=0', monitor_inputs=True)
        mapping = monitored['mixers']['silence']['mapping']
        self.assertEqual(monitored['devices']['capture']['channels'], 8)
        self.assertEqual(mapping[0]['sources'], [dict(channel=0,gain=0.,scale='linear'),dict(channel=1,gain=0.,scale='linear')])
        self.assertTrue(all(row['mute'] and not row['sources'] for row in mapping[1:]))

    def test_protected_camilla_mapping_and_peak_limits(self):
        from script.raspi_drc.camilla import protected_preview
        for count in (1,4,6,8):
            config = copy.deepcopy(self.config)
            template = config['outputs'][0]
            for index,row in enumerate(config['outputs']):
                if index < count:
                    row.update({key:value for key,value in template.items() if key not in ('id','physical_channel','name')})
                else:
                    row.update(enabled=False, muted=True)
            config['input_channels'] = [3,6]
            config['outputs'][0]['route'] = [.5,-.5]
            config['outputs'][0]['physical_channel'],config['outputs'][7]['physical_channel'] = 8,1
            preview, manifest = protected_preview(config, 'hw:CARD=Mock,DEV=0', 'hw:CARD=Mock,DEV=0')
            self.assertTrue(all(name.endswith('_'+manifest['created_date']) for name in preview['filters']))
            self.assertEqual(preview['devices']['volume_limit'], 0)
            mapping = preview['mixers']['routing']['mapping']
            self.assertEqual(len(mapping), 8)
            self.assertEqual(sum(not row['mute'] for row in mapping), count)
            self.assertEqual(mapping[7]['sources'], [dict(channel=2,gain=.5,inverted=False,scale='linear'),
                                                       dict(channel=5,gain=.5,inverted=True,scale='linear')])
            for row in manifest['outputs']:
                if row['muted']:
                    self.assertTrue(mapping[row['physical_channel']-1]['mute'])
                    self.assertEqual(mapping[row['physical_channel']-1]['sources'], [])
                else:
                    self.assertLessEqual(row['predicted_peak_bound_dbfs'], row['cap_dbfs']-.99)
                    step = next(s for s in preview['pipeline'] if s.get('channels')==[row['physical_channel']-1])
                    self.assertEqual(preview['filters'][step['names'][-1]]['parameters']['clip_limit'],row['cap_dbfs'])
        muted_config = copy.deepcopy(self.config)
        for row in muted_config['outputs']:
            row['muted'] = True
        preview, manifest = protected_preview(muted_config, 'hw:CARD=Mock,DEV=0', 'hw:CARD=Mock,DEV=0')
        self.assertTrue(all(row['muted'] for row in manifest['outputs']))
        self.assertEqual(preview['filters'], {})

    def test_protected_camilla_native_file_render(self):
        import shutil
        import subprocess
        from scipy.signal import sosfilt
        from script.raspi_drc.camilla import protected_preview, check_configuration
        from script.raspi_drc.filters import protection_sos, peak_coefficients
        from script.raspi_drc.model import atomic_json
        executable = shutil.which('camilladsp')
        if executable is None or 'CamillaDSP 4.1.3 ' not in subprocess.check_output([executable,'--version'],text=True):
            self.skipTest('CamillaDSP 4.1.3が未導入')
        configurations = ((4, 'rca'), (6, 'airplay'), (8, 'rca'))
        for count, source, peak_limit in ((count, source, mode) for count, source in configurations for mode in (False, True, 'final_only')):
            with self.subTest(count=count,source=source,peak_limit=peak_limit), tempfile.TemporaryDirectory() as folder:
                config = copy.deepcopy(self.config)
                template = config['outputs'][0]
                for row in config['outputs'][4:count]:
                    row.update({key:value for key,value in template.items() if key not in ('id','physical_channel','name')})
                config['input_channels'] = [3,6]
                config['source'] = source
                config['outputs'][0]['route'] = [.5,-.5]
                for row in config['outputs'][2:4]:
                    row.update(protection_hz=[30,350], measurement_hz=[40,300], correction_hz=[60,200])
                for row in config['outputs'][4:count]:
                    row.update(protection_hz=[3000,20000], measurement_hz=[4000,16000], correction_hz=[5000,12000])
                filt = dict(type='PK', frequency_hz=800, gain_db=-2, q=1.4)
                legacy=peak_limit is True
                preview, manifest = protected_preview(config,'hw:CARD=Mock,DEV=0','hw:CARD=Mock,DEV=0',
                                                       filters=None if legacy else {'out1': [filt]},
                                                       limit_playback_input=legacy)
                self.assertEqual(manifest['mode'], 'protected_playback' if legacy else 'protected_peq')
                if peak_limit=='final_only':
                    from script.raspi_drc.combined import unity_playback
                    preview,manifest=unity_playback(preview,manifest)
                with self.assertRaises(ValueError):
                    protected_preview(config,'hw:CARD=Mock,DEV=0','hw:CARD=Mock,DEV=0',
                                      filters={'out1': [dict(filt, gain_db=2)]})
                check_configuration(preview,executable)
                capture_channels = preview['devices']['capture']['channels']
                path = Path(folder)
                x = np.random.default_rng(23).uniform(-.99,.99,(16384,capture_channels))
                indices = [0,1] if source=='airplay' else [2,5]
                x[1:2000,indices[0]] = .99
                x[1:2000,indices[1]] = -.99
                x = np.concatenate((x*.0001, x))
                x.astype('<f8').tofile(path/'input.raw')
                preview['devices'].update(enable_rate_adjust=False,
                    capture=dict(type='RawFile',channels=capture_channels,filename=str(path/'input.raw'),format='F64_LE'),
                    playback=dict(type='File',channels=8,filename=str(path/'output.raw'),format='F64_LE'))
                atomic_json(path/'offline.yml',preview)
                subprocess.run([executable,'-l','error','-g','0',str(path/'offline.yml')],check=True,timeout=20,capture_output=True)
                y = np.fromfile(path/'output.raw',dtype='<f8').reshape(-1,8)
                self.assertEqual(y.shape,(len(x),8))
                for row,details in zip(config['outputs'],manifest['outputs']):
                    index = row['physical_channel']-1
                    if details['muted']:
                        self.assertFalse(np.any(y[:,index]))
                    else:
                        sos = protection_sos(row, config['sample_rate'])
                        if row['id'] == 'out1' and not legacy:
                            numerator, denominator = peak_coefficients(filt, config['sample_rate'])
                            sos = np.vstack((sos, np.asarray([*numerator, *denominator])/denominator[0]))
                        routed = x[:,indices] @ row['route']
                        if legacy:
                            limit = 10**(details['input_limit_dbfs']/20)
                            self.assertLess(np.max(abs(routed[:len(x)//2])), limit)
                            self.assertGreater(np.max(abs(routed[len(x)//2:])), limit)
                            self.assertEqual(details['headroom_gain_db'], 0.)
                            routed = np.clip(routed, -limit, limit)
                        expected = sosfilt(sos, routed * 10**(details['headroom_gain_db']/20))
                        if peak_limit=='final_only':
                            self.assertEqual(details['headroom_gain_db'],0.)
                            cap=10**(row['cap_dbfs']/20)
                            expected=np.clip(expected,-cap,cap)
                            if index==0:
                                old=10**(-19.6/20)
                                clipped=np.clip(sosfilt(sos,np.clip(routed,-old,old)),-cap,cap)
                                self.assertGreater(np.max(abs(expected-clipped)),1e-3)
                        np.testing.assert_allclose(y[:,index],expected,rtol=0,atol=1e-7)
                        self.assertLessEqual(np.max(abs(y[:,index])),10**(row['cap_dbfs']/20))

    def test_isolated_camilla_measurement_route(self):
        import shutil
        import subprocess
        from scipy.signal import sosfilt
        from script.raspi_drc.camilla import protected_preview, check_configuration
        from script.raspi_drc.filters import protection_sos
        from script.raspi_drc.model import fingerprint, atomic_json
        config = copy.deepcopy(self.config)
        selected = config['outputs'][0]
        selected['physical_channel'], config['outputs'][7]['physical_channel'] = 8, 1
        selected.update(route=[0, -1], protection_hz=[3000, 20000],
                        measurement_hz=[4000, 16000], correction_hz=[5000, 12000])
        original_hash = fingerprint(config)
        capture, playback = 'hw:CARD=Loopback,DEV=1,SUBDEV=1', 'hw:CARD=Mock,DEV=0'
        preview, manifest = protected_preview(config, capture, playback, measurement_output=selected['id'])
        self.assertEqual(fingerprint(config), original_hash)
        self.assertEqual(manifest['settings_hash'], original_hash)
        self.assertEqual(manifest['source'], 'measurement')
        self.assertEqual(preview['devices']['capture']['channels'], 2)
        self.assertTrue(preview['devices']['enable_rate_adjust'])
        mapping = preview['mixers']['routing']['mapping']
        self.assertTrue(all(row['mute'] and not row['sources'] for row in mapping[:7]))
        self.assertEqual(mapping[7]['sources'], [dict(channel=0, gain=1, inverted=False, scale='linear')])
        details = manifest['outputs'][7]
        self.assertEqual(details['measurement_hz'], selected['measurement_hz'])
        self.assertEqual(details['cap_dbfs'], selected['measurement_max_dbfs'])
        self.assertLessEqual(details['predicted_peak_bound_dbfs'], selected['measurement_max_dbfs']-0.99)
        with self.assertRaises(ValueError):
            protected_preview(config, capture, playback, measurement_output='out8')
        with self.assertRaises(ValueError):
            protected_preview(config, playback, playback, measurement_output=selected['id'])
        executable = shutil.which('camilladsp')
        if executable is None or 'CamillaDSP 4.1.3 ' not in subprocess.check_output([executable,'--version'],text=True):
            return
        check_configuration(preview, executable)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            x = np.random.default_rng(21).uniform(-.99, .99, (16384, 2))
            x[:4096, 0] = 0
            x.astype('<f8').tofile(path/'input.raw')
            preview['devices'].update(enable_rate_adjust=False,
                capture=dict(type='RawFile', channels=2, filename=str(path/'input.raw'), format='F64_LE'),
                playback=dict(type='File', channels=8, filename=str(path/'output.raw'), format='F64_LE'))
            atomic_json(path/'offline.yml', preview)
            subprocess.run([executable, '-l', 'error', '-g', '0', str(path/'offline.yml')],
                           check=True, timeout=20, capture_output=True)
            y = np.fromfile(path/'output.raw', dtype='<f8').reshape(-1, 8)
            self.assertFalse(np.any(y[:, :7]))
            self.assertFalse(np.any(y[:4096, 7]))
            expected = sosfilt(protection_sos(selected, config['sample_rate']),
                               x[:, 0]*10**(details['headroom_gain_db']/20))
            np.testing.assert_allclose(y[:, 7], expected, rtol=0, atol=1e-7)
            self.assertLessEqual(np.max(abs(y[:, 7])), 10**(selected['measurement_max_dbfs']/20))

    def test_muted_measurement_transition_restores_baseline(self):
        import json
        from unittest.mock import patch
        from script.raspi_drc import measurement_switch
        from script.raspi_drc.model import fingerprint

        class FakeClient:
            def __init__(self, config):
                self.config = config
                self.muted = False
                self.changes = []
            def command(self, name):
                return {'GetConfigJson': json.dumps(self.config), 'GetState': 'Running', 'GetVolume': 0.,
                        'GetMute': self.muted, 'GetClippedSamples': 0,
                        'GetPlaybackSignalPeak': [-1000.]*8}[name]
            def validate_config(self, config): return config
            def set_mute(self, muted): self.muted = muted
            def set_config(self, config):
                if not self.muted:
                    raise AssertionError('unmuted switch')
                self.config = config
                self.changes.append(fingerprint(config))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(measurement_switch, 'RUNS_DIR', root), \
                    patch.object(measurement_switch, 'check_configuration', return_value='CamillaDSP 4.1.3 mock'):
                for count in (4, 6, 8):
                    config = copy.deepcopy(self.config)
                    template = config['outputs'][0]
                    for row in config['outputs'][4:count]:
                        row.update({key:value for key,value in template.items() if key not in ('id','physical_channel','name')})
                    destination = root/f'trial{count}'
                    manifest = measurement_switch.prepare(config, 'hw:CARD=Mock,DEV=0',
                        'hw:CARD=Loopback,DEV=1,SUBDEV=1', 'hw:CARD=Mock,DEV=0', 'out1', destination)
                    baseline = json.loads((destination/'baseline.json').read_text())
                    client = FakeClient(baseline)
                    approval = dict(confirmed=True, manifest_hash=fingerprint(manifest))
                    with self.assertRaisesRegex(ValueError, '承認'):
                        measurement_switch.run_muted_switch(client, config, destination, {}, lambda: None)
                    self.assertEqual(client.changes, [])
                    state = measurement_switch.run_muted_switch(client, config, destination, approval, lambda: None)
                    self.assertEqual(state['state'], 'restored_muted')
                    self.assertEqual(client.config, baseline)
                    self.assertTrue(client.muted)
                    self.assertEqual(client.changes, [manifest['measurement']['configuration_hash'], fingerprint(baseline)])
                    client = FakeClient(baseline)
                    def monitor():
                        if client.config != baseline:
                            raise ValueError('監視途絶')
                    with self.assertRaisesRegex(ValueError, '監視途絶'):
                        measurement_switch.run_muted_switch(client, config, destination, approval, monitor)
                    self.assertEqual(client.config, baseline)
                    self.assertTrue(client.muted)

    def test_power_sequence_starts_at_low_gain_and_mutes_on_failure(self):
        from script.raspi_drc.power_sequence import start, stop

        class FakeClient:
            def __init__(self, fail_at=None):
                self.muted = True
                self.gain = -60
                self.fail_at = fail_at
                self.events = []
            def command(self, name):
                return {'GetConfigJson':'{"title":"A"}', 'GetState':'Running', 'GetVolume':self.gain,
                        'GetMute':self.muted, 'GetClippedSamples':int(self.gain == self.fail_at),
                        'GetPlaybackSignalPeak':[-1000., -1000.]}[name]
            def set_mute(self, muted):
                self.muted = muted
                self.events.append(('mute', muted))
            def set_volume(self, gain):
                self.gain = gain
                self.events.append(('gain', gain))

        client = FakeClient()
        start(client, pause=lambda _: None)
        self.assertEqual(client.events[0], ('mute', False))
        self.assertEqual([event[1] for event in client.events[1:]], list(range(-55, 1, 5)))
        stop(client, pause=lambda _: None)
        self.assertTrue(client.muted)
        class EightChannelClient(FakeClient):
            def command(self, name):
                return [-1000.] * 8 if name == 'GetPlaybackSignalPeak' else super().command(name)
        client8 = EightChannelClient()
        stop(client8, pause=lambda _: None)
        self.assertTrue(client8.muted)
        cancelled = FakeClient()
        def check_cancelled():
            if cancelled.gain >= -55:
                raise ValueError('cancel')
        with self.assertRaisesRegex(ValueError,'cancel'):
            start(cancelled,pause=lambda _: None,checkpoint=check_cancelled)
        self.assertTrue(cancelled.muted)
        for fail_at in (-60, -40):
            client = FakeClient(fail_at)
            with self.assertRaisesRegex(ValueError, '起動時'):
                start(client, pause=lambda _: None)
            self.assertTrue(client.muted)
            self.assertLess(client.gain, 0)

    def test_boot_gate_allows_readiness_and_cancels_audio_start(self):
        from io import BytesIO
        import threading
        from unittest.mock import Mock
        from script.raspi_drc.server import Handler

        request = Handler.__new__(Handler)
        request.allowed_origin = Mock(return_value='http://127.0.0.1:8765')
        request.headers = {'Origin':'http://127.0.0.1:8765','Content-Type':'application/json','Content-Length':'2'}
        request.rfile = BytesIO(b'{}')
        request.path = '/api/hat/measure-mode'
        pending = threading.Event()
        pending.set()
        request.server = Mock(boot_pending=pending, boot_cancel=threading.Event(), boot_complete=Mock())
        request.server.boot_complete.wait.return_value = False
        request.json = Mock()
        request.do_POST()
        self.assertEqual(request.json.call_args.args[1],409)
        self.assertFalse(request.server.boot_cancel.is_set())
        request.rfile = BytesIO(b'{}')
        request.path = '/api/hat/mute'
        request.do_POST()
        self.assertTrue(request.server.boot_cancel.is_set())
        self.assertTrue(request.json.call_args.args[0]['ok'])

    def test_source_switch_mutes_and_selects_capture_channels(self):
        from script.raspi_drc.camilla import muted_preview
        from script.raspi_drc.model import select_source
        for source, channels in (('airplay', 2), ('rca', 8)):
            selected = select_source(self.config, source)
            self.assertEqual(selected['source'], source)
            self.assertTrue(all(row['muted'] for row in selected['outputs']))
            self.assertEqual(selected['input_channels'], self.config['input_channels'])
            preview = muted_preview(selected, 'hw:CARD=Loopback,DEV=1,SUBDEV=0',
                                    'hw:CARD=Mock,DEV=0')
            self.assertEqual(preview['devices']['capture']['channels'], channels)
            self.assertEqual(preview['mixers']['silence']['channels'], {'in': channels, 'out': 8})
            self.assertEqual(preview['devices']['enable_rate_adjust'], source == 'airplay')
            self.assertTrue(all(row['mute'] and not row['sources']
                                for row in preview['mixers']['silence']['mapping']))
        self.assertTrue(active_outputs(self.config))
        with self.assertRaises(ValueError):
            select_source(self.config, 'invalid')

    def test_manual_filters_apply_and_persist(self):
        from script.raspi_drc.filters import describe, load_profile, update_profile
        from script.raspi_drc.model import atomic_json, fingerprint
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'filters.json'
            initial = dict(schema_version=1, simulated=True, outputs={})
            atomic_json(path, initial)
            filt = dict(type='PK', frequency_hz=800, gain_db=-3, q=1.4)
            profile = update_profile(self.config, 'out1', [filt], fingerprint(initial), path)
            self.assertEqual(load_profile(self.config, path), profile)
            result = describe(self.config, profile)
            self.assertAlmostEqual(min(result['outputs'][0]['total']), -3, places=2)
            backend = MockBackend(self.config)
            backend.muted = False
            t = np.arange(48000)/48000
            stereo = np.column_stack([.001*np.sin(2*np.pi*800*t)]*2)
            before = backend.render(stereo)
            backend.apply_filters('out1', [filt])
            after = backend.render(stereo)
            ratio = np.sqrt(np.mean(after[24000:,0]**2)/np.mean(before[24000:,0]**2))
            self.assertAlmostEqual(20*np.log10(ratio), -3, places=2)
            np.testing.assert_allclose(before[:,1:], after[:,1:])
            with self.assertRaisesRegex(ValueError, '別の端末'):
                update_profile(self.config, 'out1', [], fingerprint(initial), path)

    def test_manual_filter_constraints(self):
        from script.raspi_drc.filters import validate_filters
        filt = dict(type='PK', frequency_hz=800, gain_db=-3, q=1.4)
        for changes in ({'gain_db': 1}, {'frequency_hz': 50}, {'q': float('nan')}):
            with self.assertRaises(ValueError):
                validate_filters(self.config, 'out1', [{**filt, **changes}])
        with self.assertRaisesRegex(ValueError, '最大カット'):
            validate_filters(self.config, 'out1', [filt]*3)

    def test_lan_requests_without_authentication(self):
        from email.message import Message
        from io import BytesIO
        from types import SimpleNamespace
        from unittest.mock import Mock, call
        from script.raspi_drc.server import Handler
        import threading

        def handler(host, origin=None, client='192.168.100.7'):
            h = Handler.__new__(Handler)
            h.headers = Message()
            h.headers['Host'] = host
            h.headers['Content-Type'] = 'application/json'
            h.headers['Content-Length'] = '2'
            if origin:
                h.headers['Origin'] = origin
            h.client_address = (client, 12345)
            h.server = SimpleNamespace(server_port=8765, hostnames={'localhost','raspberrypi.local'},
                                       lock=threading.Lock(), job=None)
            h.rfile = BytesIO(b'{}')
            h.json = Mock()
            h.send_bytes = Mock()
            return h

        lan = handler('192.168.100.4:8765')
        lan.path = '/'
        lan.do_GET()
        lan.send_bytes.assert_called_once()
        same_origin = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
        same_origin.path = '/api/stop'
        same_origin.do_POST()
        same_origin.json.assert_called_once_with({'ok': True})
        from unittest.mock import patch
        from contextlib import nullcontext
        mode = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
        mode.path = '/api/hat/measure-mode'
        with patch('script.raspi_drc.server.hat_profile.hardware_lock', return_value=nullcontext()), \
                patch('script.raspi_drc.server.CamillaControl') as control:
            control.return_value.command.return_value = True
            mode.do_POST()
            control.return_value.set_mute.assert_called_once_with(True)
            control.return_value.set_config.assert_not_called()
            mode.json.assert_called_once_with({'ok': True})
        mode = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
        mode.path = '/api/hat/measure-mode'
        mode.server.job = Mock()
        mode.server.job.poll.return_value = None
        with patch('script.raspi_drc.server.CamillaControl') as control:
            mode.do_POST()
            control.assert_not_called()
            mode.json.assert_called_once()
            self.assertEqual(mode.json.call_args.args[1], 400)
        from script.raspi_drc.model import atomic_json, fingerprint
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'settings.json'
            self.config['hat_workflow'] = load()['hat_workflow']
            atomic_json(path, self.config)
            with patch('script.raspi_drc.server.CONFIG_DIR', Path(folder)), \
                    patch('script.raspi_drc.server.RUNS_DIR', Path(folder)), \
                    patch('script.raspi_drc.hat_profile.CONFIG_DIR', Path(folder)), \
                    patch('script.raspi_drc.hat_profile.RUNS_DIR', Path(folder)), \
                    patch('script.raspi_drc.server.load', side_effect=lambda: load(path)):
                for source in ('airplay', 'rca'):
                    switch = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
                    switch.path = '/api/source'
                    payload = json.dumps({'source': source, 'confirmed': True}).encode()
                    switch.headers.replace_header('Content-Length', str(len(payload)))
                    switch.rfile = BytesIO(payload)
                    with patch('script.raspi_drc.hat_profile.switch_input', side_effect=lambda previous, selected: atomic_json(path, selected)) as switch_input:
                        switch.do_POST()
                        switch_input.assert_called_once()
                    self.assertEqual(switch.json.call_args.args[0]['source'], source)
                    self.assertEqual(load(path)['source'], source)
                    self.assertEqual(active_outputs(load(path)), active_outputs(self.config))
                rejected = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
                rejected.path = '/api/source'
                rejected.do_POST()
                self.assertEqual(rejected.json.call_args.args[1], 400)
                self.assertEqual(load(path)['source'], 'rca')

                def save_protection(payload):
                    request = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
                    request.path = '/api/settings'
                    encoded = json.dumps(payload).encode()
                    request.headers.replace_header('Content-Length', str(len(encoded)))
                    request.rfile = BytesIO(encoded)
                    request.do_POST()
                    return request.json.call_args.args

                for output in load(path)['outputs']:
                    channel = output['physical_channel']
                    protection = [100 + channel, 10000 - channel]
                    payload = dict(id=output['id'], enabled=channel<=4, protection_hz=protection,
                                   order=4, confirmed=True)
                    self.assertEqual(save_protection(payload), ({'ok': True},))
                    saved = next(row for row in load(path)['outputs'] if row['id']==output['id'])
                    self.assertEqual(saved['protection_hz'], protection)
                    self.assertEqual(saved['order'], 4)
                    self.assertEqual(saved['enabled'], channel<=4)
                    self.assertTrue(saved['muted'])
                    self.assertFalse(saved['approved'])
                    self.assertIsNone(saved['measurement_hz'])
                    self.assertIsNone(saved['correction_hz'])
                baseline = fingerprint(load(path))
                for invalid in (dict(payload, protection_hz=[10000,100]),
                                dict(payload, order=3), dict(payload, confirmed=False)):
                    self.assertEqual(save_protection(invalid)[1], 400)
                    self.assertEqual(fingerprint(load(path)), baseline)

                approval = dict(id='out1', enabled=True, protection_hz=[50, 10000], order=4,
                                confirmed=True, approve_measurement=True, measurement_hz=[50, 10000],
                                correction_hz=[200, 5000], cap_dbfs=-24, initial_dbfs=-40,
                                measurement_max_dbfs=-30, network='unknown')
                protected = dict(id='out1', enabled=True, protection_hz=[50, 10000], order=4,
                                 confirmed=True, approve_playback=True, cap_dbfs=-24, network='unknown')
                self.assertEqual(save_protection(dict(protected, cap_dbfs=0)), ({'ok': True},))
                self.assertEqual(load(path)['outputs'][0]['cap_dbfs'], 0)
                self.assertEqual(save_protection(dict(protected, cap_dbfs=1))[1], 400)
                self.assertEqual(save_protection(protected), ({'ok': True},))
                row = load(path)['outputs'][0]
                self.assertTrue(row['approved'])
                self.assertIsNone(row['measurement_hz'])
                play = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
                play.path = '/api/hat/playback'
                encoded = json.dumps(dict(confirmed=True, mode='protected', revision=fingerprint(load(path)))).encode()
                play.headers.replace_header('Content-Length', str(len(encoded)))
                play.rfile = BytesIO(encoded)
                with patch('script.raspi_drc.hat_profile.protected_playback') as baseline_play:
                    play.do_POST()
                    baseline_play.assert_called_once_with(load(path), delta=None)
                    play.json.assert_called_once_with({'ok': True})
                self.assertEqual(save_protection(approval), ({'ok': True},))
                self.assertEqual(load(path)['outputs'][0]['measurement_hz'], [50, 10000])
                self.assertEqual(save_protection(dict(approval, measurement_hz=[100, 8000])), ({'ok': True},))
                self.assertEqual(load(path)['outputs'][0]['measurement_hz'], [100, 8000])
                baseline = fingerprint(load(path))
                for invalid in (dict(approval, measurement_hz=[20, 10000]),
                                dict(approval, measurement_hz=[4000, 9000], correction_hz=[4500, 8000]),
                                dict(approval, protection_hz=[50, 22000], measurement_hz=[50, 22000])):
                    self.assertEqual(save_protection(invalid)[1], 400)
                    self.assertEqual(fingerprint(load(path)), baseline)
                self.assertEqual(save_protection(dict(approval, id='out2')), ({'ok': True},))
                start = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
                start.path = '/api/hat/start'
                encoded = json.dumps({'confirmed':True,'revision':fingerprint(load(path))}).encode()
                start.headers.replace_header('Content-Length', str(len(encoded)))
                start.rfile = BytesIO(encoded)
                with patch('script.raspi_drc.server.subprocess.Popen') as worker:
                    start.do_POST()
                    worker.assert_not_called()
                self.assertEqual(start.json.call_args.args[1], 400)
                self.assertIn('合成測定承認', start.json.call_args.args[0]['error'])

                run_id = 'a'*32
                playback = Path(folder)/'hat_measurement'/run_id
                current = {'filters': {}}
                atomic_json(playback/'report.json', dict(complete=True, settings_hash=fingerprint(load(path)),
                                                         configuration_hash=fingerprint(current)))
                atomic_json(playback/'manifest.json', dict(outputs=[]))
                for audition, provisional in ((False, False), (True, False), (True, True), (False, True)):
                    atomic_json(playback/'report.json', dict(complete=not provisional, provisional=provisional,
                        settings_hash=fingerprint(load(path)), configuration_hash=fingerprint(current)))
                    play = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
                    play.path = '/api/hat/playback'
                    encoded = json.dumps(dict(confirmed=True, id=run_id)).encode()
                    play.headers.replace_header('Content-Length', str(len(encoded)))
                    play.rfile = BytesIO(encoded)
                    with patch('script.raspi_drc.hat_profile.pending', return_value=playback if audition else None), \
                         patch('script.raspi_drc.hat_profile.saved_candidate', return_value={'id': run_id,'provisional':provisional}), \
                         patch('script.raspi_drc.hat_profile.hardware_lock', return_value=nullcontext()), \
                         patch('script.raspi_drc.server.threading.Thread'), \
                         patch('script.raspi_drc.server.CamillaControl') as control:
                        client = control.return_value
                        client.command.side_effect = {'GetState':'Running', 'GetConfigJson':json.dumps(current),
                            'GetClippedSamples':0, 'GetMute':True, 'GetCaptureSignalPeak':[-86., -90.] if provisional else [-1000., -1000.]}.get
                        play.do_POST()
                        changes = [event for event in client.mock_calls if event[0] in ('set_volume','set_mute')]
                        expected = [call.set_volume(-60 if audition else 0), call.set_mute(False)]
                        self.assertEqual(changes, expected)
                        self.assertEqual('token' in play.json.call_args.args[0], audition)

                destination = Path(folder)/'active-job'
                request = dict(stage='マイク位置の移動待ち', position='driver_left', confirmation='current')
                atomic_json(destination/'progress.json', request)
                atomic_json(destination/'conditions.json', dict(settings_hash=fingerprint(load(path))))
                acknowledgement = destination/'position-confirmation.json'
                payload = dict(id=destination.name, position='driver_left', confirmation='current',
                               token='owner', confirmed=True)
                for changes, accepted in (({'token': 'other'}, False), ({'confirmation': 'previous'}, False),
                                          ({'confirmed': False}, False), ({}, True)):
                    resume = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
                    resume.path = '/api/hat/resume-position'
                    resume.server.job = Mock()
                    resume.server.job.poll.return_value = None
                    resume.server.job_kind = 'hat'
                    resume.server.destination = destination
                    resume.server.monitor_token = 'owner'
                    resume.server.monitor_socket = Mock()
                    encoded = json.dumps(dict(payload, **changes)).encode()
                    resume.headers.replace_header('Content-Length', str(len(encoded)))
                    resume.rfile = BytesIO(encoded)
                    resume.do_POST()
                    if accepted:
                        resume.json.assert_called_once_with({'ok': True})
                        resume.server.monitor_socket.send.assert_called_once()
                        self.assertEqual(json.loads(acknowledgement.read_text()), request)
                    else:
                        self.assertEqual(resume.json.call_args.args[1], 400)
                        resume.server.monitor_socket.send.assert_not_called()
                        self.assertFalse(acknowledgement.exists())

                acknowledgement.unlink()
                request.update(stage='測定の再試行待ち', position='driver_center', confirmation='retry',
                               measurement_stage='FIR-B', repeat=1, reason='SNR不足')
                atomic_json(destination/'progress.json', request)
                resume = handler('192.168.100.4:8765', 'http://192.168.100.4:8765')
                resume.path = '/api/hat/resume-position'
                resume.server.job = Mock()
                resume.server.job.poll.return_value = None
                resume.server.job_kind = 'hat'
                resume.server.destination = destination
                resume.server.monitor_token = 'owner'
                resume.server.monitor_socket = Mock()
                encoded = json.dumps(dict(payload, position='driver_center', confirmation='retry')).encode()
                resume.headers.replace_header('Content-Length', str(len(encoded)))
                resume.rfile = BytesIO(encoded)
                resume.do_POST()
                resume.json.assert_called_once_with({'ok': True})
                resume.server.monitor_socket.send.assert_called_once()
                self.assertEqual(json.loads(acknowledgement.read_text()), request)

        for host, origin, client in [
            ('192.168.100.4:8765', 'http://other.example', '192.168.100.7'),
            ('other.example:8765', 'http://other.example:8765', '192.168.100.7'),
            ('192.168.100.4:8765', 'http://192.168.100.4:8765', '8.8.8.8'),
        ]:
            denied = handler(host, origin, client)
            denied.path = '/api/stop'
            denied.do_POST()
            self.assertEqual(denied.json.call_args.args[1], 403)


class HatFeedbackTest(unittest.TestCase):
    def test_iterative_feedback_fixed_band_and_best_candidate(self):
        from script.raspi_drc.feedback import optimize
        from script.raspi_drc.numerics import core
        from script.raspi_drc.model import load
        config = load(CONFIG_DIR/'mock_settings.json')
        row = config['outputs'][0]
        baseline = core.target(config) + core.peak_response(800, 1.4, 7)
        calls = []
        def measure(label, filters):
            calls.append(label)
            response = baseline.copy()
            for filt in filters:
                response += core.peak_response(filt['frequency_hz'], filt['q'], filt['gain_db'])
            return response, np.ones(len(core.GRID), dtype=bool), np.zeros(len(core.GRID))
        result = optimize(config, row, measure, 2)
        self.assertTrue(result['accepted'])
        self.assertGreater(result['improvement_db'], 0)
        self.assertEqual(calls[:3], ['A', 'B1', 'A2-1'])
        self.assertLessEqual(len(result['iterations']), 2)
