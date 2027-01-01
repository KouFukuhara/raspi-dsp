"""Acquisition and input EQ tests. No hardware access."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from script.raspi_drc import development_baseline as dev, hat_workflow as hat, input_design
from script.raspi_drc.model import load, atomic_json, fingerprint
from script.raspi_drc.paths import CONFIG_DIR
from script.raspi_drc.numerics import core
from script.raspi_drc.measurement_model import _load_repeat
from script.raspi_drc.camilla import muted_preview


def configuration():
    config=load(CONFIG_DIR/'mock_settings.json')
    config['hat_workflow']=load()['hat_workflow']
    config['measurement'].update(positions=['driver_center','driver_left','driver_right'],duration_s=2,repeats=2)
    config['quality']['partial_band_retries']=1
    for row in hat.output_plan(config):
        row['measurement_hz']=[60,8000]
        if row['id'] in ('out3','out4'):
            row.update(measurement_hz=[60,160],correction_hz=[65,150],protection_hz=[60,160])
    config['hat_workflow']['combined_measurement_groups']=['all','left','right']
    return config


def options_for(config):
    plan=dev.plan(config)
    fixed=hat.crossover.search_options(config,hat.output_plan(config))
    fixed['trials']=[plan['fixed_crossover_trial']]
    return dict(development=plan,layout='multi',timing=True,compare_filters=True,fir=True,measurement_only=True,
                virtual_design=True,diagnostic_optimization=True,snr_mode='quiet',multipoint_budget=plan['budget'],
                fixed_crossover_plan=fixed)


class DevelopmentTest(unittest.TestCase):
    def test_full_baseline_and_retry(self):
        from importlib import import_module
        mocks=import_module((__package__+'.' if __package__ else '')+'test_hat_workflow')
        worker=mocks.HatWorkflowTest()
        worker.setUp()
        config=worker.config=configuration()
        hw=config['hat_workflow']
        worker.original=muted_preview(config,hw['playback_device'],hw['playback_device'])
        worker.client=mocks.FakeCamilla(worker.original)
        options=options_for(config)
        self.assertEqual(options['development']['sweeps'],84)
        visited=[]
        actual=hat.core.analyze
        takes=[]
        def capture(probe,wave,stem,lo,hi):
            nonlocal current
            current=stem
            for suffix in ('-signal.wav','-recording.wav'):
                stem.with_name(stem.name+suffix).write_bytes(b'mock')
            if stem.name.startswith('A-1') and stem.parent.name=='ch1' and 'driver_center' in stem.parts:
                takes.append(wave.copy())
            recorded, *metadata = worker.capture(probe,wave,stem,lo,hi)
            # Quiet, stationary cabin hum in addition to independent white noise.
            # In the 60–160 Hz band the short white-noise windows alone can
            # differ by more than the permitted 3 dB even with a fixed seed.
            t = np.arange(len(recorded))/core.FS
            recorded += (1e-7*np.sin(2*np.pi*100*t))[:,None]
            return recorded, *metadata
        def analyze(*args,**kwargs):
            if 'driver_center' in current.parts and current.name=='A-1' and current.parent.name=='ch1':
                raise core.QualityError('SNR不足 mock')
            if current.name.startswith('A-1-retry'):
                self.assertFalse(args[9]['allow_partial_band'])
            return actual(*args,**kwargs)
        def confirm():
            self.assertTrue(worker.client.muted)
            request=json.loads((dest/'progress.json').read_text())
            self.assertEqual(request['stage'],'マイク位置の移動待ち')
            visited.append(request['position'])
            atomic_json(dest/'position-confirmation.json',request)
        current=None
        with tempfile.TemporaryDirectory() as tmp, patch.object(dev.shutil,'disk_usage',return_value=SimpleNamespace(free=2**35)), \
                patch.object(hat.diagnostics,'mic_signature',return_value={}), \
                patch.object(hat.diagnostics,'read_spl_reference',side_effect=ValueError('mock')), \
                patch.object(hat.diagnostics,'optimizer_diagnostics',return_value=dict(accepted=True,valid_frequency_hz=core.GRID.tolist())), \
                patch.object(core,'analyze',new=analyze):
            dest=Path(tmp)/'job'
            approved=hat.prepared_config(config)
            conditions=dict(settings_hash=fingerprint(approved),options=options)
            dest.mkdir()
            atomic_json(dest/'conditions.json',conditions)
            with patch.object(hat,'RUNS_DIR',Path(tmp)),patch.object(hat,'check_microphone',return_value={}), \
                    patch.object(hat.HatProbe,'capture_signal',capture):
                hat.run(config,dest,lambda:None,lambda:worker.client,options=options,wait_monitor=confirm)
            report=json.loads((dest/'report.json').read_text())
            self.assertEqual(visited,config['measurement']['positions'][1:])
            self.assertTrue(worker.client.muted)
            self.assertEqual(worker.client.config,worker.original)
            self.assertEqual(len(takes),2)
            np.testing.assert_array_equal(*takes)
            self.assertEqual(len(report['collection']['retries']),1)
            self.assertFalse((dest/'candidate.json').exists())
            self.assertFalse(report['collection']['complete'])  # mocked sweep edges exclude part of 60–120 Hz
            for p in report['collection']['positions'].values():
                self.assertEqual(p['saved'],28,p)
                self.assertFalse(p['missing'])
                self.assertTrue(all(p['phase_verified_ranges_hz'].values()))
            self.assertEqual(len(report['collection']['positions']),3)
            first=dest/'initial-positions'/'driver_center'/'ch1'/'A-1-retry-1.npz'
            with np.load(first,allow_pickle=False) as data:
                self.assertEqual(data['raw_ir'].size,core.FS)
                self.assertEqual(data['band_snr_db'].shape,core.GRID.shape)
            self.assertFalse(_load_repeat(first)[3].any())
            dev.verify_inventory(dest,report)
            from script.raspi_drc import virtual_design
            restored=dev.offline_config(approved,dest)
            prediction=virtual_design.from_run(dest,restored,settings_hash=fingerprint(approved),
                                               destination=Path(tmp)/'offline',joint_study=True)
            self.assertIn('hybrid',prediction['modes'])
            self.assertIn('input_eq_design',prediction)
            self.assertFalse(prediction['joint_studies'][0]['application_allowed'])
            self.assertTrue((Path(tmp)/'offline'/'report.json').is_file())
            raw=first.with_name(first.stem+'-recording.wav')
            raw.write_bytes(b'')
            with self.assertRaisesRegex(ValueError,'保存波形'):
                dev.verify_inventory(dest,report)
            raw.write_bytes(b'mock')
            first.with_suffix('.json').write_text('{}')
            with self.assertRaises(ValueError):
                dev.verify_inventory(dest,report)

    def test_plan_and_restore_fixed_measurement(self):
        config=configuration()
        options=options_for(config)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with patch.object(dev.shutil,'disk_usage',return_value=SimpleNamespace(free=2**35)):
                dev.verify(config,options,folder)
                for change in [dict(snr_mode='engine_running'),dict(fixed_crossover_plan=None),dict(electrical_diagnostics=True),
                               dict(development=dict(options['development'],retries_per_repeat=9))]:
                    with self.assertRaises(ValueError):
                        dev.verify(config,dict(options,**change),folder)
            with patch.object(dev.shutil,'disk_usage',return_value=SimpleNamespace(free=1)),self.assertRaises(ValueError):
                dev.verify(config,options,folder)
            conditions=dict(settings_hash=fingerprint(config),options=options)
            atomic_json(folder/'conditions.json',conditions)
            report=dict(options=options,feedback_transaction=dict(state='restored',conditions_hash=fingerprint(conditions)))
            atomic_json(folder/'report.json',report)
            with self.assertRaises(ValueError):
                dev.offline_config(config,folder)
            del options['development']
            atomic_json(folder/'conditions.json',conditions)
            atomic_json(folder/'report.json',dict(feedback_transaction=dict(conditions_hash=fingerprint(conditions))))
            restored=dev.offline_config(config,folder)
            self.assertEqual(restored['quality']['snr_mode'],'quiet')
            self.assertTrue(hat.crossover.selected_sections(restored))
            atomic_json(folder/'conditions.json',dict(conditions,options={}))
            with self.assertRaises(ValueError):
                dev.offline_config(config,folder)
            config['measurement']['repeats']=1
            with self.assertRaises(ValueError):
                dev.plan(config)

    def test_group_peak_from_successful_retry_only(self):
        cfg=configuration()
        row=hat.output_plan(cfg)[0]
        error=core.QualityError('SNR不足 mock')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertIsNone(hat.partial_group_peak(root,row,cfg['quality'],error))
            stem=root/'A-1-retry-1'
            np.savez(stem.with_suffix('.npz'),frequency=core.GRID,magnitude=np.zeros_like(core.GRID),valid=core.GRID>0)
            atomic_json(stem.with_suffix('.json'),dict(snr_db=50.,output_peak_dbfs=-55.))
            self.assertEqual(hat.partial_group_peak(root,row,cfg['quality'],error),-55.)
            atomic_json(stem.with_suffix('.json'),dict(snr_db=50.,output_peak_dbfs=-55.,passed=False))
            self.assertIsNone(hat.partial_group_peak(root,row,cfg['quality'],error))

    def test_post_noise_is_independent(self):
        x,m,a,b=core.make_signal(100,8000,2,-35)
        y=x.copy()
        y[round((b-.8)*core.FS):round((b-.3)*core.FS)]=np.random.default_rng(44).normal(0,.02,core.FS//2)
        q=dict(configuration()['quality'],snr_mode='quiet',check_post_noise=True)
        with self.assertRaisesRegex(core.QualityError,'SNR不足') as exc:
            core.analyze(x,y,m,a,b,100,8000,2,([10,21000],[0,0]),q)
        self.assertGreater(exc.exception.info['noise_after_dbfs'],exc.exception.info['noise_before_dbfs']+10)

    def test_balance_training_and_per_point_holdout(self):
        cfg=configuration()
        positions=['driver_left','driver_center','driver_right']
        f=core.GRID
        target=core.target(cfg)
        mask=(f>200)&(f<5000)
        peak=6*np.exp(-(.5*np.log2(f/800)/.2)**2)
        groups={}
        for pos in positions:
            for side in ('left','right','all'):
                response=target+(peak if side=='left' else 0)
                groups[pos,side]=dict(response_db=np.array([response,response]),measured_band=mask,normal_hash='mock')
        result=input_design.design_input_eq(cfg,groups,positions)
        self.assertTrue(result['eligible'],result['reason'])
        self.assertTrue(any('balance_iir' in c['methods'] for c in result['candidates']))
        self.assertEqual(result['policy']['primary_position_reference'],[.25,.5,.25])
        selected=result['selected']
        self.assertTrue(np.all(np.array(selected['validation']['lr_rms_db'])<selected['validation_before']['lr_rms_db']))
        self.assertLess(selected['validation']['terms']['spatial'], selected['validation_before']['terms']['spatial'])
        groups['driver_right','right']['response_db'][1]=target+peak
        held=input_design.design_input_eq(cfg,groups,positions)
        self.assertFalse(held['eligible'])
        self.assertEqual(held['selected']['input_eq'],selected['input_eq'])
