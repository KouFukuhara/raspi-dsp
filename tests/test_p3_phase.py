"""Common time origin and P3 offline-only phase comparisons."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.signal import freqz

from script.raspi_drc import phase_study as phase, reference_measurement as ref
from script.raspi_drc.model import load
from script.raspi_drc.numerics import core


class PhaseTest(unittest.TestCase):
    def test_archive_and_old_measurement_fallback(self):
        cfg = load()
        frames, target, marker, p1, p2 = ref.reference_frames((1000,8000), (80,12000), 3,-30,-30)
        y = np.pad(frames[:,0],(1500,2000)) + np.pad(frames[:,1],(1596,1904))
        archive = {}
        cal = (np.array([20.,20000.]), np.zeros(2))
        m, valid, h, mask, info = ref.analyze(y,target,marker,p1,p2,(80,12000),3,cal,
            cfg['quality'], cfg['hat_workflow']['advanced'], archive=archive)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'A-1.npz'
            data = dict(frequency=core.GRID, magnitude=m, valid=valid, phase_valid=mask,
                        transfer_real=h.real, transfer_imag=h.imag,
                        reference_id='ref', phase_reference='common_reference')
            np.savez(path, **data)
            self.assertEqual(phase.read_ir(path, 'ref', mask)['mode'], 'amplitude_only')
            np.savez(path, **data, **archive)
            item = phase.read_ir(path, 'ref', mask)
            self.assertEqual(item['mode'], 'common_reference')
            self.assertAlmostEqual(np.argmax(abs(item['ir']))-item['origin'],96,delta=1)
            self.assertEqual(len(archive['reference_arrivals']),2)
            self.assertEqual(phase.read_ir(path,'other',mask)['mode'],'amplitude_only')
            self.assertEqual(phase.read_ir(path,'ref',mask & False)['mode'],'amplitude_only')

    def test_group_delay_and_decay_windows(self):
        f = np.arange(20.,1000.)
        h = np.exp(-2j*np.pi*f*.002)
        h[400:] *= -1
        mask = np.ones(len(f),bool)
        mask[390:400] = False
        delay = phase.group_delay_ms(h,f,mask)
        np.testing.assert_allclose(delay[mask],2,atol=1e-9)
        self.assertTrue(np.isnan(delay[~mask]).all())
        x = np.zeros(48000)
        x[7200+72] = 1
        x[7200+432] = .5
        x[7200+4800:] = .01*np.exp(-np.arange(len(x)-12000)/4500)*np.cos(np.arange(len(x)-12000)*.01)
        m = phase.windows(x,7200)
        self.assertEqual(m['direct_samples'],72)
        self.assertAlmostEqual(m['reflection_ms'],7.5)
        self.assertGreater(m['late_low_energy_db'],-60)

    def test_common_excess_rejects_missing_and_local_reflection(self):
        f = np.fft.rfftfreq(8192,1/core.FS)
        z = np.exp(-2j*np.pi*f/core.FS)
        e = .7*(1-.4*z)
        delay = np.array([10,30,20])
        ap = (.6+z)/(1+.6*z)
        h = (e*ap*z**delay[:,None])[:,None,:]*np.ones((3,2,1))
        mask = np.ones(h.shape,bool)
        mask[1,:,100:240] = False
        mask[2,1,500:600] = False
        # One seat only, different repeat, and a narrow isolated island.
        h[2,:,700:800] *= -1
        h[2,1,1100:1200] *= np.exp(.4j)
        mask[:,:,1400:1700] = False
        mask[:,:,1800:1900] = False
        result = phase.common_excess(h,f,mask,e,delay)
        self.assertFalse(any(result['valid'][100:240]))
        for i in (520,740,1150,1750):
            self.assertFalse(result['valid'][i])
        self.assertTrue(result['valid'][300])
        self.assertAlmostEqual(result['phase_rad'][300],np.angle(ap[300]),places=5)
        self.assertLess(result['length'][750],.9)
        self.assertFalse(phase.common_excess(h,f,mask & False,e,delay)['valid'].any())

    def test_predicted_phase_alone_cannot_win_and_noise_holds(self):
        self.assertFalse(phase.improved(.663,.851,78.60,42.52))
        self.assertFalse(phase.pre_energy(np.ones(4096),2048,noise_power=1.)['resolved'])
        ir = np.zeros(4096)
        ir[2000],ir[1900],ir[1980] = 1,.1,.2
        self.assertAlmostEqual(phase.pre_energy(ir,2000)['db'],10*np.log10(.01/1.05))

    def test_integer_and_conditional_fractional_delay(self):
        self.assertEqual(phase.delays(5.25,.3),[0,5])
        self.assertEqual(phase.delays(5.25,.15),[0,5,5.25])
        # Native check uses a temporary file as the only source and sink.
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            samples = np.zeros(4096)
            samples[0] = .1
            samples.tofile(p/'i')
            for d in (.5,1.25,2.5,5.75,3):
                config = dict(devices=dict(samplerate=48000,chunksize=256,
                    capture=dict(type='RawFile',channels=1,filename=str(p/'i'),format='F64_LE'),
                    playback=dict(type='File',channels=1,filename=str(p/'o'),format='F64_LE')),
                    filters={'d':dict(type='Delay',parameters=dict(delay=d,unit='samples',subsample=True))},
                    pipeline=[dict(type='Filter',channels=[0],names=['d'])])
                (p/'config.yml').write_text(json.dumps(config))
                subprocess.run(['camilladsp','-l','error','-g','0',str(p/'config.yml')],check=True,timeout=5)
                expected = phase.delay_response(d,np.fft.rfftfreq(4096,1/core.FS))
                np.testing.assert_allclose(np.fft.rfft(np.fromfile(p/'o'))/.1,expected,atol=1e-7)

    def test_candidates_are_predictions_with_common_latency_and_fixed_baseline(self):
        f = np.fft.rfftfreq(8192,1/core.FS)
        z = np.exp(-2j*np.pi*f/core.FS)
        ap = (.4+z)/(1+.4*z)
        h = np.broadcast_to(ap*z**10,(3,2,len(f))).copy()
        valid = np.broadcast_to((f>=100)&(f<3500),h.shape)
        eq = dict(peq=[],fir=[.95]+[0.]*255)
        result = phase.compare(h,f,valid,np.ones_like(f),[10]*3,eq,
            target_db=np.full(h.shape,core.db(.95)),other=np.zeros_like(h),taps=1024)
        self.assertFalse(result['application_allowed'])
        self.assertEqual(result['baseline_input_eq'],eq)
        self.assertEqual({c['fraction'] for c in result['candidates']},{0,.25,.5,1})
        self.assertEqual({len(c['allpass']) for c in result['candidates']},{0,1,2})
        for c in result['candidates']:
            self.assertIn('convolved_pre_db',c)
            self.assertIn('group_rms_db',c)
            self.assertGreater(c['cpu_seconds'],0)
        self.assertTrue(any(c['phase_rms_deg'] < result['baseline']['phase_rms_deg']
                            for c in result['candidates']))
        json.dumps(result,allow_nan=False)

    def test_run_requires_full_set_of_independent_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            report = phase.from_run(Path(folder),load(),['center','left','right'],'left',{}, {})
            self.assertEqual(report['mode'],'amplitude_only')
            self.assertFalse(report['application_allowed'])

    def test_useful_excess_correction_survives_realistic_a_pre_energy(self):
        f = np.fft.rfftfreq(8192,1/core.FS)
        z = np.exp(-2j*np.pi*f/core.FS)
        # A already contains a small early arrival. A causal reference filter
        # alone has no pre-energy, so a relative dB ratio to that zero is undefined.
        h = np.broadcast_to((.4+z)/(1+.4*z)*z**120+.03*z**20,(3,2,len(f))).copy()
        valid = np.broadcast_to((f>=100)&(f<3500),h.shape)
        out = phase.compare(h,f,valid,np.ones_like(f),[120]*3,{},target_db=core.db(h)-1,
                            other=np.zeros_like(h),taps=1024)
        self.assertIsNotNone(out['selected'])
        winner = out['candidates'][out['selected']]
        self.assertLessEqual(winner['filter_pre_db'],-30)
        self.assertLessEqual(max(winner['added_pre_db']),-30)
        self.assertFalse(out['application_allowed'])

    def test_complete_common_ir_archive_to_prediction(self):
        from script.raspi_drc.model import fingerprint, atomic_json
        from script.raspi_drc.paths import CONFIG_DIR
        cfg = load(CONFIG_DIR/'mock_settings.json')
        cfg['outputs'] = cfg['outputs'][:2]
        cfg['hat_workflow'] = load()['hat_workflow']
        cfg['hat_workflow']['combined_measurement_groups'] = ['left','right','all']
        cfg['measurement']['repeats'] = 2
        pos = ['center','left','right']
        f = core.GRID
        mask = (f>=100) & (f<=3500)
        ir = np.zeros(core.FS)
        ir[7200] = 1
        record = dict(frequency=f,valid=mask,phase_valid=mask,reference_id='out1',
            phase_reference='common_reference',transfer_imag=np.zeros_like(f))
        design = dict(eligible=True,selected=dict(input_eq={}),normal_configuration_hash='fixed',
                      fixed_anchor_db=[0,0,0],valid_ranges_hz=[[200,3000]])
        with tempfile.TemporaryDirectory() as tmp:
            for p in pos:
                root = Path(tmp)/'initial-positions'/p/'shared-reference'
                atomic_json(root/'report.json',dict(reference='out1'))
                for name in ('out1','out2'):
                    folder = root/name
                    folder.mkdir()
                    for i in (1,2):
                        np.savez(folder/f'A-{i}.npz',**record,electrical_real=np.ones_like(f),
                            electrical_imag=np.zeros_like(f),transfer_real=np.ones_like(f))
                for group,channels in [('left',[0]),('right',[1]),('all',[0,1])]:
                    folder = root/'groups'/('combined-'+group)
                    mapping = [dict(dest=c,sources=[dict(channel=0,gain=0)]) for c in channels]
                    native = dict(devices=dict(capture=dict(channels=1)),
                        filters=dict(g=dict(type='Gain',parameters=dict(gain=0))),
                        mixers=dict(routing=dict(channels=dict(out=2),mapping=mapping)),
                        pipeline=[dict(type='Mixer',name='routing'),dict(type='Filter',channels=channels,names=['g'])])
                    atomic_json(folder/'A-configuration.json',native)
                    meta = dict(measurement_configuration_hash=fingerprint(native),
                        normal_configuration_hash='fixed',outputs=[dict(comparison=dict(accepted=True))],
                        group_attenuation_db=0)
                    atomic_json(folder/'measurement-manifest.json',dict(path_records=[meta],attenuation_db=0))
                    amp = len(channels)
                    for i in (1,2):
                        atomic_json(folder/f'A-{i}.json',dict(passed=True))
                        data = dict(record,transfer_real=np.full_like(f,amp),magnitude=np.full_like(f,core.db(amp)))
                        np.savez(folder/f'A-{i}.npz',**data)
                        np.savez(folder/f'phase-A-{i}.npz',**data,group_configuration_hash=fingerprint(native),
                            reference_verified=True,raw_ir=ir*amp,origin_samples=7200,calibration_hz=[20.,20000.],
                            calibration_db=[0.,0.],reference_arrivals=[100,500],sample_rate=core.FS,
                            timing_uncertainty_samples=.5)
            result = phase.from_run(tmp,cfg,pos,'left',design,{p:{'out1':0} for p in pos})
            self.assertEqual(result['mode'],'common_excess_prediction')
            self.assertEqual(len(result['windows']),18)
            self.assertGreaterEqual(result['ranges_hz'][0][0],200)
            self.assertLessEqual(result['ranges_hz'][-1][1],3000)
            self.assertIsNone(result['selected'])
            json.dumps(result,allow_nan=False)
