"""Protected crossover, coherent response and preset regression tests."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import sosfreqz

from script.raspi_drc import acoustics, advanced, combined, crossover, hat_profile, hat_workflow as hat, parallel_input
from script.raspi_drc.camilla import check_configuration, protected_preview
from script.raspi_drc.filters import protection_sos, signal_sos
from script.raspi_drc.model import atomic_json, fingerprint, load
from script.raspi_drc.numerics import core
from script.raspi_drc.paths import CONFIG_DIR
from test_hat_workflow import FakeCamilla


class CrossoverTest(unittest.TestCase):
    def setUp(self):
        self.config=load(CONFIG_DIR/'mock_settings.json')
        self.config['hat_workflow']=load()['hat_workflow']
        self.hw=self.config['hat_workflow']
        for row in self.config['outputs'][:4]:
            band=[33,20000] if row['physical_channel']<=2 else [30,160]
            row.update(protection_hz=band,measurement_hz=band,correction_hz=band,approved=True,enabled=True,muted=False)
        self.rows=hat.output_plan(self.config)
        self.options=crossover.search_options(self.config,self.rows,dict(
            high_outputs=['out1','out2'],low_outputs=['out3','out4'],
            trials=[dict(frequency_hz=80,family='butterworth',order=2),dict(frequency_hz=80,family='linkwitz_riley',order=4)],
            enabled_default=True,evaluation_octaves=.25,phase_step_ms=.5,trial_duration_s=3))
        self.trial=self.options['trials'][1]

    def test_native_crossover_preserves_protection_and_peak(self):
        design=crossover.candidate_config(self.config,self.trial,self.options)
        design['outputs'][0].update(trim_db=-2.,polarity=-1)
        a,b=combined.matched_playback(self.config,self.hw['playback_device'],self.hw['playback_device'],
                                      {},candidate_config=design)
        check_configuration(a[0]);check_configuration(b[0])
        for row,changed in zip(self.rows,design['outputs']):
            reference=protection_sos(row,self.config['sample_rate'])
            actual=signal_sos(changed,self.config['sample_rate'])
            np.testing.assert_array_equal(reference,actual[:len(reference)])
            f=np.geomspace(1,23999,4096)
            self.assertTrue(np.all(abs(sosfreqz(actual,worN=f,fs=48000)[1]) <= abs(sosfreqz(reference,worN=f,fs=48000)[1])+1e-8))
        for row in b[1]['outputs'][:4]:
            self.assertLessEqual(row['predicted_peak_bound_dbfs'],row['cap_dbfs'])
        self.assertTrue(all(row['muted'] for row in b[1]['outputs'][4:]))
        self.assertEqual(b[1]['outputs'][0]['trim_db'],-2.)
        self.assertEqual(b[1]['outputs'][0]['polarity'],-1)
        invalid=deepcopy(design);invalid['outputs'][0]['crossover'][0]['frequency_hz']=10
        with self.assertRaises(ValueError):
            protected_preview(invalid,self.hw['playback_device'],self.hw['playback_device'])

    def measured_groups(self):
        frequency=core.GRID[(core.GRID>=48)&(core.GRID<=160)]
        target=core.target(self.config)[np.isin(core.GRID,frequency)]
        rows=[]
        for name in ('all','left','right'):
            bias=5 if name!='right' else 4
            rows.append(dict(id=name,name=name,frequency_hz=frequency.tolist(),target=target.tolist(),
                before=(target+bias).tolist(),after=(target+1).tolist(),restored=(target+bias).tolist(),
                before_db=bias,after_db=1.,improvement_db=bias-1,baseline_drift_db=0.,accepted=True,
                centers_verified=True,anchor_db=0.,attenuation_db=0.))
        return rows

    def test_joint_measured_search_rejects_missing_band_or_stereo_regression(self):
        groups=self.measured_groups()
        score=crossover.measured_score(groups,self.config,55,115)
        self.assertTrue(score['accepted'])
        missing=deepcopy(groups);missing[2]['frequency_hz']=missing[2]['frequency_hz'][50:]
        self.assertFalse(crossover.measured_score(missing,self.config,55,115)['accepted'])
        bad=deepcopy(groups);bad[1]['after']=(np.asarray(bad[1]['target'])-4).tolist()
        self.assertFalse(crossover.measured_score(bad,self.config,55,115)['accepted'])

    def test_reject_local_regression_above_crossover(self):
        groups=self.measured_groups()
        g=groups[0]
        f=np.asarray(g['frequency_hz'])
        m=(f>115)&(f<=115*2**(1/3))
        g['after']=np.where(m,np.asarray(g['target'])-7,g['after']).tolist()
        result=crossover.measured_score(groups,self.config,55,115)
        self.assertFalse(result['accepted'])
        self.assertIn('隣接帯域',result['reason'])
        g['after']=g['before'][:]
        g['restored']=np.where(m,np.asarray(g['before'])+2,g['before']).tolist()
        self.assertFalse(crossover.upper_band_check(g,115,self.config['quality'])['accepted'])

    def test_phase_and_coherent_simulation(self):
        f=np.array([80.,100.])
        transfer=np.ones((1,2,2),dtype=complex)
        transfer[:,1]=-1
        routes=np.ones((2,1))
        np.testing.assert_allclose(acoustics.coherent_sum(transfer,routes,f),0)
        inverse,score=acoustics.regularized_relative_inverse(transfer,routes)
        self.assertLessEqual(np.max(abs(inverse)),1.000001)
        self.assertLessEqual(score['relative_error_after'],score['relative_error_before'])
        predicted=acoustics.coherent_sum(transfer,routes,f,delays={1:300})
        self.assertAlmostEqual(abs(predicted[0,0,0]),2)
        t=np.arange(48000)/48000
        thd=acoustics.sine_thd(.2*np.sin(2*np.pi*1000*t)+.002*np.sin(2*np.pi*2000*t),1000,48000)
        self.assertAlmostEqual(thd['thd_percent'],1,places=5)
        positions=[2,4,6,8,10]
        marker=core.sweep(50,300,.45,-30,.025)
        recording=np.zeros(13*core.FS)
        for index,position in enumerate(positions):
            start=int(position*core.FS)+2400+(192 if index%2 else 0)
            recording[start:start+len(marker)]=marker
        recording+=np.random.default_rng(42).normal(0,1e-9,len(recording))
        relative={}
        measured=advanced.timing_arrivals(recording,marker,positions,self.hw['advanced'],self.config['quality'],[50,300],
            phase_hz=80,complex_result=relative)
        self.assertAlmostEqual(measured['phase_degrees'],-115.2,delta=2)
        self.assertGreater(np.count_nonzero(relative['valid']),0)


    def test_linear_fir_and_diagnostic_transform(self):
        f=core.GRID[(core.GRID>=200)&(core.GRID<=5000)]
        target=core.target(self.config)[np.isin(core.GRID,f)]
        residual=6*np.exp(-.5*(np.log2(f/1200)/.55)**2)
        result=dict(frequency_hz=f.tolist(),valid_ranges_hz=[[float(f[0]),float(f[-1])]],
                    after=(target+residual).tolist(),target=target.tolist(),best_filters=[])
        coeff=advanced.design_fir(self.config,self.rows[0],result,phase='linear')
        self.assertIsNotNone(coeff)
        np.testing.assert_allclose(coeff[:-1],coeff[-2::-1],atol=1e-12)
        mixed=advanced.design_fir(self.config,self.rows[0],result,phase='mixed')
        self.assertIsNotNone(mixed)
        advanced.validate_fir(self.config,self.rows[0],mixed)
        self.assertFalse(np.allclose(mixed,coeff))
        self.assertAlmostEqual(acoustics.calibrated_spl(np.full(100,.1),reference_rms_dbfs=-20,reference_spl_db=94),94)
        x=np.random.default_rng(42).normal(0,.1,48000)
        _,transfer,valid=acoustics.loopback_transfer(x,x*.5,48000)
        np.testing.assert_allclose(transfer[valid],.5,atol=1e-12)

    def test_worker_selects_crossover_before_individual_equalization(self):
        from script.raspi_drc.camilla import muted_preview
        self.config['measurement']['duration_s']=2
        original=muted_preview(self.config,self.hw['playback_device'],self.hw['playback_device'])
        client=FakeCamilla(original)
        calls=[]
        plan=deepcopy(self.options);plan['trials']=[self.trial]
        def repeats(*args,**kwargs):
            calls.append('individual')
            target=core.target(self.config)
            return target,np.ones(len(target),dtype=bool),np.zeros(len(target)),[dict(output_peak_dbfs=-40.)]
        def measure_groups(*args,**kwargs):
            calls.append('cross' if kwargs.get('crossover_changed') else 'final')
            return self.measured_groups()
        def timing(*args,**kwargs):
            calls.append('timing')
            return {},dict(accepted=False,reason='模擬で位相保留')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);destination=root/'job';destination.mkdir()
            with patch.object(hat,'RUNS_DIR',root),patch.object(hat,'check_microphone',return_value={}), \
                 patch.object(hat,'check_configuration'),patch.object(hat,'HatProbe') as probe, \
                 patch.object(hat,'search_level',return_value=-40),patch.object(hat,'measure_repeats',side_effect=repeats), \
                 patch.object(hat,'measure_combined',side_effect=measure_groups),patch.object(hat,'measure_timing',side_effect=timing):
                probe.return_value.max_input.return_value=0.
                hat.run(self.config,destination,lambda:None,lambda:client,options=dict(crossover=True,crossover_plan=plan))
            report=json.loads((destination/'report.json').read_text())
            self.assertTrue(report['complete'])
            self.assertTrue(report['crossover']['accepted'])
            self.assertEqual(len(report['selected_crossovers']),4)
            self.assertEqual(calls[:4],['individual']*4)
            self.assertEqual(calls[4:6],['cross','timing'])
            self.assertEqual(calls[6:10],['individual']*4)
            self.assertTrue(client.muted)

    def test_slot_roundtrip_and_changed_settings(self):
        design=crossover.candidate_config(self.config,self.trial,self.options)
        _,pair=combined.matched_playback(self.config,self.hw['playback_device'],self.hw['playback_device'],{},candidate_config=design)
        native,manifest=combined.unity_playback(*pair); manifest['settings_hash']=fingerprint(self.config)
        report=dict(complete=True,simulated=False,settings_hash=fingerprint(self.config),configuration_hash=fingerprint(native),
                    outputs=[dict(id=r['id']) for r in self.rows],combined=dict(complete=True,accepted=True),
                    selected_crossovers=crossover.selected_sections(design),selected_filters={r['id']:[] for r in self.rows})
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); run_id='a'*32; destination=root/'hat_measurement'/run_id;destination.mkdir(parents=True)
            with patch.object(hat_profile,'RUNS_DIR',root),patch.object(hat_profile,'CONFIG_DIR',root):
                baseline,_=protected_preview(self.config,self.hw['playback_device'],self.hw['playback_device'])
                atomic_json(hat_profile.startup_path(),baseline)
                atomic_json(destination/'report.json',report);atomic_json(destination/'manifest.json',manifest);atomic_json(destination/'candidate.json',native)
                client=FakeCamilla(baseline)
                report.update(complete=False,simulated=True)
                atomic_json(destination/'report.json',report)
                with patch.object(hat_profile,'CamillaControl',return_value=client):
                    hat_profile.save_slot(1,run_id,'試験',self.config)
                (destination/'report.json').unlink()
                hat_profile.activate_slot(1,self.config,lambda:client)
                self.assertTrue(client.muted);self.assertEqual(client.volume,-60)
                startup=hat_profile.read(hat_profile.startup_path())
                expected,_=parallel_input.playback(self.config,native,manifest)
                self.assertEqual(startup,expected)
                self.assertIn('comparison_sum',startup['mixers'])
                saved=hat_profile.directory(hat_profile.saved_candidate()['id'])
                primary,_=parallel_input.primary(startup,hat_profile.read(saved/'manifest.json'))
                self.assertEqual(primary,native)
                changed=deepcopy(self.config);changed['quality']['improvement_db']=.4
                hat_profile.activate_slot(1,changed,lambda:client)
                self.assertEqual(hat_profile.saved_candidate()['settings_hash'],fingerprint(changed))
                changed['outputs'][0]['cap_dbfs']=-40
                with self.assertRaises(ValueError):
                    hat_profile.activate_slot(1,changed,lambda:client)
