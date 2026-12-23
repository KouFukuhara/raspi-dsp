"""P2 acceptance, residual and recovery regression tests (offline fixtures)."""
import unittest
from copy import deepcopy
import numpy as np
from script.raspi_drc import feedback, combined
from script.raspi_drc.model import load
from script.raspi_drc.paths import CONFIG_DIR
from script.raspi_drc.numerics import core


class AcceptanceTest(unittest.TestCase):
    def setUp(self):
        self.config=load(CONFIG_DIR/'mock_settings.json')
        self.band=(core.GRID>=300)&(core.GRID<=2000)
        self.target=core.target(self.config)
        self.a=np.tile(self.target+3,(3,1))

    def test_acceptance_table_and_boundaries(self):
        for improvement,drift,accepted in ((.4,.2,True),(.3,.1,False),(.5,.6,False),
                                            (1.2,1.1,False),(.35,.1,True),
                                            (.35-1e-6,.1,False),(.35+1e-6,.1,True),
                                            (1.,1.,True),(1.,1.000001,False)):
            with self.subTest(improvement=improvement,drift=drift):
                result=feedback.evaluate(self.a,self.a-improvement,self.a+drift,self.band,
                                         self.config,np.zeros(3),True)
                self.assertEqual(result['accepted'],accepted)
        b=self.a-.8;b[2]=self.a[2]+.1
        self.assertFalse(feedback.evaluate(self.a,b,self.a,self.band,self.config,np.zeros(3),True)['accepted'])

    def test_required_missing_band_and_safety(self):
        masks=np.ones(len(core.GRID),bool)
        bmask=masks.copy();bmask[self.band]=False
        result=feedback.evaluate(self.a,self.a-1,self.a,self.band,self.config,np.zeros(3),True,
                                 quality_masks=[masks,bmask,masks])
        self.assertEqual(result['status'],'remeasure')
        unsafe=feedback.evaluate(self.a,self.a-1,self.a,self.band,self.config,np.zeros(3),True,
                                 constraints={'clipping':False})
        self.assertEqual(unsafe['status'],'safety_stop')

    def test_partial_candidate_does_not_shrink_formal_mask(self):
        self.config['quality']['partial_band_retries']=1
        a=self.target.copy()
        a += 4*(core.GRID<1000)+1*(core.GRID>=1000)
        mask=self.band.copy()
        bmask=mask&(core.GRID>=1000)
        zero=np.zeros(len(core.GRID))
        result=combined.compare(self.config,[self.config['outputs'][0]],
                                [(a,mask,zero),(a-1,bmask,zero),(a,mask,zero)],[],has_advanced=True)
        self.assertFalse(result['accepted'])
        self.assertGreater(result['missing_bins'],0)
        self.assertIn('exploratory',result)

    def test_stereo_missing_side_cannot_pass(self):
        self.assertFalse(combined.accept_groups([dict(id='all',baseline_drift_db=.1,
                                   improvement_db=.8,accepted=True)],self.config,
                                   required_groups=['left','right','all']))

    def test_equal_location_weights_and_no_regression(self):
        from script.raspi_drc import hat_workflow as hat
        row=self.config['outputs'][0]
        a=self.target+np.where(core.GRID<800.,-2.,2.)
        error,_=core.errors(a[None,:],self.band,self.config)
        spread=np.zeros(len(core.GRID))
        def capture(fraction):
            return {'all':([(a,self.band,spread),(a-fraction*error[0],self.band,spread),
                           (a,self.band,spread)],dict(id='all'))}
        points={'center':capture(.02),'left':capture(.5)}
        result=hat.compare_positions(self.config,[row],[('all',{row['id']:1.})],points,{row['id']:[]},{},advanced_changed=True)
        self.assertTrue(result['accepted'])
        self.assertTrue(all(r['accepted'] for r in result['points']))
        points['center']=capture(-.1)
        self.assertFalse(hat.compare_positions(self.config,[row],[('all',{row['id']:1.})],points,
                                               {row['id']:[]},{},advanced_changed=True)['accepted'])

    def test_later_trial_must_keep_baseline_and_best(self):
        mask=self.band
        def point(delta,band=mask,shift=0.):
            f=core.GRID[band]
            c=dict(frequency_hz=f.tolist(),target=[0.]*len(f),before=[3.+shift]*len(f),
                   after=[3.+shift-delta]*len(f),restored=[3.+shift]*len(f),baseline_drift_db=0.,
                   anchor_db=0.,id='all',attenuation_db=0.)
            return dict(accepted=True,complete=True,points=[dict(position='center',groups=[c])])
        first=point(.7)
        worse=point(.6)
        self.assertFalse(feedback.compare_rounds(first,worse,self.config)['accepted'])
        self.assertTrue(feedback.compare_rounds(first,point(1.2),self.config)['accepted'])
        self.assertFalse(feedback.compare_rounds(first,point(1.4,mask&(core.GRID>=500)),self.config)['accepted'])
        self.assertFalse(feedback.compare_rounds(first,point(1.4,shift=1.1),self.config)['accepted'])



class ResidualTest(unittest.TestCase):
    def test_damped_total_replacement_and_repeat_limit(self):
        cfg=load(CONFIG_DIR/'mock_settings.json')
        band=(core.GRID>=300)&(core.GRID<=3000)
        target=core.target(cfg)
        a=target+6*np.exp(-.5*(np.log2(core.GRID/800)/.5)**2)
        old=[dict(type='PK',frequency_hz=800,q=1.,gain_db=-1.)]
        response=core.peak_response(800,1.,-1.)
        result=feedback.residual_candidate(a+response+.4,band,cfg,np.zeros(1),old,baseline=a)
        self.assertLessEqual(result['filter_change_max_db'],1.+1e-8)
        self.assertLessEqual(result['model_update_max_db'],1.)
        self.assertLessEqual(len(result['filters']),cfg['peq']['max_filters'])
        np.testing.assert_allclose(feedback.bounded_residual_update([-8,-1,1,8]),[-1,-.5,.5,1])

    def test_first_best_retained_when_second_measurement_fails(self):
        from unittest.mock import patch
        cfg=load(CONFIG_DIR/'mock_settings.json')
        row=cfg['outputs'][0]
        f=core.GRID;mask=(f>=300)&(f<=3000)
        a=core.target(cfg)+6*np.exp(-.5*(np.log2(f/800)/.5)**2)
        filters=[dict(type='PK',frequency_hz=800,q=1.,gain_db=-2.)]
        second=[dict(type='PK',frequency_hz=800,q=1.,gain_db=-2.5)]
        zero=np.zeros(len(f))
        def measure(label,values):
            return (core.target(cfg) if label=='B1' else a,mask,zero)
        with patch.object(feedback,'residual_candidate',side_effect=[
            dict(filters=filters,eligible=True,predicted_improvement_db=2.),
            dict(filters=second,eligible=True,predicted_improvement_db=.5)]):
            result=feedback.optimize(cfg,row,measure,2)
        self.assertEqual(result['best_filters'],filters)
        self.assertEqual(result['best_iteration'],1)
        self.assertFalse(result['iterations'][1]['accepted'])


    def test_input_residual_preserves_raw_A_and_holdout(self):
        from script.raspi_drc import input_design
        cfg=load(CONFIG_DIR/'mock_settings.json');cfg['hat_workflow']=load()['hat_workflow']
        cfg['airplay_capture_device']=load()['airplay_capture_device']
        f=core.GRID;target=core.target(cfg);mask=(f>=200)&(f<=5000)
        positions=['center','left','right']
        a=target+4*np.exp(-.5*(np.log2(f/800)/.2)**2)
        groups={(p,side):dict(response_db=np.array([a,a]),measured_band=mask,normal_hash='fixture')
                for p in positions for side in ('left','right','all')}
        initial=input_design.design_input_eq(cfg,groups,positions)
        self.assertTrue(initial['eligible'])
        points=[]
        fixed=np.zeros(len(f),bool)
        for lo,hi in initial['valid_ranges_hz']:
            fixed|=(f>=lo)&(f<=hi)
        for p in positions:
            paths=[]
            for side in ('left','right'):
                eq=initial['selected']['input_eq'].get(side,{})
                response=core.db(input_design.filter_response(eq.get('peq',[]),eq.get('fir'),cfg['sample_rate']))
                paths.append(dict(id=side,frequency_hz=f[fixed].tolist(),before=a[fixed].tolist(),
                    after=(a+response+.6)[fixed].tolist(),target=target[fixed].tolist(),baseline_drift_db=.1))
            points.append(dict(position=p,groups=paths))
        result=input_design.residual_input_eq(cfg,groups,positions,dict(complete=True,accepted=True,points=points),initial)
        self.assertTrue(all(r['max_model_update_db']<=1 for r in result['changes']))
        self.assertTrue(all(np.array_equal(item['response_db'],np.array([a,a])) for item in groups.values()))
        if result.get('eligible'):
            self.assertLessEqual(max(result['selected']['filter_change_max_db']),1.+1e-8)
            self.assertEqual(result['fixed_anchor_db'],initial['fixed_anchor_db'])


class RecoveryTest(unittest.TestCase):
    def test_disk_full_after_candidate_restores_original_while_muted(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from test_hat_workflow import FakeCamilla
        from script.raspi_drc import usb_trial
        from script.raspi_drc.camilla import muted_preview
        native=muted_preview(load(CONFIG_DIR/'mock_settings.json'),'hw:CARD=Mock,DEV=0','hw:CARD=Mock,DEV=0')
        candidate=dict(native,description='trial')
        fake=FakeCamilla(native);fake.volume=0
        with TemporaryDirectory() as tmp:
            transition=usb_trial.TrialTransition(fake,Path(tmp),native)
            transition.switch(candidate,'B_muted')
            with patch.object(usb_trial,'atomic_json',side_effect=OSError('ENOSPC')):
                with self.assertRaises(OSError):
                    transition.restore()
            self.assertEqual(fake.config,native)
            self.assertTrue(fake.muted)

    def test_completed_rejected_report_requires_recovery(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock,patch
        from types import SimpleNamespace
        from threading import RLock
        from script.raspi_drc import server,hat_profile
        from script.raspi_drc.model import atomic_json
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            atomic_json(dest/'report.json',dict(complete=True,feedback_transaction=dict(accepted=False)))
            job=Mock(returncode=0)
            state=SimpleNamespace(lock=RLock(),trial_recovery=True)
            with patch.object(hat_profile,'pending',return_value=dest),patch.object(hat_profile,'restore') as restore:
                server.recover_hat(state,job,dest)
            restore.assert_called_once_with(dest,startup=False)
            self.assertFalse(state.trial_recovery)

    def test_overload_rejected_during_fake_playback(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from test_hat_workflow import FakeCamilla
        from script.raspi_drc import hat_workflow as hat
        from script.raspi_drc.camilla import protected_preview
        cfg=load(CONFIG_DIR/'mock_settings.json');cfg['hat_workflow']=load()['hat_workflow']
        hw=cfg['hat_workflow'];row=hat.output_plan(cfg)[0]
        native,_=protected_preview(cfg,hw['measurement_capture_device'],hw['playback_device'],measurement_output=row['id'])
        client=FakeCamilla(native);client.volume=0
        with TemporaryDirectory() as tmp:
            probe=hat.HatProbe(dict(output_limit_dbfs=-30.),[row],Path(tmp),client,lambda:None)
            client.set_mute(False)
            with patch.object(client,'processing_load',return_value=99.):
                with self.assertRaisesRegex(ValueError,'処理負荷上限'):
                    probe.check_state(playing=True)
            client.set_mute(True)

    def test_missing_original_recovers_durable_boot_muted(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from test_hat_workflow import FakeCamilla
        from script.raspi_drc import hat_profile
        from script.raspi_drc.model import atomic_json
        from script.raspi_drc.camilla import muted_preview
        cfg=load(CONFIG_DIR/'mock_settings.json')
        native=muted_preview(cfg,'hw:CARD=Mock,DEV=0','hw:CARD=Mock,DEV=0')
        changed=deepcopy(native);changed['description']='trial'
        fake=FakeCamilla(changed);fake.muted=False
        with TemporaryDirectory() as tmp:
            root=Path(tmp);dest=root/'hat_measurement'/('a'*32);dest.mkdir(parents=True)
            boot=root/'startup.json';atomic_json(boot,native)
            atomic_json(dest.parent/'active.json',dict(id=dest.name))
            with patch.object(hat_profile,'RUNS_DIR',root),patch.object(hat_profile,'startup_path',return_value=boot):
                hat_profile.restore(dest,startup=True,client_factory=lambda:fake)
                self.assertIsNone(hat_profile.pending())
            self.assertTrue(fake.muted);self.assertEqual(fake.config,native)
            self.assertEqual(fake.volume,-60)

    def test_failed_recovery_retains_marker_and_mute(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from test_hat_workflow import FakeCamilla
        from script.raspi_drc import hat_profile
        from script.raspi_drc.model import atomic_json
        from script.raspi_drc.camilla import muted_preview
        native=muted_preview(load(CONFIG_DIR/'mock_settings.json'),'hw:CARD=Mock,DEV=0','hw:CARD=Mock,DEV=0')
        fake=FakeCamilla(native);fake.muted=False
        with TemporaryDirectory() as tmp:
            root=Path(tmp);dest=root/'hat_measurement'/('b'*32);dest.mkdir(parents=True)
            atomic_json(dest.parent/'active.json',dict(id=dest.name))
            with patch.object(hat_profile,'RUNS_DIR',root),patch.object(hat_profile,'startup_path',return_value=root/'missing'):
                with self.assertRaises((OSError,ValueError)):
                    hat_profile.restore(dest,startup=True,client_factory=lambda:fake)
                self.assertEqual(hat_profile.pending(),dest)
            self.assertTrue(fake.muted)


if __name__=='__main__':
    unittest.main()
