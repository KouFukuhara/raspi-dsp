"""Three-point mock measurements. No live sound card, service or slot changes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from script.raspi_drc import (hat_profile as hp, hat_workflow as hat, joint_refinement as joint,
                              model, slot_feedback as sf, slot_transfer, spatial)
from script.raspi_drc.numerics import core


class Client:
    def validate_config(self, value):
        return value

    def close(self):
        pass


class SlotFeedbackTest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        for key in ('RUNS_DIR','CONFIG_DIR'):
            p=patch.object(hp,key,self.root)
            p.start()
            self.addCleanup(p.stop)
        from importlib import import_module
        prefix=(__package__+'.' if __package__ else '')
        self.cfg=import_module(prefix+'test_development_baseline').configuration()
        self.cfg['source']='rca'
        self.cfg['hat_workflow']['max_iterations']=2
        self.cfg['measurement']['repeats']=2
        self.rows=model.active_outputs(self.cfg)
        self.positions=['driver_center','driver_left','driver_right']
        self.options=dict(input_eq_only=True,layout='multi',virtual_design=True,
                          compare_filters=True,timing=True,diagnostic_optimization=True)
        self.ids=[]
        self.calls=[]
        self.saved=[]
        self.mode='normal'

    def prepare(self):
        entries=hp.slots()
        parent=self.root/'hat_measurement'
        parent.mkdir()
        for i,gain in enumerate([-.1,-1.4],1):
            peak=dict(type='PK',frequency_hz=970,q=.7,gain_db=gain)
            inputs={k:dict(peq=[peak.copy()]) for k in ('left','right')}
            profile=dict(created_date='2026-12-28',input_eq=inputs,shelves=[],outputs={
                row['id']:dict(peq=[],fir=None,crossover=[],phase=[],delay=0,
                    cap=row['measurement_max_dbfs'],band=row['protection_hz'],route=row['route'])
                for row in self.rows})
            path=slot_transfer.compile_profile(self.cfg,profile,{k:k for k in profile['outputs']})
            entry=hp.store_snapshot(parent/('a'*32),'test '+str(i),self.cfg,*path,{},Client)
            entries[str(i)]=entry
            self.ids.append(entry['id'])
        model.atomic_json(self.root/'hardware_check/filter_slots.json',entries)
        self.approval=sf.selection(self.cfg,self.options,dict(baseline=1,candidate=2,ids=self.ids))
        self.original=entries

    def measure(self,index,pair,previous):
        # The same measured-response model and compiled filter paths as the slot workflow.
        f=core.GRID
        valid=(f>=55)&(f<=2050)
        before=core.target(self.cfg)+np.where((f>500)&(f<1900),5.,0.)
        a,b=[spatial.response(n,self.cfg) for n,_ in pair]
        delta=core.db(b[0]/a[0])
        if self.mode=='degrade' and index==2:
            delta=-delta
        if self.mode=='flat':
            delta*=0.
        def capture(cfg,rows,paths_pair,best,peaks,folder,*args,paths,captured_groups,**kw):
            self.calls.append((index,folder.name))
            if previous:
                self.assertEqual(set(kw['fixed_reference']),{'left','right','all'})
            for group,weights in paths:
                captures=[(y,valid,np.zeros(len(f))) for y in (before,before+delta,before)]
                metadata=dict(id=group,name=group,attenuation_db=0.,input_dbfs=-42.,
                    baseline_id='fixed',restored_id='fixed',outputs=list(weights),
                    input_eq_diagnostics={'A':{'accepted':True},'B':{'accepted':self.mode!='bad_diag'}})
                captured_groups[group]=captures,metadata
        with patch.object(hat,'measure_combined',side_effect=capture):
            return hat.measure_input_eq_iteration(self.cfg,self.rows,self.positions,pair,{},
                self.root/str(index),None,None,None,None,None,None,lambda _:None,
                group_diagnostics=lambda *args:None,slot_pair=True,prior=previous)

    def execute(self,guard=lambda:None):
        return sf.run(self.cfg,self.approval,self.positions,self.root,self.measure,guard,
                      lambda log:self.saved.append(deepcopy(log)))

    def test_measure_adjust_verify_and_export(self):
        self.prepare()
        state=self.execute()
        self.assertEqual(state['best_iteration'],2,[(e['reason'],e['result'].get('decision')) for e in state['iterations']])
        self.assertEqual(self.calls,[(i,p) for i in (1,2) for p in self.positions])
        self.assertEqual(hp.slots(),self.original)
        self.assertFalse(hp.startup_path().exists())
        report=dict(simulated=True,complete=True,feedback_transaction=dict(state='restored'),slot_feedback=state)
        model.atomic_json(self.root/'report.json',report)
        model.atomic_json(self.root/'resolution.json',dict(state='restored'))
        with self.assertRaises(ValueError):
            sf.download(self.root,self.cfg)
        model.atomic_json(self.root/'report.json',dict(report,simulated=False))
        payload,_=sf.download(self.root,self.cfg)
        self.assertEqual(model.fingerprint(slot_transfer.decode(payload.decode(),self.cfg)),state['iterations'][1]['profile_hash'])
        model.atomic_json(self.root/'failure.json',{})
        with self.assertRaises(ValueError):
            sf.download(self.root,self.cfg)

    def test_keep_first_when_second_degrades(self):
        self.prepare()
        self.mode='degrade'
        state=self.execute()
        self.assertEqual(state['best_iteration'],1)
        self.assertFalse(state['iterations'][1]['accepted'])
        self.assertEqual(hp.read(self.root/'best-slot.json')['sha256'],state['iterations'][0]['profile_hash'])

    def test_bass_missing_bins_and_changed_measurement(self):
        self.prepare()
        result=self.measure(1,sf.paths(self.cfg,*sf.profiles(self.cfg,self.approval)),None)
        p=sf.policy()
        self.assertTrue(sf.assess(self.cfg,result,self.positions,p)[0])
        for field,value in [('input_dbfs',-43),('missing_bins',1),('restored_id','changed')]:
            trial=deepcopy(result)
            trial['points'][2]['groups'][1][field]=value
            self.assertFalse(sf.assess(self.cfg,trial,self.positions,p,result)[0])
        self.assertFalse(sf.assess(self.cfg,result,self.positions,p,centers=[15000])[0])
        group=next(g for g in result['points'][1]['groups'] if g['id']=='all')
        group['after']=(np.array(group['before'])+0.7).tolist()
        self.assertFalse(sf.assess(self.cfg,result,self.positions,p)[0])

    def test_bad_diagnostic_and_disconnect(self):
        self.prepare()
        self.mode='bad_diag'
        self.assertIsNone(self.execute()['best_iteration'])
        self.assertFalse((self.root/'best-slot.json').exists())
        def stop():
            raise TimeoutError('監視切断')
        with self.assertRaises(TimeoutError):
            self.execute(stop)
        self.assertEqual(hp.slots(),self.original)

    def test_web_requires_current_policy_and_separate_slots(self):
        from importlib import import_module
        from unittest.mock import Mock
        from script.raspi_drc import server
        prefix=(__package__+'.' if __package__ else '')
        web=import_module(prefix+'test_line_calibration').LineCalibrationTest().web
        self.prepare()
        with patch.object(server,'RUNS_DIR',self.root), patch.object(server,'load',return_value=self.cfg), \
             patch.object(server.subprocess,'Popen') as spawn, patch.object(server.threading,'Thread'), \
             patch.object(server.socket,'socketpair',return_value=(Mock(),Mock())):
            meta,_=web(None,'/api/hat/options')
            options=dict(self.options,slot_feedback=dict(baseline=1,candidate=2,ids=self.ids),
                         fir=True,snr_mode='quiet',targets=['standard'],target_revision=meta['revision'],
                         electrical_diagnostics=True,multipoint_budget=meta['multipoint_budget'])
            body=dict(confirmed=True,combined_confirmed=True,loopback_confirmed=True,
                      revision=model.fingerprint(self.cfg),options=options)
            self.assertIn('error',web(body,'/api/hat/start')[0])
            spawn.assert_not_called()
            options['slot_feedback_revision']=meta['slot_feedback_revision']
            response,job=web(body,'/api/hat/start')
            self.assertIn('token',response)
            spawn.assert_called_once()
            stored=hp.read(job.destination/'conditions.json')['options']
            self.assertEqual(stored['slot_feedback'],self.approval)
            self.assertEqual(sf.selection(self.cfg,stored,stored['slot_feedback']),self.approval)

    def test_approval_and_stale_slot(self):
        self.prepare()
        for key in ['input_eq_only','diagnostic_optimization','virtual_design','timing']:
            with self.assertRaises(ValueError):
                sf.selection(self.cfg,dict(self.options,**{key:False}),self.approval)
        with self.assertRaises(ValueError):
            sf.selection(self.cfg,self.options,dict(self.approval,candidate=1))
        self.original['2']['name']='changed'
        model.atomic_json(self.root/'hardware_check/filter_slots.json',self.original)
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(self.calls,[])

    def test_joint_stereo_needs_shared_support_and_training_only(self):
        f=core.GRID
        mask=(f>900)&(f<1100)
        peak=dict(type='PK',frequency_hz=1000.,q=2,gain_db=-1.)
        profile=dict(outputs={k:dict(peq=[peak.copy()]) for k in ('l','r')})
        data=dict(mask=mask,masks=np.array([mask]*3))
        h=np.ones((4,len(f)),complex)
        def options():
            return list(joint.stereo_options(profile,['l','r'],data,h,joint.settings(self.cfg),self.cfg))
        with patch.object(spatial,'predict',return_value=(h[0].real,h[0].real*0,h[0].real)) as pred:
            bank=options()
            self.assertTrue(any(pair['l'][0]['gain_db']<-1 and pair['r'][0]['gain_db']>-1 for pair,_ in bank))
            self.assertEqual(pred.call_args.args[-1],0)
            data['masks'][2]=False
            self.assertEqual(options(),[])

    def test_worker_restores_mute_and_original_after_three_point_comparison(self):
        from importlib import import_module
        from script.raspi_drc.camilla import muted_preview
        prefix=(__package__+'.' if __package__ else '')
        mocks=import_module(prefix+'test_hat_workflow')
        worker=mocks.HatWorkflowTest()
        worker.setUp()
        self.cfg=worker.config=import_module(prefix+'test_development_baseline').configuration()
        self.cfg['source']='rca'
        self.cfg['hat_workflow']['max_iterations']=2
        self.rows=model.active_outputs(self.cfg)
        self.prepare()
        device=self.cfg['hat_workflow']['playback_device']
        worker.original=muted_preview(self.cfg,device,device)
        worker.client=mocks.FakeCamilla(worker.original)
        destination=self.root/'job'
        options=dict(self.options,slot_feedback=self.approval,fir=True,
                     multipoint_budget=hat.multipoint_comparison_settings())
        confirmed=[]
        def confirm():
            self.assertTrue(worker.client.muted)
            request=hp.read(destination/'progress.json')
            confirmed.append(request['position'])
            model.atomic_json(destination/'position-confirmation.json',request)
        def capture(probe,wave,stem,lo,hi):
            for suffix in ('-signal.wav','-recording.wav'):
                stem.with_name(stem.name+suffix).write_bytes(b'mock')
            # The dedicated stereo sweep uses a split mixer before routing.
            if 'measurement_stereo' in worker.client.config['mixers']:
                wave=np.column_stack((wave,np.zeros_like(wave)))
            recorded,*metadata=worker.capture(probe,wave,stem,lo,hi)
            t=np.arange(len(recorded))/core.FS
            recorded+=(1e-7*np.sin(2*np.pi*100*t))[:,None]
            return recorded,*metadata
        with patch.object(hat.diagnostics,'mic_signature',return_value={}), \
             patch.object(hat.diagnostics,'read_spl_reference',side_effect=ValueError('mock')), \
             patch.object(hat.diagnostics,'optimizer_diagnostics',return_value=dict(accepted=True,valid_frequency_hz=core.GRID.tolist())):
            worker.run_worker(self.root,lambda:None,capture,options=options,wait_monitor=confirm)
        report=hp.read(destination/'report.json')
        self.assertEqual(report['feedback_transaction']['state'],'restored')
        self.assertTrue(report['simulated'])
        first=report['slot_feedback']['iterations'][0]['result']
        self.assertEqual(first['measured_positions'],self.positions)
        self.assertEqual(len(first['points']),3)
        self.assertEqual(confirmed[:3],self.positions[1:]+self.positions[:1])
        self.assertTrue(worker.client.muted)
        self.assertEqual(worker.original,worker.client.config)
        self.assertEqual(hp.slots(),self.original)
        self.assertFalse(hp.startup_path().exists())
