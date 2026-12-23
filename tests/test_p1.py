"""P1 offline regression checks. Synthetic models only; no audio I/O."""
import unittest
import numpy as np
from script.raspi_drc import alignment
from script.raspi_drc.model import load
from script.raspi_drc.numerics import core
from script.raspi_drc.paths import CONFIG_DIR


class AlignmentTest(unittest.TestCase):
    def test_fixed_phase_sum_uses_branch_ratio_and_preserves_mask(self):
        f=np.array([80.,100.,120.])
        branches=np.array([[[1,1,1],[1,1,1]],[[1,1,1],[1,1,1]]],complex)
        observed=np.full((2,3),6.020599913279624)
        ratio=np.array([[1,1,1],[-1,1j,1]],complex)
        predicted=branches.sum(axis=0)
        updated=alignment.predict_group(observed,predicted,branches,ratio,np.array([False,True,True]))
        self.assertTrue(np.isnan(updated[:,0]).all())
        self.assertTrue(np.allclose(updated[:,1],3.01029995664))
        self.assertTrue(np.allclose(updated[:,2],observed[:,2]))
        with self.assertRaises(ValueError):
            alignment.predict_group(observed,np.zeros_like(predicted),branches,ratio,np.ones(3,bool))

    def test_timing_search_shared_sub_and_holdout(self):
        cfg=load(CONFIG_DIR/'mock_settings.json')
        cfg['hat_workflow']=load()['hat_workflow']
        f=core.GRID
        band=(f>=80)&(f<=160)
        rows={}
        for p in ('center','left','right'):
            for name,ids in [('left',[0,2]),('right',[1,3]),('all',[0,1,2,3])]:
                h=np.zeros((4,2,len(f)),complex)
                for j in ids:
                    h[j]=1 if j<2 else np.exp(-2j*np.pi*f*240/core.FS)
                z=h[ids].sum(axis=0)
                rows[p,name]=dict(transfer=h,active=ids,electrical=np.ones((len(ids),len(f)),complex),
                                  predicted=z,measured=core.db(z),valid=band,
                                  phase_verified=np.zeros(len(f),bool),validation_rms_db=0.)
        result=alignment.search_fixed(cfg,rows)
        self.assertFalse(result['application_allowed'])
        self.assertEqual(result['selected']['delays']['out3'],result['selected']['delays']['out4'])
        self.assertEqual(result['selected']['trims_db']['out3'],result['selected']['trims_db']['out4'])
        self.assertEqual(min(result['selected']['delays'].values()),0)
        self.assertEqual(result['selected']['crossovers'],alignment.selected_sections(cfg))

class InputEqTest(unittest.TestCase):
    def setUp(self):
        from script.raspi_drc import hat_workflow as hat
        self.cfg=load(CONFIG_DIR/'mock_settings.json')
        self.cfg['hat_workflow']=load()['hat_workflow']
        self.cfg['airplay_capture_device']=load()['airplay_capture_device']
        self.hw=self.cfg['hat_workflow']
        self.rows=hat.output_plan(self.cfg)

    def test_input_eq_native_and_signed_group_response(self):
        from script.raspi_drc import combined
        from script.raspi_drc.camilla import protected_preview, check_configuration
        from script.raspi_drc.measurement_model import electrical_response
        self.cfg['outputs'][0]['route']=[.5,-.5]
        filter_eq={'left':{'peq':[dict(type='PK',frequency_hz=800,q=1.,gain_db=-3)]},
                   'right':{'peq':[dict(type='PK',frequency_hz=1200,q=1.,gain_db=-2)]}}
        for source in ('rca','airplay'):
            self.cfg['source']=source
            capture=self.hw['playback_device'] if source=='rca' else self.cfg['airplay_capture_device']
            normal=protected_preview(self.cfg,capture,self.hw['playback_device'],input_eq=filter_eq)
            f=np.array([250.,800.,1200.,3000.])
            indices=self.cfg['input_channels'] if source=='rca' else [1,2]
            expected=electrical_response(normal[0],1,f,input_channel=indices[0])+electrical_response(normal[0],1,f,input_channel=indices[1])
            weights=dict(combined.groups(self.rows,['all'],input_side=True))['all']
            routes,details=combined.measurement_pair(self.cfg,[normal],weights,self.rows,
                                  {r['id']:-45 for r in self.rows},group_name='all')
            # Compare with known group attenuation and identical output guards.
            self.assertTrue(details['path_records'][0]['outputs'][0]['comparison']['accepted'])
            self.assertGreater(np.max(abs(expected)),1e-8)
            check_configuration(routes[0])

    def test_input_eq_rebind_and_impulse_response(self):
        from script.raspi_drc.camilla import protected_preview,rebind_inputs,input_steps
        from script.raspi_drc.measurement_model import electrical_response,render_linear
        from script.raspi_drc import hat_workflow as hat,combined
        from copy import deepcopy
        capture=self.hw['playback_device']
        eq={'left':dict(peq=[dict(type='PK',frequency_hz=800,q=1.,gain_db=-2)])}
        normal,manifest=protected_preview(self.cfg,capture,capture,input_eq=eq)
        moved=deepcopy(normal)
        rebind_inputs(moved,{ch-1:i for i,ch in enumerate(self.cfg['input_channels'])},2)
        moved['devices']['capture']['channels']=2
        self.assertEqual(input_steps(moved)[0]['channels'],[0])
        f=np.fft.rfftfreq(65536,1/self.cfg['sample_rate'])
        frames=np.zeros((65536,2));frames[0,:]=1
        y=render_linear(moved,frames)
        for row in self.rows:
            channel=row['physical_channel']
            expected=sum(electrical_response(moved,channel,f,input_channel=i) for i in (1,2))
            np.testing.assert_allclose(np.fft.rfft(y[:,channel-1]),expected,atol=1e-7)
        used={r['physical_channel']-1 for r in self.rows}
        self.assertEqual(np.max(abs(y[:,[ch for ch in range(8) if ch not in used]])),0)
        self.assertLess(np.max(abs(y[-2048:])),1e-7)
        baseline,candidate=combined.matched_playback(self.cfg,capture,capture,{},input_eq=eq)
        self.assertTrue(hat.verify_input_only_paths(baseline,candidate))
        modified=deepcopy(self.cfg);modified['outputs'][0]['trim_db']=-2
        changed=protected_preview(modified,capture,capture,input_eq=eq)
        with self.assertRaises(ValueError):
            hat.verify_input_only_paths(baseline,changed)

    def test_input_output_budget_is_shared(self):
        from script.raspi_drc.camilla import protected_preview
        peq=[dict(type='PK',frequency_hz=800,q=1.,gain_db=-3)]*2
        eq={'left':dict(peq=peq)}
        with self.assertRaises(ValueError):
            protected_preview(self.cfg,self.hw['playback_device'],self.hw['playback_device'],
                              filters={'out1':peq},input_eq=eq)

    def test_plan_and_stereo_shape(self):
        from script.raspi_drc import input_design
        for n,expected in ((4,42),(6,54),(8,66)):
            plan=input_design.measurement_plan(n,3,2)
            self.assertEqual(plan['initial_state_sweeps'],expected)
            self.assertEqual(plan['input_eq_state_sweeps'],18)
            self.assertEqual(plan['input_eq_aba2_sweeps'],54)
            self.assertEqual(input_design.measurement_plan(n,3,2,branches_changed=True)['comparison_state_sweeps'],expected)
        left=np.array([2.,4.,6.])
        self.assertAlmostEqual(input_design.stereo_metrics(left,left-4)['level_db'],4)
        self.assertAlmostEqual(input_design.stereo_metrics(left,left-4)['shape_rms_db'],0)
        self.assertTrue(np.allclose(input_design.predict_stereo(np.ones(3),-np.ones(3),np.ones(3),np.ones(3)),0))

    def test_input_design_reserves_holdout_and_requires_all_locations(self):
        from script.raspi_drc import input_design
        f=core.GRID; target=core.target(self.cfg)
        mask=(f>=200)&(f<=5000)
        groups={}
        peak=4*np.exp(-(.5*np.log2(f/800)/.2)**2)
        positions=['center','left','right']
        for pos in positions:
            for side in ('left','right','all'):
                measured=np.array([target+peak,target+peak])
                groups[pos,side]=dict(response_db=measured,measured_band=mask,normal_hash='test')
        result=input_design.design_input_eq(self.cfg,groups,positions)
        self.assertTrue(result['eligible'],result['reason'])
        self.assertEqual(result['selection_repeat'],'training')
        self.assertEqual(result['policy']['mode'],'amplitude_only')
        self.assertIn('phase',result['policy']['omitted_terms'])
        self.assertLess(result['selected']['validation']['target_rms_db'],result['selected']['validation_before']['target_rms_db'])
        # A different second repeat must reject the selected training design
        # without selecting an alternative from the held-out repeat.
        for data in groups.values():
            data['response_db'][1]=target
        holdout=input_design.design_input_eq(self.cfg,groups,positions)
        self.assertFalse(holdout['eligible'])
        self.assertEqual(holdout['selected']['input_eq'],result['selected']['input_eq'])
        self.assertFalse(input_design.design_input_eq(self.cfg,groups,['center'])['eligible'])
        del groups['right','all']
        self.assertFalse(input_design.design_input_eq(self.cfg,groups,positions)['eligible'])

    def test_independent_group_reference_has_separate_marker_and_target(self):
        from unittest.mock import Mock,patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from script.raspi_drc import hat_workflow as hat,combined,reference_measurement
        from script.raspi_drc.camilla import protected_preview
        from script.raspi_drc.model import atomic_json
        from test_hat_workflow import FakeCamilla
        self.cfg['measurement']['duration_s']=2
        capture=self.hw['playback_device']
        normal=protected_preview(self.cfg,capture,capture)
        client=FakeCamilla(normal[0]);client.volume=0
        transition=Mock();transition.switch.side_effect=lambda native,stage:client.set_config(native)
        peaks={r['id']:-40. for r in self.rows}
        f=core.GRID
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            groups=root/'groups';groups.mkdir()
            for row in self.rows:
                folder=root/f'ch{row["physical_channel"]}';folder.mkdir()
                native,_=protected_preview(self.cfg,self.hw['measurement_capture_device'],capture,measurement_output=row['id'])
                atomic_json(folder/'A-configuration.json',native)
                atomic_json(folder/'level.json',{'input_dbfs':-45.})
            for name,weights in hat.verification_paths(self.cfg,self.rows):
                routes,details=combined.measurement_pair(self.cfg,[normal],weights,self.rows,peaks)
                folder=groups/('combined-'+name);folder.mkdir()
                atomic_json(folder/'A-configuration.json',routes[0])
                atomic_json(folder/'level.json',dict(details,input_dbfs=-45.))
            recorded=np.zeros((8,2))
            with patch.object(hat,'check_microphone'),patch.object(hat.HatProbe,'capture_signal',return_value=(recorded,[-45.]*8,-45.,None,0)),patch.object(reference_measurement,'analyze',return_value=(np.zeros(len(f)),np.ones(len(f),bool),np.ones(len(f),complex),np.ones(len(f),bool),{})):
                results=hat.measure_group_reference_phase(self.cfg,self.rows,peaks,root,root,'out1',[1000.,4000.],
                    client,transition,lambda:None,None,lambda _:None,lambda *a,**kw:None)
            self.assertEqual(set(results),{'left','right','all'})
            self.assertTrue(all(r['accepted'] for r in results.values()),results)
            from script.raspi_drc.measurement_model import _load_repeat
            _,_,_,phase=_load_repeat(groups/'combined-all'/'phase-A-1.npz')
            self.assertTrue(phase.all())

    def test_input_iteration_only_measures_three_groups_per_position(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from script.raspi_drc import hat_workflow as hat, combined
        capture=self.hw['playback_device']
        eq={'left':dict(peq=[dict(type='PK',frequency_hz=800,q=1.,gain_db=-2)])}
        pair=combined.matched_playback(self.cfg,capture,capture,{},input_eq=eq)
        calls=[]
        f=core.GRID; band=(f>=250)&(f<=4500)
        target=core.target(self.cfg)
        peak=4*np.exp(-(.5*np.log2(f/800)/.2)**2)
        def capture_groups(config,rows,playback_pair,best,confirmed_peaks,destination,*args,paths=None,captured_groups=None,**kwargs):
            calls.append([name for name,_ in paths])
            for name,weights in paths:
                captured_groups[name]=([(target+peak,band,np.zeros(len(f))),
                                        (target,band,np.zeros(len(f))),
                                        (target+peak,band,np.zeros(len(f)))],
                                       dict(id=name,name=name,attenuation_db=0.,outputs=list(weights),
                                            input_eq_diagnostics={'A':{'accepted':True},'B':{'accepted':name!='right'}}))
        with TemporaryDirectory() as tmp, patch.object(hat,'measure_combined',side_effect=capture_groups):
            result=hat.measure_input_eq_iteration(self.cfg,self.rows,['c','l','r'],pair,{},Path(tmp)/'iteration',
                       None,None,None,None,None,None,lambda pos:None,group_diagnostics=lambda *args:None)
            self.assertTrue(result['complete'])
            self.assertFalse(result['diagnostics_verified'])
            self.assertEqual(result['measurement_plan']['input_eq_state_sweeps'],18)
            self.assertEqual(calls,[['all','left','right']]*3)



class FirLengthTest(unittest.TestCase):
    def test_training_selection_prefers_short_equal_candidate(self):
        from unittest.mock import patch
        from script.raspi_drc import advanced
        cfg=load(CONFIG_DIR/'mock_settings.json');cfg['hat_workflow']=load()['hat_workflow']
        row=cfg['outputs'][0]
        design=dict(frequency_hz=[500.,1000.,2000.],valid_ranges_hz=[[500.,2000.]],after=[3.,3.,3.],
                    target=[0.,0.,0.],best_filters=[])
        def synth(config,*args,**kwargs):
            n=config['hat_workflow']['advanced']['fir_taps']
            result=np.zeros(n);result[0]=10**(-2.0/20)
            return result.tolist()
        with patch.object(advanced,'design_fir',side_effect=synth), patch.object(advanced,'validate_fir'):
            selected, report=advanced.select_fir_length(cfg,row,design,np.array([[3.,3.,3.]]))
        self.assertEqual(len(selected),1024)
        self.assertEqual(report['selected_taps'],1024)
        self.assertEqual({c['taps'] for c in report['candidates']},{1024,2048,4096})
        self.assertEqual(report['selection_repeat'],'training')
if __name__=='__main__':
    unittest.main()
