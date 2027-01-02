"""Training separation, stereo phase support, independent delays and Pareto selection."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from script.raspi_drc import joint_refinement as joint, model, slot_refinement as slot, spatial
from script.raspi_drc import stereo_refinement as stereo
from script.raspi_drc.spatial import F,core


class StereoRefinement(unittest.TestCase):
    def setUp(self):
        self.cfg=model.load()
        self.params=joint.settings(self.cfg)
        self.p=self.params['stereo_search']
        self.rows=spatial.branches(self.cfg)
        self.keys=[r['id'] for r in self.rows]
        self.profile=dict(outputs={k:dict(phase=[],delay=0) for k in self.keys})
        self.mask=(F>=400)&(F<=1400)

    def test_initial_and_joint_pass_share_the_same_cap(self):
        cfg=deepcopy(self.cfg)
        request=dict(reference={'joint_hash':model.fingerprint(self.params)},target=cfg['target_points'],
                     quality='quick',spatial='mock')
        with patch.object(slot,'baseline',return_value=({},self.profile,self.rows,95)), \
             patch.object(slot,'search',return_value=(None,{})) as first, \
             patch.object(joint,'expand',return_value=None) as second, \
             patch.object(spatial,'catalog'),patch.object(spatial,'response'):
            slot.design(cfg,request,{},lambda label:None)
        for call in [first,second]:
            adv=call.call_args.args[0]['hat_workflow']['advanced']
            self.assertEqual(adv['combined_fir_cut_db'],4)
            self.assertEqual(adv['fir_max_cut_db'],3)
        self.assertEqual(cfg,self.cfg)

    def test_no_shape_gain_from_global_offset_or_data_gap(self):
        data=dict(masks=[None,None,np.array([True,False,True,True])])
        def metrics(x):
            with patch.object(spatial,'predict',return_value=(0,0,np.array(x))):
                return stereo.shape(data,None,np.zeros(4),0,self.p)
        np.testing.assert_allclose(metrics([1,500,-3,2]),metrics([-9,-1,-13,-8]))
        self.assertTrue(np.all(metrics([1,0,-5,2])>metrics([1,0,-3,2])))

    def test_allpass_is_unit_gain_and_requires_continuous_phase(self):
        w=2*np.pi*865/core.FS
        alpha=np.sin(w)/16
        b=float((1-alpha)/(1+alpha))
        a=float(-2*np.cos(w)/(1+alpha))
        self.profile['outputs'][self.keys[1]]['phase']=[[b,a,1.,a,b]]
        items=list(stereo.ap_options(self.profile,self.keys,self.mask,self.p))
        self.assertTrue(items)
        for side,ratio,meta in items:
            self.assertEqual(side,1)
            self.assertTrue(self.p['ap_q_bounds'][0]<=meta['ap_q']<=self.p['ap_q_bounds'][1])
            np.testing.assert_allclose(abs(ratio),1,atol=1e-10)
            self.assertLessEqual(abs(np.angle(ratio,deg=True)).max(),self.p['ap_max_phase_deg'])
        self.mask[np.argmin(abs(F-865))]=False
        self.assertFalse(list(stereo.ap_options(self.profile,self.keys,self.mask,self.p)))

    def test_fir_phase_ignores_check_recording_and_stops_at_gaps(self):
        mask=self.mask & ((F<680)|(F>790))
        B=stereo.phase_basis(mask,30)
        h=np.ones((4,len(F)),complex)
        z=np.exp(.2j*np.sin(F/180))
        data=dict(relative=np.tile(z,(2,2,1)),mask=mask)
        phase=stereo.balanced_curve(data,h,B,.2)
        self.assertIsNotNone(phase)
        self.assertGreater(abs(phase).max(),.01)
        self.assertTrue(np.all(phase[~mask]==0))
        data['relative'][:,1]=np.nan
        np.testing.assert_allclose(phase,stereo.balanced_curve(data,h,B,.2))

    def test_no_relief_in_missing_or_destructive_branch(self):
        h=np.ones((4,len(F)),complex)
        raw=np.ones((4,2,len(F)),complex)
        raw[1]*=-.3
        raw[:,1]=np.nan
        data=dict(transfer=raw,masks=np.tile(self.mask,(3,1)))
        y=np.where(F>850,1.,-1.)
        with patch.object(spatial,'predict',return_value=(0,0,y)) as predict:
            relief=stereo.relief(data,h,np.zeros_like(F),F)
            self.assertEqual(predict.call_args.args[-1],0)
        self.assertGreater(relief[0].max(),0.)
        self.assertTrue(np.all(relief[1]==0.))
        self.assertTrue(np.all(relief[:,~self.mask]==0.))

    def test_sub_pair_never_negative_and_includes_independent_shifts(self):
        self.profile['outputs'][self.keys[3]]['delay']=3
        pairs=stereo.delay_pairs(self.rows,self.profile,self.cfg,8,self.p)
        self.assertIn((1,-1),pairs)
        self.assertTrue(all(0<=a<=8 and -3<=b<=8 and abs(a-b)<=self.p['max_side_difference_samples']
                            for a,b in pairs))

    def test_invalid_policy_limits(self):
        for key,value in [('tail_fraction',0),('front_size',128),('offsets_hz',[.1]),('ap_offsets_hz',[np.nan])]:
            with self.assertRaises(ValueError):
                stereo.validate(dict(self.p,**{key:value}))

    def test_nondominated_archive_is_bounded_and_keeps_winner(self):
        front=stereo.Frontier(3)
        def add(a,b):
            item=dict(after=[a,b,1,1,1],sum_spread_after_db=2,sum_tail_after_db=3,
                      mean_db=[0],max_db=[.1],joint_score=-(2*a+b))
            front.include(item,None,None)
        add(1,5)
        add(2,6)
        self.assertEqual(len(front.entries),1)
        for i in range(1,6):
            add(i,6-i)
        self.assertEqual(len(front.entries),3)
        self.assertEqual(front.best()[0]['after'][:2],[1,5])
        add(.5,.5)
        self.assertEqual(len(front.entries),1)

    def test_held_out_sum_dip_cannot_be_hidden_by_improved_mean(self):
        cfg=self.cfg
        request=dict(reference={'joint_hash':model.fingerprint(self.params)},target=cfg['target_points'],
                     quality='quick',spatial='mock',id='mock')
        low=(F>68)&(F<135)
        data=dict(lmask=low,mask=self.mask,masks=np.array([self.mask]*3),
                  relative=np.ones((2,2,len(F))),transfer=np.ones((len(self.rows),2,len(F))),
                  e=np.ones((len(self.rows),len(F))),ref=np.zeros((3,2,len(F))))
        h=np.ones((len(self.rows),len(F)),complex)
        def metric(v):
            return np.full(5,v),np.full(7,v),np.zeros((3,low.sum()))
        record=dict(sub_samples=1,sub_pair=[1,2])
        summary=dict(joint={},limits=slot.settings())
        with patch.object(slot,'baseline',return_value=({},self.profile,self.rows,95)), \
             patch.object(slot,'search',return_value=(None,summary)), \
             patch.object(joint,'expand',return_value=( (record,{},h) )), \
             patch.object(spatial,'catalog'),patch.object(spatial,'response',return_value=h), \
             patch.object(slot.slot_transfer,'compile_profile',return_value=({},{})) as compile_path, \
             patch.object(spatial,'metrics',side_effect=[metric(1),metric(.9)]*2), \
             patch.object(slot.rq,'impulse_check',return_value={'passed':True}), \
             patch.object(stereo,'shape',side_effect=[np.array(x) for x in [(2,4),(1,3),(2,4),(1,5)]]):
            result,summary=slot.design(cfg,request,data,lambda label:None)
        self.assertIsNone(result)
        self.assertIn('谷',summary['confirmation']['reason'])
        paths=compile_path.call_args.args[1]['outputs']
        self.assertEqual([paths[k]['delay'] for k in self.keys[2:4]],[1,2])
        self.assertEqual([self.profile['outputs'][k]['delay'] for k in self.keys[2:4]],[0,0])

    def test_low_screen_uses_training_only_and_all_seats(self):
        mask=(F>68)&(F<135)
        data=dict(lmask=mask,low=np.ones((3,4,2,mask.sum()),complex))
        data['low'][:,:,1]=np.nan
        signal=np.ones((4,len(F)),complex)
        base=(None,np.full(7,20.),np.full((3,mask.sum()),20*np.log10(4)))
        def screen():
            return stereo.low_options(data,signal,[(1,2)],base,slot.settings(),
                                      spatial.hp.read(spatial.POLICY),95,94,5,lambda:None)
        self.assertEqual(screen(),[(1,2)])
        data['low'][2,:,0]*=1.2
        self.assertEqual(screen(),[])
