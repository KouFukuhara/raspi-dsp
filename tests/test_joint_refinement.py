"""Offline stereo role mapping, training isolation and bounded design variants."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from script.raspi_drc import joint_refinement as joint, model, spatial, camilla
from script.raspi_drc.spatial import F


class JointTest(unittest.TestCase):
    def setUp(self):
        self.cfg = model.load()
        self.p = joint.settings(self.cfg)

    def test_extra_cut_requires_both_channels_and_common_sum(self):
        mask = (F>800)&(F<1200)
        data = dict(masks=np.array([mask]*3),mask=mask)
        y = np.ones(len(F))
        with patch.object(spatial,'predict',return_value=(2*y,y,y)) as predict:
            items = list(joint.new_peaks(self.cfg,data,None,joint.extension()))
            self.assertTrue(items)
            for j,peak in items:
                self.assertEqual(j,0)
                self.assertLess(peak['gain_db'],0)
                self.assertTrue(800<peak['frequency_hz']<1200)
            self.assertEqual(predict.call_args.args[-1],0)
            data['masks'][2,::3]=False
            self.assertFalse(list(joint.new_peaks(self.cfg,data,None,joint.extension())))
            self.assertEqual(predict.call_count,1)

    def test_local_budget_preserves_other_limits(self):
        old = deepcopy(self.cfg)
        design = joint.design_budget(self.cfg,joint.extension())
        self.assertEqual(design['peq']['max_filters'],4)
        self.assertEqual(old,self.cfg)
        design['peq']['max_filters']=old['peq']['max_filters']
        self.assertEqual(design,old)
        with patch.object(joint.hp,'read',return_value=dict(joint.extension(),max_filters=5)):
            with self.assertRaises(ValueError):
                joint.extension()

    def test_combined_fir_limit_is_local_and_individual_limit_still_applies(self):
        from script.raspi_drc import input_design
        original=deepcopy(self.cfg)
        design=joint.slot_budget(self.cfg)
        self.assertEqual(self.cfg,original)
        self.assertEqual(design['hat_workflow']['advanced']['fir_max_cut_db'],3)
        self.assertEqual(design['hat_workflow']['advanced']['combined_fir_cut_db'],4)
        with self.assertRaises(ValueError):
            joint.slot_budget(self.cfg,4.01)
        row=spatial.branches(self.cfg)[0]
        def fir(amount):
            hz=np.fft.rfftfreq(4096,1/48000)
            spectrum=10**(-amount*np.exp(-.5*((hz-1000)/140)**2)/20)
            return np.roll(np.fft.irfft(spectrum),2048).tolist()
        def validate(cfg,a,b):
            inputs={'left':dict(peq=[],fir=fir(a))}
            input_design.validate_input_eq(cfg,inputs,{}, {row['id']:fir(b)})
        validate(self.cfg,1.4,1.5)
        with self.assertRaises(ValueError):
            validate(self.cfg,1.9,1.9)
        validate(design,1.9,1.9)
        with self.assertRaises(ValueError):
            validate(design,2.1,2.1)
        with self.assertRaises(ValueError):
            validate(design,3.2,.3)

    def test_sum_shape_excludes_unreliable_bins_and_is_independent_of_level(self):
        data=dict(masks=np.array([[True,True,False]]*3))
        def score(y):
            with patch.object(spatial,'predict',return_value=[None,None,np.array(y)]):
                return joint.sum_shape(data,None,np.zeros(3),0)
        self.assertEqual(score([1,3,200]),score([-9,-7,0]))
        self.assertGreater(score([1,4,0]),score([1,3,0]))

    def test_fir_peak_and_gain(self):
        taps = np.zeros(2048)
        taps[500]=1
        variants = list(joint.fir_alternatives(taps.tolist(),[1024,2048]))
        self.assertEqual(len(variants),3)
        for (_,size),a,error in variants:
            self.assertEqual(len(a),size)
            self.assertEqual(np.argmax(abs(a)),500)
            self.assertAlmostEqual(error,0)

    def test_stereo_pairs_with_shuffled_hardware(self):
        for count in (4,6,8):
            cfg = deepcopy(self.cfg)
            for i in range(4,count):
                cfg['outputs'][i]=dict(deepcopy(cfg['outputs'][i%2]),id=f'out{i+1}',physical_channel=i+1)
            rows = cfg['outputs']
            rows[0]['physical_channel'],rows[3]['physical_channel']=4,1
            rows.reverse()
            branches = spatial.branches(cfg)
            self.assertEqual([r['id'] for r in branches[:4]],['out1','out2','out3','out4'])
            self.assertEqual(len(branches),count)
            device = cfg['hat_workflow']['playback_device']
            native,_ = camilla.protected_preview(cfg,device,device)
            response = spatial.response(native,cfg)
            self.assertEqual(response.shape,(count,len(F)))
            for j,row in enumerate(branches):
                expected = spatial.mm.pipeline_responses(native,cfg['input_channels'][j%2],F)
                np.testing.assert_allclose(response[j],expected[row['physical_channel']-1])
            data = dict(transfer=np.ones((count,2,len(F))),e=np.ones_like(response),
                        ref=np.zeros((3,2,len(F))),lmask=(F>68)&(F<135),mask=(F>350)&(F<1200),
                        relative=np.ones((2,2,len(F))),masks=np.ones((3,len(F)),bool))
            data['low']=np.ones((3,count,2,data['lmask'].sum()))
            trial=np.ones_like(response)
            trial[-1]=2
            y=spatial.predict(data,trial,0)
            np.testing.assert_allclose(y[:,0],spatial.core.db(np.array([1,1+2/count,1+1/count])))
            scores,_,bass=spatial.metrics(data,trial,np.zeros_like(F),0,spatial.hp.read(spatial.POLICY))
            self.assertTrue(np.isfinite(scores).all())
            np.testing.assert_allclose(bass,spatial.core.db(count+1))
            branches[-1]['route']=[1,0]
            with self.assertRaises(ValueError):
                spatial.branches(cfg)

    def test_joint_search_without_timing_winner_does_not_promote_baseline(self):
        from script.raspi_drc import slot_refinement
        rows=spatial.branches(self.cfg)
        profile=dict(input_eq={},outputs={r['id']:dict(delay=0,peq=[],fir=None) for r in rows})
        mask=(F>400)&(F<1300)
        data=dict(lmask=(F>68)&(F<135),mask=mask,masks=np.array([mask]*3),
                  relative=np.ones((2,2,len(F))),transfer=np.ones((len(rows),2,len(F))),
                  e=np.ones((len(rows),len(F))),ref=np.zeros((3,2,len(F))))
        summary=dict(limits=slot_refinement.settings(),trials=0,families={})
        params=dict(self.p,extra_crossovers=[],plan=dict(trials=[]))
        with patch.object(spatial,'metrics',return_value=(np.ones(5),)), \
             patch.object(joint,'stereo_options',return_value=[]) as stereo:
            result=joint.expand(self.cfg,rows,profile,data,np.ones((len(rows),len(F)),complex),
                                np.zeros(len(F)),95,'quick',lambda _:None,None,summary,params)
        stereo.assert_called_once()
        self.assertIsNone(result)
        self.assertIsNone(summary['joint']['seed'])

    def test_crossovers_and_missing_data(self):
        rows=spatial.branches(self.cfg)
        spec=self.p['extra_crossovers'][0]
        profile=dict(outputs={r['id']:dict(crossover=[dict(spec,type='highpass' if i<2 else 'lowpass')])
                              for i,r in enumerate(rows)})
        original=deepcopy(profile)
        ratio,_=joint.crossover_ratio(rows,profile,spec)
        np.testing.assert_allclose(ratio,1)
        self.assertEqual(profile,original)
        with self.assertRaises(ValueError):
            joint.crossover_ratio(rows,profile,dict(spec,frequency_hz=2))
        m=np.zeros(len(F),bool)
        data=dict(mask=m,masks=np.array([m,m,m]),lmask=m)
        self.assertEqual(joint.coverage(data,[20,60])[0]['counts'],[0]*4)
