from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from script.raspi_drc import (continuous_refinement as cr, correction_view as view,
                              joint_refinement as joint, model, response_quality as rq, spatial)
from script.raspi_drc.spatial import F


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.p=joint.settings(model.load())['response_quality']

    def test_complete_path_includes_tone_and_only_routed_eq(self):
        cfg=model.load()
        rows=[dict(id='L',route=[1,0]),dict(id='R',route=[0,1])]
        base=dict(shelves=[[.5,0,0,0,0]],input_eq=dict(left=dict(fir=[.75])),
                  outputs={'L':{},'R':dict(fir=[.9])})
        check=joint.check_path_cuts(base,base,rows,cfg)
        self.assertFalse(check['exceeded'])
        self.assertAlmostEqual(check['before']['L']['cut_db'],-20*np.log10(.5*.75))
        self.assertAlmostEqual(check['before']['R']['cut_db'],-20*np.log10(.5*.9))
        trial=deepcopy(base)
        trial['outputs']['L']['fir']=[.99]
        trial['outputs']['R']['fir']=[.89]
        self.assertEqual(joint.check_path_cuts(base,trial,rows,cfg)['exceeded'],['L'])
        trial['outputs']['L']['fir']=[1.]
        trial['outputs']['R']['fir']=[.78]
        self.assertEqual(joint.check_path_cuts(base,trial,rows,cfg)['exceeded'],['R'])

    def test_cut_is_peak_of_sum_not_sum_of_peaks(self):
        profile=dict(shelves=[[.8,.2,0,0,0]],outputs={'out':dict(fir=[.8,-.2])})
        peak=joint.path_cuts(profile,[dict(id='out',route=[1,0])],48000)['out']
        self.assertAlmostEqual(peak['cut_db'],-20*np.log10(.6))
        self.assertAlmostEqual(peak['cut_db'],-peak['tone_db']-peak['fir_db'])

    def test_bands_and_constant_offset(self):
        m=np.ones(len(F),bool)
        weights=rq.weights(m,~m,self.p)
        self.assertAlmostEqual(weights.sum(),1)
        self.assertFalse(weights[F>1800].any())
        self.assertAlmostEqual(weights[(F>=350)&(F<750)].sum()/weights[(F>=136)&(F<350)].sum(),2)
        y=np.sin(F/400)
        offset,ripple=rq.components(y,weights)
        np.testing.assert_allclose(rq.components(y-10,weights),[offset-10,ripple])
        with self.assertRaises(ValueError):
            rq.weights(~m,m,self.p)

    def test_reference_ignores_holdout_and_unreliable_interference(self):
        h=np.ones((4,len(F)),complex)
        data=dict(mask=F>350,masks=np.ones((3,len(F)),bool),relative=np.ones((2,2,len(F)),complex),
                  transfer=np.ones((4,2,len(F)),complex))
        data['transfer'][0,0]*=-.8
        data['relative'][:,0]*=-1
        data['relative'][:,1]=np.nan
        opposed,aligned=rq.classify(data,h,0,3)
        np.testing.assert_array_equal(opposed,F>350)
        self.assertFalse(aligned.any())
        data['relative'][0,0]*=-1
        a,b=rq.classify(data,h,0,3)
        self.assertFalse((a|b).any())

    def test_agreement_in_both_directions(self):
        a=dict(quality_gain=.1,shape_gain_db=.03)
        b=dict(a,shape_gain_db=.001)
        self.assertIsNone(rq.agreement(a,a,self.p))
        self.assertTrue(rq.agreement(a,b,self.p))
        self.assertTrue(rq.agreement(b,a,self.p))

    def test_direction_limits_and_failed_solver(self):
        jac=np.array([[1.,0.],[0.,-1.]])
        args=(jac,[(-.1,.1),(-1.,1.)],np.ones(2),np.ones(2))
        v=cr.direction(*args)
        self.assertTrue((jac@v<0).all())
        self.assertLessEqual(abs(v[0]),.1)
        with patch.object(cr,'minimize') as solve:
            solve.return_value.success=False
            self.assertIsNone(cr.direction(*args))

    def test_impulse_translation_and_tail(self):
        x=np.zeros((2000,2))
        x[400]=1
        x[100,0]=.1
        x[850,1]=.2
        p=self.p['impulse']
        a=rq.energy(x,p)
        np.testing.assert_allclose(a,rq.energy(np.roll(x,230,axis=0),p))
        self.assertGreater(a[0,0],a[0,1])
        self.assertGreater(a[1,1],a[1,0])
        with self.assertRaises(ValueError):
            rq.energy(x*0,p)

    def test_policy_rejects_unsafe_and_invalid_values(self):
        for key,value in [('min_repeat_fraction',0),('weights',[1,2]),('min_bins',True)]:
            with self.assertRaises(ValueError):
                rq.validate(dict(self.p,**{key:value}))
        for key,value in [('delay_samples',2.5),('phase_deg',5),('steps',[1.5])]:
            with self.assertRaises(ValueError):
                cr.validate(dict(self.p['continuous'],**{key:value}))

    def test_eq_plot_excludes_protection_and_unselected_input(self):
        def fir(v):
            return dict(type='Conv',parameters=dict(type='Values',values=[v]))
        native=dict(devices=dict(samplerate=48000,playback=dict(channels=2)),
                    filters=dict(ch1_protect_1=fir(.1),ch1_fir=fir(.5),input_fir=fir(.5)),
                    pipeline=[dict(type='Filter',channels=[0],names=['input_fir']),
                              dict(type='Mixer',name='routing'),
                              dict(type='Filter',channels=[0],names=['ch1_protect_1','ch1_fir'])],
                    mixers=dict(routing=dict(mapping=[dict(dest=0,sources=[dict(channel=0),dict(channel=2)])])))
        before=deepcopy(native)
        result=view.electrical(native,[1,2],F)
        self.assertEqual(len(result),1)
        np.testing.assert_allclose(result[0]['db'],-12.0412)
        self.assertEqual(before,native)

    def test_curve_mask_and_identity(self):
        data=dict(ref=np.ones((3,2,len(F))),masks=np.array([F>100]*3))
        with patch.object(spatial,'response'),patch.object(spatial,'predict',return_value=data['ref'][:,0]+1):
            c=view.cabin({},dict(name='A'),data)
        self.assertIsNone(c['groups'][0]['after'][0])
        self.assertEqual(c['groups'][2]['after'][-1],2)
        self.assertEqual(c['configuration_hash'],model.fingerprint(dict(name='A')))
        with patch.object(spatial,'catalog',return_value=dict(key='new')):
            self.assertFalse(view.compatible({},dict(measurement_key='old',settings_hash=model.fingerprint({}))))
