"""P3 rank and constrained fixed-route predictions, synthetic data."""
import tempfile
from pathlib import Path
import unittest
import json
import numpy as np

from script.raspi_drc import mimo_study as mimo


class MimoTest(unittest.TestCase):
    def setUp(self):
        self.f = np.linspace(71,145,41)
        self.h = np.array([[1.,.1],[.15,1.],[.7,.75],[.3,.65]])[:,:,None,None]*np.ones((4,2,2,41),complex)
        self.mask = np.ones_like(self.h,bool)
        self.route = np.eye(2)
        self.target = np.einsum('porf,o->prf',self.h,[.55,.94])

    def test_rank_one_and_noisy_columns_fall_back(self):
        for error in (0,.001,.03):
            h = self.h.copy()
            h[:,1] = h[:,0]+error*h[:,1]
            h[:,1,1] += error*2
            out = mimo.compare(h,self.f,self.mask,self.route,self.target)
            self.assertEqual(out['selected'],'common')
            self.assertFalse(out['application_allowed'])
            self.assertEqual(len(out['modes']),1)
            json.dumps(out,allow_nan=False)

    def test_regularized_fixed_routing_and_independent_holdout(self):
        result = mimo.compare(self.h,self.f,self.mask,self.route,self.target,holdout=[3])
        self.assertTrue(result['rank']['usable_bins'])
        self.assertEqual(list(result['modes']),['common','per_output','regularized'])
        for mode in result['modes'].values():
            self.assertLessEqual(mode['mono_peak'],1)
            self.assertLessEqual(mode['opposite_peak'],1)
            self.assertLessEqual(mode['max_curvature'],.08+1e-9)
            self.assertLessEqual(mode['max_change'],.6+1e-9)
        winner = result['modes'][result['selected']]
        self.assertLess(winner['unknown_error'],result['modes']['common']['unknown_error'])
        self.assertEqual(result['selected'],'regularized')
        # Changing the unknown point cannot change training.
        self.target[3] *= 2
        altered = mimo.compare(self.h,self.f,self.mask,self.route,self.target,holdout=[3])
        self.assertEqual(result['weights_real'],altered['weights_real'])
        self.assertEqual(result['weights_imag'],altered['weights_imag'])

    def test_no_crossfeed_or_unrealizable_path_and_missing_data(self):
        for route in (np.array([[1,1],[0,1]]), np.array([[1,0],[0,0]])):
            with self.assertRaises(ValueError):
                mimo.compare(self.h,self.f,self.mask,route,self.target)
        self.mask[1,0,0,5] = False
        self.h[1,0,0,5] = np.nan
        result = mimo.compare(self.h,self.f,self.mask,self.route,self.target)
        self.assertEqual(result['rank']['valid_bins'],40)
        self.assertIsNone(result['rank']['bins'][5]['ratio_db'])
        np.testing.assert_allclose(np.array(result['weights_real'])[:,5],1)
        self.assertIsNone(result['modes']['common']['unknown_error'])

    def test_one_copy_of_electrical_response_and_no_duplicate_group_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'coherent-model.npz'
            ix = [0,0,1,2,3]
            np.savez(path,frequency=self.f,positions=list('aabcd'),groups=['left','right','left','left','right'],
                output_ids=['s1','s2'],transfer_real=self.h[ix].real,transfer_imag=self.h[ix].imag,
                electrical_real=np.zeros((len(ix),2,41)),electrical_imag=np.zeros((len(ix),2,41)))
            report = mimo.inspect_model(path,['a','b','c','d'],['s1','s2'],[71,145])
            self.assertEqual(report['rank']['valid_bins'],41)
            self.assertFalse(report['verified'])
            self.assertEqual(report['rank']['median_ratio_db'],mimo.rank(self.h,self.f,self.mask)['median_ratio_db'])
            missing = mimo.inspect_model(path,['a','b','e'],['s1','s2'],[71,145])
            self.assertEqual(missing['selected'],'common')

    def test_verified_zero_coupling_is_distinct_from_a_missing_measurement(self):
        self.h[0,1] = 0
        self.h[1,0] = 0
        result = mimo.rank(self.h,self.f,self.mask)
        self.assertEqual(result['usable_bins'],len(self.f))
        self.h[:] = 0
        self.assertEqual(mimo.rank(self.h,self.f,self.mask)['usable_bins'],0)
