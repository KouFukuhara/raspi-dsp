import io
import unittest
from unittest.mock import patch

import numpy as np

from script.raspi_drc import spatial as s


class SpatialTest(unittest.TestCase):
    def setUp(self):
        self.policy = s.hp.read(s.POLICY)

    def branch(self, ref='out1', bad=0):
        f = s.F
        a = np.ones_like(f)
        snr = a*30
        snr[bad] = 10
        handle = io.BytesIO()
        np.savez(handle,frequency=f,sample_rate=s.core.FS,phase_reference='common_reference',
                 reference_id=ref,electrical_real=2*a,electrical_imag=a*0,
                 transfer_real=6*a,transfer_imag=a*0,valid=a>0,phase_valid=a>0,
                 band_snr_db=snr,band_snr_threshold_db=15,timing_uncertainty_samples=0.)
        handle.seek(0)
        return handle

    def test_common_repeat_mask_and_electrical_deembedding(self):
        x,m = s.pair([self.branch(),self.branch(bad=5)],self.policy)
        self.assertEqual(int(m.sum()),len(s.F)-2)
        self.assertFalse(m[5])
        np.testing.assert_allclose(x[:,m],3)
        with self.assertRaises(ValueError):
            s.pair([self.branch(),self.branch('out2')],self.policy)

    def test_individual_seat_and_session_veto(self):
        a,t,b = np.ones(5),np.ones(7),np.zeros((3,4))
        base = a,t,b
        self.assertGreater(s.improvement(base,(a*.5,t,b),self.policy),0)
        for j in range(len(t)):
            self.assertLess(s.improvement(base,(a*.5,t+np.eye(7)[j],b),self.policy),0)
        self.assertLess(s.improvement(base,(a*.5,t,b+1),self.policy),0)

    def test_speaker_identity_and_replacement(self):
        from copy import deepcopy
        cfg = s.model.load()
        changed = deepcopy(cfg)
        changed['outputs'][0]['model'] += ' changed'
        self.assertRaises(ValueError,s.compatible,cfg,changed)
        self.assertRaises(ValueError,s.load,cfg,'wrong','invalid')

    def test_failed_holdout_returns_unmodified_branch(self):
        cfg = s.model.load()
        calls = []
        def score(data,h,target,rep,p):
            calls.append(rep)
            value = 1 if np.allclose(h,1) else 2*rep
            return np.full(5,value),np.ones(7),np.zeros((3,4))
        orig = np.ones((4,len(s.F)),complex)
        with patch.object(s,'metrics',score):
            opt,delays,h,_,reason = s.search({},cfg,[('base',orig)],{},'quick')
        self.assertEqual((opt,delays,reason),('base',{},'holdout'))
        self.assertEqual(calls.count(1),2)
        np.testing.assert_equal(h,orig)
