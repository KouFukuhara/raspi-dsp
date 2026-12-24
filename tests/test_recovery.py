"""Offline checks. No device access, no external files."""
import unittest
from copy import deepcopy

import numpy as np

from script.raspi_drc import recovery
from script.raspi_drc.acoustics import sine_thd
from script.raspi_drc.numerics import core


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.policy = recovery.settings()

    def test_marker_does_not_change_sweep_or_extend_band(self):
        self.assertIsNone(recovery.marker_band([30,160], self.policy))
        self.assertIsNone(recovery.marker_band([3000,18000], self.policy))
        band=recovery.marker_band([100,15000],self.policy)
        self.assertEqual(band,[500,2000])
        x,m,p,q=core.make_signal(100,15000,2,-30,marker_hz=band)
        old=core.make_signal(100,15000,2,-30)[0]
        np.testing.assert_array_equal(x[4*core.FS:8*core.FS],old[4*core.FS:8*core.FS])
        self.assertEqual(len(old),len(x))
        self.assertLessEqual(np.max(abs(x)),np.max(abs(old))+1e-7)
        with self.assertRaises(ValueError):
            core.make_signal(30,160,2,-30,marker_hz=band)

    def test_conditioned_matches_cannot_promote_bad_raw(self):
        x,m,p,q=core.make_signal(100,16000,2,-45)
        y=x+.08*np.sin(np.arange(len(x))*2*np.pi*3/core.FS)
        review=recovery.audit_markers(y,m,(p,q),self.policy)
        self.assertGreater(min(review['highpass']['correlations']),.5)
        self.assertLess(min(review['raw']['correlations']),.12)
        with self.assertRaises(ValueError):
            recovery.confirm_original(y,m,(p,q),review,100)
        with self.assertRaises(core.QualityError) as error:
            core.analyze(x,y,m,p,q,100,16000,2,None,dict(marker_recovery=self.policy,drift_ppm=100))
        self.assertIn('marker_review',error.exception.info)
        self.assertTrue(str(error.exception).startswith('同期不良'))

    def test_confirmation_rejects_displaced_and_inverted_matches(self):
        x,m,p,q=core.make_signal(100,15000,2,-20,marker_hz=[500,2000])
        review=recovery.audit_markers(x,m,(p,q),self.policy)
        recovery.confirm_original(x,m,(p,q),review,100)
        for field,index,value in [('drift_ppm',None,150),('signs',1,-1),('samples',0,0)]:
            bad=deepcopy(review)
            if index is None:
                bad['bandpass'][field]=value
            else:
                bad['bandpass'][field][index]=value
            with self.assertRaises(ValueError):
                recovery.confirm_original(x,m,(p,q),bad,100)

    def test_low_noise_remains_rejected_and_harmonics_remain_visible(self):
        t=np.arange(core.FS)/core.FS
        fundamental=.2*np.sin(2*np.pi*80*t)
        y=fundamental+.1*np.sin(2*np.pi*3*t)
        metrics=recovery.residual_metrics(y,80,5,self.policy)
        self.assertTrue(metrics['diagnostic_only'])
        self.assertTrue(metrics['low_frequency_dominated'])
        self.assertGreater(metrics['raw_thdn_percent'],40)
        with self.assertRaises(ValueError):
            sine_thd(y,80,core.FS)
        bad=fundamental+.02*np.sin(2*np.pi*160*t)
        self.assertAlmostEqual(recovery.residual_metrics(bad,80,5,self.policy)['raw_thdn_percent'],10,places=4)
        with self.assertRaises(ValueError):
            recovery.residual_metrics(np.zeros_like(t),80,5,self.policy)
        with self.assertRaises(ValueError):
            recovery.residual_metrics(np.ones_like(t),80,5,self.policy)

    def test_missing_channel_and_mixed_coverage(self):
        from script.raspi_drc.replay_design import search
        cfg={'peq':dict(max_filters=3,max_filter_cut_db=3,max_total_cut_db=6,q_values=[2.8])}
        plan=dict(max_cut_db=1,max_unpaired_cut_db=.5,cut_step_db=.25,search_step_bins=3,
                  spill_db=.5,dip_db=-2)
        self.assertEqual(search(cfg,{'left':None},['left'],plan)[0],[])
        mask=(core.GRID>50)&(core.GRID<120)
        values=np.zeros((2,2,2,len(mask)))-core.peak_response(80,2.8,-1)
        sample=dict(mask=mask,scores=values)
        data={'left':sample,'right':None}
        self.assertEqual(search(cfg,data,list(data),plan)[0],[])
        data['right']=deepcopy(sample)
        candidate=search(cfg,data,list(data),plan)[0]
        self.assertTrue(candidate and candidate[0]['gain_db']<0)
        data['right']['scores'][1]*=-1
        self.assertFalse(search(cfg,data,list(data),plan)[0])
