import unittest
import numpy as np
from script.raspi_drc import group_search as gs


class GroupSearchTest(unittest.TestCase):
    def test_marker_swap_and_disagreement(self):
        # Both markers must match a single time origin even when the
        # source-to-microphone peak alternates between reflected lobes.
        y=np.zeros(90000)
        marker=gs.core.sweep(500,2000,.45,-10,.1)
        for start in (10000,50000):
            y[start:start+len(marker)]=marker
        template,shift,_=gs.registration(y,[10000,50000],None)
        self.assertAlmostEqual(shift,0,places=3)
        _,shift,_=gs.registration(y,[10016,50016],template)
        self.assertAlmostEqual(shift,-16,places=3)
        for bad in ([10000,50016],[10060,50060]):
            with self.assertRaises(ValueError):
                gs.registration(y,bad,template)
        with self.assertRaises(ValueError):
            gs.registration(-y,[10000,50000],template)

    def test_combined_regression_disqualifies(self):
        vals=gs.objective(np.array([[1.,1.,-.01],[0.,0.,0.],[.1,.1,.1]]))
        self.assertTrue(np.isneginf(vals[0]))
        self.assertEqual(vals.argmax(),2)

    def test_holdout_and_fixed_reference(self):
        f=gs.F
        mask=(f>80)&(f<110)
        h=np.ones((4,2,len(f)),complex)
        error=np.stack([np.full(len(f),2.),np.zeros(len(f))])
        groups=[(ids,mask,error,mask) for ids in ([0,2],[1,3],[0,1,2,3])]
        z=np.ones((4,2,len(f)),complex)
        z[:,1]*=10**(-2/20)
        indices=np.array([[0]*4,[1]*4])
        for k,expected in [(0,2.),(1,-2.)]:
            scores=gs.score_model(h,groups,z,k,1)(indices)
            np.testing.assert_allclose(scores[0],0,atol=1e-6)
            np.testing.assert_allclose(scores[1],expected,atol=1e-6)
        z[2:,1]=-1
        self.assertTrue(np.all(np.isneginf(gs.score_model(h,groups,z,0,1)(indices)[1])))

    def test_phase_uses_both_sides(self):
        h=np.ones((4,2,len(gs.F)),complex)
        h[2:]*=1j
        groups=[(ids,np.ones(len(gs.F),bool),None,None) for ids in ([0,2],[1,3],[0,1,2,3])]
        z=np.ones((4,1,len(gs.F)),complex)
        z[2:]*=-1j
        result=gs.phase_model(h,groups,z,1)(np.zeros((1,4),int),details=True)
        self.assertAlmostEqual(result['improvement_deg'],90)
