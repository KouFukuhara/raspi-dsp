import unittest
import numpy as np
from script.raspi_drc.center_review import evaluate, suggest


class CenterReviewTest(unittest.TestCase):
    def test_sideband_and_restore(self):
        f=np.arange(68.,201.)
        a=np.full_like(f,2.)
        b=np.zeros_like(f)
        v=f>0
        q=dict(baseline_rms_db=1.,improvement_db=.35)
        def check():
            return evaluate(f,a,b,a.copy(),0*f,v,q)['center_pass']
        self.assertTrue(check())
        b[f>135]=2.2
        self.assertFalse(check())
        with self.assertRaises(ValueError):
            evaluate(f,a,b,a+2,0*f,v,q)
        v[2]=False
        with self.assertRaises(ValueError):
            check()

    def test_cuts_only(self):
        f=np.arange(68.,201.)
        self.assertFalse(suggest(f,np.full_like(f,-2.))[0])
        err=3*np.exp(-((f-119)/25)**2)
        cuts,residual=suggest(f,err)
        self.assertTrue(1<=len(cuts)<=2)
        self.assertTrue(all(-3<=x['gain_db']<0 for x in cuts))
        self.assertLess(np.linalg.norm(residual),np.linalg.norm(err))


    def test_spatial_lr4_replacement(self):
        from script.raspi_drc.spatial_review import response, compare
        f=np.geomspace(68,135,120)
        h=np.ones((3,4,2,len(f)),complex)
        y=response(h,f,80,(0,0),[])
        np.testing.assert_allclose(y[:,2],20*np.log10(4))
        np.testing.assert_allclose(y[:,0],20*np.log10(2))
        pk=[dict(frequency_hz=122,gain_db=-3,q=2)]
        a=response(h,f,95,(0,0),[])
        b=response(h,f,95,(0,0),pk)
        self.assertTrue((b<a).all())
        np.testing.assert_allclose(b[:,2]-a[:,2],b[:,0]-a[:,0],atol=1e-10)
        self.assertEqual(compare(f,h,np.zeros_like(f),pk)['count'],38)
