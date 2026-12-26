import unittest
import numpy as np
from script.raspi_drc.stereo_refine import select, db, N, GRID, peak


class StereoRefineTest(unittest.TestCase):
    def setUp(self):
        self.f = 20*2**(np.arange(1200)/120)
        self.valid = np.ones(len(self.f), bool)
        self.old = np.zeros((2,2048))
        self.old[0,940] = .995
        self.old[1,943] = .995
        self.error = -db(peak(self.f,(1350,2.8,-3)))

    def solve(self):
        return select(self.f, self.error, self.valid, self.old)

    def test_preserves_timing_and_cut_budget(self):
        info,h,ratio = self.solve()
        self.assertTrue(info['choice']['passed'])
        self.assertGreaterEqual(info['choice']['min_total_db'],-8)
        self.assertLess(np.max(abs(np.angle(ratio[0]/ratio[1],deg=True))),.5)
        self.assertLess(np.max(abs(db(ratio[:,GRID<=160]))),.1)
        self.assertLessEqual(db(np.fft.rfft(h,N)).max(),0)

    def test_gap(self):
        self.valid[np.argmin(abs(self.f-500))] = False
        with self.assertRaises(ValueError):
            self.solve()

    def test_bad_gain(self):
        self.old *= 1.5
        with self.assertRaises(ValueError):
            self.solve()

    def test_no_improvement(self):
        self.error[:] = 0
        with self.assertRaises(ValueError):
            self.solve()

    def test_nonfinite(self):
        self.error[np.argmin(abs(self.f-500))] = np.nan
        with self.assertRaises(ValueError):
            self.solve()
