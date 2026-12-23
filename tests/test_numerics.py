"""Regression tests for the migrated numerical core, independent of the legacy project."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from script.raspi_drc.model import load
from script.raspi_drc.numerics import core


class NumericsTest(unittest.TestCase):
    def test_calibration_file(self):
        with tempfile.TemporaryDirectory() as folder:
            calibration = Path(folder)/'calibration.txt'
            calibration.write_text('10 -1\n100 0\n20000 2\n', encoding='utf-8')
            f, g = core.cal_read(calibration)
            np.testing.assert_array_equal(f, [10, 100, 20000])
            np.testing.assert_array_equal(g, [-1, 0, 2])

    def test_signal_alignment(self):
        x,m,a,b=core.make_signal(30,16000,4,-35)
        t=np.arange(len(x)); delay=700; scale=1+35e-6
        rng=np.random.default_rng(4)
        y=np.interp((t-delay)/scale,t,x,left=0,right=0)*.4+rng.normal(0,1e-6,len(x))
        mag,ok,info=core.analyze(x,y,m,a,b,30,16000,4,(np.array([20,20000]),np.zeros(2)),load()['quality'])
        mask=(core.GRID>=100)&(core.GRID<=5000)
        self.assertTrue(np.all(ok[mask])); self.assertLess(abs(info['drift_ppm']-35),2); self.assertLess(core.rms(mag[mask]-core.db(.4)),.5)
        with self.assertRaises(ValueError): core.analyze(x,np.zeros_like(y),m,a,b,30,16000,4,(np.array([20,20000]),np.zeros(2)),load()['quality'])
        with self.assertRaises(ValueError): core.analyze(x,np.ones_like(y),m,a,b,30,16000,4,(np.array([20,20000]),np.zeros(2)),load()['quality'])


    def test_sync_rematches_reflections_and_still_rejects_excess_drift(self):
        x, marker, p1, p2 = core.make_signal(30,16000,4,-35)
        fs = core.FS
        first, second = p1*fs, p2*fs
        reflection = round(.0035*fs)
        y = x.astype(float)
        for offset, direct, echo in ((first,1.,-.75),(second,.75,-1.)):
            y[offset:offset+len(marker)] = marker*direct
            y[offset+reflection:offset+reflection+len(marker)] += marker*echo
        cal=(np.array([20,20000]),np.zeros(2))
        q=dict(load()['quality'])
        q.pop('snr_mode',None)
        self.assertNotEqual(core.locate(y,marker,p1)[2],core.locate(y,marker,p2)[2])
        _, _, info=core.analyze(x,y,marker,p1,p2,30,16000,4,cal,q)
        self.assertAlmostEqual(info['drift_ppm'],0,delta=3)
        self.assertGreater(info['recorded_marker_correlation'],.6)
        t=np.arange(len(y))
        noisy=y+.02*np.sin(2*np.pi*30.07*t/fs)
        engine=dict(q,snr_mode='engine_running')
        _,_,info=core.analyze(x,noisy,marker,p1,p2,30,16000,4,cal,engine)
        self.assertEqual(info['sync_match_highpass_hz'],100)
        self.assertGreater(info['recorded_marker_correlation'],.9)
        self.assertAlmostEqual(info['drift_ppm'],0,delta=3)
        with self.assertRaisesRegex(core.QualityError,'同期不良'):
            core.analyze(x,np.interp(t/(1+260e-6),t,noisy),marker,p1,p2,30,16000,4,cal,engine)

        too_fast=np.interp(t/(1+260e-6),t,y)
        with self.assertRaisesRegex(core.QualityError,'同期不良'):
            core.analyze(x,too_fast,marker,p1,p2,30,16000,4,cal,q)


    def test_snr_failure_reports_noise_and_preserves_gate(self):
        x, marker, p1, p2 = core.make_signal(30, 16000, 4, -45)
        y = x + np.random.default_rng(9).normal(0, .002, len(x))
        q = dict(load()['quality'])
        q.pop('snr_mode',None)
        with self.assertRaisesRegex(core.QualityError, 'SNR不足') as error:
            core.analyze(x, y, marker, p1, p2, 30, 16000, 4,
                         (np.array([20, 20000]), np.zeros(2)), q)
        info = error.exception.info
        self.assertLess(info['snr_db'], q['snr_db'])
        self.assertAlmostEqual(info['noise_rms_dbfs'], core.db(.002), delta=1)
        self.assertGreater(min(info['marker_correlations']), .12)


    def test_engine_running_excludes_noisy_frequencies(self):
        x, marker, p1, p2 = core.make_signal(20, 16000, 4, -30)
        t = np.arange(len(x))/core.FS
        y = x + .008*np.sin(2*np.pi*30*t)
        cal = (np.array([20, 20000]), np.zeros(2))
        q = dict(load()['quality'])
        q.pop('snr_mode', None)
        with self.assertRaisesRegex(core.QualityError, 'SNR不足'):
            core.analyze(x,y,marker,p1,p2,20,16000,4,cal,q)
        q['snr_mode'] = 'engine_running'
        _, valid, info = core.analyze(x,y,marker,p1,p2,20,16000,4,cal,q)
        self.assertFalse(valid[np.argmin(abs(core.GRID-30))])
        self.assertTrue(valid[(core.GRID>=500)&(core.GRID<=4000)].all())
        self.assertEqual(info['band_snr_target'], max(q['snr_db'],q['band_snr_db']))
        self.assertLess(info['snr_db'], q['snr_db'])
        with self.assertRaises(core.QualityError):
            core.analyze(x,np.ones_like(y),marker,p1,p2,20,16000,4,cal,q)

    def test_measurement_band_snr_excludes_out_of_band_noise(self):
        lo, hi, duration = 200, 8000, 2
        x, marker, p1, p2 = core.make_signal(lo, hi, duration, -30)
        t = np.arange(len(x)) / core.FS
        y = x + .02 * np.sin(2 * np.pi * 20 * t)
        calibration = (np.array([20, 20000]), np.zeros(2))
        quality = dict(load()['quality'], snr_mode='quiet')
        with self.assertRaisesRegex(core.QualityError, 'SNR不足'):
            core.analyze(x, y, marker, p1, p2, lo, hi, duration, calibration, quality)
        quality['snr_band_hz'] = [lo, hi]
        _, valid, info = core.analyze(x, y, marker, p1, p2, lo, hi, duration, calibration, quality)
        self.assertGreaterEqual(info['snr_db'], quality['snr_db'])
        self.assertLess(info['wideband_snr_db'], quality['snr_db'])
        self.assertTrue(valid[(core.GRID >= 500) & (core.GRID <= 4000)].all())
        in_band_noise = y + .02 * np.sin(2 * np.pi * 500 * t)
        with self.assertRaisesRegex(core.QualityError, 'SNR不足'):
            core.analyze(x, in_band_noise, marker, p1, p2, lo, hi, duration, calibration, quality)


    def test_peq(self):
        s=load(); band=(core.GRID>=50)&(core.GRID<=8000)
        peak=-core.peak_response(220,1.4,-5); err=np.stack([peak,peak*.9,peak*1.05]); filters,total=core.fit_peq(err,band,s)
        self.assertTrue(filters); self.assertLessEqual(len(filters),3); self.assertGreaterEqual(total.min(),-6.00001); self.assertTrue(np.all(total<=1e-8)); self.assertLess(core.rms((err+total)[:,band]),core.rms(err[:,band]))
        filters,_=core.fit_peq(-err,band,s); self.assertEqual(filters,[])
        filters,_=core.fit_peq(np.stack([peak,-peak]),band,s); self.assertEqual(filters,[])


    def test_quality(self):
        s=load(); a=np.zeros(len(core.GRID)); mask=np.ones(len(a),bool); band=(core.GRID>=50)&(core.GRID<=8000); mask[band]=False
        with self.assertRaises(ValueError): core.extract({('center','left'):(a,mask,a)},50,8000,s)
        with self.assertRaises(ValueError): core.extract({('center','left'):(a,~np.zeros(len(a),bool),a+5)},50,8000,s)

