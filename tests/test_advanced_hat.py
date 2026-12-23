"""Offline validation of native FIR, delay and engine-noise-aware design."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import butter,sosfilt,lfilter

from script.raspi_drc import advanced, hat_workflow as hat
from script.raspi_drc.camilla import protected_preview, check_configuration
from script.raspi_drc.level_search import search_level
from script.raspi_drc.filters import peak_coefficients
from script.raspi_drc.model import load, atomic_json
from script.raspi_drc.numerics import core
from script.raspi_drc.paths import CONFIG_DIR
from script.raspi_drc.usb_trial import TrialTransition
from test_hat_workflow import FakeCamilla


class AdvancedHatTest(unittest.TestCase):
    def setUp(self):
        self.config=load(CONFIG_DIR/'mock_settings.json')
        self.config['hat_workflow']=load()['hat_workflow']
        self.hw=self.config['hat_workflow']
        self.row=self.config['outputs'][0]

    def candidate_fir(self):
        band=(core.GRID>=200)&(core.GRID<=5000)
        f=core.GRID[band]
        residual=6*np.exp(-.5*(np.log2(f/1200)/.55)**2)
        result=dict(frequency_hz=f.tolist(),valid_ranges_hz=[[float(f[0]),float(f[-1])]],
                    after=(core.target(self.config)[band]+residual).tolist(),
                    target=core.target(self.config)[band].tolist(),best_filters=[])
        coefficients=advanced.design_fir(self.config,self.row,result)
        self.assertIsNotNone(coefficients)
        self.assertGreater(core.rms(residual)-core.rms(residual+advanced.fir_response(coefficients,f)),
                           self.config['quality']['improvement_db'])
        return coefficients

    def test_fir_and_delay_native_render(self):
        coefficients=self.candidate_fir()
        with self.assertRaises(ValueError):
            advanced.validate_fir(self.config,self.row,np.asarray(coefficients)*2)
        route,manifest=protected_preview(self.config,self.hw['measurement_capture_device'],self.hw['playback_device'],
                                          measurement_output='out1',firs={'out1':coefficients},delays={'out1':192})
        check_configuration(route)
        self.assertEqual(manifest['outputs'][0]['fir_taps'],1024)
        self.assertEqual(manifest['outputs'][0]['delay_samples'],192)
        client=FakeCamilla(route);client.set_volume(0)
        probe=hat.HatProbe(dict(output_limit_dbfs=self.row['measurement_max_dbfs']),[self.row],Path('.'),client,lambda:None)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            waveform=np.random.default_rng(42).uniform(-.99,.99,8192)
            waveform[-2048:]=0
            expected=probe.channel_responses(waveform)[0]
            np.column_stack((waveform,np.zeros(len(waveform)))).astype('<f8').tofile(root/'input.raw')
            route['devices'].update(enable_rate_adjust=False,
                capture=dict(type='RawFile',channels=2,filename=str(root/'input.raw'),format='F64_LE'),
                playback=dict(type='File',channels=8,filename=str(root/'output.raw'),format='F64_LE'))
            atomic_json(root/'route.yml',route)
            subprocess.run(['camilladsp','-l','error','-g','0',str(root/'route.yml')],check=True,timeout=20,capture_output=True)
            output=np.fromfile(root/'output.raw',dtype='<f8').reshape(-1,8)
            np.testing.assert_allclose(output[:,0],expected,atol=1e-7,rtol=0)
            self.assertFalse(np.any(output[:,1:]))
            self.assertLessEqual(np.max(abs(output)),10**(self.row['measurement_max_dbfs']/20))

    def test_independent_wideband_reference_with_low_frequency_target(self):
        from script.raspi_drc import reference_measurement as ref
        frames,target,marker,p1,p2=ref.reference_frames((1000,8000),(30,160),4,-25,-25)
        self.assertFalse(np.any(frames[:,0]*frames[:,1]))
        self.assertFalse(np.any(target[:5*core.FS]))
        recorded=np.pad(frames[:,0],(2400,3000))+np.pad(frames[:,1],(2592,2808))
        recorded=np.interp(np.arange(len(recorded))/1.00004,np.arange(len(recorded)),recorded)
        options=self.hw['advanced'];quality=dict(self.config['quality'],allow_partial_band=True,full_band_measurement=True)
        result=ref.alignment(recorded,marker,p1,p2,options,quality)
        self.assertAlmostEqual(result['drift_ppm'],40,delta=2)
        self.assertAlmostEqual(result['reference_arrivals'][0],(p1*core.FS+2400)*1.00004,delta=2)
        magnitude,valid,transfer,phase,info=ref.analyze(recorded,target,marker,p1,p2,(30,160),4,
            (np.array([20.,20000.]),np.zeros(2)),quality,options)
        frequency=core.GRID[np.argmin(abs(core.GRID-80))]
        index=np.argmin(abs(core.GRID-80))
        expected=-2*np.pi*frequency*192/core.FS
        self.assertTrue(valid[index])
        self.assertTrue(phase[index])
        self.assertAlmostEqual(float(np.angle(transfer[index]*np.exp(-1j*expected))),0,delta=.2)
        with self.assertRaises(core.QualityError):
            ref.alignment(np.zeros_like(recorded),marker,p1,p2,options,quality)

    def test_wideband_reference_matches_recorded_reflections(self):
        from scipy.signal import fftconvolve
        from script.raspi_drc import reference_measurement as ref
        frames,target,marker,p1,p2=ref.reference_frames((1000,8000),(30,160),4,-25,-25)
        impulse=np.zeros(2000)
        impulse[np.arange(12)*100]=np.r_[1.,np.full(11,.6)]
        colored=fftconvolve(frames[:,0],impulse)
        recorded=np.pad(colored,(2400,3000))+np.pad(frames[:,1],(2592,2808+len(impulse)-1))
        result=ref.alignment(recorded,marker,p1,p2,self.hw['advanced'],self.config['quality'])
        self.assertEqual(result['reference_match_mode'],'recorded_reference')
        self.assertLess(max(result['reference_correlations']),self.hw['advanced']['timing_correlation'])
        self.assertGreater(result['reference_rematch_correlation'],.95)
        self.assertAlmostEqual(result['reference_arrivals'][0],p1*core.FS+2400,delta=1)
        # A missing second marker and a recording dominated by noise must still fail.
        missing=recorded.copy();start=round(p2*core.FS+2400);missing[start:start+len(marker)+len(impulse)]=0
        with self.assertRaises(core.QualityError):
            ref.alignment(missing,marker,p1,p2,self.hw['advanced'],self.config['quality'])
        noisy=recorded.copy();noise=np.random.default_rng(42).normal(0,.2,core.FS//2)
        noisy[(p1-1)*core.FS+2400: (p1-1)*core.FS+2400+len(noise)]+=noise
        with self.assertRaises(core.QualityError):
            ref.alignment(noisy,marker,p1,p2,self.hw['advanced'],self.config['quality'])

    def test_acoustic_reference_with_independent_clock(self):
        marker=core.sweep(500,6000,.45,-30,.025)
        positions=[2,4,6,8,10]
        x=np.zeros(13*core.FS)
        for i,position in enumerate(positions):
            start=int(position*core.FS)+2400+(192 if i%2 else 0)
            x[start:start+len(marker)]=marker
        y=np.interp(np.arange(len(x))/1.00004,np.arange(len(x)),x)
        result=advanced.timing_arrivals(y,marker,positions,self.hw['advanced'],self.config['quality'])
        self.assertAlmostEqual(result['relative_samples'],192,delta=2)
        self.assertAlmostEqual(result['drift_ppm'],40,delta=2)
        self.assertEqual(advanced.delay_samples(self.config,{'out1':0,'out2':192}),{'out1':192,'out2':0})
        with self.assertRaises(advanced.TimingQualityError):
            advanced.timing_arrivals(np.zeros_like(y),marker,positions,self.hw['advanced'],self.config['quality'])

    def test_timing_worker_measures_and_verifies_relative_delay(self):
        rows=self.config['outputs'][:2]
        for row in self.config['outputs'][2:]:
            row.update(enabled=False,muted=True)
        original,_=protected_preview(self.config,self.hw['playback_device'],self.hw['playback_device'])
        client=FakeCamilla(original);client.set_volume(0)
        rng=np.random.default_rng(7)
        def capture(probe,frames,stem,lo,hi):
            response=probe.channel_responses(frames)
            mixed=np.zeros(len(frames))
            peaks=[-1000.]*8
            for channel,values in zip(probe.channels,response):
                shift=192 if channel==1 else 0
                mixed+=np.pad(values,(shift,0))[:len(values)]
                peaks[channel]=float(core.db(np.max(abs(values))))
            recorded=np.pad(mixed,(2400,2*core.FS))+rng.normal(0,1e-9,len(mixed)+2400+2*core.FS)
            return np.column_stack((recorded,recorded)),peaks,max(peaks),(0,1200),0
        with tempfile.TemporaryDirectory() as folder:
            destination=Path(folder)
            transition=TrialTransition(client,destination,original)
            with patch.object(hat,'check_microphone'),patch.object(hat.HatProbe,'capture_signal',capture):
                delays,report=hat.measure_timing(self.config,rows,{r['id']:[] for r in rows},{},
                    {r['id']:-40 for r in rows},destination,self.hw['playback_device'],client,transition,
                    lambda:None,lambda seconds:None,lambda *args,**kwargs:None)
            self.assertTrue(report['accepted'],report['reason'])
            self.assertAlmostEqual(delays['out1'],192,delta=2)
            self.assertEqual(delays['out2'],0)
            self.assertLess(abs(report['after']['out2']),2)

    def test_engine_noise_uses_reliable_contiguous_bands(self):
        rng=np.random.default_rng(7)
        noise=sosfilt(butter(4,150,fs=core.FS,btype='lowpass',output='sos'),rng.normal(0,.1,core.FS))
        noise+=rng.normal(0,1e-6,len(noise))
        active=noise.copy()
        active+=sosfilt(butter(4,[500,5000],fs=core.FS,btype='bandpass',output='sos'),rng.normal(0,.005,len(noise)))
        bands=core.short_band_snr(noise,active,30,8000,25)
        self.assertTrue(bands)
        self.assertTrue(all(lo>150 for lo,hi in bands))
        calls=[]
        def probe(level):
            calls.append(level)
            return dict(output_peak_dbfs=-40,peak_dbfs=-30,response_dbfs=-40,noise_rms_dbfs=-48,
                        snr_db=8,response_confirmed=True,band_snr_ready=True)
        level=search_level(probe,-40,-40,-30,25,self.config['measurement']['level_search'],1,allow_band_snr=True)
        self.assertEqual(level,-40)
        self.assertEqual(calls,[-40])

    def test_fir_only_workflow_measures_and_saves_selected_coefficients(self):
        for row in self.config['outputs'][1:]:row.update(enabled=False,muted=True)
        original,_=protected_preview(self.config,self.hw['playback_device'],self.hw['playback_device'])
        client=FakeCamilla(original)
        rng=np.random.default_rng(42)
        def capture(probe,waveform,stem,lo,hi):
            predicted=probe.predicted_peak(waveform)
            b,a=peak_coefficients(dict(frequency_hz=1000,gain_db=8,q=.8),core.FS)
            response=lfilter(b,a,probe.electrical_response(waveform))
            recorded=np.pad(response,(core.FS,3*core.FS))+rng.normal(0,1e-9,len(response)+4*core.FS)
            peaks=[-1000.]*8;peaks[probe.channel]=predicted
            return np.column_stack((recorded,recorded)),peaks,predicted,(0,core.FS//2),core.FS
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);destination=root/'job';destination.mkdir()
            with patch.object(hat,'RUNS_DIR',root),patch.object(hat,'check_microphone',return_value={}),patch.object(hat.HatProbe,'capture_signal',capture):
                hat.run(self.config,destination,lambda:None,lambda:client,
                        options=dict(fir=True,fir_only=True,snr_mode='quiet',target_points=[[20,0],[16000,0]]))
            report=json.loads((destination/'report.json').read_text())
            self.assertTrue(report['complete'])
            self.assertTrue(report['outputs'][0]['fir_trial']['accepted'])
            self.assertEqual(report['selected_filters']['out1'],[])
            self.assertEqual(len(report['selected_firs']['out1']),1024)
            self.assertEqual(len(list(destination.glob('fir-out1-*.wav'))),1)
            self.assertTrue(client.muted)
