"""Acoustic diagnostics, measured constraints and safe recovery regressions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
from scipy.signal import lfilter

from script.raspi_drc import diagnostics, acoustics, feedback, hat_workflow as hat, hat_profile
from script.raspi_drc.camilla import muted_preview, protected_preview, check_configuration
from script.raspi_drc.model import load, fingerprint
from script.raspi_drc.numerics import core
from script.raspi_drc.paths import CONFIG_DIR
from script.raspi_drc.usb_trial import TrialTransition
from test_hat_workflow import FakeCamilla


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.config=load(CONFIG_DIR/'mock_settings.json')
        self.config['hat_workflow']=load()['hat_workflow']
        self.hw=self.config['hat_workflow']
        self.row=self.config['outputs'][0]
        self.d=diagnostics.settings()

    def test_permanent_loopback_ports_are_isolated(self):
        config = load()
        original = fingerprint(config)
        self.assertEqual(diagnostics.LOOPBACK_PORTS, {'out7':7,'out8':8})
        for output, adc in diagnostics.LOOPBACK_PORTS.items():
            self.assertEqual(diagnostics.request(config, 'loopback', output, adc)['input_channel'], adc)
            with self.assertRaises(ValueError):
                diagnostics.request(config, 'loopback', output, 1)
            temporary = diagnostics.loopback_config(config, output)
            native, manifest = protected_preview(temporary, self.hw['measurement_capture_device'],
                self.hw['playback_device'], measurement_output=output)
            self.assertEqual([row['physical_channel'] for row in manifest['outputs'] if not row['muted']], [adc])
            self.assertEqual(manifest['outputs'][adc-1]['cap_dbfs'], -5)
            check_configuration(native)
            self.assertEqual(fingerprint(config), original)

    def test_tone_alignment_thd_and_gain_reference(self):
        x,marker,p1,p2=diagnostics.tone_signal(self.row,1000,-25,self.d)
        t=np.arange(round(self.d['tone_seconds']*core.FS))/core.FS
        start=round((p1+1.2)*core.FS)
        x[start:start+len(t)]+=.00056*np.sin(2*np.pi*2000*t)
        recorded=np.pad(x,(192,core.FS))
        steady=diagnostics.aligned_tone(recorded,marker,p1,p2,self.d,self.config['quality'])
        result=acoustics.sine_thd(steady,1000,core.FS,5)
        self.assertAlmostEqual(result['thd_percent'],1,delta=.1)
        self.assertAlmostEqual(acoustics.calibrated_spl(np.full(100,.1),reference_rms_dbfs=-20,reference_spl_db=94),94)

    def test_diagnostics_mask_and_candidate_rejection(self):
        f=core.GRID[(core.GRID>=200)&(core.GRID<=1800)]
        levels=[dict(valid=True,frequency_hz=f.tolist(),response_db=np.zeros(len(f)).tolist(),input_dbfs=-30),
                dict(valid=True,frequency_hz=f.tolist(),response_db=np.zeros(len(f)).tolist(),input_dbfs=-27)]
        thd=[dict(valid=True,frequency_hz=400,thd_percent=.5,noise_floor_percent=.2),
             dict(valid=True,frequency_hz=800,thd_percent=.7,noise_floor_percent=.2),
             dict(valid=True,frequency_hz=1600,thd_percent=8,noise_floor_percent=.2)]
        mask=diagnostics.diagnostic_mask(thd,levels,self.d)
        self.assertTrue(mask[np.argmin(abs(core.GRID-800))])
        self.assertFalse(mask[np.argmin(abs(core.GRID-1600))])
        baseline=dict(thd=thd,levels=levels,valid_frequency_hz=core.GRID[mask].tolist())
        candidate=dict(baseline,thd=[dict(r,thd_percent=r['thd_percent']+1) for r in thd])
        self.assertFalse(diagnostics.compare_diagnostic_results(baseline,candidate,self.d)['accepted'])
        candidate=dict(baseline)
        changed=np.zeros(len(f));changed[(f>500)&(f<900)]=1.5
        candidate['levels']=[levels[0],dict(levels[1],response_db=changed.tolist())]
        self.assertFalse(diagnostics.compare_diagnostic_results(baseline,candidate,self.d)['accepted'])

    def test_iir_candidate_with_failed_diagnostic_is_rejected(self):
        grid=core.GRID
        valid=(grid>=200)&(grid<=3000)
        base=core.target(self.config)+5*np.exp(-.5*(np.log2(grid/1000)/.5)**2)
        cand=core.target(self.config)
        def measure(label,filters):
            return (cand if label.startswith('B') else base,valid,np.zeros(len(grid)))
        result=feedback.optimize(self.config,self.row,measure,1,manual_filters=[dict(type='PK',frequency_hz=1000,gain_db=-3,q=1)],
                                 constraint_mask=lambda:valid,candidate_check=lambda label:False)
        self.assertFalse(result['accepted'])
        self.assertIn('歪み',result['iterations'][0]['reason'])

    def test_levels_abort_increase_after_response_compression(self):
        fake=Mock()
        fake.max_input.return_value=-10
        fake.cap=-5
        base=dict(response_confirmed=True,peak_dbfs=-30,response_dbfs=-40,output_peak_dbfs=-30,noise_rms_dbfs=-80,snr_db=40)
        fake.probe.side_effect=[base,dict(base,output_peak_dbfs=-27,response_dbfs=-40)]
        grid=core.GRID
        valid=(grid>=200)&(grid<=3000)
        with tempfile.TemporaryDirectory() as folder, patch.object(diagnostics,'measure_repeats',return_value=(np.zeros(len(grid)),valid,np.zeros(len(grid)),[])):
            results=diagnostics.compare_levels(fake,self.row,-30,self.d,self.config,None,Path(folder),lambda _:None,lambda *a,**k:None)
        self.assertEqual(fake.probe.call_count,2)
        self.assertTrue(results[0]['valid'])
        self.assertFalse(results[1]['valid'])
        self.assertFalse(diagnostics.diagnostic_mask([],results,self.d).any())

    def test_diagnostic_worker_restores_original_and_never_creates_candidate(self):
        native=muted_preview(self.config,self.hw['playback_device'],self.hw['playback_device'])
        fake=FakeCamilla(native)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);dest=root/'job';dest.mkdir()
            request=diagnostics.request(self.config,'loopback',self.row['id'],3)
            with patch.object(hat,'RUNS_DIR',root),patch.object(diagnostics,'run',return_value=dict(mode='loopback',levels=[])):
                hat.run(self.config,dest,lambda:None,lambda:fake,options={'diagnostic_request':request})
            report=json.loads((dest/'report.json').read_text())
            self.assertTrue(report['complete'])
            self.assertTrue(report['diagnostic_only'])
            self.assertEqual(fingerprint(fake.config),fingerprint(native))
            self.assertTrue(fake.muted)
            self.assertFalse((dest/'candidate.json').exists())

    def test_acoustic_gain_and_start(self):
        original,_=protected_preview(self.config,self.hw['playback_device'],self.hw['playback_device'])
        fake=FakeCamilla(original)
        fake.set_volume(0)
        before,meta=protected_preview(self.config,self.hw['measurement_capture_device'],
            self.hw['playback_device'],measurement_output=self.row['id'])
        offset=meta['outputs'][self.row['physical_channel']-1]['headroom_gain_db']
        self.assertLess(offset,0)
        before['filters'][before['pipeline'][-1]['names'][0]]['parameters']['gain']=0.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            transition=TrialTransition(fake,root,original)
            for mode in ('levels','thd','spl'):
                probe=diagnostics.make_probe(self.config,self.row,self.d,root,fake,transition,lambda:None,mode)
                self.assertEqual(fake.config,before)
                ceiling=probe.max_input()
                with patch.object(diagnostics,'search_level') as search:
                    diagnostics.confirm_level(probe,self.row,self.config,lambda _:None,lambda *a,**kw:None)
                initial,maximum=search.call_args.args[1:3]
                self.assertAlmostEqual(initial,min(ceiling,offset)+self.row['initial_dbfs']-self.row['measurement_max_dbfs'])
                self.assertEqual(maximum,ceiling)
            transition.restore()

    def test_loopback_capture_path_and_native_protection(self):
        native,_=protected_preview(self.config,self.hw['playback_device'],self.hw['playback_device'])
        fake=FakeCamilla(native)
        fake.set_volume(0)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            transition=TrialTransition(fake,root,native)
            probe=diagnostics.make_probe(self.config,self.row,self.d,root,fake,transition,lambda:None,'loopback',3)
            self.assertEqual(probe.record_channels,8)
            self.assertEqual(probe.record_format,'S32_LE')
            frames=np.zeros((2,8),dtype='<i4');frames[:,2]=2**30
            np.testing.assert_array_equal(probe.decode_recording(frames.tobytes())[:,0],[.5,.5])
            self.assertTrue(all(r['mute'] for r in fake.config['mixers']['routing']['mapping'] if r['dest']!=self.row['physical_channel']-1))
            transition.restore()

    def test_all_modes_analyze_synthetic_recording(self):
        d=dict(self.d,frequencies_hz=[1000],sweep_seconds=2)
        config=self.config
        config['measurement']['repeats']=1
        gain=.3
        class Probe:
            cap=-5
            channel=0
            paths={0:(np.array([[1.,0.,0.,1.,0.,0.]]),gain,None,0,0)}
            def max_input(self): return -10
            def predicted_peak(self,waveform): return float(core.db(np.max(abs(waveform))*gain))
            def probe(self,level):
                db=level+float(core.db(gain))
                return dict(response_confirmed=True,peak_dbfs=db,response_dbfs=db,output_peak_dbfs=db,
                            noise_rms_dbfs=-100,snr_db=65)
            def capture_signal(self,waveform,stem,lo,hi):
                x=np.pad(np.asarray(waveform)*gain,(core.FS,core.FS))
                x+=np.random.default_rng(42).normal(0,1e-8,len(x))
                peak=self.predicted_peak(waveform)
                return np.column_stack((x,x)),[peak]+[-1000.]*7,peak,(0,core.FS//2),core.FS
        probe=Probe()
        calibration=(np.array([10.,23999.]),np.zeros(2))
        reference=dict(signature={'mock':True},reference_rms_dbfs=-20,reference_spl_db=94,reference_frequency_hz=1000)
        with tempfile.TemporaryDirectory() as folder:
            for mode in ('thd','levels','spl','loopback'):
                root=Path(folder)/mode;root.mkdir()
                request=diagnostics.request(config,mode,self.row['id'],1 if mode=='loopback' else None)
                with patch.object(diagnostics,'make_probe',return_value=probe),patch.object(diagnostics,'confirm_level',return_value=-30), \
                     patch.object(hat,'check_microphone',return_value={'card':'mock'}), \
                     patch.object(diagnostics,'mic_signature',return_value=reference['signature']), \
                     patch.object(diagnostics,'read_spl_reference',return_value=reference):
                    result=diagnostics.run(config,request,root,None,None,lambda:None,lambda _:None,lambda *a,**k:None,
                                           {'card':'mock'} if mode!='loopback' else None,calibration,diagnostic_settings=d)
                if mode=='thd':
                    self.assertTrue(result['thd'][0]['valid'])
                    self.assertLess(result['thd'][0]['thd_percent'],.1)
                elif mode=='spl':
                    self.assertAlmostEqual(result['spl_db'],94-30+float(core.db(gain))-3.0103+20,delta=.03)
                else:
                    self.assertEqual(len(result['levels']),2)
                    self.assertTrue(all(r['valid'] for r in result['levels']))
                    self.assertLess(np.max(abs(np.asarray(result['levels'][-1]['difference_db']))),.1)
                    if mode=='loopback':
                        self.assertLess(np.max(abs(np.asarray(result['levels'][0]['electrical_response_db']))),.2)

    def test_worker_rejects_filter_when_level_and_thd_feedback_fails(self):
        self.config['measurement']['duration_s']=2
        self.config['measurement']['repeats']=1
        self.config['quality']['partial_band_retries']=1
        for row in self.config['outputs'][1:]:
            row.update(enabled=False,muted=True)
        native=muted_preview(self.config,self.hw['playback_device'],self.hw['playback_device'])
        fake=FakeCamilla(native)
        grid=core.GRID
        valid=(grid>=200)&(grid<=3000)
        base=core.target(self.config)+5*np.exp(-.5*(np.log2(grid/1000)/.5)**2)
        def measured(destination,label,*a,**kw):
            mag=core.target(self.config) if label.startswith('B') else base
            return mag,valid,np.zeros(len(grid)),[dict(output_peak_dbfs=-40.)]
        def diagnostic(*a,**kwargs):
            accepted=kwargs.get('baseline') is None
            return dict(accepted=accepted,reason='模擬歪み制約',valid_frequency_hz=grid[valid].tolist())
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);dest=root/'job';dest.mkdir()
            with patch.object(hat,'RUNS_DIR',root),patch.object(hat,'check_microphone',return_value={'card':'mock'}), \
                 patch.object(diagnostics,'mic_signature',return_value={'mock':True}),patch.object(hat,'check_configuration'), \
                 patch.object(hat,'HatProbe') as probe,patch.object(hat,'search_level',return_value=-30), \
                 patch.object(hat,'measure_repeats',side_effect=measured),patch.object(diagnostics,'optimizer_diagnostics',side_effect=diagnostic):
                probe.return_value.max_input.return_value=0.
                hat.run(self.config,dest,lambda:None,lambda:fake,options=dict(diagnostic_optimization=True,
                    manual_filters={self.row['id']:[dict(type='PK',frequency_hz=1000,gain_db=-3,q=1)]}))
            report=json.loads((dest/'report.json').read_text())
            self.assertTrue(report['complete'])
            self.assertFalse(report['outputs'][0]['diagnostics']['B1']['accepted'])
            self.assertFalse(report['selected_filters'][self.row['id']])
            self.assertTrue(fake.muted)

    def test_web_loopback_requires_explicit_physical_confirmation(self):
        from email.message import Message
        from io import BytesIO
        from types import SimpleNamespace
        import threading
        from script.raspi_drc import server
        c=self.config
        available=server.hat_design_options(c)
        data=dict(confirmed=True,revision=fingerprint(c),options=dict(target_revision=available['revision'],
            targets=['standard'],layout='single',snr_mode='quiet',diagnostic_request=dict(
                mode='loopback',output='out7',input_channel=7)))
        def handler(payload):
            h=server.Handler.__new__(server.Handler)
            h.headers=Message();h.headers['Host']='192.168.1.2:8765';h.headers['Origin']='http://192.168.1.2:8765'
            h.headers['Content-Type']='application/json'
            raw=json.dumps(payload).encode();h.headers['Content-Length']=str(len(raw))
            h.client_address=('192.168.1.3',12345);h.path='/api/hat/start';h.rfile=BytesIO(raw)
            h.server=SimpleNamespace(server_port=8765,hostnames=set(),lock=threading.Lock(),job=None,monitor_socket=None)
            h.json=Mock()
            return h
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(server,'RUNS_DIR',root),patch.object(hat_profile,'RUNS_DIR',root),patch.object(server,'load',return_value=c), \
                 patch.object(server.subprocess,'Popen') as popen, patch.object(server.threading,'Thread'),patch.object(server.socket,'socketpair') as sockets:
                sockets.return_value=(Mock(),Mock());sockets.return_value[1].fileno.return_value=4
                denied=handler(data);denied.do_POST()
                self.assertEqual(denied.json.call_args.args[1],400)
                self.assertIn('ラインループバック',denied.json.call_args.args[0]['error'])
                popen.assert_not_called()
                accepted=handler(dict(data,loopback_confirmed=True));accepted.do_POST()
                self.assertIn('token',accepted.json.call_args.args[0])
                popen.assert_called_once()
                worker=accepted.server.destination
                options=json.loads((worker/'conditions.json').read_text())['options']
                self.assertEqual(options['diagnostic_request']['input_channel'],7)
                self.assertEqual(options['diagnostics_revision'],fingerprint(available['diagnostics']))

    def test_capture_calibration_reference_persists_measured_rms(self):
        t=np.arange(self.d['reference_seconds']*core.FS)/core.FS
        samples=np.rint(.1*np.sin(2*np.pi*1000*t)*2**23).astype(np.int32)
        stereo=np.repeat(samples,2)
        packed=np.column_stack((stereo&255,(stereo>>8)&255,(stereo>>16)&255)).astype(np.uint8).tobytes()
        signature={'card':'mock','gain':'fixed'}
        with tempfile.TemporaryDirectory() as folder, patch.object(diagnostics,'RUNS_DIR',Path(folder)):
            root=Path(folder);destination=root/'calibration';destination.mkdir()
            with patch.object(diagnostics,'mic_signature',return_value=signature),patch.object(diagnostics.subprocess,'Popen') as process:
                process.return_value.communicate.return_value=(packed,b'')
                process.return_value.returncode=0
                process.return_value.poll.return_value=0
                value=diagnostics.capture_reference(self.hw,{'card':'mock'},self.d,94,destination,lambda:None)
            self.assertAlmostEqual(value['reference_rms_dbfs'],-23.0103,places=3)
            self.assertEqual(json.loads(diagnostics.spl_reference_path().read_text())['reference_spl_db'],94)
            self.assertTrue((destination/'reference-recording.wav').is_file())

    def test_reference_fingerprint_mismatch(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(diagnostics,'RUNS_DIR',Path(folder)):
            path=diagnostics.spl_reference_path();path.parent.mkdir()
            path.write_text(json.dumps(dict(signature={'gain':'old'},reference_spl_db=94,reference_rms_dbfs=-20)))
            with patch.object(diagnostics,'mic_signature',return_value={'gain':'new'}):
                with self.assertRaisesRegex(ValueError,'再校正'):
                    diagnostics.read_spl_reference(self.hw,{})
