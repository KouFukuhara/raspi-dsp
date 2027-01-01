"""Offline HAT line calibration. All files and job launches are isolated."""
from copy import deepcopy
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from script.raspi_drc import diagnostics, hat_profile as hp, line_calibration as lc, server
from script.raspi_drc.model import atomic_json, fingerprint, load
from script.raspi_drc.paths import CONFIG_DIR


class LineCalibrationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = load(CONFIG_DIR/'mock_settings.json')
        self.config['hat_workflow'] = load()['hat_workflow']
        for change in (patch.object(hp,'RUNS_DIR',self.root), patch.object(server,'RUNS_DIR',self.root),
                       patch.object(server,'load',return_value=self.config)):
            change.start()
            self.addCleanup(change.stop)
        self.source = self.run_fixture('a','out8')
        self.other = self.run_fixture('b','out8')
        self.body = dict(action='register', confirmed=True, revision=None, id=self.source.name, output='out8')

    def run_fixture(self, key, output):
        root = self.root/'hat_measurement'/(key*32)
        cfg = self.config
        channel = lc.PAIRS[output]
        request = diagnostics.request(cfg,'loopback',output,channel)
        hw = cfg['hat_workflow']
        native,_ = diagnostics.protected_preview(diagnostics.loopback_config(cfg,output),
            hw['measurement_capture_device'],hw['playback_device'],measurement_output=output)
        atomic_json(root/'diagnostic-configuration.json',native)
        atomic_json(root/'conditions.json',dict(config=cfg,settings_hash=fingerprint(cfg),
                    options=dict(diagnostic_request=request)))
        levels = [dict(valid=True,frequency_hz=[100,500,1000,4000,10000],snr_db=50,
                       input_dbfs=db,output_peak_dbfs=-44, response_db=[-2,0,-1,-4,-10],
                       electrical_response_db=[-1,0,-1,-4,-9],dsp_response_db=[-1,0,0,0,-1])
                  for db in (-25,-22)]
        thd = [dict(valid=True,path_confirmed=True,diagnostic_qualified=True,frequency_hz=f,
                    input_dbfs=-25,fundamental_rms_dbfs=y) for f,y in [(500,-40),(10000,-49)]]
        data = dict(request,levels=levels,thd=thd,input_dbfs=-25,settings=diagnostics.settings())
        atomic_json(root/'report.json',dict(simulated=False,complete=True,diagnostic_only=True,
                    settings_hash=fingerprint(cfg),diagnostics=data))
        atomic_json(root/'resolution.json',dict(state='restored'))
        atomic_json(root/'diagnostic-summary.json',dict(created_date='2026-12-31'))
        return root

    def register(self):
        state = lc.update(self.body)
        return lc.snapshot({'out8':state['out8']['revision']},['out8'])

    def test_frozen_reference_preserves_dsp_and_original_report(self):
        records = self.register()
        original = hp.read(self.other/'report.json')
        report = deepcopy(original)
        self.assertEqual(lc.results(self.other,report),{})
        atomic_json(self.other/lc.SNAPSHOT,records)
        lc.update(dict(self.body,action='clear',revision=records['out8']['revision']))
        self.assertEqual(lc.status(),{})
        result = lc.results(self.other,report)['out8']
        self.assertTrue(result['applied'])
        self.assertEqual(result['levels'][0]['raw_db'][-1],-10)
        self.assertEqual(result['levels'][0]['calibrated_db'],[-1,0,0,0,-1])
        self.assertAlmostEqual(result['tones'][1]['calibrated_db'],0,delta=.1)
        self.assertEqual(report,original)
        self.assertEqual(hp.read(self.other/'report.json'),original)
        self.assertEqual(hp.read(self.source/'report.json'),original)
        self.assertFalse(lc.results(self.source,original,records)['out8']['applied'])

    def test_invalid_and_partial_measurements_are_never_registered(self):
        original = hp.read(self.source/'report.json')
        for changes in [dict(complete=False),dict(simulated=True),dict(diagnostic_only=False),
                        dict(settings_hash='wrong')]:
            atomic_json(self.source/'report.json',dict(original,**changes))
            with self.assertRaises(ValueError):
                lc.update(self.body)
        for changes in [dict(valid=False),dict(snr_db=0),dict(output_peak_dbfs=0),
                        dict(frequency_hz=[100,400,600,4000,10000]),dict(response_db=[1]*5)]:
            report = deepcopy(original)
            report['diagnostics']['levels'][0].update(changes)
            atomic_json(self.source/'report.json',report)
            with self.assertRaises(ValueError):
                lc.update(self.body)
        self.assertEqual(lc.status(),{})

    def test_reports_use_common_points_and_skip_unqualified_tones(self):
        records = self.register()
        report = hp.read(self.other/'report.json')
        row = report['diagnostics']['levels'][0]
        row['frequency_hz'][2] = 1200
        report['diagnostics']['thd'][1]['diagnostic_qualified'] = False
        result = lc.results(self.other,report,records)['out8']
        self.assertEqual(result['levels'][0]['frequency_hz'],[100,500,4000,10000])
        self.assertEqual([r['hz'] for r in result['tones']],[500])

    def test_pair_isolation_and_changed_conditions(self):
        records = self.register()
        revision = records['out8']['revision']
        with self.assertRaises(ValueError):
            lc.snapshot({'out8':revision},['out7'])
        with self.assertRaises(ValueError):
            lc.snapshot({'out8':'stale'},['out8'])
        with self.assertRaises(ValueError):
            lc.update(dict(self.body,output='out7'))
        with self.assertRaises(ValueError):
            lc.update(dict(self.body,action='clear'))
        original = hp.read(self.other/'report.json')
        for changes in [dict(input_channel=7),dict(input_dbfs=-20),dict(levels=[])]:
            report = deepcopy(original)
            report['diagnostics'].update(changes)
            self.assertFalse(lc.results(self.other,report,records)['out8']['applied'])
        native = hp.read(self.other/'diagnostic-configuration.json')
        native['devices']['samplerate'] = 44100
        atomic_json(self.other/'diagnostic-configuration.json',native)
        self.assertFalse(lc.results(self.other,original,records)['out8']['applied'])

    def test_combined_report_only_derives_electrical_data(self):
        records = self.register()
        report = hp.read(self.other/'report.json')
        report.update(diagnostic_only=False,outputs=[{'response_db':[-9.5]}])
        data = report.pop('diagnostics')
        self.assertEqual(lc.results(self.other,report,records),{})
        data['settings']['auto'] = True
        report['electrical_diagnostics'] = [data]
        original = deepcopy(report)
        conditions = hp.read(self.other/'conditions.json')
        conditions['options'] = dict(electrical_diagnostics=True)
        atomic_json(self.other/'conditions.json',conditions)
        atomic_json(self.other/'electrical-out8'/'diagnostic-configuration.json',
                    hp.read(self.other/'diagnostic-configuration.json'))
        self.assertTrue(lc.results(self.other,report,records)['out8']['applied'])
        self.assertEqual(original,report)
        report = dict(report,diagnostic_only=True,diagnostics=dict(mode='levels',output='out1'))
        self.assertEqual(lc.results(self.other,report,records),{})

    def test_port_replacement_does_not_change_other_port_or_old_snapshot(self):
        records = self.register()
        seven = self.run_fixture('c','out7')
        state = lc.update(dict(self.body,output='out7',id=seven.name))
        self.assertEqual(state['out8']['revision'],records['out8']['revision'])
        new = lc.update(dict(self.body,id=self.other.name,revision=state['out8']['revision']))
        self.assertEqual(new['out7'],state['out7'])
        self.assertNotEqual(new['out8']['revision'],state['out8']['revision'])
        report = hp.read(self.other/'report.json')
        self.assertTrue(lc.results(self.other,report,records)['out8']['applied'])

    def test_dsp_level_change_disables_calibration(self):
        records = self.register()
        path = self.other/'diagnostic-configuration.json'
        native = hp.read(path)
        gain = native['pipeline'][-1]['names'][0]
        native['filters'][gain]['parameters']['gain'] -= 1
        atomic_json(path,native)
        report = hp.read(self.other/'report.json')
        self.assertFalse(lc.results(self.other,report,records)['out8']['applied'])

    def test_corrupt_reference_skipped(self):
        records = self.register()
        records['out8']['profile']['levels'][0]['path_db'][0] += 1
        atomic_json(lc._path('out8'),records['out8'])
        self.assertIn('error',lc.status()['out8'])
        report = hp.read(self.other/'report.json')
        self.assertFalse(lc.results(self.other,report,records)['out8']['applied'])

    def web(self,payload,path='/api/hat/line-calibration'):
        h = server.Handler.__new__(server.Handler)
        h.headers = Message()
        h.headers['Host'] = '192.168.1.2:8765'
        h.headers['Origin'] = 'http://192.168.1.2:8765'
        h.headers['Content-Type'] = 'application/json'
        raw = json.dumps(payload).encode()
        h.headers['Content-Length'] = str(len(raw))
        h.client_address = ('192.168.1.3',12345)
        h.path = path
        h.rfile = BytesIO(raw)
        h.server = SimpleNamespace(server_port=8765,hostnames=set(),lock=threading.Lock(),job=None,monitor_socket=None)
        h.json = Mock()
        h.do_POST() if payload is not None else h.do_GET()
        return h.json.call_args.args[0],h.server

    def test_web_confirmation_preview_and_snapshot_are_separate_from_worker(self):
        self.assertIn('error',self.web(dict(self.body,confirmed=False))[0])
        self.assertIn('error',self.web(dict(self.body,id='../outside'))[0])
        refs,_ = self.web(self.body)
        revision = refs['out8']['revision']
        preview = dict(self.body,action='preview',id=self.other.name,revision=revision)
        self.assertIn('error',self.web(dict(preview,confirmed=False))[0])
        self.assertTrue(self.web(preview)[0]['out8']['applied'])
        path = '/api/hat/line-calibration?id='+self.other.name
        self.assertEqual(self.web(None,path)[0],{})
        atomic_json(self.other/lc.SNAPSHOT,lc.snapshot({'out8':revision},['out8']))
        self.assertTrue(self.web(None,path)[0]['out8']['applied'])
        options = dict(target_revision=server.hat_design_options(self.config)['revision'],
            targets=['standard'],layout='single',snr_mode='quiet',diagnostic_request=dict(
                mode='loopback',output='out8',input_channel=8))
        data = dict(confirmed=True,loopback_confirmed=True,revision=fingerprint(self.config),options=options,
                    line_references={'out8':revision})
        with patch.object(server.subprocess,'Popen') as popen, patch.object(server.threading,'Thread'), \
             patch.object(server.socket,'socketpair',return_value=(Mock(),Mock())):
            self.assertIn('error',self.web(data,'/api/hat/start')[0])
            popen.assert_not_called()
            response,job = self.web(dict(data,line_wiring_confirmed=True),'/api/hat/start')
            self.assertIn('token',response)
            popen.assert_called_once()
            self.assertEqual(hp.read(job.destination/lc.SNAPSHOT)['out8']['revision'],revision)
            conditions = hp.read(job.destination/'conditions.json')
            self.assertNotIn('line_references',conditions['options'])
            data.pop('line_references')
            self.assertIn('error',self.web(data,'/api/hat/start')[0])
            # The mocked worker never runs recovery. End its temporary session.
            (self.root/'hat_measurement'/'active.json').unlink()
            response,plain = self.web(data,'/api/hat/start')
            self.assertIn('token',response)
            self.assertFalse((plain.destination/lc.SNAPSHOT).exists())
            self.assertEqual(hp.read(plain.destination/'conditions.json'),conditions)
