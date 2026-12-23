"""Performance and listening protocols use isolated synthetic fixtures only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from script.raspi_drc import trials as t


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.case = dict(rate=48000,outputs=4,chunk=256,taps=1024)
        self.record = dict(case=self.case,source='rca',duration_s=7200,stage='representative',
            configuration_id='synthetic',latency_ms=11,xruns=0,clips=0,undervoltage=0,
            throttling=0,temperature_c=56.,memory_kib=51200,conditions='fixture')
        self.limit = 1000*self.case['chunk']/48000

    def test_matrix_and_short_partitioned_synthetic_run(self):
        self.assertEqual(len(t.matrix()),36)
        self.assertEqual(len({tuple(v.values()) for v in t.matrix()}),36)
        with patch('subprocess.run',side_effect=AssertionError),patch('socket.socket',side_effect=AssertionError):
            for case in t.matrix():
                report = t.synthetic(case,blocks=4)
                self.assertEqual(report['kind'],'synthetic')
                self.assertIsNone(report['xruns'])
                self.assertIsNone(report['latency_ms'])
                self.assertGreater(report['memory_kib'],0)
                self.assertIsNone(report['passed'])
                self.assertLessEqual(report['p50_ms'],report['p99_ms'])
                self.assertLessEqual(report['p99_ms'],report['max_ms'])
        with self.assertRaises(ValueError):
            t.synthetic(dict(self.case,taps=32768))

    def test_partitioned_filter_matches_direct(self):
        taps = t.synthetic_fir(1024)
        self.assertEqual(len(taps),1024)
        self.assertLessEqual(np.max(abs(np.fft.rfft(taps,8192))),1.000001)
        x = np.random.default_rng(42).normal(size=(2,4096))
        run = t.partitioned(taps,2,256)
        y = np.hstack([run(v) for v in np.split(x,16,axis=1)])
        np.testing.assert_allclose(y[0],np.convolve(x[0],taps)[:4096],atol=1e-9)

    def test_realtime_needs_coverage_and_hardware_evidence(self):
        count = round(7200*48000/256)
        times = np.full(count,self.limit*.6)
        self.assertTrue(t.performance('realtime',self.record,times)['passed'])
        for key in ('latency_ms','memory_kib','temperature_c','undervoltage','xruns','conditions'):
            value = dict(self.record)
            del value[key]
            self.assertIsNone(t.performance('realtime',value,times)['passed'])
        for field in ('clips','throttling','xruns','undervoltage'):
            self.assertFalse(t.performance('realtime',dict(self.record,**{field:1}),times)['passed'])
        self.assertIsNone(t.performance('realtime',dict(self.record,stage='final'),times)['passed'])
        self.assertIsNone(t.performance('realtime',self.record,times[:6])['passed'])
        self.assertIsNone(t.performance('stdio',self.record,times)['passed'])
        times[0] = self.limit
        self.assertFalse(t.performance('realtime',self.record,times)['passed'])
        with self.assertRaises(ValueError):
            t.performance('realtime',self.record,[1,np.nan])
        with self.assertRaises(ValueError):
            t.performance('realtime',dict(self.record,xruns=-1),[1,2])


class TrialTest(unittest.TestCase):
    def setUp(self):
        self.form = t.protocol(seed=42,trials=8)

    def test_missing_data_is_never_a_zero_or_a_win(self):
        report = t.summary(self.form)
        self.assertEqual(report['dirac_comparison'],'未判定')
        self.assertFalse(report['complete'])
        self.assertEqual(len(report['conditions']),4)
        for row in report['conditions'].values():
            self.assertIsNone(row['left_rms_db'])
        self.assertEqual(len(self.form['training']),3)
        self.assertGreaterEqual(len(self.form['unknown']),4)
        self.assertFalse(set(self.form['training']) & set(self.form['unknown']))
        self.form['unknown'][0] = self.form['training'][0]
        with self.assertRaises(ValueError):
            t.summary(self.form)

    def test_synthetic_recordings_and_listening_are_separate(self):
        form = self.form
        form['conditions'] = {k:'fixture' for k in form['conditions']}
        for run in form['sessions']:
            run.update(date='2026-12-23' if run==form['sessions'][0] else '2026-12-24',reinstalled=True)
            for row in run['measurements']:
                row.update({k:1. for k in t.METRICS})
                row.update(level_offset_db=.1,kind='vehicle',pre_energy_db=-40.)
                if row['position']==form['unknown'][1]:
                    row['crossover_worst_db'] = 4.
            for entry in run['listening']:
                self.assertIn(entry['x'],('A','B'))
                self.assertNotEqual(entry['A'],entry['B'])
                entry.update(answer=entry['x'],preference='A',kind='listening')
        result = t.summary(form)
        self.assertTrue(result['complete'])
        self.assertEqual(result['conditions']['input_eq']['crossover_worst_db'],4.)
        self.assertEqual(result['listening']['correct'],result['listening']['trials'])
        self.assertEqual(sum(result['listening']['preferences'].values()),result['listening']['trials'])
        self.assertNotIn('優勝',result['dirac_comparison'])
        row = form['sessions'][1]['measurements'][0]
        row['kind']='synthetic'
        self.assertFalse(t.summary(form)['complete'])
        row.update(kind='vehicle',level_offset_db=.101)
        self.assertFalse(t.summary(form)['complete'])
        row.update(level_offset_db=0.,thd_percent=None)
        self.assertFalse(t.summary(form)['complete'])

    def test_cli_is_explicit_and_never_overwrites(self):
        from script.raspi_drc import p3
        with tempfile.TemporaryDirectory() as tmp, patch.object(p3,'RUNS_DIR',Path(tmp)):
            folder = p3.main(['plan'])
            self.assertTrue((folder/'protocol.json').is_file())
            self.assertTrue((folder/'budget.csv').is_file())
            another = p3.main(['plan'])
            self.assertNotEqual(folder,another)
            report = p3.main(['summary',str(folder/'protocol.json')])
            data = json.loads((report/'summary.json').read_text())
            self.assertEqual(data['dirac_comparison'],'未判定')

    def test_evidence_kind_cannot_be_changed_by_the_import_command(self):
        with self.assertRaises(ValueError):
            t.performance('realtime',dict(case=t.matrix()[0],kind='stdio'),[.1,.1])

    def test_partial_listening_answers_count_independently(self):
        session = self.form['sessions'][0]
        session['listening'][0].update(kind='listening',preference='tie')
        session['listening'][1].update(kind='listening',answer='B')
        report = t.summary(self.form)
        self.assertEqual(report['listening']['trials'],1)
        self.assertEqual(report['listening']['preferences']['tie'],1)
        self.assertFalse(report['complete'])
