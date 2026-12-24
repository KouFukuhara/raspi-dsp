"""Synthetic fixtures for the read-only post-measurement report."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from script.raspi_drc import offline_review as review, offline_benchmark as bench
from script.raspi_drc.numerics import core


class OfflineReviewTest(unittest.TestCase):
    def test_native_file_only(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            for case in (bench.matrix()[0],bench.matrix()[-1]):
                native=bench.compile_case(case,root)
                self.assertEqual(native['devices']['capture']['type'],'RawFile')
                self.assertEqual(native['devices']['playback']['type'],'File')
                self.assertNotIn('Alsa',json.dumps(native))
            with self.assertRaises(ValueError):
                bench.compile_case(dict(outputs=9),root)

    def test_reweight_training_only(self):
        candidates=[dict(eligible=True,methods=[str(i)],training=dict(target_rms_db=a,lr_rms_db=[b],
                    terms=dict(target=a,level=b))) for i,(a,b) in enumerate([(1,2),(2,1),(0,0)])]
        candidates[-1]['eligible']=False
        weights=review.weight_sensitivity(candidates,dict(weights=dict(target=.5,level=.5)))
        self.assertEqual([r['candidate_index'] for r in weights],[0,0,1])
        self.assertNotIn('score',candidates[0])

    def test_repeat_envelope_and_asymmetric_spread(self):
        base=np.zeros((3,2,2,50))
        base[:,0]=3
        response=np.array([[-2.]*50,[0.]*50])
        result=review.repeat_sensitivity(base,response,['a','b','c'])
        self.assertTrue(result['all_non_degraded'])
        same=review.repeat_sensitivity(base,response,['a','b','c'],previous=response)
        self.assertEqual(same['points'][0]['lr_improvement_db'],[0.,0.])
        base[1,0,0]+=3
        result=review.repeat_sensitivity(base,response,['a','b','c'])
        self.assertFalse(result['all_non_degraded'])
        self.assertLess(result['points'][1]['min_lr_reduction_db2'],0)
        self.assertFalse(result['application_allowed'])

    def test_ir_relative_origin_and_time_windows(self):
        origin=int(.15*core.FS)
        x=np.zeros(core.FS)
        x[origin+96]=1.
        x[origin+96+720]=.4
        mask=(core.GRID>50)&(core.GRID<3000)
        mask[(core.GRID>300)&(core.GRID<600)]=False
        item=dict(ir=x,origin=origin,valid=mask)
        result=review.time_pair(item,dict(fir=[0]*48+[1]))
        self.assertEqual(len(result['phase_ranges_hz']),2)
        before,after=result['before'],result['predicted']
        self.assertEqual(before['direct_samples'],96)
        self.assertEqual(after['direct_samples'],144)
        self.assertAlmostEqual(before['reflection_ms'],15.)
        self.assertAlmostEqual(after['peak_ms']-before['peak_ms'],1.)
        self.assertGreater(before['window_sensitivity'][0]['phase_change_rms_deg'],
                           before['window_sensitivity'][-1]['phase_change_rms_deg'])
        self.assertEqual(len(result['envelope']['before']),600)
        json.dumps(result,allow_nan=False)
        from script.raspi_drc.hat_report import render_offline
        prediction=dict(id='a'*32,source_run='<untrusted>',created_date='2026-12-24',
                        time_review=dict(rows=[dict(result,position='center',side='left',corrected=True)]))
        html=render_offline(prediction)
        self.assertIn('群遅延',html)
        self.assertIn('&lt;untrusted&gt;',html)
        self.assertNotIn('<untrusted>',html)
        self.assertEqual(html.count('<polyline '),2)
        from unittest.mock import Mock,patch
        from script.raspi_drc import server
        with TemporaryDirectory() as directory,patch.object(server,'RUNS_DIR',Path(directory)):
            job=Path(directory)/'offline_design'/prediction['id']
            job.mkdir(parents=True)
            (job/'report.json').write_text(json.dumps(dict(prediction,predicted=True)))
            handler=Mock(path='/api/hat/offline-report?id='+prediction['id'])
            server.Handler.do_GET(handler)
            self.assertEqual(handler.send_bytes.call_args.args[0],html.encode())
            handler.path='/api/hat/offline-report?id=../bad'
            server.Handler.do_GET(handler)
            self.assertEqual(handler.json.call_args.args[1],400)
        with self.assertRaises(ValueError):
            review.time_pair(dict(item,valid=mask&False),{})

    def test_missing_common_reference_is_explicit(self):
        result=review.time_review(Path('/unused'),dict(measurement=dict(repeats=2)),{},['center'],{})
        self.assertFalse(result['application_allowed'])
        self.assertTrue(all(r.get('reason') for r in result['rows']))
