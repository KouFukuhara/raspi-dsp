import unittest
from copy import deepcopy

import numpy as np

from script.raspi_drc import door_review, hat_workflow
from script.raspi_drc.numerics import core


class DoorTest(unittest.TestCase):
    def test_delay_sign_and_sum(self):
        a=np.ones((2,len(core.GRID)),complex)
        mask=np.ones(len(core.GRID),bool)
        right=a*np.exp(2j*np.pi*core.GRID*9/core.FS)
        m,valid=door_review.sum_repeats(a,right,mask,(0,9),(1,1))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(m,20*np.log10(2))
        mask[len(mask)//2]=False
        _,valid=door_review.sum_repeats(a,right,mask,(0,9),(1,1))
        self.assertFalse(valid[len(mask)//2+1])

    def test_trial_limits(self):
        v=dict(manual_filters=dict(out1=[],out2=[],out3=[],out4=[]),manual_delays={})
        stage=dict(sub_samples=0,peq=[{},{}],doors={"out1":{"delay_samples":0,"peq":{"frequency_hz":1321,"q":2.8,"gain_db":-3}},"out2":{"delay_samples":9,"peq":{"frequency_hz":1585,"q":2.8,"gain_db":-3}}})
        hat_workflow.apply_door_trial(v,stage)
        self.assertEqual(v['manual_delays'],dict(out1=0,out2=9))
        self.assertEqual(v['manual_filters']['out3'],[])
        for key,x in [('delay_samples',25),('delay_samples',True),('gain_db',1),
                      ('frequency_hz',160),('q',float('nan'))]:
            trial=deepcopy(stage)
            output=trial['doors']['out2']
            (output if key=='delay_samples' else output['peq'])[key]=x
            with self.assertRaises(ValueError):
                hat_workflow.apply_door_trial(deepcopy(v),trial)

    def test_batch_reuses_one_snapshot(self):
        from unittest.mock import patch
        a=np.ones((2,len(core.GRID)),complex)
        mask=np.ones(len(core.GRID),bool)
        with patch.object(door_review,'unsmoothed',return_value=(a[0],mask)) as load:
            from pathlib import Path
            first,second=door_review.screen_batches(Path('mock'),np.zeros(len(core.GRID)),
                [([],[]),([],[])],workers=1)
            self.assertEqual(load.call_count,4)
            self.assertEqual(first,second)
            self.assertEqual(len(first),41)

    def test_door_phase_pair_preserves_limits(self):
        from unittest.mock import patch
        from script.raspi_drc.model import fingerprint
        from scipy.signal import freqz
        rows=[dict(id='out1',physical_channel=1),dict(id='out2',physical_channel=2)]
        def channel(native,channel):
            return native['pipeline'][channel-1]
        def response(native,channel_id):
            y=np.ones_like(core.GRID,dtype=complex)
            for name in channel(native,channel_id)['names'][:-1]:
                p=native['filters'][name]['parameters']
                y*=freqz([p['b0'],p['b1'],p['b2']],[1,p['a1'],p['a2']],worN=core.GRID,fs=core.FS)[1]
            return y
        native=dict(filters={'end':dict(type='Limiter')},
            pipeline=[dict(names=['end']) for _ in rows])
        manifest=dict(configuration_hash=fingerprint(native),common_safety_db=-20.,
            outputs=[dict(impulse_l1_bound=1.,predicted_peak_bound_dbfs=-20.) for _ in rows])
        pair=[(native,manifest),(deepcopy(native),deepcopy(manifest))]
        with patch.object(hat_workflow,'output_step',side_effect=lambda n,i:channel(n,i+1)), \
                patch('script.raspi_drc.measurement_model.electrical_response',side_effect=response), \
                patch.object(hat_workflow.combined,'match_playback_paths',side_effect=lambda p,**kw:p):
            trial=hat_workflow.door_phase_pair(pair,rows)
            self.assertEqual(pair[1][0],native)
            self.assertEqual(trial[0][0],native)
            for i in [1,2]:
                self.assertEqual(channel(trial[1][0],i)['names'][-1],'end')
                np.testing.assert_allclose(abs(response(trial[1][0],i)),1,atol=1e-9)
            native_bad=deepcopy(pair)
            native_bad[1][0]['filters']['end']['type']='Gain'
            with self.assertRaises(ValueError):
                hat_workflow.door_phase_pair(native_bad,rows)
