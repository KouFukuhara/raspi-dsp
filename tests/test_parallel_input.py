import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from script.raspi_drc import camilla, combined, hat_profile, model, parallel_input, server
from script.raspi_drc.measurement_model import render_linear


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.cfg=model.load()
        self.cfg['source']='rca'
        self.device=self.cfg['hat_workflow']['playback_device']
        self.main=combined.unity_playback(*camilla.protected_preview(self.cfg,self.device,self.device,
            filters={'out1':[dict(type='PK',frequency_hz=1000,gain_db=-2,q=1)]}, delays={'out1':12}))
        self.pair=parallel_input.playback(self.cfg,*self.main)

    def test_reference_is_separate_and_reversible(self):
        n,m=self.pair
        self.assertEqual(parallel_input.primary(n,m),self.main)
        hat_profile.check_slot_path(self.cfg,m,n)
        x=np.zeros((8192,8));x[0,:2]=.1
        np.testing.assert_allclose(render_linear(n,x),render_linear(self.main[0],x))
        x[0,:2]=0
        x[0,2]=.1
        y=render_linear(n,x)
        self.assertTrue(np.any(y[:,0]) and np.any(y[:,2]))
        self.assertFalse(np.any(y[:,[1,3,4,5,6,7]]))
        self.assertNotEqual(y[0,0],0)
        for k in ('comparison_sum','routing'):
            bad=deepcopy(n)
            bad['mixers'][k]['mapping'][0]['sources'][0]['gain']=2
            with self.assertRaises(ValueError):
                hat_profile.check_slot_path(self.cfg,m,bad)
        bad=deepcopy(n);bad['pipeline'].pop()
        with self.assertRaises(ValueError):
            hat_profile.check_slot_path(self.cfg,m,bad)

    def test_routes_and_source_exclusion(self):
        n,m=self.pair
        with patch.object(server,'Camilla') as client:
            client.return_value.command.side_effect=lambda cmd:dict(GetConfigJson=json.dumps(n),
                GetState='Running',GetMute=True,GetVolume=-60,GetClippedSamples=0,
                GetPlaybackSignalPeak=[-1000]*8,GetCaptureSignalPeak=[-1000]*8)[cmd]
            live=server.live_dsp()
            self.assertEqual(live['comparison_inputs'],[3,4])
            self.assertEqual(len(live['output_routes']),8)
            self.assertEqual([[s['channel']+1 for s in row['sources']]for row in live['output_routes']],
                             [[1,3],[2,4],[1,3],[2,4],[],[],[],[]])
        self.assertIsNone(parallel_input.profile(dict(self.cfg,source='airplay'),m))
        self.assertIsNone(parallel_input.profile(self.cfg,dict(m,source='measurement')))
        with self.assertRaises(ValueError):
            parallel_input.profile(dict(self.cfg,input_channels=[1,3]),m)
