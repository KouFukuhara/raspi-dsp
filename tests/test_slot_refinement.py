"""Safety vetoes, repeat separation and reference pinning. No hardware access."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from script.raspi_drc import hat_profile as hp, model, slot_refinement as r, spatial, web_design as web


class RefinementTest(unittest.TestCase):
    def setUp(self):
        self.p = hp.read(spatial.POLICY)
        self.limits = r.settings()
        self.low = np.array([70,80,90,95,100,120])
        self.base = (np.ones(5),np.ones(7),np.zeros((3,6)))
        self.trial = (.9*np.ones(5),.9*np.ones(7),np.zeros((3,6)))

    def verdict(self):
        return r.assess(self.base,self.trial,self.low,95,self.p,self.limits)['reason']

    def test_bass_and_session_vetoes(self):
        self.assertIsNone(self.verdict())
        for j in range(7):
            self.trial[1][j] = 1.001
            self.assertIsNotNone(self.verdict())
            self.trial[1][j] = .9
        for j in range(3):
            bass=self.trial[2][j]
            bass[0]=.51
            self.assertEqual(self.verdict(),'低域の局所変化')
            bass[:4]=.12
            self.assertEqual(self.verdict(),'低域量の変化')
            bass[:]=0
            bass[3]=-.11
            self.assertEqual(self.verdict(),'クロス付近の谷が悪化')
            bass[:]=0
        self.trial[0][1]=1.2
        self.assertIsNotNone(self.verdict())
        self.trial[0][1]=np.nan
        with self.assertRaises(ValueError):
            self.verdict()

    def test_band_gaps_and_unused_repeat(self):
        mask=(r.F>400)&(r.F<1400)
        mask[(r.F>720)&(r.F<900)]=False
        data=dict(mask=mask,relative=np.full((2,2,len(r.F)),np.exp(.2j)))
        data['relative'][:,1]=np.nan
        h=np.ones((4,len(r.F)),complex)
        curves=list(r.phase_curves(data,h,self.limits,'quick'))
        self.assertTrue(curves)
        for _,_,curve in curves:
            self.assertTrue(np.isfinite(curve).all())
            self.assertFalse(curve[~mask].any())
            self.assertGreater(abs(curve).max(),0)
        data['mask'][:]=False
        with self.assertRaises(ValueError):
            list(r.phase_curves(data,h,self.limits,'quick'))

    def test_holdout_rejection_keeps_original(self):
        cfg=model.load()
        profile={'outputs':{'x':{'delay':0}}}
        h=np.ones((4,len(r.F)),complex)
        req=dict(reference={},spatial='index',quality='quick',target=cfg['target_points'])
        winner=({'sub_samples':0},{},h)
        data={'lmask':(r.F>=68)&(r.F<=135)}
        def metrics(score):
            return (np.full(5,score),np.ones(7),np.zeros((3,data['lmask'].sum())))
        with patch.object(r,'baseline',return_value=({},profile,[dict(id='x',route=[1,0])],95)), \
                patch.object(r,'search',return_value=(winner,dict(limits=self.limits))) as search, \
                patch.object(spatial,'response',return_value=h),patch.object(spatial,'catalog'), \
                patch.object(r.slot_transfer,'compile_profile',return_value=({},{})), \
                patch.object(spatial,'metrics',side_effect=[metrics(1),metrics(.9),metrics(1),metrics(2)]) as score:
            result,summary=r.design(cfg,req,data,lambda *_:None)
        self.assertIsNone(result)
        self.assertEqual(summary['timing_result'],'holdout')
        self.assertEqual([call.args[3] for call in score.call_args_list],[0,0,1,1])
        search.assert_called_once()

    def test_source_substitution_is_offline_only(self):
        cfg=model.load()
        original=deepcopy(cfg)
        saved=dict(cfg,source='airplay' if cfg['source']=='rca' else 'rca')
        with patch.object(spatial,'catalog',side_effect=lambda c:c==saved):
            self.assertEqual(r.design_config(cfg),saved)
            changed=dict(cfg,input_channels=[6,7])
            self.assertEqual(r.design_config(changed),changed)
        self.assertEqual(cfg,original)

    def test_reference_slot_protected_even_on_history_restore(self):
        cfg=model.load()
        ref=dict(slot=1,entry_hash='old')
        with tempfile.TemporaryDirectory() as tmp,patch.object(hp,'RUNS_DIR',Path(tmp)), \
                patch.object(web,'ROOT',Path(tmp)/'web_design'),patch.object(web,'RUNS_DIR',Path(tmp)):
            folder=web.ROOT/('a'*32)
            request=dict(reference=ref,id='b'*32,revision=model.fingerprint(cfg))
            files=dict(candidate={},manifest={},report=dict(reference=ref))
            for key,value in files.items():
                web.write(folder/(key+'.json'),value)
            web.write(folder/'request.json',request)
            web.write(folder/'status.json',dict(verified=True,hash=web.digest(files),stage='verified'))
            self.assertFalse(web.status(SimpleNamespace(job_kind=None))['compatible'])
            with self.assertRaisesRegex(ValueError,'上書き'):
                web.archive_command(dict(action='restore',id=folder.name,slot=1,
                                         confirmed=True,revision=web.digest(hp.slots())))
            with self.assertRaisesRegex(ValueError,'基準スロット'):
                web.register(folder,2,web.digest(hp.slots()))
            self.assertFalse(any(hp.slots().values()))
