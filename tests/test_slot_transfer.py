"""Isolated slot transfer under a new output layout. No live DSP writes."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from script.raspi_drc import camilla, combined, hat_profile as hp, model, slot_transfer as st, web_design


class ValidateOnly:
    def validate_config(self, native):
        return native

    def close(self):
        pass


class TransferTest(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.root=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for mod,name,value in ((hp,'RUNS_DIR',self.root),(hp,'CONFIG_DIR',self.root),
                               (web_design,'ROOT',self.root/'web_design')):
            stack.enter_context(patch.object(mod,name,value))
        self.cfg=model.load()
        stack.enter_context(patch.object(st,'load',return_value=self.cfg))
        device=self.cfg['hat_workflow']['playback_device']
        self.cfg['source']='rca'
        native,m=combined.unity_playback(*camilla.protected_preview(self.cfg,device,device,
            filters={'out1':[dict(type='PK',frequency_hz=1000,gain_db=-2,q=1)]}))
        folder=self.root/'hat_measurement'/('a'*32)
        folder.mkdir(parents=True)
        model.atomic_json(folder/'manifest.json',m)
        model.atomic_json(folder/'candidate.json',native)
        entry=hp.snapshot_entry(folder,'test',self.cfg,ValidateOnly)
        slots=hp.slots()
        slots['1']=entry
        model.atomic_json(self.root/'hardware_check/filter_slots.json',slots)
        self.revision=model.fingerprint(slots)
        self.content=st.transfer(dict(action='export',revision=self.revision,slot=1),ValidateOnly)['content']
        self.preview=st.transfer(dict(action='preview',revision=self.revision,content=self.content))
        self.body=dict(action='import',confirmed=True,revision=self.revision,slot=2,
            profile=self.preview['profile'],settings=self.preview['settings'],content=self.content,
            mapping={r['id']:r['id'] for r in model.active_outputs(self.cfg)})

    def test_roundtrip_no_playback_and_stale_overwrite(self):
        self.assertNotIn('devices',self.content)
        st.transfer(self.body,ValidateOnly)
        self.assertFalse(hp.startup_path().exists())
        self.assertEqual(st.export_profile(self.cfg,2)['content'],self.content)
        with self.assertRaises(ValueError):
            st.transfer(self.body,ValidateOnly)
        old=hp.slots()['2']
        st.transfer(dict(self.body,revision=model.fingerprint(hp.slots())),ValidateOnly)
        self.assertEqual(hp.read(web_design.ROOT/'backups'/(model.fingerprint(old)+'.json')),old)

    def test_remap_with_local_protection(self):
        c=deepcopy(self.cfg)
        row=c['outputs'][0]
        row.update(id='new-driver',model='local',cap_dbfs=-5)
        d=st.decode(self.content,c)
        native,m=st.compile_profile(c,d,{'new-driver':'out1',**{k:k for k in self.body['mapping'] if k!='out1'}})
        hp.check_slot_path(c,m,native)
        self.assertEqual(m['outputs'][0]['cap_dbfs'],-5)
        self.assertEqual(m['outputs'][0]['peq'][0]['gain_db'],-2)

    def test_tamper_gain_and_missing_confirmation(self):
        for body in (dict(self.body,confirmed=False),dict(self.body,settings='bad'),dict(self.body,slot=True),
                     dict(self.body,content=self.content.replace('test','altered')),dict(self.body,mapping={})):
            with self.assertRaises(ValueError):
                st.transfer(body,ValidateOnly)
        data=json.loads(self.content)['profile']
        data['outputs']['out1']['peq'][0]['gain_db']=10
        with self.assertRaises(ValueError):
            st.compile_profile(self.cfg,data,self.body['mapping'])
        for coeff in ([2,0,0,0,0],[1,0,0,0,1],[float('nan'),0,0,0,0]):
            with self.assertRaises(ValueError):
                st.biquad(coeff,False)
        self.assertEqual(model.fingerprint(hp.slots()),self.revision)

    def test_api_large_file_limit_is_local_to_transfer(self):
        from io import BytesIO
        from threading import Lock
        from types import SimpleNamespace
        from unittest.mock import Mock
        from script.raspi_drc.server import Handler
        for path,expected in [('/api/hat/slot-transfer',200),('/api/hat/slot-save',400)]:
            handler=Handler.__new__(Handler)
            origin='http://127.0.0.1:8765'
            handler.allowed_origin=Mock(return_value=origin)
            payload=json.dumps(dict(self.body,action='preview',content=self.content+' '*40000)).encode()
            handler.headers={'Origin':origin,'Content-Type':'application/json','Content-Length':str(len(payload))}
            handler.rfile=BytesIO(payload)
            handler.path=path
            handler.server=SimpleNamespace(lock=Lock(),job=None)
            handler.json=Mock()
            handler.do_POST()
            args=handler.json.call_args.args
            self.assertEqual(args[1] if len(args)>1 else 200,expected)
