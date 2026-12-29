"""No user slots or live DSP calls, including failure and recovery paths."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from script.raspi_drc import camilla, combined, hat_profile as hp, model, parallel_input
from script.raspi_drc import web_design as design
from test_hat_workflow import FakeCamilla


class WebDesignTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for module, name, value in ((hp, 'RUNS_DIR', root), (hp, 'CONFIG_DIR', root),
                                    (design, 'RUNS_DIR', root), (design, 'ROOT', root/'web_design')):
            stack.enter_context(patch.object(module, name, value))
        self.cfg = model.load()
        self.cfg['source'] = 'rca'
        stack.enter_context(patch.object(model, 'load', return_value=self.cfg))
        device = self.cfg['hat_workflow']['playback_device']
        self.fake = FakeCamilla(camilla.muted_preview(self.cfg, device, device))
        stack.enter_context(patch.object(hp, 'CamillaControl', return_value=self.fake))
        stack.enter_context(patch.object(hp, 'check_configuration'))
        self.boot = hp.startup_path()
        design.write(self.boot, self.fake.config)
        n, m = combined.unity_playback(*camilla.protected_preview(self.cfg, device, device,
            filters={'out1':[dict(type='PK', frequency_hz=1000, gain_db=-2, q=1)]}))
        self.native, manifest = parallel_input.playback(self.cfg, n, m)
        self.folder = design.ROOT/('b'*32)
        self.folder.mkdir(parents=True)
        files = dict(candidate=self.native, manifest=manifest, report=dict(provisional=True))
        for key, data in files.items():
            design.write(self.folder/(key+'.json'), data)
        design.write(self.folder/'request.json', dict(revision=design.digest(self.cfg), id='a'*32))
        design.write(self.folder/'status.json', dict(verified=True, hash=design.digest(files)))
        self.server = SimpleNamespace(job_kind=None)
        self.body = dict(action='register', confirmed=True, slot=1, id=self.folder.name,
                         revision=design.digest(hp.slots()))

    def test_registration_is_separate_from_muted_recall(self):
        old = design.read(self.boot)
        result = design.command(self.server, self.body)
        self.assertEqual(result['entry'], hp.slots()['1']['id'])
        self.assertEqual(design.read(self.boot), old)
        self.assertEqual(self.fake.config, old)
        apply = dict(self.body, action='apply', entry=result['entry'])
        self.fake.muted = False
        with self.assertRaises(ValueError):
            design.command(self.server, apply)
        self.assertEqual(self.fake.config, old)
        self.fake.muted = True
        design.command(self.server, apply)
        self.assertTrue(self.fake.muted)
        self.assertEqual(self.fake.config, self.native)
        self.assertEqual(design.read(self.boot), self.native)

    def test_confirmation_stale_slot_and_tampering(self):
        for change in (dict(confirmed=False), dict(revision='stale'), dict(slot=True), dict(id='../bad')):
            with self.assertRaises(ValueError):
                design.command(self.server, dict(self.body, **change))
        design.write(self.folder/'candidate.json', {})
        with self.assertRaises(ValueError):
            design.command(self.server, self.body)
        self.assertFalse(any(hp.slots().values()))

    def test_interrupted_job_cannot_be_registered(self):
        design.write(self.folder/'status.json', dict(stage='設計中'))
        self.assertTrue(design.status(self.server)['failed'])
        with self.assertRaises(ValueError):
            design.command(self.server, self.body)

    def test_missing_verification_and_changed_registration(self):
        self.assertRaises(ValueError, design.line_recordings)
        result = design.command(self.server, self.body)
        slots = hp.slots()
        slots['1'] = None
        design.write(design.RUNS_DIR/'hardware_check/filter_slots.json', slots)
        self.assertNotIn('entry', design.status(self.server))
        with self.assertRaises(ValueError):
            design.command(self.server, dict(self.body, action='apply', entry=result['entry']))

    def test_history_metadata_only_and_restore(self):
        original = self.fake.config
        folder = self.folder
        design.write(folder/'status.json',dict(design.read(folder/'status.json'),stage='検証済み'))
        with patch.object(design.spatial,'catalog',return_value=None):
            self.assertEqual(design.library()['designs'][0]['source'],'a'*32)
            star = dict(self.body,action='favorite',value=True)
            self.assertTrue(design.archive_command(star)['designs'][0]['favorite'])
            self.assertFalse(design.archive_command(dict(star,value=False))['designs'][0]['favorite'])
            for k in ('../test','0'*31,None):
                with self.assertRaises(ValueError):
                    design.archive_detail(k)
            restore = dict(self.body,action='restore')
            data = design.archive_command(restore)
            self.assertIn('1',data['occupied'])
            self.assertRaises(ValueError,design.archive_command,restore)
            self.assertRaises(ValueError,design.archive_command,dict(restore,confirmed=False))
            rename = dict(self.body,revision=data['revision'],action='rename',name='テスト')
            data = design.archive_command(rename)
            self.assertEqual(data['slots']['1'],'テスト')
            copy = dict(self.body,revision=data['revision'],action='copy',destination=2)
            data = design.archive_command(copy)
            self.assertEqual(data['slots']['2'],'テスト')
            clear = dict(self.body,revision=data['revision'],action='clear')
            data = design.archive_command(clear)
            self.assertNotIn('1',data['occupied'])
            backup = dict(self.body,revision=data['revision'],action='backup',id=data['backups'][0]['id'])
            with patch.object(camilla,'check_configuration'):
                data = design.archive_command(backup)
            self.assertIn('1',data['occupied'])
        self.assertEqual(self.fake.config,original)
        self.assertEqual(design.read(self.boot),original)

    def test_saved_quality_and_target_ids(self):
        from script.raspi_drc.server import hat_design_options
        opts = hat_design_options(self.cfg)
        (hp.RUNS_DIR/'hat_measurement'/self.body['id']).mkdir(parents=True)
        job = dict(self.body,action='start',quality='deep',revision=design.digest(self.cfg),
                   target_revision=opts['revision'],targets=['standard'])
        with patch.object(design.subprocess,'Popen') as spawn:
            spawn.return_value.poll.return_value = None
            self.assertRaises(ValueError,design.command,self.server,dict(job,quality='wrong'))
            state = design.command(self.server,job)
            self.assertEqual(state['targets'],['standard'])
            self.assertEqual(state['quality'],'deep')
            self.assertTrue(state['running'])
