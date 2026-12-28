import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from script.raspi_drc import hat_profile as hp


class ManualSlotTest(unittest.TestCase):
    def test_unpinned_uses_measured_checks(self):
        with patch.object(hp, 'measured_candidate', return_value='checked') as check:
            self.assertEqual(hp.slot_candidate('folder', {}, {}), 'checked')
            check.assert_called_once_with('folder', {})

    def test_snapshot_bound_to_candidate_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(hp, 'RUNS_DIR', Path(tmp)):
            folder = Path(tmp)/'preset'
            folder.mkdir()
            pin = Path(tmp)/'hardware_check'/'manual_slots'/'preset.json'
            pin.parent.mkdir(parents=True)
            candidate = {'title':'test'}
            manifest = dict(configuration_hash=hp.fingerprint(candidate), settings_hash=hp.fingerprint({}))
            report = dict(manual_design=True, provisional=True, registered_by_user=True,
                          complete=False, simulated=False, confirmation_measurement_skipped=True,
                          settings_hash=hp.fingerprint({}), configuration_hash='normalized')
            entry = dict(id='preset', manual_snapshot=True, configuration_hash='normalized')
            for name, value in [('report',report),('manifest',manifest),('candidate',candidate)]:
                hp.atomic_json(folder/(name+'.json'),value)
            with self.assertRaises(OSError):
                hp.slot_candidate(folder,entry,{})
            hp.atomic_json(pin,dict(entry, settings_hash=hp.fingerprint({}), report_hash=hp.fingerprint(report),
                                    manifest_hash=hp.fingerprint(manifest),candidate_hash=hp.fingerprint(candidate)))
            with patch.object(hp,'registered_caps') as caps:
                self.assertEqual(hp.slot_candidate(folder,entry,{}),(report,candidate))
                caps.assert_called_once_with({},manifest)
            report.update(confirmation_measurement_skipped=False,center_verified=True)
            hp.atomic_json(folder/'report.json',report)
            with patch.object(hp,'registered_caps'):
                self.assertEqual(hp.slot_candidate(folder,entry,{'changed':True}),(report,candidate))
            hp.atomic_json(folder/'candidate.json',{})
            with self.assertRaises(ValueError):
                hp.slot_candidate(folder,entry,{})

    def test_comparison_inputs_are_isolated(self):
        from script.raspi_drc import model, camilla, combined
        config=model.load()
        playback=config['hat_workflow']['playback_device']
        comparison=dict(config,source='rca',input_channels=[3,4])
        native,manifest=combined.unity_playback(*camilla.protected_preview(comparison,playback,playback))
        config=dict(config,source='rca',input_channels=[1,2])
        with self.assertRaises(ValueError):
            hp.check_slot_path(config,manifest,native)
        manifest['comparison_inputs']=[3,4]
        hp.check_slot_path(config,manifest,native)
        for changed in (dict(source='airplay'),dict(input_channels=[3,4])):
            with self.assertRaises(ValueError):
                hp.check_slot_path(dict(config,**changed),manifest,native)
        native['mixers']['routing']['mapping'][0]['sources'][0]['channel']=0
        with self.assertRaises(ValueError):
            hp.check_slot_path(config,manifest,native)
