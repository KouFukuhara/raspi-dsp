"""Offline guard checks for repeat, time and coverage decisions."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch, Mock
import numpy as np

from script.raspi_drc import collection_quality as cq, development_baseline as dev, diagnostics, hat_workflow as hat
from script.raspi_drc.numerics import core
from importlib import import_module
configuration=import_module((__package__+'.' if __package__ else '')+'test_development_baseline').configuration


class CollectionTest(unittest.TestCase):
    def test_coverage_beyond_fixed_cross(self):
        cfg=configuration()
        self.assertTrue(dev.plan(cfg)['unsupported_ranges_hz'])
        f=core.GRID
        paths=('left','right','all')
        mask=cq.required_band(cfg)
        self.assertTrue(mask[np.argmin(abs(f-55))] and mask[np.argmin(abs(f-115))])
        measured=dict(paths={name:dict(frequency_hz=f.tolist()) for name in paths})
        coherent={('p',name):dict(valid=mask,phase_verified=mask.copy(),independent_phase_verified=True) for name in paths}
        coherent['p','left']['phase_verified'][f<60]=False
        status=cq.gaps(cfg,coherent,measured,'p')
        self.assertGreaterEqual(status['anchor_bins'],24)
        self.assertTrue(status['missing_ranges_hz']['left']['phase'])
        self.assertFalse(status['missing_ranges_hz']['all']['phase'])
        self.assertFalse(status['missing_ranges_hz']['left']['amplitude'])

    def test_supplement_retains_first_recording(self):
        cfg=configuration()
        cfg['quality']['check_post_noise']=True
        phase=cq.required_band(cfg)
        j=np.argmin(abs(core.GRID-80))
        phase[j]=False
        archive=dict(band_snr_db=np.full(len(phase),40.),band_snr_threshold_db=25.)
        retry=Mock(return_value=True)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            stem=root/'phase-A-2'
            stem.with_suffix('.npz').write_bytes(b'first')
            args=(cfg,stem,archive,phase,retry,'独立位相','left',2)
            self.assertFalse(hat.supplement_phase(*args))
            retry.assert_not_called()
            archive['band_snr_db'][j]=19
            self.assertTrue(hat.supplement_phase(*args))
            retry.assert_called_once()
            self.assertEqual((root/'low-snr/phase-A-2/phase-A-2.npz').read_bytes(),b'first')

    def test_thd_only_retests_confirmed_low_snr(self):
        low=dict(frequency_hz=100,valid=False,path_confirmed=True,reason='歪み測定の基本波SNR不足')
        ok=dict(frequency_hz=100,valid=True,path_confirmed=True)
        def measure():
            return diagnostics.thd_measurement(None,dict(measurement_hz=[60,160]),-45,dict(frequencies_hz=[100]),
                {},None,Path('/unused'),None,None,retry_tone=lambda *args:True)
        with patch.object(diagnostics,'tone_result',side_effect=[low,ok]) as tone:
            self.assertTrue(measure()[0]['retried'])
            self.assertEqual([call.args[3] for call in tone.call_args_list],[-45,-45])
            self.assertNotEqual(tone.call_args_list[0].args[7],tone.call_args_list[1].args[7])
        for change in (dict(path_confirmed=False),dict(reason='歪み測定の定常性不足')):
            with patch.object(diagnostics,'tone_result',return_value=dict(low,**change)) as tone:
                self.assertFalse(measure()[0]['valid'])
                tone.assert_called_once()

    def test_diagnostic_budget_and_movement(self):
        plan=dev.plan(configuration())
        self.assertEqual(plan['estimated_with_moves_seconds'],plan['estimated_seconds']+2*plan['move_reserve_seconds'])
        self.assertFalse(cq.retry_room(plan,1000,100,(100,90),2,12))
        self.assertFalse(cq.retry_room(plan,101,1000,(100,90),2,12))
        self.assertTrue(cq.retry_room(plan,200,1000,(100,90),2,12))
        self.assertTrue(cq.forecast(plan,1,10,1800)['at_risk'])
