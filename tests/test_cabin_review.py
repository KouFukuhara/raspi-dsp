import unittest
import tempfile
from pathlib import Path
import numpy as np

from script.raspi_drc.cabin_review import phase_pair,review_phase
from script.raspi_drc.numerics import core


class CabinTest(unittest.TestCase):
    def test_wrap_invalid_and_disagreement(self):
        phase=np.array([[179,0,45,1],[-179,20,50,1]])
        h=np.ones((2,len(core.GRID)),complex)
        h[:,:4]=np.exp(1j*np.deg2rad(phase))
        v=np.ones(h.shape,bool)
        v[0,2]=False
        db=np.zeros(h.shape)
        db[0,3]=2
        valid,angle,delta=phase_pair(h,v,db,1.5)
        self.assertAlmostEqual(abs(angle[0]),180)
        self.assertAlmostEqual(delta[0],2)
        self.assertTrue(valid[0])
        self.assertTrue(np.isnan(angle[1:4]).all())

    def test_retry_only_incomplete(self):
        config=dict(outputs=[dict(id=k,enabled=True,muted=False) for k in ('l','r')],
                    quality=dict(band_snr_db=15,repeat_rms_db=1.5))
        opts=dict(fixed_crossover_plan=dict(trials=[dict(frequency_hz=80)],evaluation_octaves=.25),
                  reference_output='l')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'l').mkdir()
            f=core.GRID
            for i in (1,2):
                np.savez(root/'l'/f'A-{i}.npz',frequency=f,reference_id='l',
                         sample_rate=core.FS,phase_reference='common_reference',
                         timing_uncertainty_samples=.5,valid=f>0,phase_valid=f>0,
                         transfer_real=f*0+1,transfer_imag=f*0,magnitude=f*0,band_snr_db=f*0+25)
            result=review_phase(root,config,opts)
            self.assertEqual(result['retry_targets'],['r'])
            self.assertFalse(result['independent_phase_verified'])
            opts['reference_output']='r'
            with self.assertRaises(ValueError):
                review_phase(root,config,opts)

    def test_bass_identity_requires_matching_arrival(self):
        from script.raspi_drc.usb_level_check import bass_identity
        ref=core.sweep(30,160,1,-40,.15)
        y=np.pad(ref,(core.FS,core.FS*3))
        self.assertTrue(bass_identity(y,ref,core.FS,30,160)['confirmed'])
        self.assertFalse(bass_identity(y,ref,core.FS+500,30,160)['confirmed'])
        self.assertFalse(bass_identity(np.zeros_like(y),ref,core.FS,30,160)['confirmed'])
