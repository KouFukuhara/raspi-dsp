import unittest
from unittest.mock import patch
import numpy as np
from script.raspi_drc import four_branch as branch
from script.raspi_drc.numerics import core


class BranchTest(unittest.TestCase):
    def setUp(self):
        self.ids = list('abcd')
        self.cfg = dict(source='rca', sample_rate=48000, hat_workflow=dict(playback_device='mock'),
                        outputs=[dict(id=i,crossover=[dict(frequency_hz=95)]) for i in self.ids])
        self.data = {i:{} for i in self.ids}
        for key,mode in zip(self.ids,['iir','fir','hybrid']):
            self.data[key][mode] = dict(training_eligible=True, eligible=True,
                training_improvement_db=1., validation_improvement_db=.8,
                filters=[] if mode=='fir' else [dict(frequency_hz=500,gain_db=-2,q=1)],
                fir=None if mode=='iir' else [1.,0.])

    def run_search(self):
        with patch.object(branch,'protected_preview',return_value=(None,dict(configuration_hash='hash'))), \
                patch.object(branch,'filter_response',return_value=np.ones(len(core.GRID))):
            return branch.search(self.cfg,self.ids,['center'],self.data,{})

    def test_mixed(self):
        result = self.run_search()
        self.assertTrue(result['eligible'])
        self.assertEqual(result['combinations'],8)
        self.assertEqual(result['branch_modes'],dict(a='iir',b='fir',c='hybrid',d='off'))
        self.assertEqual(set(result['firs']),{'b','c'})
        self.assertEqual(result['verified_groups'],0)

    def test_frozen_winner(self):
        self.data['a']['iir']['eligible']=False
        self.assertFalse(self.run_search()['eligible'])
        del self.data['a']
        with self.assertRaises(ValueError):
            self.run_search()

    @patch.object(core,'target',return_value=np.zeros(len(core.GRID)))
    def test_coherent_cancellation(self,_):
        n=len(core.GRID)
        valid=np.ones(n,bool)
        item=dict(active=[0,2],transfer=np.ones((4,2,n),complex),electrical=np.ones((2,n)),
                  predicted=np.full((2,n),2.),measured=np.zeros((2,n)),valid=valid,
                  phase_verified=valid,independent_phase_verified=True)
        source={('center','left'):item}
        groups=branch.group_data(self.cfg,source,['center'])
        h=np.ones((4,n),complex)
        self.assertEqual(branch.score_groups(groups,h)[0]['gain_db'],0.)
        h[2]*=-1
        self.assertIsNone(branch.score_groups(groups,h))
        item['independent_phase_verified']=False
        self.assertFalse(branch.group_data(self.cfg,source,['center']))

    @patch('script.raspi_drc.measurement.output_plan')
    def test_limits(self,plan):
        plan.return_value=[dict(id=i,measurement_max_dbfs=-5) for i in self.ids]
        self.cfg.update(measurement=dict(repeats=2))
        self.cfg['hat_workflow']['combined_measurement_groups']=['left','right','all']
        options=dict(virtual_design=True,compare_filters=True,diagnostic_optimization=True,
            timing=True,fir=True,fixed_crossover_plan=dict(high_outputs=['a','b'],low_outputs=['c','d'],trials=[{}]))
        branch.validate_request(self.cfg,options)
        plan.return_value[2]['measurement_max_dbfs']=-4
        with self.assertRaises(ValueError):
            branch.validate_request(self.cfg,options)

    def test_diagnostic_reserve_and_tones(self):
        d=dict(maximum_thd_percent=5,minimum_tone_snr_db=25,frequencies_hz=[50,63,80,100,125])
        self.assertEqual(branch.diagnostic_snr(d),31)
        adjusted=branch.diagnostic_tones(d)
        self.assertEqual(adjusted['frequencies_hz'],[50,68,80,107,125])
        self.assertEqual(d['frequencies_hz'],[50,63,80,100,125])
        self.assertEqual(adjusted['maximum_thd_percent'],5)
        self.assertEqual(branch.diagnostic_tones(dict(d,frequencies_hz=[63,68]))['frequencies_hz'],[63,68])
