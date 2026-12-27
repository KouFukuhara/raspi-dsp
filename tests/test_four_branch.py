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

    def phase_source(self):
        self.cfg['target_points']=[[20,0],[20000,0]]
        self.cfg['hat_workflow']['advanced']=dict(timing_max_ms=4)
        n=len(core.GRID)
        values={}
        for name,active in [('left',[0,2]),('right',[1,3]),('all',[0,1,2,3])]:
            values['center',name]=dict(active=active,transfer=np.ones((4,2,n),complex),
              electrical=np.ones((len(active),n)),predicted=np.full((2,n),float(len(active))),
              measured=np.zeros((2,n)),valid=np.ones(n,bool),phase_verified=np.ones(n,bool),
              independent_phase_verified=True)
        return values

    @patch.object(branch,'protected_preview',return_value=(None,dict(configuration_hash='hash')))
    def test_latency_matched_phase_candidates(self,preview):
        data={k:{} for k in self.ids}
        for key,kind in [('a','fir_linear'),('c','fir_mixed')]:
            data[key][kind]=dict(self.data['b']['fir'],fir=np.eye(1,256,127)[0].tolist())
        source=self.phase_source()
        result=branch.search(self.cfg,self.ids,['center'],data,source)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['delays'],dict(a=0,b=127,c=0,d=127))
        self.assertTrue(result['timing_verification_required'])
        self.assertEqual(result['polarities'],dict.fromkeys(self.ids,1))
        self.assertNotIn('polarity',self.cfg['outputs'][0])
        source['center','left']['phase_verified'][abs(core.GRID-95).argmin()]=False
        self.assertFalse(branch.search(self.cfg,self.ids,['center'],data,source)['eligible'])
        self.cfg['hat_workflow']['advanced']['timing_max_ms']=1
        source['center','left']['phase_verified'][:]=True
        self.assertFalse(branch.search(self.cfg,self.ids,['center'],data,source)['eligible'])

    def test_joint_holdout_rejects_unrepeatable_alignment(self):
        source=self.phase_source()
        n=len(core.GRID)
        # A 180-degree error on one recording alone cannot justify deployment.
        for item in source.values():
            item['transfer'][2,1,:]=-1.5
            item['predicted']=item['transfer'][item['active']].sum(axis=0)
        groups=branch.group_data(self.cfg,source,['center'])
        h=np.ones((4,n),complex)
        h[2]=.9
        self.assertIsNotNone(branch.score_groups(groups,h))
        self.assertIsNone(branch.score_groups(groups,h,test=True))

    def test_polarity_configuration_keeps_original(self):
        result=branch.timed_config(self.cfg,{'c':-1})
        self.assertEqual(result['outputs'][2]['polarity'],-1)
        self.assertNotIn('polarity',result['outputs'][1])
        self.assertNotIn('polarity',self.cfg['outputs'][2])

    def test_broad_reference_with_narrow_diagnostic_window(self):
        from types import SimpleNamespace
        from script.raspi_drc import virtual_design as vd
        f=core.GRID
        region=(f>400)&(f<700)
        training=region.astype(float)*4
        model=SimpleNamespace(magnitude=np.array([[[training,training]]]),
                              valid=np.ones((1,1,2,len(f)),bool))
        row=dict(id='a',enabled=True,muted=False,correction_hz=[100,5000])
        self.cfg.update(outputs=[row],target_points=[[20,0],[20000,0]],quality=dict(improvement_db=.35),
             peq=dict(q_values=[2.8],max_filter_cut_db=3,max_total_cut_db=5,max_filters=2,min_improvement_db=.2))
        with patch.object(vd.advanced,'hybrid_candidates',return_value=[]), \
             patch.object(vd.advanced,'select_fir_length',return_value=(None,{})):
            def trial(broad):
                return vd._fit_output(self.cfg,row,model,0,region,broad_anchor=broad)['iir']
            self.assertFalse(trial(False)['eligible'])
            fit=trial(True)
            self.assertTrue(fit['eligible'])
            self.assertEqual(fit['reference_db'],[0])
            self.assertTrue(all(400<item['frequency_hz']<700 for item in fit['filters']))
            model.magnitude[0,0,1,:]=0
            self.assertFalse(trial(True)['eligible'])
            self.assertEqual(trial(True)['filters'],fit['filters'])

    def test_guard_prevents_cuts_in_nearby_dip(self):
        band=(core.GRID>400)&(core.GRID<700)
        err=np.where(band,4.,-5.)[None,:]
        cfg=dict(peq=dict(q_values=[.5],max_filter_cut_db=3,max_total_cut_db=5,
                          max_filters=2,min_improvement_db=.7))
        self.assertTrue(core.fit_peq(err,band,cfg)[0])
        self.assertFalse(core.fit_peq(err,band,cfg,guard_band=np.ones_like(band))[0])

    def test_resume_requires_time_stop_and_same_conditions(self):
        o=dict(independent_outputs=True,layout='single',position='center',snr_mode='quiet',microphone_orientation_deg=90)
        rows=[dict(id=i,diagnostics=dict(A=dict(accepted=True))) for i in self.ids]
        p=dict(options=dict(o,electrical_diagnostics=True),snr_mode='quiet',
               initial_positions=[dict(position='center',outputs=rows)],feedback_transaction=dict(state='restored'))
        new=dict(o,retry_from='f'*32,same_conditions_confirmed=True)
        def valid(reason='測定時間上限',**updates):
            return branch.resumable_baseline(p,dict(new,**updates),reason)
        self.assertTrue(valid())
        self.assertFalse(valid(same_conditions_confirmed=False))
        self.assertFalse(valid(microphone_orientation_deg=0))
        self.assertFalse(valid('暗騒音が変動'))
        self.assertFalse(valid('停止要求'))
        p['skipped_baselines']=[dict(output='combined-all')]
        self.assertTrue(valid('マイク入力上限超過'))
        p['skipped_baselines']=[dict(output='out1')]
        self.assertFalse(valid('マイク入力上限超過'))
        p.pop('skipped_baselines')
        rows.pop()
        self.assertFalse(valid())

    def test_tone_marker_rematch_requires_matching_waveforms(self):
        from script.raspi_drc import diagnostics as dg
        d=dict(tone_seconds=1.)
        row=dict(measurement_hz=[500,2000])
        x,m,t1,t2=dg.tone_signal(row,107,-28,d)
        def check(signal):
            return dg.aligned_tone(signal,m,t1,t2,d,dict(drift_ppm=100),audit=audit)
        audit={}
        # Two almost equal opposite lobes, 19 samples apart, swap maxima.
        signal=x.copy()
        for t,g in ((t1,.97),(t2,1.03)):
            a=round(t*core.FS)+19
            signal[a:a+len(m)]-=g*m
        self.assertTrue(np.isfinite(check(signal)).all())
        self.assertGreater(audit['recorded_marker_correlation'],.98)
        self.assertLess(abs(audit['rematched_drift_ppm']),100)
        start=round(t2*core.FS)
        for damaged in (-m,np.zeros_like(m),np.roll(m,80)):
            bad=x.copy()
            bad[start:start+len(m)]=damaged
            with self.assertRaises(ValueError):
                check(bad)
