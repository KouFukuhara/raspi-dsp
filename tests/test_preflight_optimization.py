"""Deterministic transfer functions and recorded-round mocks. No live audio."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import sosfreqz

from script.raspi_drc import advanced, combined, crossover, feedback, hat_workflow, joint_study, virtual_design
from script.raspi_drc.measurement import output_plan
from script.raspi_drc.measurement_model import MeasurementModel
from script.raspi_drc.model import atomic_json, fingerprint, load
from script.raspi_drc.numerics import core
from script.raspi_drc.paths import CONFIG_DIR


def config():
    c=load(CONFIG_DIR/'mock_settings.json')
    c['hat_workflow']=deepcopy(load()['hat_workflow'])
    c['measurement'].update(positions=['driver_left','driver_center','driver_right'],repeats=2)
    for r in output_plan(c):
        r.update(protection_hz=[30,16000],measurement_hz=[30,12000],correction_hz=[40,8000])
    plan=crossover.search_options(c,output_plan(c))
    c['hat_workflow']['advanced']['timing_max_ms']=4
    c['hat_workflow']['crossover_search']=plan
    return crossover.candidate_config(c,plan['trials'][1],plan)


def synthetic_groups(c,delay=96,sign=1):
    groups={}
    f=core.GRID
    rows=output_plan(c)
    h=np.ones((len(rows),2,len(f)),complex)
    e=np.array([sosfreqz(crossover.sections(row,core.FS),worN=f,fs=core.FS)[1] for row in rows])
    h[2:]*=sign*np.exp(-2j*np.pi*delay*f/core.FS)
    band=(f>40)&(f<5000)
    for p in c['measurement']['positions']:
        for name,indices in [('left',[0,2]),('right',[1,3]),('all',[0,1,2,3])]:
            total=(h[indices]*e[indices,None,:]).sum(axis=0)
            groups[p,name]=dict(transfer=h.copy(),electrical=e[indices],active=indices,predicted=total,
                response_db=core.target(c)+core.db(total),measured_band=band.copy(),phase_verified=band.copy(),
                valid=band.copy(),independent_phase_verified=True,normal_hash='same',validation_rms_db=0.,reference='out1')
    return groups


class JointTest(unittest.TestCase):
    def test_joint_training_native_and_holdout(self):
        c=config()
        original=fingerprint(c)
        groups=synthetic_groups(c,sign=-1)
        positions=c['measurement']['positions']
        def compare():
            study=joint_study.compare(c,groups,positions)
            self.assertFalse(study['application_allowed'])
            return study['domains'][0]
        domain=compare()
        best=domain['selected']
        self.assertIsNotNone(best,domain['reason'])
        self.assertEqual(len(domain['candidates']),4)
        self.assertTrue(best['validation_passed'],best)
        self.assertEqual(best['relative_delay_samples'],-96)
        self.assertEqual(best['low_polarity_multiplier'],-1)
        self.assertEqual(best['delays']['out1'],96)
        self.assertEqual(best['delays']['out3'],0)
        self.assertTrue(best['parser'].startswith('CamillaDSP 4.1.3'))
        self.assertFalse(best['requires_new_baseline'])
        self.assertEqual([v['relative_time_ms'] for v in best['time_sensitivity']],[-.1,.1])
        self.assertTrue(all(v['mean_improvement_db']>0 for v in best['time_sensitivity']))
        self.assertEqual(original,fingerprint(c))
        # Change only the last measured repetition. No re-selection is permitted.
        for g in groups.values():
            g['response_db'][-1]=core.target(c)
        rejected=compare()['selected']
        self.assertEqual(rejected['configuration_hash'],best['configuration_hash'])
        self.assertFalse(rejected['validation_passed'])

    def test_missing_phase_and_reference_fail_closed(self):
        c=config()
        groups=synthetic_groups(c)
        positions=c['measurement']['positions']
        def held():
            result=joint_study.compare(c,groups,positions)['domains'][0]
            self.assertIsNone(result['selected'])
        g=groups[positions[-1],'all']
        i=np.argmin(abs(core.GRID-80))
        g['phase_verified'][i]=False
        held()
        g['phase_verified'][i]=True
        g['reference']='other'
        held()
        g['reference']='out1'
        g['active']=[0,2]
        held()
        del groups[positions[-1],'all']
        held()

    def test_changed_crossover_requires_new_baseline(self):
        c=config()
        c['hat_workflow']['crossover_search']['trials']=[dict(family='linkwitz_riley',frequency_hz=100,order=4)]
        trial=joint_study.compare(c,synthetic_groups(c),c['measurement']['positions'])['domains'][0]
        self.assertIsNotNone(trial['selected'],trial['reason'])
        self.assertTrue(trial['selected']['requires_new_baseline'])
        self.assertFalse(trial['application_allowed'])


class FirTest(unittest.TestCase):
    def test_cascade_metrics_and_precursor(self):
        freq=np.linspace(60.,8000.,120)
        impulse=np.zeros(1024);impulse[120]=1
        metrics=advanced.impulse_metrics(impulse,[],freq,core.FS)
        self.assertAlmostEqual(metrics['peak_ms'],2.5)
        self.assertAlmostEqual(metrics['group_delay_min_ms'],2.5,places=7)
        self.assertLess(metrics['pre_energy_db'],-100)
        impulse[0]=.1
        self.assertGreater(advanced.impulse_metrics(impulse,[],freq,core.FS)['pre_energy_db'],-30)
        with self.assertRaises(ValueError):
            advanced.impulse_metrics(np.zeros(1024),[],freq,core.FS)

    def test_bad_first_length_does_not_discard_later_lengths(self):
        c=config()
        c['hat_workflow']['advanced']['fir_taps']=2048
        row=output_plan(c)[0]
        data=dict(frequency_hz=[500.,1000.,2000.],best_filters=[])
        def design(cfg,*args,**kwargs):
            n=cfg['hat_workflow']['advanced']['fir_taps']
            if n==1024:
                raise ValueError('mock length failure')
            h=np.zeros(n)
            h[0]=.8
            return h
        with patch.object(advanced,'design_fir',new=design),patch.object(advanced,'validate_fir'):
            h,report=advanced.select_fir_length(c,row,data,np.full((3,3),3.))
        self.assertEqual(len(h),2048)
        self.assertEqual(report['candidates'][0]['reason'],'mock length failure')
        self.assertFalse(report['candidates'][-1]['eligible'])
        self.assertEqual(report['selected_impulse']['coefficient_bytes_f64'],16384)

    def test_hybrid_uses_multiple_peq_shares_and_respects_gaps(self):
        c=config(); row=output_plan(c)[0]
        f=core.GRID
        mask=(f>200)&(f<6000)&((f<1400)|(f>2500))
        errors=np.tile(5*np.exp(-.5*(np.log2(f/800)/.45)**2),(3,1))
        peq=[dict(type='PK',gain_db=-2.,q=1.,frequency_hz=800.)]
        candidates=list(advanced.hybrid_candidates(c,row,errors,mask,peq))
        self.assertEqual([x[2]['peq_scale'] for x in candidates],[1,.5])
        self.assertTrue(any(x[1] for x in candidates))
        for initial,h,report in candidates:
            if h:
                advanced.validate_fir(c,row,h,initial)
                self.assertLessEqual(report['selected_impulse']['pre_energy_db'],-30)
                self.assertLessEqual(abs(advanced.fir_response(h,f[~mask])).max(),
                                     c['hat_workflow']['advanced']['fir_outside_tolerance_db']+.001)
        self.assertEqual(peq[0]['gain_db'],-2.)


class FeedbackTest(unittest.TestCase):
    """Run real group and round decisions using nine repeatable synthetic paths."""
    def setUp(self):
        self.c=config()
        self.rows=output_plan(self.c)
        self.positions=self.c['measurement']['positions']
        self.paths=combined.groups(self.rows,['all','left','right'])
        self.empty={row['id']:[] for row in self.rows}

    def compare(self,old,new):
        return feedback.compare_rounds(old,new,self.c,positions=self.positions,
                                       groups=[name for name,_ in self.paths])

    def measure(self,excess,drift=0.,imbalance=0.):
        f=core.GRID
        def capture(level,offset=0.):
            return (core.target(self.c)+level*(f<400)+offset,np.ones(f.size,bool),np.zeros(f.size))
        locations={}
        for pos in self.positions:
            groups={}
            for name,weights in self.paths:
                meta=dict(id=name,baseline_id='A-'+name,restored_id='A-'+name,candidate_id=str(excess)+name,
                          outputs=list(weights),duration_s=3.,input_dbfs=-40.,attenuation_db=-8.)
                side={'left':1,'right':-1,'all':0}[name]
                groups[name]=([capture(6.+side),capture(excess+imbalance*side),capture(6.+side,drift)],meta)
            locations[pos]=groups
        return hat_workflow.compare_positions(self.c,self.rows,self.paths,locations,self.empty,{},advanced_changed=True)

    def test_feedback_retains_best_balance_and_rejects_drift(self):
        best=self.measure(3.)
        self.assertTrue(best['accepted'])
        improved=self.measure(1.)
        self.assertTrue(self.compare(best,improved)['accepted'])
        self.assertFalse(self.compare(improved,best)['accepted'])
        worse=self.measure(1.,imbalance=.5)
        self.assertTrue(worse['accepted'])
        self.assertIn('左右差',self.compare(best,worse)['reason'])
        self.assertFalse(self.compare(best,self.measure(1.,drift=1.1))['accepted'])
        self.assertFalse(self.compare(self.measure(3.,drift=1.1),improved)['accepted'])
        self.assertTrue(self.compare(self.measure(6.),improved)['accepted'])

    def test_changed_or_missing_records_cannot_replace_best(self):
        best=self.measure(3.)
        trial=self.measure(1.)
        for key,value in [('restored_id','wrong'),('duration_s',5.),('input_dbfs',-38.),('outputs',[]),
                          ('candidate_id',None),('missing_bins',1),('centers_verified',False),
                          ('anchor_db',float('nan')),('baseline_drift_db',float('inf'))]:
            with self.subTest(key=key):
                new=deepcopy(trial)
                new['points'][1]['groups'][0][key]=value
                self.assertFalse(self.compare(best,new)['accepted'])
        for mutate in (lambda p:p.pop(),lambda p:p.append(p[0]),lambda p:p[1]['groups'].pop(),
                       lambda p:p[0]['groups'].append(p[0]['groups'][0]),
                       lambda p:p[0]['groups'][0]['frequency_hz'].reverse(),
                       lambda p:p[2]['groups'][0]['after'].__setitem__(0,float('nan'))):
            new=deepcopy(trial)
            mutate(new['points'])
            self.assertFalse(self.compare(best,new)['accepted'])
        trial['diagnostics_verified']=False
        self.assertFalse(self.compare(best,trial)['accepted'])

    def test_fixed_gain_and_route_required_before_sweeps(self):
        before=self.measure(3.)
        pair=[({},dict(common_safety_db=-10.)),({},dict(common_safety_db=-10.))]
        def check(fixed):
            return hat_workflow.fixed_repeat_paths(self.c,self.rows,self.paths,before,pair,fixed,lambda pos:{})
        with patch.object(combined,'match_playback_paths',return_value=pair) as match, \
             patch.object(combined,'measurement_pair',return_value=([{'test':'a'}],{})) as routes:
            self.assertIsNone(check(-9.))
            match.assert_not_called()
            self.assertIsNone(check(-11.))
            routes.assert_called_once()
            for point in before['points']:
                for g in point['groups']:
                    g['baseline_id']=fingerprint({'test':'a'})
            self.assertEqual(check(-11.),pair)
            self.assertEqual(routes.call_count,10)
            match.assert_called_with(pair,fixed_gain=-11.)

    def test_budget_counts_all_positions_once(self):
        self.assertEqual(feedback.repeat_budget(90,180,4,2,5,{'a':3,'b':4},{'a':6,'b':8}),
                         dict(signal_seconds=128,wall_seconds=268))

    def test_residual_only_updates_diagnosed_training_bins(self):
        f=core.GRID
        ids=list(self.empty)
        shape=(3,len(ids),2,len(f))
        records=[dict(position=p,output=o,output_peak_dbfs=-34.) for p in self.positions for o in ids]
        model=MeasurementModel(self.positions,ids,np.zeros(shape),np.ones(shape,bool),
            np.ones(shape,complex),np.zeros(shape,bool),np.ones((3,len(ids),len(f)),complex),records,'mock')
        bins=np.flatnonzero((f>400)&(f<800))[:5]
        freq=f[bins].tolist()
        observations=[dict(id=ids[0],accepted=True,baseline_drift_db=0.,frequency_hz=freq,
            before=[0.,0.,0.,-15.,0.],after=[3.,3.,3.,-10.,3.],target=[0.]*5)]
        model.valid[0,0,0,bins[2]]=False
        constraints={o:np.ones(f.size,bool) for o in ids}
        constraints[ids[0]][bins[4]]=False
        positions=[dict(position=p,outputs=[dict(id=o,diagnostics={'A':dict(accepted=True,
            valid_frequency_hz=freq if p!=self.positions[-1] else freq[1:])}) for o in ids]) for p in self.positions]
        with TemporaryDirectory() as directory, patch.object(virtual_design,'load_model',return_value=model), \
             patch.object(virtual_design,'design',return_value={'selected':None}):
            root=Path(directory)
            atomic_json(root/'report.json',dict(initial_positions=positions,collection={'complete':True}))
            def update():
                return virtual_design.residual_feedback(root,self.c,'mock',observations,
                    dict(filters=self.empty,firs={}),root/'trial',constraints=constraints)
            result=update()
            self.assertEqual(result['changes'][0]['updated_bins'],1)
            expected=np.zeros(shape)
            expected[0,0,0,bins[1]]=1.
            np.testing.assert_array_equal(model.magnitude,expected)
            observations[0]['frequency_hz']=list(reversed(freq))
            self.assertFalse(update()['changes'])
            np.testing.assert_array_equal(model.magnitude,expected)
