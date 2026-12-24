"""Offline regressions for the December level and incomplete-baseline review."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from script.raspi_drc import baseline_review, hat_profile, hat_workflow, level_review
from script.raspi_drc.model import atomic_json, fingerprint, load
from script.raspi_drc.numerics import core
from script.raspi_drc.paths import CONFIG_DIR


class DesignReviewTest(unittest.TestCase):
    def test_position_order_missing_and_cap(self):
        rows = [dict(id=k,measurement_max_dbfs=-8.) for k in ('door','sub')]
        center = dict(door=-32., sub=-30.)
        entries = [('center',center),('left',dict(door=-11., sub=-10.)),('right',dict(door=-9.,sub=-8.))]
        for order in (entries,entries[::-1],entries[1:]+entries[:1]):
            result = level_review.position_peaks(dict(order),'center',rows)
            self.assertEqual(result,center)
            self.assertIsNot(result,center)
        for incomplete in ({},dict(door=-10.),dict(door=-10.,sub=-7.),dict(door=-10.,sub=np.nan)):
            self.assertFalse(level_review.position_peaks(dict(right=entries[-1][1],center=incomplete),'center',rows))

    def test_meter_estimate_main_and_unknown_path(self):
        source = dict(channel=0,scale='linear',gain=1)
        native = dict(pipeline=[dict(type='Mixer',name='routing'),dict(type='Filter',channels=[0],names=['limit'])],
                      mixers=dict(routing=dict(mapping=[dict(dest=0,sources=[source])])),
                      filters=dict(limit=dict(type='Limiter',parameters=dict(clip_limit=-19.56,soft_clip=False))))
        self.assertTrue(level_review.input_limiter(native,[-12],0,False)[0]['exceeded'])
        self.assertFalse(level_review.input_limiter(native,[-12],-8,False)[0]['exceeded'])
        self.assertIsNone(level_review.input_limiter(native,[-12],0,True)[0]['exceeded'])
        native['mixers']['routing']['mapping'][0]['sources'].append(dict(source,channel=1,inverted=True))
        row = level_review.input_limiter(native,[-20.,-20.],0.,False)[0]
        self.assertTrue(row['upper_bound'])
        self.assertAlmostEqual(row['full_scale_main_db'],-25.5806,places=4)
        native['pipeline'].insert(0,dict(type='Filter',channels=[0],names=['pre']))
        self.assertFalse(level_review.input_limiter(native,[-5,-5],0.,False))

    def test_approval_uses_limits_without_editing_config(self):
        cfg = load(CONFIG_DIR/'mock_settings.json')
        cfg['measurement']['level_search'].update(direct_step_db=.5,step_db=5.)
        copy = deepcopy(cfg)
        for network in ('unknown','none'):
            row = dict(cfg['outputs'][0], network=network)
            item = level_review.approval(cfg,[row])[row['id']]
            self.assertEqual(item['step_db'],.5)
            self.assertEqual(item['initial_dbfs'],row['initial_dbfs'])
            self.assertEqual(item['max_attempts'],cfg['measurement']['level_search']['max_attempts'])
        self.assertEqual(cfg,copy)

    def test_group_common_band_and_phase_are_separate(self):
        low = (core.GRID>=60)&(core.GRID<=120)
        data = np.zeros((2,len(low)))
        cfg = dict(quality=dict(repeat_p95_db=1.,repeat_rms_db=1.))
        disjoint = baseline_review.repeat_mask(data,[low,~low],cfg)
        groups = {('p','left'):dict(normal_hash='same',response_db=data+2, measured_band=low),
                  ('p','right'):dict(normal_hash='same',response_db=data,measured_band=disjoint)}
        evidence = baseline_review.group_review(groups,'p')
        self.assertTrue(evidence['paths']['right']['recorded'])
        self.assertEqual(evidence['paths']['right']['common_bins'],0)
        self.assertFalse(evidence['paths']['all']['recorded'])
        self.assertIsNone(evidence['left_minus_right'])
        groups['p','right']['measured_band']=low
        measured = baseline_review.group_review(groups,'p')
        self.assertEqual(measured['left_minus_right']['level_db'],2)
        self.assertEqual(measured['left_minus_right']['shape_rms_db'],0)
        self.assertTrue(measured['left_minus_right']['bass_complete'])
        self.assertFalse(measured['balance_review']['application_allowed'])
        self.assertEqual(measured['balance_review']['trim_db'],-2)
        self.assertEqual(measured['balance_review']['predicted_db'],0)
        self.assertFalse(measured['phase_verified'])
        groups['p','right']['normal_hash']='other'
        self.assertIsNone(baseline_review.group_review(groups,'p')['left_minus_right'])
        self.assertIsNone(baseline_review.group_review(groups,'q')['left_minus_right'])

    def test_stereo_regression_holds_the_whole_proposal(self):
        from script.raspi_drc.replay_review import screen_stereo
        review=dict(individual_stereo=[dict(metrics=dict(baseline=dict(total_rms_db=2.),
                                                        proposal=dict(total_rms_db=2.1)))])
        selection=dict(selected=['out2'])
        screen_stereo(review,selection)
        self.assertTrue(review['stereo_hold'])
        self.assertEqual(selection['selected'],[])
        self.assertEqual(selection['amplitude_only'],['out2'])

    def test_supplement_requires_explicit_position_and_matched_conditions(self):
        cfg=load(CONFIG_DIR/'mock_settings.json')
        cfg['measurement']['positions']=['center','left','right']
        cfg['hat_workflow']=load()['hat_workflow']
        key='c'*32
        options=dict(layout='single',position='left',snr_mode='quiet',retry_from=key,
            same_conditions_confirmed=True,measurement_only=True,compare_filters=True,timing=True,
            virtual_design=True,target_points=cfg['target_points'])
        source=dict(options,layout='multi')
        for k in ('retry_from','position','same_conditions_confirmed'):
            source.pop(k)
        with tempfile.TemporaryDirectory() as tmp, patch.object(hat_workflow,'RUNS_DIR',Path(tmp)), \
                patch.object(hat_profile,'RUNS_DIR',Path(tmp)):
            root=Path(tmp)/'hat_measurement'/key
            point=root/'initial-positions'/'left'
            point.mkdir(parents=True)
            saved=dict(settings_hash=fingerprint(cfg),calibration_sha256=hat_workflow.hashlib.sha256(
                (hat_workflow.CALIBRATION_DIR/cfg['hat_workflow']['calibration_file']).read_bytes()).hexdigest(),
                recovery_policy=hat_workflow.recovery.settings())
            skipped=[dict(position='left',output='out2')]
            atomic_json(point/'checkpoint.json',dict(saved,position='left',skipped=skipped))
            atomic_json(root/'conditions.json',dict(config=cfg,options=source,settings_hash=saved['settings_hash']))
            atomic_json(root/'report.json',dict(saved,options=source,measurement_only=True,complete=False,simulated=False,
                measurement_duration_s=min(4,cfg['measurement']['duration_s']),measurement_level_search=cfg['measurement']['level_search'],
                positions=cfg['measurement']['positions'],skipped_baselines=skipped,baseline_collection_complete=True,
                snr_mode='quiet',target_points=cfg['target_points'],baseline_crossovers=hat_workflow.crossover.selected_sections(cfg)))
            atomic_json(root/'resolution.json',dict(state='restored'))
            self.assertEqual(hat_profile.history()[0]['retry_positions'],['left'])
            self.assertGreater(hat_workflow.continuation_source(cfg,options)[1],0)
            for change in (dict(position='right'),dict(same_conditions_confirmed=False),dict(microphone_orientation_deg=90),
                           dict(target_points=[]),dict(layout='multi')):
                with self.assertRaises(ValueError):
                    hat_workflow.continuation_source(cfg,dict(options,**change))
            with self.assertRaises(ValueError):
                hat_workflow.continuation_source(dict(cfg,source='changed'),options)

    def test_reused_group_checks_stimulus_and_compiled_path(self):
        from script.raspi_drc import baseline_retry, combined
        from script.raspi_drc.camilla import protected_preview
        from scipy.io import wavfile
        cfg=load(CONFIG_DIR/'mock_settings.json')
        cfg['hat_workflow']=load()['hat_workflow']
        cfg['measurement'].update(duration_s=2,repeats=2)
        rows=hat_workflow.output_plan(cfg)
        hw=cfg['hat_workflow']
        playback=hw['playback_device']
        normal=protected_preview(cfg,playback,playback)
        date=normal[1]['created_date']
        peaks={r['id']:r['measurement_max_dbfs']-6 for r in rows}
        weights=dict(combined.groups(rows,['all']))['all']
        paths,details=combined.measurement_pair(cfg,(normal,),weights,rows,peaks,
            use_sweep_peak=True,use_approved_cap=True,group_name='all')
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'initial-positions'/'center'/'shared-reference'/'groups'/'combined-all'
            folder.mkdir(parents=True)
            meta=dict(details,id='all',duration_s=2,input_dbfs=-25)
            atomic_json(folder/'measurement-manifest.json',meta)
            atomic_json(folder/'level.json',dict(details,weights=weights,input_dbfs=-25))
            atomic_json(folder/'A-configuration.json',paths[0])
            stim=core.make_signal(*details['measurement_hz'],2,-25)[0]
            frames=np.column_stack((stim,np.zeros_like(stim)))
            for i in (1,2):
                atomic_json(folder/f'A-{i}.json',dict(passed=True))
                wavfile.write(folder/f'A-{i}-signal.wav',core.FS,(frames*2**31).astype('<i4'))
                np.savez(folder/f'A-{i}.npz',frequency=core.GRID,magnitude=np.zeros_like(core.GRID),valid=core.GRID>0)
            def check():
                return baseline_retry.verify_group(folder,cfg,rows,'all',weights,peaks,date)
            self.assertEqual(check()['id'],'all')
            atomic_json(folder/'measurement-manifest.json',dict(meta,input_dbfs=-24))
            with self.assertRaisesRegex(ValueError,'刺激'):
                check()
            atomic_json(folder/'measurement-manifest.json',meta)
            atomic_json(folder/'A-configuration.json',dict(paths[0],pipeline=[]))
            with self.assertRaisesRegex(ValueError,'経路'):
                check()
