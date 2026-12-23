"""Offline regression tests for measurement path consistency and diagnostic provenance."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np

from script.raspi_drc import combined, diagnostics, hat_workflow as hat
from script.raspi_drc.camilla import protected_preview
from script.raspi_drc.measurement_model import electrical_response, compare_electrical_paths
from script.raspi_drc.model import load, fingerprint
from script.raspi_drc.paths import CONFIG_DIR


class MeasurementPathTest(unittest.TestCase):
    def setUp(self):
        self.config = load(CONFIG_DIR/'mock_settings.json')
        self.config['hat_workflow'] = load()['hat_workflow']
        for row in self.config['outputs'][:2]:
            row['measurement_hz']=[60,8000]
        for row in self.config['outputs'][2:4]:
            row.update(protection_hz=[30,160],measurement_hz=[30,160],correction_hz=[40,150])
        self.hw = self.config['hat_workflow']
        self.capture = self.hw['measurement_capture_device']
        self.playback = self.hw['playback_device']

    def test_normal_and_isolated_have_common_headroom(self):
        rows = hat.output_plan(self.config)
        native, manifest = protected_preview(self.config, self.playback, self.playback)
        gains = [m['headroom_gain_db'] for m in manifest['outputs'] if not m['muted']]
        self.assertEqual(len(set(gains)), 1)
        isolated_gains = []
        for row in rows:
            _, details = protected_preview(self.config, self.capture, self.playback,
                                            measurement_output=row['id'])
            isolated_gains.append(details['outputs'][row['physical_channel']-1]['headroom_gain_db'])
        self.assertEqual(len(set(isolated_gains)), 1)
        self.assertLessEqual(max(isolated_gains), min(gains))

    def test_common_gain_match_copies_original_and_reduces_only(self):
        native, manifest = protected_preview(self.config, self.playback, self.playback)
        active = [r for r in manifest['outputs'] if not r['muted']]
        for ix, row in enumerate(active):
            gain = -28.976 if ix < 2 else -20.239
            row['headroom_gain_db'] = gain
            next_step = next(s for s in native['pipeline'] if s.get('channels') == [row['physical_channel']-1])
            native['filters'][next_step['names'][0]]['parameters']['gain'] = gain
        self.assertAlmostEqual(max(r['headroom_gain_db'] for r in active)-min(r['headroom_gain_db'] for r in active),8.737)
        manifest['configuration_hash']=fingerprint(native)
        snapshot = deepcopy((native, manifest))
        pair = combined.match_playback_paths([(native, manifest)])
        self.assertEqual((native, manifest), snapshot)
        self.assertEqual({r['headroom_gain_db'] for r in pair[0][1]['outputs'] if not r['muted']}, {-28.976})
        changed=deepcopy(native)
        changed['mixers']['routing']['mapping'][active[0]['physical_channel']-1]['sources'][0]['inverted']=True
        with self.assertRaisesRegex(ValueError,'ハッシュ不一致'):
            combined.match_playback_paths([(changed,manifest)])

    def test_input_response_detects_routing_polarity_gain_and_delay(self):
        native, manifest = protected_preview(self.config, self.playback, self.playback)
        row = next(r for r in manifest['outputs'] if not r['muted'])
        ch = row['physical_channel']
        source = native['mixers']['routing']['mapping'][ch-1]['sources'][0]
        f = np.array([200., 1000., 3000.])
        full = electrical_response(native, ch, f, input_channel=source['channel']+1)
        stage = electrical_response(native, ch, f)
        self.assertTrue(np.allclose(full, stage*source['gain']*(-1 if source.get('inverted') else 1)))
        changed = deepcopy(native)
        altered = changed['mixers']['routing']['mapping'][ch-1]['sources'][0]
        altered['inverted'] = not altered.get('inverted', False)
        self.assertTrue(np.allclose(electrical_response(changed,ch,f,input_channel=source['channel']+1),-full))
        self.assertFalse(compare_electrical_paths(electrical_response(changed,ch,f,input_channel=source['channel']+1),full)['accepted'])
        changed = deepcopy(native)
        step=next(x for x in changed['pipeline'] if x.get('channels')==[ch-1])
        changed['filters'][step['names'][0]]['parameters']['gain']-=1.
        self.assertFalse(compare_electrical_paths(electrical_response(changed,ch,f,input_channel=source['channel']+1),full)['accepted'])
        step['names'].insert(-1,'test_delay')
        changed['filters']['test_delay']=dict(type='Delay',parameters=dict(delay=5,unit='samples'))
        changed['filters'][step['names'][0]]['parameters']['gain']+=1.
        self.assertFalse(compare_electrical_paths(electrical_response(changed,ch,f,input_channel=source['channel']+1),full)['accepted'])
        changed=deepcopy(native)
        altered=changed['mixers']['routing']['mapping'][ch-1]['sources'][0]
        altered['channel'] = (source['channel']+1) % changed['devices']['capture']['channels']
        self.assertTrue(np.allclose(electrical_response(changed,ch,f,input_channel=source['channel']+1),0))


    def test_fixed_crossover_applies_before_all_measurements(self):
        from script.raspi_drc import crossover
        plan = crossover.search_options(self.config, hat.output_plan(self.config))
        plan['trials'] = [dict(frequency_hz=100,family='linkwitz_riley',order=4)]
        fixed = crossover.fixed_config(self.config, plan)
        self.assertEqual(crossover.selected_sections(self.config), {})
        self.assertEqual(len(crossover.selected_sections(fixed)),4)
        native, manifest = protected_preview(fixed,self.playback,self.playback)
        route, isolated = protected_preview(fixed,self.capture,self.playback,measurement_output='out1')
        self.assertEqual(manifest['outputs'][0]['crossover'],isolated['outputs'][0]['crossover'])
        f=np.array([40.,100.,1000.])
        g=isolated['outputs'][0]['headroom_gain_db']-manifest['outputs'][0]['headroom_gain_db']
        self.assertTrue(np.allclose(electrical_response(route,1,f),electrical_response(native,1,f)*10**(g/20)))


    def test_phase_uncertainty_masks_above_four_khz(self):
        from script.raspi_drc import reference_measurement
        from script.raspi_drc.numerics import core
        def analyze(*args, **kwargs):
            kwargs['timing']['transfer']=np.ones(len(core.GRID),complex)
            return np.zeros(len(core.GRID)),np.ones(len(core.GRID),bool),{}
        with patch.object(reference_measurement,'alignment',return_value={'timing_uncertainty_samples':.5}), \
             patch.object(reference_measurement.core,'analyze',side_effect=analyze):
            _,_,_,phase,_=reference_measurement.analyze(None,None,None,0,1,[33,20000],2,None,{}, {})
        self.assertTrue(phase[core.GRID<=4000].all())
        self.assertFalse(phase[core.GRID>4000].any())

    def test_different_excitation_requires_verified_level_span(self):
        from script.raspi_drc.measurement_model import excitation_compatibility
        from script.raspi_drc.numerics import core
        model=SimpleNamespace(positions=['center','right'],outputs=['out1'],records=[
            dict(position='center',output='out1',output_peak_dbfs=-32.1),
            dict(position='right',output='out1',output_peak_dbfs=-42.1)])
        mask,info=excitation_compatibility(model,{},.75)
        self.assertFalse(mask['out1'].any())
        self.assertIn('再測定',info['out1']['reason'])
        f=core.GRID[::40]
        levels=[dict(valid=True,output_peak_dbfs=peak,frequency_hz=f.tolist(),response_db=np.zeros(len(f)).tolist())
                for peak in (-43,-31)]
        evidence={p:{'out1':{'diagnostics':{'A':{'levels':levels}}}} for p in model.positions}
        mask,_=excitation_compatibility(model,evidence,.75)
        self.assertTrue(np.all(mask['out1'][::40]))
        self.assertEqual(int(mask['out1'].sum()),len(f))

    def test_direct_limit_is_optional_and_only_tightens(self):
        from script.raspi_drc.level_search import measurement_limits
        cfg=deepcopy(self.config)
        cfg['measurement']['level_search'].update(step_db=5,direct_step_db=1)
        self.assertEqual(measurement_limits(cfg,[dict(network='none')])['step_db'],1)
        self.assertEqual(measurement_limits(cfg,[dict(network='passive')])['step_db'],5)
        self.assertEqual(cfg['measurement']['level_search']['step_db'],5)


    def test_direct_search_uses_at_most_five_one_second_probes(self):
        from script.raspi_drc.level_search import search_level, measurement_limits
        cfg=deepcopy(self.config)
        cfg['measurement']['level_search'].update(step_db=5,direct_step_db=1,max_signal_seconds=5,max_attempts=11)
        signals=[]
        def probe(level):
            signals.append(level)
            return dict(output_peak_dbfs=level-5,peak_dbfs=level-20,response_dbfs=level-25,
                        noise_rms_dbfs=-80,snr_db=1,response_confirmed=True)
        with self.assertRaisesRegex(ValueError,'時間上限'):
            search_level(probe,-50,-20,-10,30,measurement_limits(cfg,[dict(network='none')]),1)
        self.assertEqual(signals,[-50,-49,-48,-47,-46])

    def test_missing_microphone_rejected_before_device_open(self):
        with patch.object(hat.Path,'glob',return_value=[]):
            with self.assertRaisesRegex(ValueError,'UMIK-1'):
                hat.check_microphone(self.hw)


class DiagnosticClassificationTest(unittest.TestCase):
    def test_noise_dominated_thd_is_unresolved(self):
        d=dict(maximum_thd_percent=3)
        self.assertEqual(diagnostics.classify_tone(dict(valid=True,thd_percent=10.61,noise_floor_percent=13.10),d)['status'],'noise_limited')
        self.assertEqual(diagnostics.classify_tone(dict(valid=True,thd_percent=10.61,noise_floor_percent=.1),d)['status'],'high_distortion')
        self.assertEqual(diagnostics.classify_tone(dict(valid=True,thd_percent=.5,noise_floor_percent=.1),d)['status'],'qualified')
        self.assertEqual(diagnostics.classify_tone(dict(valid=False,reason='同期マーカー不一致'),d)['status'],'sync_failed')
        self.assertEqual(diagnostics.classify_tone(dict(measured=False,valid=False),d)['status'],'not_measured')

    def test_positive_gain_in_unqualified_band_is_detected(self):
        from script.raspi_drc.numerics import core
        allowed=core.GRID>=71
        result=diagnostics.check_diagnostic_gain(
            [dict(type='PK',frequency_hz=63,q=2,gain_db=3)],None,allowed)
        self.assertFalse(result['accepted'])
        self.assertGreater(result['maximum_denied_gain_db'],2)


if __name__ == '__main__':
    unittest.main()
