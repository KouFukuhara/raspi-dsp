"""Report and navigation regressions. No service or audio device is used."""
from html.parser import HTMLParser
from pathlib import Path
import unittest

from script.raspi_drc.hat_report import render


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if tag == 'a' and attrs.get('href', '').startswith('#'):
            self.links.append(attrs['href'][1:])


class WebReportTest(unittest.TestCase):
    def test_views_and_emergency_actions(self):
        page = Page()
        page.feed((Path(__file__).resolve().parents[1] / 'web/index.html').read_text())
        self.assertEqual(len(page.ids), len(set(page.ids)))
        for view in ('playback', 'measure', 'results', 'hardware'):
            self.assertIn(view, page.links)
            self.assertIn(view, page.ids)
        for action in ('hat-mode-mute', 'hat-stop', 'hat-position-resume'):
            self.assertLess(page.ids.index(action), page.ids.index('playback'))

    def test_feedback_and_partial_measurement(self):
        group = dict(name='L+R', frequency_hz=[100, 100.5, 101], before=[1, None, 3],
                     after=[2, 3, 4], restored=[1, 1, 3], valid_ranges_hz=[[100, 101]],
                     cap_dbfs=-5, input_dbfs=-23, reason='比較')
        event = dict(iteration=2, accepted=False,
                     result=dict(points=[dict(position='center', groups=[group])]))
        html = render(dict(input_eq_feedback=[event], best_input_eq_iteration=1,
                           feedback_transaction=dict(measured_path_id='measured-A',best_measured_candidate_id='playback-B',
                                                     termination='収束 <確認>'),
                           input_eq_termination='改善なし <終了>'), 'test')
        for expected in ('最良試行の測定用構成 measured-A','通常再生用の候補 playback-B','反復終了理由 収束 &lt;確認&gt;',
                         '入力EQ 2', '最良の入力EQ試行 1', '改善なし &lt;終了&gt;',
                         '100–101 Hz', '-23.0 dBFS', '-5.0 dBFS', '実測 B', '復元 A2'):
            self.assertIn(expected, html)
        self.assertNotIn('L', html.split('id="curve-0-before" d="')[1].split('"')[0])

    def test_manual_design_is_labeled_without_measured_b(self):
        html = render(dict(manual_design=True, simulated=True, provisional=True,
                           selected_filters={'out1': [dict(frequency_hz=125, gain_db=-1, q=2)]}), 'test')
        self.assertIn('125 Hz', html)
        self.assertIn('補正後の実測なし', html)
        self.assertNotIn('<svg', html)

    def test_baseline_copies_are_not_measured_candidates(self):
        row = dict(name='L', frequency_hz=[100, 100.5], before=[1, 2], after=[1, 2],
                   restored=[1, 2], iterations=[], accepted=False)
        html = render(dict(outputs=[row], initial_positions=[dict(position='center', outputs=[row])]), 'test')
        self.assertIn('実測 A', html)
        self.assertNotIn('実測 B', html)
        self.assertNotIn('復元 A2', html)


class PlaybackResponseTest(unittest.TestCase):
    def test_live_paths_and_missing_or_mismatched_cabin(self):
        import json
        import threading
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from script.raspi_drc import server
        server_state = SimpleNamespace(response_lock=threading.Lock(), response_cache=None)
        native = dict(devices=dict(samplerate=48000, capture=dict(channels=8)),
                      filters={'eq':dict(type='Conv',parameters=dict(type='Values',values=[.5]))},
                      mixers={'routing':dict(channels={'out':8},mapping=[
                          dict(dest=0,sources=[dict(channel=2,scale='linear',gain=1)]),
                          dict(dest=1,sources=[dict(channel=3,scale='linear',gain=1)]),
                          dict(dest=2,mute=True,sources=[dict(channel=2,scale='linear',gain=1)])])},
                      pipeline=[dict(type='Filter',channels=[2],names=['eq']),dict(type='Mixer',name='routing')])
        digest=server.fingerprint(native)
        with tempfile.TemporaryDirectory() as tmp, patch.object(server,'RUNS_DIR',Path(tmp)), patch.object(server,'Camilla') as cam:
            client=cam.return_value
            client.command.side_effect=lambda name: {'GetConfigJson':json.dumps(native),'GetState':'Running'}[name]
            response=server.playback_response(server_state,digest)
            self.assertNotIn('cabin',response)
            self.assertEqual([(r['input'],r['output']) for r in response['paths']],[(3,1),(4,2)])
            self.assertAlmostEqual(response['paths'][0]['db'][0],-6.021,places=3)
            self.assertEqual(response['paths'][1]['db'][0],0)
            with self.assertRaises(ValueError):
                server.playback_response(server_state,'stale')
            path=Path(tmp)/'hardware_check'/'playback_curves'/(digest+'.json')
            for key in ('stale',digest):
                server.atomic_json(path,dict(configuration_hash=key,series=[]))
                server_state.response_cache=None
                self.assertEqual('cabin' in server.playback_response(server_state,digest),key==digest)
            native['filters']['eq']['parameters']['values']=[1]
            with self.assertRaises(ValueError):
                server.playback_response(server_state,digest)
