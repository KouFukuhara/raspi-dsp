"""Render a local, read-only comparison for an archived replay design."""
import argparse
from html import escape
import json
import re

from .measurement_model import _digest
from .paths import RUNS_DIR


def table(head, rows):
    def line(tag, cells):
        return '<tr>'+''.join(f'<{tag}>{escape(str(c))}</{tag}>' for c in cells)+'</tr>'
    return '<div><table><thead>'+line('th',head)+'</thead><tbody>'+''.join(
        line('td',row) for row in rows)+'</tbody></table></div>'


def bands(values):
    return '、'.join(f'{lo:.1f}–{hi:.1f}' for lo,hi in values) or '未判定'


def render(report, summary):
    review = report['review']
    registered = review['registered']
    selection = report['selection']
    position = {'driver_center':'中央','driver_left':'左','driver_right':'右'}
    label = lambda p:position.get(p,p)
    state = dict(verified_archive='合格',band_review_only='帯域限定',excluded='除外',missing='欠測')
    records = {(r['output'],r['position']):r for r in summary['records']}
    def status(k,p):
        return ' / '.join(state[t['status']] for t in records[k,p]['repeats'])
    def eq(items):
        return '、'.join(f"{f['frequency_hz']:.1f} Hz {f['gain_db']:+g} dB Q{f['q']:g}" for f in items) or 'なし'
    tested = selection.get('amplitude_only', selection['selected'])
    reason = selection.get('hold_reason','実車での補正後測定と独立検証が必要')
    html = ['''<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>保存測定の再解析と常用設定の比較</title>
<style>body{max-width:1100px;margin:auto;padding:3vw;color:#172e3b;background:#f6f8fa;font:16px/1.7 system-ui}
h1{font-size:1.75rem}h2{font-size:1.2rem;margin-top:2em}div{overflow:auto}
table{width:100%;background:white;border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums}
td,th{text-align:left;padding:.6em;border-bottom:1px solid #d7e1e5}th{background:#174356;color:white;white-space:nowrap}
strong{display:block;padding:1em;background:#ffefd1;color:#693e04}small{overflow-wrap:anywhere}
@media print{body{font-size:11pt}table{font-size:9pt}div{overflow:visible}tr{break-inside:avoid}}</style>
<main><small>RASPI DRC　／　保存した基準 A の再解析</small><h1>常用設定と補正案の比較</h1>''',
        '<strong>実機未適用　'+escape(reason)+'</strong>',
        f"""<p>測定時は {escape(registered['baseline_source'].upper())}、常用は {escape(registered['source'].upper())}。
        測定時のターゲットと固定ゲイン {registered['matched_gain_db']:.2f} dB で比較。
        入力ピーク 0 dBFS での常用経路の線形動作の目安は主音量 {registered['linear_main_max_db']:.2f} dB 以下（定常時）。
        通常再生中の超過頻度は未測定です。</p>
        <h2>1　候補の判定</h2><p>単体の予測改善幅を {selection['final_threshold_db']:.2f} dB まで検討。
        実測採用には最低 {max(.35,report['threshold_db']):.2f} dB の改善と各経路での検証が必要です。</p>""",
        table(['出力','常用 PEQ','振幅の比較案','採否理由'],
              [(k,eq(registered['peq'][k]),eq(v['peq']) if k in tested else 'なし',
                selection['excluded'].get(k,reason)) for k,v in report['outputs'].items()]),
        '<h2>2　個別出力の左右差</h2><p>同じ地点の2回目を使用。各欄は左 − 右の平均 / 形状差 RMS / 総差 RMS（dB）。'
        '共通で有効な周波数だけを使い、左右別の正規化はしていません。左右を同時に鳴らした応答は別に測定します。</p>']
    stereo=[]
    for pair in review['individual_stereo']:
        m=pair['metrics']
        def metrics(key):
            return ' / '.join(f'{m[key][k]:.3f}' for k in ('level_db','shape_rms_db','total_rms_db'))
        stereo.append([label(pair['position']),pair['left']+' − '+pair['right'],
                       bands(m['baseline']['common_ranges_hz']),metrics('baseline'),metrics('registered'),metrics('proposal')])
    html.extend([table(['地点','左 − 右','反復共通 Hz','基準 A','常用予測','比較案予測'],stereo),
        '<h2>3　目標との RMS 誤差</h2><p>値は dB で、小さいほど目標に近くなります。初回の基準レベルを固定し、'
        '2回目にフィルター応答を加えた予測です。2回目は選定にも使ったため独立した検証にはなりません。'
        '「参考」は地点間の共通帯域が足りず、その地点だけの帯域で評価した値です。</p>'])
    scores=[]
    for r in review['positions']:
        k,p=r['output'],r['position']
        scores.append([k,label(p),status(k,p),bands(r['scoring_ranges_hz'])+('（参考）' if r['diagnostic_only'] else ''),
                       *(f"{r['rms_db'][v]:.3f}" for v in ('baseline','registered','proposal'))])
    html.extend([table(['出力','地点','反復 1 / 2','採点帯域 Hz','基準 A','常用予測','比較案予測'],scores),
        '<h2>4　合成基準 A と時間差</h2><p>60–120 Hz の反復共通帯域。共通時間基準の独立検証まで遅延・極性の変更は保留です。</p>',
        table(['地点','左','右','左右同相'],[[label(p),*(bands(x['paths'][side]['bass_ranges_hz']) if x['paths'][side]['recorded']
            else '未収録' for side in ('left','right','all'))] for p,x in review['combined_evidence'].items()]),
        '<h2>5　元の収録状況と有効帯域</h2><p>帯域限定は元の全体判定に不合格で、再解析による診断だけに使った反復です。</p>',
        table(['出力','地点','反復 1 / 2','反復共通 Hz'],[(k,label(p),status(k,p),bands(r['common_ranges_hz'])) for (k,p),r in records.items()]),
        '<p><small>測定 '+escape(', '.join(report['source_runs']))+'<br>再解析 '+escape(report['replay_id'])+
        '<br>常用 '+escape(registered['id'])+'<br>構成検査 '+escape(', '.join(report['checks']))+' · '+
        escape(next(iter(report['checks'].values())))+'</small></p></main></html>'])
    return ''.join(html)


def write(key):
    if not re.fullmatch('[a-f0-9]{32}',key):
        raise ValueError('設計ID不正')
    root = RUNS_DIR/'replay_design'/key
    report = json.loads((root/'report.json').read_text())
    if not re.fullmatch('[a-f0-9]{32}',report['replay_id']) or not report['review']['registered'] or 'selection' not in report:
        raise ValueError('常用比較付き段階選定の記録が必要です')
    path = RUNS_DIR/'acoustic_replay'/report['replay_id']/'report.json'
    if report['replay_sha256'] != _digest(path):
        raise ValueError('再解析記録が変更されています')
    content = render(report,json.loads(path.read_text()))
    with (root/'report.html').open('x',encoding='utf-8') as file:
        file.write(content)
    return root/'report.html'


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--design',required=True)
    print(write(cli.parse_args().design))
