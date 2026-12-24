"""Plot same-position L minus R for matching repeated individual outputs."""
import argparse
import json
import re
from html import escape

import numpy as np

from . import baseline_review, filters
from .measurement_model import _digest
from .model import fingerprint
from .multi_run_design import read, run_path
from .numerics import core
from .partial_run_design import load_source
from .paths import RUNS_DIR
from .usb_level_check import require


def chart(series):
    # A None splits a trace, including across a single invalid grid bin.
    def paths(index):
        points=[]
        pen='M'
        for point in series:
            if point is None:
                pen='M'
                continue
            hz,initial,current=point
            x=52+834*np.log(hz/20)/np.log(1000)
            y=162-8*point[index]
            points.append(f'{pen}{x:.2f},{y:.2f}')
            pen='L'
        return ''.join(points)
    parts=['<svg viewBox="0 0 900 354" role="img" aria-label="周波数別の左と右の差。正は左が強い">']
    for db in range(-16,17,4):
        y=162-8*db
        color='#526478' if db==0 else '#dee4eb'
        parts.append(f'<path d="M52 {y}H886" stroke="{color}"/><text x="43" y="{y+5}" text-anchor="end">{db}</text>')
    for hz in (20,50,100,200,500,1000,2000,5000,10000,20000):
        x=52+834*np.log(hz/20)/np.log(1000)
        parts.append(f'<path d="M{x} 34V290" stroke="#dee4eb"/><text x="{x}" y="314" text-anchor="middle">{hz if hz<1000 else str(hz//1000)+"k"}</text>')
    parts.extend(['<text x="8" y="17">dB</text><text x="425" y="342">周波数 Hz</text>',
        f'<path fill="none" stroke="#2269a2" stroke-width="2.5" d="{paths(1)}"/>',
        f'<path fill="none" stroke="#b63d19" stroke-width="2.5" stroke-dasharray="6 3" d="{paths(2)}"/>',
        '<line y1="34" y2="290" stroke="#102132" opacity="0"/></svg>'])
    return ''.join(parts)


def render(report,summary):
    profile=report['review']['registered']
    require(summary['input_hash']==fingerprint(summary['records']),'測定記録不一致')
    _,cfg,_,_=load_source(run_path(summary['source_runs'][0]))
    root=RUNS_DIR/'acoustic_replay'/report['replay_id']
    outputs={r['id']:r for r in cfg['outputs']}
    pairs=list(baseline_review.stereo_pairs(list(r for r in outputs.values() if r['enabled'] and not r['muted'])))
    records={(r['output'],r['position']):r for r in summary['records'] if 'derived' in r}
    pieces=['''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>周波数ごとの左右差</title><style>body{font:16px/1.65 system-ui;color:#142e40;background:#f3f6fa;margin:auto;max-width:970px;padding:3vw}
article{padding:1rem;background:white;margin:1em 0;border-radius:10px}h1,h2{line-height:1.3}h2{font-size:1.15rem}
svg,input{width:100%}svg{font:14px system-ui;fill:#385365}b{color:#2269a2}strong{color:#b63d19}output{display:block;font-variant-numeric:tabular-nums}
small{overflow-wrap:anywhere}</style><main><h1>周波数ごとの左右差</h1>
<p><b>実線　基準 A の実測</b>　<strong>破線　常用 PEQ 適用時の予測</strong></p>
<p>左 − 右の相対レベル。正は左、負は右が強く、0 に近いほど差が小さくなります。
各出力の2反復を dB で平均し、同じ地点で両側が有効な周波数だけを表示します。空白は判定できない範囲です。</p>
<p>個別出力を同じゲインで比較しています。車内での同時再生や補正後の実測は含みません。スライダーで有効な周波数を移動できます。</p>''']
    for left,right in pairs:
        for pos in summary['combined_evidence']:
            if (left,pos) not in records or (right,pos) not in records:
                continue
            signals=[]
            valid=np.ones_like(core.GRID,dtype=bool)
            limited=False
            for key in (left,right):
                record=records[key,pos]
                output=outputs[key]
                name=f"{pos}-ch{output['physical_channel']}.npz"
                require(name==record['derived'] and re.fullmatch(r'[a-z][a-z0-9_-]{0,31}-ch[1-8]\.npz',name)
                        and _digest(root/name)==record['sha256'],'派生ファイル不一致')
                with np.load(root/name,allow_pickle=False) as data:
                    require(np.array_equal(data['frequency'],core.GRID),'周波数軸不一致')
                    values=data['values']
                    valid &= baseline_review.repeat_mask(values,data['valid'],cfg)
                lo,hi=output['correction_hz']
                valid &= (core.GRID>=lo)&(core.GRID<=hi)
                limited |= any(r['status']!='verified_archive' for r in record['repeats'])
                eq=filters.equalizer_response(profile['peq'][key],core.FS,core.GRID)[1]
                signals.append(np.array([values.mean(0),values.mean(0)+eq]))
            delta=signals[0]-signals[1]
            if not valid.any():
                continue
            points=[list(np.round(row,3)) if ok else None for row,ok in zip(np.column_stack((core.GRID,delta.T)),valid)]
            samples=[r for r in points if r]
            title={'driver_left':'左','driver_right':'右','driver_center':'中央'}.get(pos,pos)
            pieces.append('<article><h2>運転席 '+escape(title)+'　'+escape(outputs[left]['name']+' − '+outputs[right]['name'])+'</h2>')
            if limited:
                pieces.append('<small>全体 SNR 不足の反復を含むため、帯域限定の参考値です。</small>')
            pieces.append(chart(points))
            initial=int(np.argmax(np.abs(np.array(samples)[:,1])))
            pieces.append(f'<input aria-label="周波数" type="range" min="0" max="{len(samples)-1}" value="{initial}"><output></output>')
            pieces.append('<script type="application/json">'+json.dumps(samples,allow_nan=False)+'</script></article>')
    pieces.append('<small>常用登録 '+escape(profile['id'])+'<br>再解析 '+escape(report['replay_id'])+'</small></main>')
    pieces.append('''<script>
for(const card of document.querySelectorAll('article')){
 const data=JSON.parse(card.querySelector('script').textContent),slider=card.querySelector('input');
 const svg=card.querySelector('svg'),line=svg.querySelector('line');
 slider.oninput=()=>{
   const [hz,a,b]=data[slider.value],x=52+834*Math.log(hz/20)/Math.log(1000);
   line.setAttribute('x1',x);line.setAttribute('x2',x);line.setAttribute('opacity',0.8);
   const label=v=>v===0?'0.00 dB':(v>0?'左 +':'右 +')+Math.abs(v).toFixed(2)+' dB';
   card.querySelector('output').textContent=hz.toFixed(1)+' Hz　基準 '+label(a)+'　常用予測 '+label(b);
 };
 svg.onclick=e=>{
   const rect=svg.getBoundingClientRect(),x=(e.clientX-rect.left)*900/rect.width;
   const d=r=>Math.abs(52+834*Math.log(r[0]/20)/Math.log(1000)-x);
   slider.value=data.reduce((i,r,j)=>d(r)<d(data[i])?j:i,0);slider.oninput();
 };
 slider.oninput();
}
</script></html>''')
    return ''.join(pieces)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--design',required=True)
    key=cli.parse_args().design
    require(re.fullmatch('[a-f0-9]{32}',key),'設計ID不正')
    folder=RUNS_DIR/'replay_design'/key
    report=read(folder/'report.json')
    require(re.fullmatch('[a-f0-9]{32}',report['replay_id']),'再解析ID不正')
    source=RUNS_DIR/'acoustic_replay'/report['replay_id']/'report.json'
    require(_digest(source)==report['replay_sha256'],'再解析記録不一致')
    content=render(report,read(source))
    with (folder/'stereo.html').open('x',encoding='utf-8') as f:
        f.write(content)
    print(folder/'stereo.html')
