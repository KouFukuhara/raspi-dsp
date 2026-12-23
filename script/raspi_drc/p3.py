"""Explicit offline research CLI. Never contacts a live device or service."""
import argparse
import csv
from datetime import date
import json
from pathlib import Path
import uuid

import numpy as np

from . import trials
from .model import atomic_json
from .paths import RUNS_DIR


def _table(path, rows):
    with path.open('x',encoding='utf-8',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main(arguments=None):
    parser = argparse.ArgumentParser(description='P3 オフライン解析。音声デバイスは使用しません。')
    commands = parser.add_subparsers(dest='mode',required=True)
    commands.add_parser('plan',help='処理予算表と比較試験の記入用紙を作成')
    commands.add_parser('synthetic',help='36条件を短い合成信号で比較')
    for kind in ('realtime','stdio'):
        ingest = commands.add_parser(kind,help='収録済みの処理時間と観測値を集計')
        ingest.add_argument('record',type=Path)
        ingest.add_argument('times',type=Path,help='1チャンクごとの処理時間ms、1次元npy')
    commands.add_parser('summary',help='独立測定・聴取表の集計').add_argument('protocol',type=Path)
    diag = commands.add_parser('rank',help='保存済みモデルから低域の特異値比を確認')
    diag.add_argument('model',type=Path)
    diag.add_argument('--outputs',nargs='+',required=True)
    diag.add_argument('--band',nargs=2,type=float,required=True)
    phase = commands.add_parser('phase',help='共通基準付きAと固定入力補正を比較')
    phase.add_argument('run',type=Path)
    phase.add_argument('design',type=Path)
    phase.add_argument('arrivals',type=Path)
    phase.add_argument('--side',choices=('left','right'),required=True)
    phase.add_argument('--taps',type=int,choices=(1024,2048,4096),default=1024)
    phase.add_argument('--delay',type=float,default=0.)
    args = parser.parse_args(arguments)
    folder = RUNS_DIR/'offline_design'/f'{date.today().isoformat()}-p3-{args.mode}-{uuid.uuid4().hex}'
    folder.mkdir(parents=True)
    if args.mode=='plan':
        _table(folder/'budget.csv',[dict(case,**dict.fromkeys(('kind','source','stage','duration_s',
               'p50_ms','p99_ms','max_ms',*trials.OBSERVATIONS,'passed'))) for case in trials.matrix()])
        form = trials.protocol()
        atomic_json(folder/'protocol.json',form)
        _table(folder/'listener.csv',[dict(session=i+1,trial=j+1,answer='',preference='')
            for i,session in enumerate(form['sessions']) for j,_ in enumerate(session['listening'])])
        atomic_json(folder/'performance-form.json',dict(case=trials.matrix()[0],
            **dict.fromkeys(('source','stage','configuration_id','conditions','duration_s',*trials.OBSERVATIONS))))
        return folder
    if args.mode=='summary':
        report = trials.summary(_read(args.protocol))
        _table(folder/'measurements.csv',[dict(condition=k,**v) for k,v in report['conditions'].items()])
        atomic_json(folder/'listening.json',report['listening'])
    elif args.mode=='synthetic':
        report = [trials.synthetic(c) for c in trials.matrix()]
        _table(folder/'synthetic.csv',[dict(row['case'],**{k:v for k,v in row.items() if k!='case'}) for row in report])
    elif args.mode in ('stdio','realtime'):
        times = np.load(args.times,allow_pickle=False,mmap_mode='r')
        if times.ndim!=1 or len(times)>6_000_000 or times.dtype.kind not in 'fiu':
            raise ValueError('1回8時間相当までの数値配列を指定してください')
        report = trials.performance(args.mode,_read(args.record),times)
    elif args.mode=='rank':
        from .mimo_study import inspect_model
        data = _read(args.model/'report.json')
        report = inspect_model(args.model/'coherent-model.npz',data['positions'],args.outputs,args.band)
        report.update(source_id=args.model.name,band_hz=args.band)
    else:
        from .phase_study import from_run
        from .crossover import fixed_config
        from .hat_workflow import prepared_config
        from .model import fingerprint
        measurement = _read(args.run/'report.json')
        design = _read(args.design/'report.json')
        config = prepared_config(_read(args.run/'conditions.json')['config'])
        if (fingerprint(config)!=design['settings_hash'] or measurement['positions']!=design['positions']
                or design.get('coherent_source_run',args.run.name)!=args.run.name
                or measurement.get('settings_hash')!=design['settings_hash']):
            raise ValueError('測定と設計の条件が一致しません')
        config = fixed_config(config,measurement.get('options',{}).get('fixed_crossover_plan'))
        config['target_points'] = measurement['target_points']
        report = from_run(args.run,config,measurement['positions'],args.side,
            design.get('input_eq_design',{}),_read(args.arrivals),taps=args.taps,requested_delay=args.delay)
        report.update(source_id=args.run.name,design_id=args.design.name,simulated=measurement.get('simulated'))
    atomic_json(folder/(args.mode+'.json'),report)
    return folder


if __name__=='__main__':
    print(main())
