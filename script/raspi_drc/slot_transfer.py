"""Portable correction parameters. Only the receiving Pi compiles the DSP path."""
from copy import deepcopy
from datetime import date
import json
import math
import re

import numpy as np

from . import camilla, combined, hat_profile as hp, parallel_input
from .camilla_readonly import Camilla
from .model import active_outputs, atomic_json, fingerprint, load, number, require

MAX_BYTES = 2 * 1024 * 1024
FORMAT = 'raspi-dsp-slot-v1'


def extras(native, names, prefix):
    values = []
    for name in names:
        if name.startswith(prefix):
            f = native['filters'][name]
            p = f['parameters']
            require(f['type']=='Biquad' and p['type']=='Free', '追加フィルター形式不正')
            values.append([p[k] for k in ('b0','b1','b2','a1','a2')])
    return values


def export_profile(config, slot, client_factory=Camilla):
    if slot == 'active':
        entry = hp.saved_candidate()
        require(entry is not None and entry['settings_hash']==fingerprint(config), '登録済み構成を確認してください')
        client = client_factory()
        try:
            require(client.command('GetState')=='Running' and
                    fingerprint(json.loads(client.command('GetConfigJson')))==entry['configuration_hash'],
                    '現在の再生構成と登録が異なります')
        finally:
            client.close()
        folder = hp.directory(entry['id'])
        native = hp.read(folder/'candidate.json')
        name = next((e['name'] for e in hp.slots().values() if e and
                     e['configuration_hash']==entry['configuration_hash']), '現在の構成')
    else:
        require(type(slot) is int and 1 <= slot <= hp.SLOT_COUNT, 'スロット番号不正')
        entry = hp.slots()[str(slot)]
        require(entry, '空きスロットです')
        folder = hp.directory(entry['id'])
        _, native = hp.slot_candidate(folder,entry,config)
        name = entry['name']
    m = hp.read(folder/'manifest.json')
    require(fingerprint(native)==m['configuration_hash'] and not m.get('comparison_inputs')
            and m.get('playback_gain_mode')=='unity_final_only', '通常再生用スロットに保存してください')
    hp.check_slot_path(config,m,native)
    native,m = parallel_input.primary(native,m)
    inputs = camilla.input_steps(native)
    shelves = [extras(native,s['names'],('balance_', 'bass_trim_', 'portable_input_')) for s in inputs]
    require(not any(shelves) or len(shelves)==2 and shelves[0]==shelves[1], '左右の追加EQが異なります')
    eq=deepcopy(m.get('input_eq',{}))
    for side,item in eq.items():
        if item.get('fir') is not None:
            item['fir']=next(f['parameters']['values'] for n,f in native['filters'].items()
                             if n.startswith(f'input_{side}_fir_'))
    outputs = {}
    for row in m['outputs']:
        if row['muted']:
            continue
        names = camilla.output_step(native,row['physical_channel']-1)['names']
        firs = [native['filters'][n]['parameters']['values'] for n in names if native['filters'][n]['type']=='Conv']
        require(len(firs)<=1 and (fingerprint(firs[0]) if firs else None)==row.get('fir_sha256'), '出力FIR不一致')
        outputs[row['id']] = dict(peq=row.get('peq',[]), fir=firs[0] if firs else None,
            crossover=row.get('crossover',[]), delay=row.get('delay_samples',0),
            phase=extras(native,names,('door_phase_', 'portable_phase_')),
            cap=row['cap_dbfs'], band=row['protection_hz'], route=row['route'])
    data = dict(format=FORMAT, created_date=m.get('portable_date',m['created_date']), name=name,
                sample_rate=m['sample_rate'], outputs=outputs, input_eq=eq,
                shelves=shelves[0] if shelves else [])
    content = json.dumps(dict(profile=data,sha256=fingerprint(data)), ensure_ascii=False,allow_nan=False,
                         separators=(',',':'))
    require(len(content.encode())<=MAX_BYTES, 'ファイルが大きすぎます')
    return dict(filename=f"raspi-dsp-{data['created_date']}-slot-{slot}.json",content=content)


def decode(content, config):
    require(isinstance(content,str) and len(content.encode())<=MAX_BYTES, 'ファイルサイズ不正')
    package=json.loads(content)
    data=package['profile']
    require(package['sha256']==fingerprint(data) and data['format']==FORMAT
            and set(data)=={'format','created_date','name','sample_rate','outputs','input_eq','shelves'},
            'ファイル形式またはチェックサム不一致')
    require(date.fromisoformat(data['created_date']).isoformat()==data['created_date']
            and data['sample_rate']==config['sample_rate'], '作成日またはサンプルレート不一致')
    require(isinstance(data['name'],str) and 1<=len(data['name'].strip())<=40, '名前不正')
    def check_eq(item):
        require(isinstance(item,dict), '補正項目不正')
        fir=item.get('fir')
        if fir is not None:
            require(isinstance(fir,list) and len(fir) in (256,512,1024,2048,4096)
                    and all(type(x) in (int,float) and math.isfinite(x) and abs(x)<=1.001 for x in fir),
                    'FIR形式不正')
    require(isinstance(data['input_eq'],dict) and set(data['input_eq'])<={'left','right'}, '入力EQ不正')
    for eq in data['input_eq'].values():
        check_eq(eq)
    outputs=data['outputs']
    require(isinstance(outputs,dict) and 1<=len(outputs)<=8,'出力数不正')
    for key,row in outputs.items():
        check_eq(row)
        require(isinstance(row['band'],list) and len(row['band'])==2 and isinstance(row['route'],list)
                and len(row['route'])==2 and all(type(n) in (int,float) for n in row['band']+row['route'])
                and isinstance(row['crossover'],list) and len(row['crossover'])<=2, '帯域・経路の表示情報不正')
        number(row['cap'],-90,0,'出力上限')
        require(re.fullmatch(r'[A-Za-z0-9_-]{1,64}',key) and key!='-'
                and set(row)=={'peq','fir','delay','crossover','phase','band','route','cap'}, '出力項目不正')
        require(type(row['delay']) is int and row['delay']>=0, '遅延不正')
    return data


def biquad(values, phase):
    """Accept only stable all-pass or non-boosting input sections."""
    require(isinstance(values,list) and len(values)==5, '追加EQ係数不正')
    b0,b1,b2,a1,a2 = [number(x,-4,4,'追加EQ係数') for x in values]
    if phase:
        require([b0,b1,b2]==[a2,a1,1], '全域通過係数不正')
    # |H|² bounds reduce to quadratic inequalities in cos(w), including extrema.
    def squared(x,y,z):
        return np.array([4*x*z,2*y*(x+z),(x-z)**2+y*y])
    b,a = squared(b0,b1,b2),squared(1,a1,a2)
    for u,v,w in (a-b,b-0.25*a):
        points=[-1,1]
        if u>0 and abs(v)<2*u:
            points.append(-v/(2*u))
        require(min((u*x+v)*x+w for x in points)>=-1e-13, '追加EQの利得制約違反')
    require(max(abs(np.roots([1,a1,a2])))<.9999, '追加EQが不安定です')
    bound=camilla.impulse_l1_bound([[b0,b1,b2,1,a1,a2]])
    require(math.isfinite(bound) and bound<=6, '追加EQのピーク上限違反')
    return dict(type='Biquad',parameters=dict(type='Free',b0=b0,b1=b1,b2=b2,a1=a1,a2=a2)),bound


def compile_profile(config, data, mapping, *, measurement=False):
    from .joint_refinement import slot_budget
    design=deepcopy(slot_budget(config))
    local={r['id']:r for r in active_outputs(design)}
    require(local and isinstance(mapping,dict) and set(mapping)==set(local), '全有効出力の対応を確認してください')
    peqs,firs,delays,phases={},{},{},{}
    for key,row in local.items():
        source=mapping[key]
        if source is None:
            continue
        item=data['outputs'][source]
        row['cap_dbfs']=min(row['cap_dbfs'],number(item['cap'],-90,0,'出力上限'))
        peqs[key]=item['peq']
        if item['fir'] is not None:
            firs[key]=item['fir']
        if item['delay']:
            delays[key]=item['delay']
        if not row.get('crossover'):
            row['crossover']=item['crossover']
        phases[key]=item['phase']
    require(peqs, '移行する出力を選択してください')
    device=design['hat_workflow']['playback_device']
    capture=device if design['source']=='rca' else design['airplay_capture_device']
    native,m=camilla.protected_preview(design,capture,device,filters=peqs,firs=firs,
                                       delays=delays,input_eq=data['input_eq'])
    stamp=m['created_date']
    shelves=data['shelves']
    require(isinstance(shelves,list) and len(shelves)<=2, '入力追加EQ数不正')
    common=1.
    for index,values in enumerate(shelves):
        name=f'portable_input_{index}_{stamp}'
        native['filters'][name],bound=biquad(values,False)
        common*=bound
        steps=camilla.input_steps(native)
        require(len(steps)==2,'左右入力EQを確認してください')
        for step in steps:
            step['names'].insert(index,name)
    for row in m['outputs']:
        if row['muted']:
            continue
        phase=phases.get(row['id'],[])
        require(isinstance(phase,list) and len(phase)<=1, '全域通過段数不正')
        row['routed_input_l1_bound']*=common
        if phase:
            name=f"portable_phase_{row['physical_channel']}_{stamp}"
            native['filters'][name],bound=biquad(phase[0],True)
            camilla.output_step(native,row['physical_channel']-1)['names'].insert(-1,name)
            row['impulse_l1_bound']*=bound
    m.update(configuration_hash=fingerprint(native),portable_date=data['created_date'])
    if measurement:
        # Retain the measurement headroom stage and exclude parallel playback.
        # Extra input shelves must be included in the stereo sweep bounds.
        if common!=1.:
            m['input_eq_l1_bounds']=[v*common for v in m['input_eq_l1_bounds']]
        return native,m
    native,m=combined.unity_playback(native,m)
    native,m=parallel_input.playback(config,native,m)
    hp.check_slot_path(config,m,native)
    return native,m


def transfer(body, client_factory=Camilla):
    from . import web_design
    with hp.hardware_lock():
        cfg=load()
        entries=hp.slots()
        require(body.get('revision')==fingerprint(entries) and not hp.pending() and
                not (hp.RUNS_DIR/'usb_filter_trials/active.json').exists(), 'スロットと試聴状態を再確認してください')
        action=body['action']
        if action=='export':
            return export_profile(cfg,body['slot'],client_factory)
        data=decode(body['content'],cfg)
        if action=='preview':
            targets=[dict(id=r['id'],name=r['name'],band=r['protection_hz'],cap=r['cap_dbfs'],
                          crossover=r.get('crossover',[]),route=r['route']) for r in active_outputs(cfg)]
            sources=[dict(id=k,cap=v['cap'],band=v['band'],route=v['route'],crossover=v['crossover'],
                          peq=len(v['peq']),fir=len(v['fir'] or []),delay=v['delay']) for k,v in data['outputs'].items()]
            return dict(name=data['name'],created=data['created_date'],sources=sources,targets=targets,
                        settings=fingerprint(cfg),profile=fingerprint(data))
        slot=body['slot']
        require(action=='import' and body.get('confirmed') is True and type(slot) is int
                and 1<=slot<=hp.SLOT_COUNT and body['settings']==fingerprint(cfg)
                and body['profile']==fingerprint(data), '取込先と構成を再確認してください')
        native,m=compile_profile(cfg,data,body['mapping'])
        folder=hp.RUNS_DIR/'hat_measurement'
        folder.mkdir(parents=True,exist_ok=True)
        entry=hp.store_snapshot(folder/fingerprint(data)[:32],data['name'],cfg,native,m,{},client_factory)
        web_design.backup_slot(entries[str(slot)])
        entries[str(slot)]=entry
        atomic_json(hp.RUNS_DIR/'hardware_check/filter_slots.json',entries)
        return dict(slot=slot,id=entry['id'])
