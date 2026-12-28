"""Protected, concurrent RCA comparison bus. Only compile for normal playback."""
from copy import deepcopy
import json
import math

from .backend import active_outputs
from .camilla import impulse_l1_bound, input_steps, output_step
from .filters import signal_sos
from .model import fingerprint
from .paths import CONFIG_DIR
from .usb_level_check import require


def profile(config, manifest):
    if config['source'] != 'rca' or manifest.get('comparison_inputs') or manifest.get('source')=='measurement':
        return None
    spec = json.loads((CONFIG_DIR/'rca_comparison.json').read_text())
    require(spec['schema_version']==1 and spec['inputs']==[3,4], '比較入力設定不正')
    if config['hat_workflow']['playback_device'] != spec['device']:
        return None
    routes = {}
    for row in active_outputs(config):
        route = spec['outputs'].get(row['id'])
        if not route or row['model'] != route['model'] or row['protection_hz'] != route['protection_hz']:
            continue
        require(route['channel']==row['physical_channel'] and route['input'] in spec['inputs']
                and row['route']==[int(ch==route['input']) for ch in spec['inputs']],
                '比較入力の左右または物理出力が設定と異なります')
        routes[row['id']] = route
    if not routes:
        return None
    require(not set(config['input_channels']) & set(spec['inputs']), '補正入力と比較入力が重複しています')
    return dict(spec, outputs=routes)


def primary(native, manifest):
    """Remove only the generated playback extension before validation or input rebinding."""
    if 'parallel_rca' not in manifest:
        require('comparison_sum' not in native['mixers'], '比較経路の記録がありません')
        return native,manifest
    n,m = deepcopy(native),deepcopy(manifest)
    saved = m.pop('parallel_rca')
    count = n['devices']['playback']['channels']
    n['mixers'].pop('comparison_sum')
    mixer = n['mixers']['routing']
    mixer['channels']['out'] = count
    mixer['mapping'] = mixer['mapping'][:count]
    n['pipeline'] = n['pipeline'][:saved['main_steps']]
    for name in saved['filters']:
        del n['filters'][name]
    require(fingerprint(n)==saved['main_hash'], '比較経路の主信号が変更されています')
    m['configuration_hash'] = saved['main_hash']
    return n,m


def playback(config, native, manifest):
    """Expand internal buses, protect the dry input, then limit each physical sum."""
    spec = profile(config,manifest)
    if not spec:
        return native,manifest
    require('parallel_rca' not in manifest and native['devices']['capture']['device']==spec['device']
            and native['devices']['capture']['channels']==config['physical_inputs']
            and manifest['configuration_hash']==fingerprint(native), '比較経路の入力機器または構成不一致')
    n,m = deepcopy(native),deepcopy(manifest)
    mixer = n['mixers']['routing']
    count = n['devices']['playback']['channels']
    require(mixer['channels']['out']==count and len(mixer['mapping'])==count
            and sum(step['type']=='Mixer' for step in n['pipeline'])==1
            and all(step['type']=='Filter' and all(ch+1 in config['input_channels'] for ch in step['channels'])
                    for step in input_steps(n)), '比較入力に補正が混入する構成です')
    saved = dict(main_hash=fingerprint(native), main_steps=len(n['pipeline']), filters=[],
                 profile=spec, peak_bounds_dbfs={})
    rows = {r['physical_channel']:r for r in active_outputs(config)}
    def source(index):
        return dict(channel=index, gain=1., scale='linear', inverted=False)
    mapping, limits = [],[]
    for index,route in enumerate(mixer['mapping'][:count]):
        require(route['dest']==index, '物理チャンネルの順序不正')
        sources = []
        if not route.get('mute'):
            row = rows[index+1]
            item = next(v for v in m['outputs'] if v['physical_channel']==index+1)
            require(not item['muted'] and all(s['channel']+1 in config['input_channels'] for s in route['sources']),
                    '主信号の入力割当不正')
            sources.append(source(index))
            ref = spec['outputs'].get(row['id'])
            if ref:
                stage = output_step(n,index)
                limit = stage['names'][-1]
                require(n['filters'][limit]['type']=='Limiter' and n['filters'][limit]['parameters']
                        ==dict(soft_clip=False,clip_limit=item['cap_dbfs']) and item['cap_dbfs']<=row['cap_dbfs'],
                        '比較再生の最終制限不正')
                bus = len(mixer['mapping'])
                mixer['mapping'].append(dict(dest=bus,mute=False,sources=[source(ref['input']-1)]))
                names = [name for name in stage['names'] if '_headroom_' in name]
                for name in names:
                    filt = n['filters'][name]
                    require(filt['type']=='Gain' and filt['parameters']['gain']<=0,'比較入力ゲイン不正')
                sos = signal_sos(dict(protection_hz=row['protection_hz'],order=row['order'],
                                      crossover=ref['crossover']),config['sample_rate'])
                for j,(b0,b1,b2,a0,a1,a2) in enumerate(sos):
                    name = f"reference_{row['physical_channel']}_{j}_{m['created_date']}"
                    require(name not in n['filters'], '比較経路のフィルター名重複')
                    n['filters'][name] = dict(type='Biquad',parameters=dict(type='Free',
                        b0=b0/a0,b1=b1/a0,b2=b2/a0,a1=a1/a0,a2=a2/a0))
                    names.append(name)
                    saved['filters'].append(name)
                n['pipeline'].append(dict(type='Filter',channels=[bus],names=names))
                sources.append(source(bus))
                limits.append(dict(type='Filter',channels=[index],names=[limit]))
                # The original branch ends in its own limiter. Bound the sum before the final limiter.
                saved['peak_bounds_dbfs'][row['id']] = 20*math.log10(10**(item['cap_dbfs']/20)+impulse_l1_bound(sos))
        mapping.append(dict(dest=index,mute=not sources,sources=sources))
    require(len(limits)==len(spec['outputs']), '比較経路の有効出力数不一致')
    mixer['channels']['out'] = len(mixer['mapping'])
    n['mixers']['comparison_sum'] = dict(channels={'in':mixer['channels']['out'],'out':count},mapping=mapping)
    n['pipeline'].append(dict(type='Mixer',name='comparison_sum'))
    n['pipeline'].extend(limits)
    m.update(parallel_rca=saved,configuration_hash=fingerprint(n))
    return n,m
