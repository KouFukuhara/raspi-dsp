"""Opt-in reusable acoustic baseline. Evidence here never authorizes application."""
import hashlib
import json
import shutil

import numpy as np

from . import crossover, diagnostics, collection_quality
from .measurement import output_plan, ranges
from .model import fingerprint
from .numerics import core
from .paths import CONFIG_DIR


def plan(config):
    from .hat_workflow import selected_positions, verification_paths, multipoint_comparison_settings
    spec=json.loads((CONFIG_DIR/'development_baseline.json').read_text())
    rows=output_plan(config)
    positions=selected_positions(config,'multi')
    groups=[name for name,_ in verification_paths(config,rows)]
    count=config['measurement']['repeats']
    if (spec['schema_version']!=1 or spec['snr_mode']!='quiet'
            or type(spec['retries_per_repeat']) is not int or not 0<=spec['retries_per_repeat']<=1
            or type(spec['move_reserve_seconds']) is not int or not 0<=spec['move_reserve_seconds']<=300
            or type(spec['min_free_mib']) is not int or spec['min_free_mib']<=0
            or len(positions)!=3 or len(set(positions))!=3 or count<2
            or set(groups)!={'left','right','all'} or not config['hat_workflow'].get('advanced')):
        raise ValueError('開発用基準には3地点・2反復以上・左右と同相全体・時間基準が必要です')
    fixed=crossover.search_options(config,rows)
    if spec['fixed_crossover_trial'] not in fixed['trials']:
        raise ValueError('固定クロスが候補設定にありません')
    fixed['trials']=[spec['fixed_crossover_trial']]
    crossover.fixed_config(config,fixed)
    duration=min(4,config['measurement']['duration_s'])
    n=len(positions)
    paths=n*(len(rows)+len(groups))
    sweeps=2*count*paths
    diag=dict(diagnostics.settings(),auto=True)
    signal=sweeps*(duration+.9)+paths*config['hat_workflow']['signal_seconds']*config['measurement']['level_search']['max_attempts']
    signal+=n*sum(diagnostics.profile_signal_cost(r,diag,config) for r in rows)
    wall=sweeps*(duration+15)+paths*8+n*sum(diagnostics.profile_wall_cost(r,diag,config) for r in rows)
    limits=multipoint_comparison_settings()
    if signal>limits['max_total_signal_seconds'] or wall>limits['max_job_seconds']:
        raise ValueError('開発用基準の見積もりが承認可能な時間を超えます')
    return dict(**spec,**collection_quality.requirements(config),outputs=[r['id'] for r in rows],positions=positions,groups=groups,
                repeats=count,duration_s=duration,sweeps=sweeps,diagnostic_paths=n*len(rows),
                estimated_seconds=round(wall),estimated_signal_seconds=round(signal,2),
                estimated_with_moves_seconds=round(wall+(n-1)*spec['move_reserve_seconds']),
                diagnostic_hash=fingerprint(diag),search_hash=fingerprint(crossover.search_plans(config,rows)),
                fixed_plan_hash=fingerprint(fixed),budget=limits)


def verify(config,options,folder):
    approved=options['development']
    if (not isinstance(approved,dict) or fingerprint(approved)!=fingerprint(plan(config))
            or fingerprint(options.get('fixed_crossover_plan'))!=approved['fixed_plan_hash']
            or options.get('layout')!='multi' or options.get('snr_mode')!=approved['snr_mode']
            or options.get('multipoint_budget')!=approved['budget']
            or not all(options.get(k) is True for k in ('measurement_only','timing','virtual_design','compare_filters','diagnostic_optimization'))
            or any(options.get(k) for k in ('electrical_diagnostics','electrical_source_run','retry_from','crossover','diagnostic_request','input_eq_source'))):
        raise ValueError('開発用基準の条件が一致しません。再読込して確認してください')
    if shutil.disk_usage(folder).free<approved['min_free_mib']*1024**2:
        raise ValueError('開発用基準の保存に必要な空き容量がありません')


def offline_config(config,source):
    """Restore measured routing under the same settings, retaining the new target."""
    report=json.loads((source/'report.json').read_text())
    conditions=json.loads((source/'conditions.json').read_text())
    expected=report.get('feedback_transaction',{}).get('conditions_hash')
    if (expected and fingerprint(conditions)!=expected) or conditions['settings_hash']!=fingerprint(config):
        raise ValueError('基準測定の承認条件不一致')
    options=conditions['options']
    if options.get('development'):
        if not expected or report.get('options')!=options or report.get('feedback_transaction',{}).get('state')!='restored':
            raise ValueError('開発用の測定計画を照合できません')
        verify_inventory(source,report)
    result=crossover.fixed_config(config,options.get('fixed_crossover_plan'))
    if options.get('virtual_design'):
        result['measurement']['duration_s']=min(result['measurement']['duration_s'],4)
    result['quality']['snr_mode']=options.get('snr_mode',result['quality']['snr_mode'])
    if options.get('development'):
        result['quality']['check_post_noise']=True
    result['quality']['full_band_measurement']=bool(options.get('compare_filters'))
    return result


def audit(directory,config,position,outputs,evidence):
    """Inventory one position while still muted there. Inspect only this point's NPZs."""
    from .measurement_model import _repeat, validate_coherent_model
    root=directory/'initial-positions'/position
    shared=root/'shared-reference'
    repeats=config['measurement']['repeats']
    missing=[]
    records=[]
    warnings=[]
    usable={}
    excluded=[]
    raw_sizes={}
    def check(folder,key,phase=False,independent=False):
        masks=[]
        values=[]
        for i in range(1,repeats+1):
            file=info=None
            try:
                if independent:
                    file=folder/f'phase-A-{i}.npz'
                    info=json.loads(file.with_suffix('.json').read_text())
                else:
                    file,info=_repeat(folder,i)
                with np.load(file,allow_pickle=False) as data:
                    valid=data['valid'].copy()
                    if phase:
                        valid &= data['phase_valid']
                    if (info.get('passed') is False or not np.array_equal(data['frequency'],core.GRID)
                            or not valid.any() or not np.isfinite(data['magnitude'][valid]).all()
                            or not np.isfinite(data['raw_ir']).all() or not bool(data['post_noise_checked'])
                            or not np.isfinite(data['band_snr_db'][valid]).all()):
                        raise ValueError('有効データ不足')
                    values.append(data['magnitude'])
                masks.append(valid)
                records.append(dict(path=str(file.relative_to(directory)),quality_hash=fingerprint(info),
                                    sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
                for suffix in ('-signal.wav','-recording.wav'):
                    raw=file.with_name(file.stem+suffix)
                    if not raw.is_file() or not raw.stat().st_size:
                        missing.append(f'{key} #{i} {suffix}')
                    else:
                        raw_sizes[str(raw.relative_to(directory))]=raw.stat().st_size
            except (KeyError,ValueError,OSError):
                if file is not None and info is not None and file.is_file():
                    excluded.append(dict(path=str(file.relative_to(directory)),quality_hash=fingerprint(info),
                                         sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
                missing.append(f'{key} #{i}')
        if len(masks)==repeats:
            from .baseline_review import repeat_mask
            mask=repeat_mask(np.asarray(values),masks,config)
            usable[key]=ranges(mask)
            if not mask.any():
                warnings.append(key+' 反復共通帯域なし')
    results={item['id']:item for item in outputs}
    for row in output_plan(config):
        key=row['id']
        check(root/f"ch{row['physical_channel']}",key)
        check(shared/key,'共通基準 '+key,True)
        diagnostic=results.get(key,{}).get('diagnostics',{}).get('A',{})
        if diagnostic.get('accepted') is not True or not diagnostic.get('valid_frequency_hz'):
            warnings.append(key+' 歪み診断の有効帯域なし')
    verified={}
    try:
        coherent=validate_coherent_model(directory,config,[position])
    except (OSError,KeyError,ValueError):
        coherent={}
        warnings.append('共通基準の独立検証不可')
    readiness=collection_quality.gaps(config,coherent,evidence,position)
    if readiness['anchor_bins']<24:
        warnings.append('500–2000 Hzの左右・同相共通基準不足')
    for name,gaps in readiness['missing_ranges_hz'].items():
        item=evidence['paths'].get(name,{})
        group=shared/'groups'/('combined-'+name)
        check(group,'合成 '+name)
        check(group,'独立位相 '+name,True,True)
        if not item.get('common_bins'):
            warnings.append(name+' 合成の反復共通帯域なし')
        elif not item.get('bass_complete'):
            warnings.append(name+' 60–120 Hzに未確認帯域あり')
        verified[name]=coherent.get((position,name),{}).get('phase_verified_ranges_hz',[])
        if not verified[name]:
            warnings.append(name+' 独立検証済み位相なし')
        elif gaps['phase']:
            warnings.append(name+' クロス候補の比較帯域に独立位相の不足あり')
        if gaps['amplitude']:
            warnings.append(name+' クロス候補の比較帯域に振幅の不足あり')
    return dict(readiness,records=records,raw_sizes=raw_sizes,metadata=metadata(directory,root),
                outputs_hash=fingerprint(outputs),excluded=excluded,expected=2*repeats*(len(output_plan(config))+len(evidence['paths'])),
                repeat_ranges_hz=usable,missing=missing,warnings=warnings,phase_verified_ranges_hz=verified,application_allowed=False)


def metadata(source,root):
    patterns=('ch*/A-configuration.json','ch*/A-manifest.json','ch*/level.json',
              'ch*/diagnostic-A/*.json','shared-reference/report.json',
              'shared-reference/*/configuration.json','shared-reference/groups/*/*configuration.json',
              'shared-reference/groups/*/measurement-manifest.json','shared-reference/groups/*/level.json')
    from .measurement_model import _digest
    return {str(p.relative_to(source)):_digest(p)
            for pattern in patterns for p in root.glob(pattern)}


def verify_inventory(source,report):
    """Check the recorded NPZ set and digests before using a development baseline."""
    import re
    points=report.get('collection',{}).get('positions',{})
    if not points or set(points)!=set(report.get('positions',[])):
        raise ValueError('地点別の保存記録が不足しています')
    for position,summary in points.items():
        if not re.fullmatch(r'[a-z][a-z0-9_-]{0,31}',position):
            raise ValueError('測定位置不正')
        root=source/'initial-positions'/position
        inventory=json.loads((root/'collection.json').read_text())
        if fingerprint(inventory)!=summary.get('inventory_hash'):
            raise ValueError('収録一覧の変更を検出しました')
        if 'metadata' in inventory:
            outputs=[p['outputs'] for p in report.get('initial_positions',[]) if p['position']==position]
            if (len(outputs)!=1 or fingerprint(outputs[0])!=inventory['outputs_hash']
                    or metadata(source,root)!=inventory['metadata']):
                raise ValueError('経路・マイクレベル・診断記録の変更を検出しました')
            for key,size in inventory['raw_sizes'].items():
                raw=(source/key).resolve()
                if not raw.is_relative_to(root.resolve()) or not raw.is_file() or raw.stat().st_size!=size:
                    raise ValueError('保存波形の欠落またはサイズ変更を検出しました')
        records=inventory['records']+inventory['excluded']
        expected={entry['path'] for entry in records}
        actual={str(path.relative_to(source)) for pattern in ('ch*/A-*.npz','shared-reference/*/A-*.npz',
                'shared-reference/groups/combined-*/A-*.npz','shared-reference/groups/combined-*/phase-A-*.npz')
                for path in root.glob(pattern)}
        if actual!=expected:
            raise ValueError('収録一覧と測定ファイルの組み合わせが一致しません')
        for entry in records:
            path=(source/entry['path']).resolve()
            if (not path.is_relative_to(root.resolve()) or path.suffix!='.npz'
                    or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']
                    or fingerprint(json.loads(path.with_suffix('.json').read_text()))!=entry['quality_hash']):
                raise ValueError('保存した応答と収録一覧が一致しません')
