"""Compile level-matched, protected measurements of coherent output groups."""
from copy import deepcopy

import numpy as np
from scipy.signal import butter, sosfilt, sosfreqz, fftconvolve

from .camilla import configure_measurement_capture, impulse_l1_bound, protected_preview, routing_step, output_step, input_steps
from .measurement import ranges
from .model import fingerprint
from .numerics import core
from .feedback import evaluate, common_reliable_band, acceptance
from .filters import signal_sos, validate_filters
from .usb_level_check import require


def groups(rows, selected, *, input_side=False):
    """Preserve the signed normal routing weights for L, R and correlated L+R."""
    result = []
    seen = set()
    for name in ('all', 'left', 'right'):
        if name not in selected:
            continue
        weights = {row['id']: (sum(row['route']) if name == 'all' else row['route'][0 if name == 'left' else 1])
                   for row in rows}
        weights = {row['id']:weights[row['id']] for row in rows
                   if weights[row['id']] or (input_side and name=='all' and any(row['route']))}
        key = tuple(weights.items())
        if weights and (input_side or key not in seen):
            result.append((name, weights))
            seen.add(key)
    return result


def matched_playback(config, capture, playback, filters, firs=None, delays=None, *, profile_date=None, candidate_config=None, baseline_delays=None, input_eq=None, baseline_input_eq=None):
    """Use common conservative headroom across every active output and both paths."""
    a, am = protected_preview(config, capture, playback, delays=baseline_delays, profile_date=profile_date,input_eq=baseline_input_eq)
    b, bm = protected_preview(candidate_config or config, capture, playback, filters=filters, firs=firs, delays=delays, profile_date=profile_date,input_eq=input_eq)
    return match_playback_paths([(a, am), (b, bm)])


def match_playback_paths(paths, *, fixed_gain=None):
    """Apply one gain to the baseline and every competing native configuration."""
    paths = deepcopy(tuple(paths))
    for native, manifest in paths:
        require(manifest.get('configuration_hash') == fingerprint(native), '再生経路構成ハッシュ不一致')
    gain = min(row['headroom_gain_db'] for _, manifest in paths
               for row in manifest['outputs'] if not row['muted'])
    if fixed_gain is not None:
        require(np.isfinite(fixed_gain) and fixed_gain<=gain+1e-8,'固定基準Aの出力余裕が不足')
        gain=float(fixed_gain)
    for native, manifest in paths:
        for details in manifest['outputs']:
            if details['muted']:
                continue
            step = output_step(native,details['physical_channel']-1)
            filt = native['filters'][step['names'][0]]
            require(filt['type'] == 'Gain' and np.isclose(filt['parameters']['gain'], details['headroom_gain_db'], rtol=0, atol=1e-8),
                    '出力ゲイン構成不正')
            details['predicted_peak_bound_dbfs'] += gain-details['headroom_gain_db']
            details['headroom_gain_db'] = gain
            filt['parameters']['gain'] = gain
        manifest['common_safety_db'] = gain
        manifest['configuration_hash'] = fingerprint(native)
    return tuple(paths)


def unity_playback(candidate, manifest):
    """Use the approved final limiter only. Leave measurement and archived paths intact."""
    require(manifest.get('mode') in ('protected_baseline','protected_peq','protected_playback')
            and manifest['configuration_hash']==fingerprint(candidate), '通常再生への変換元が不正です')
    candidate, manifest = deepcopy(candidate), deepcopy(manifest)
    archived = manifest.get('playback_gain_mode') == 'unity_with_input_limit'
    active = [row for row in manifest['outputs'] if not row['muted']]
    require(bool(active), '再生出力がありません')
    for row in active:
        ch = row['physical_channel']
        step = output_step(candidate,ch-1)
        names = step['names']
        filters = candidate['filters']
        cap = row['cap_dbfs']
        require(not step.get('bypassed') and len(names)>=3 and names[1].startswith(f'ch{ch}_protect_')
                and filters[names[1]]['type']=='Biquad'
                and not any(filters[n]['type']=='Limiter' for n in names[1:-1])
                and np.isfinite(cap) and cap<=0 and filters[names[-1]]['type']=='Limiter'
                and filters[names[-1]]['parameters']==dict(clip_limit=cap,soft_clip=False),
                '常用再生の保護段または最終上限が不正です')
        first = filters[names[0]]
        if archived:
            require(names[0].startswith(f'ch{ch}_input_limit_') and first['type']=='Limiter'
                    and first['parameters']==dict(clip_limit=row['input_limit_dbfs'],soft_clip=False)
                    and row['headroom_gain_db']==0, '保存済み前段リミッター不一致')
            del row['input_limit_dbfs']
            row.pop('required_input_limit_dbfs',None)
        else:
            require(names[0].startswith(f'ch{ch}_headroom_') and first['type']=='Gain'
                    and first['parameters']==dict(gain=row['headroom_gain_db']), '測定ゲイン構成不正')
            row['measurement_headroom_gain_db'] = row['headroom_gain_db']
        del filters[names.pop(0)]
        # The pre-limiter bound can exceed full scale. It is not an output guarantee.
        bound = row['impulse_l1_bound'] * row.get('routed_input_l1_bound',sum(map(abs,row['route'])))
        require(np.isfinite(bound) and bound>0, '通常再生のピーク予測が不正です')
        raw = float(20*np.log10(bound))
        row.update(headroom_gain_db=0.,pre_final_peak_bound_dbfs=raw,
                   predicted_peak_bound_dbfs=min(raw,cap),linear_main_max_db=min(0.,cap-raw))
    if 'common_safety_db' in manifest:
        manifest['measurement_common_safety_db'] = manifest.pop('common_safety_db')
    manifest.update(playback_gain_mode='unity_final_only', configuration_hash=fingerprint(candidate))
    return candidate, manifest


def legacy_unity_playback(candidate, manifest):
    """Reconstruct historical candidates for identity checks only."""
    candidate, manifest = deepcopy(candidate), deepcopy(manifest)
    active = [row for row in manifest['outputs'] if not row['muted']]
    threshold = min(row['headroom_gain_db'] + 20*np.log10(row.get('routed_input_l1_bound',sum(abs(weight) for weight in row['route'])))
                    for row in active)
    threshold = float(min(0., threshold))
    for row in active:
        step = output_step(candidate,row['physical_channel']-1)
        old = step['names'][0]
        gain = candidate['filters'][old]
        require(gain['type'] == 'Gain' and gain['parameters']['gain'] == row['headroom_gain_db'],
                '常用再生ゲイン構成不正')
        new = old.replace('_headroom_', '_input_limit_')
        require(new != old and new not in candidate['filters'], '常用再生ピーク制限名不正')
        candidate['filters'].pop(old)
        candidate['filters'][new] = dict(type='Limiter', parameters=dict(clip_limit=threshold, soft_clip=False))
        step['names'][0] = new
        peak_bound = float(20*np.log10(row['impulse_l1_bound'] * min(10**(threshold/20), row.get('routed_input_l1_bound',sum(abs(weight) for weight in row['route'])))))
        require(peak_bound <= row['predicted_peak_bound_dbfs']+1e-8 and peak_bound <= row['cap_dbfs'],
                '常用再生の最大ピーク余裕不足')
        row.update(measurement_headroom_gain_db=row['headroom_gain_db'], headroom_gain_db=0.,
                   input_limit_dbfs=threshold, predicted_peak_bound_dbfs=peak_bound)
    manifest.update(playback_gain_mode='unity_with_input_limit', configuration_hash=fingerprint(candidate))
    return candidate, manifest


def measurement_pair(config, playback_pair, weights, rows, confirmed_peaks, *, use_sweep_peak=False,
                     use_approved_cap=False, group_name=None, adaptive_stimulus=False):
    """Measure the matched normal paths through a dedicated protected mono input.

    The group cap accounts for the number of simultaneous outputs. Individual
    responses must be verified first; the explicitly approved group level search
    can then use the per-output measurement ceilings. A common attenuation
    preserves relative speaker gains and is identical for A and B.
    """
    hw = config['hat_workflow']
    stereo_input=any(manifest.get('input_eq') for _,manifest in playback_pair)
    if stereo_input:
        require(group_name in ('all','left','right'),'入力EQ測定にはL/R/同時の指定が必要です')
        expected=dict(groups(rows,[group_name],input_side=True)).get(group_name)
        require(weights==expected,'入力EQ測定の左右割当不一致')
    active = [row for row in rows if row['id'] in weights]
    reduction = 20*np.log10(len(active))
    for row in active:
        peak = confirmed_peaks[row['id']]
        require(np.isfinite(peak) and peak <= row['measurement_max_dbfs'], '個別確認済み出力ピーク不正')
    if use_approved_cap:
        require(use_sweep_peak, '合成レベル試験には既知の測定波形が必要です')
        cap = float(min(row['measurement_max_dbfs'] for row in active)-reduction)
    else:
        cap = float(min(min(row['measurement_max_dbfs'], confirmed_peaks[row['id']]) for row in active)-reduction)
    initial = float(min(cap, min(row['initial_dbfs'] for row in active)-reduction))
    require(-90 <= initial <= cap <= 0, '合成測定の安全レベルが対応範囲外です')
    guarded = []
    for row in active:
        if row['measurement_hz'] != row['protection_hz']:
            guarded.append(row['id'])
    measurement_hz = [min(row['measurement_hz'][0] for row in active),
                      max(row['measurement_hz'][1] for row in active)]
    waveforms = []
    if use_sweep_peak and (not stereo_input or adaptive_stimulus):
        lo, hi = measurement_hz
        tone = core.sweep(lo, hi, hw['signal_seconds'], 0, .15)
        waveforms = [np.pad(tone, (core.FS//4, core.FS//4)),
                     core.make_signal(lo, hi, config['measurement']['duration_s'], 0)[0]]
    from .measurement_model import electrical_response, compare_electrical_paths, _filter_response
    playback_pair = match_playback_paths(playback_pair)
    if adaptive_stimulus:
        require(playback_pair and waveforms, '合成測定には既知の試験波形が必要です')
        # match_playback_paths applies this same gain to every output of A and B.
        start_offset = playback_pair[0][1]['common_safety_db']
    routes = []
    bounds = []
    path_records = []
    for normal, manifest in playback_pair:
        route = deepcopy(normal)
        devices = route['devices']
        devices['capture'].update(device=hw['measurement_capture_device'], channels=2)
        configure_measurement_capture(devices, config)
        route['description'] = 'raspi-drc protected combined measurement '+fingerprint(config)
        mixer = route['mixers']['routing']
        mixer['channels']['in'] = 2
        for mapping in mixer['mapping']:
            mapping.update(mute=True, sources=[])
        normal_inputs = [0,1] if manifest['source']=='airplay' else [ch-1 for ch in config['input_channels']]
        routing = routing_step(route)
        if stereo_input:
            enabled_sides=[group_name in ('all','left'),group_name in ('all','right')]
            prefix=input_steps(route)
            for step in prefix:
                require(step['type']=='Filter','入力EQの前段構成不正')
                step['channels']=[normal_inputs.index(ch) for ch in step['channels']]
            route['mixers']['measurement_stereo']=dict(channels={'in':2,'out':2},
                mapping=[dict(dest=i,mute=not enabled,sources=[dict(channel=0,gain=1.,scale='linear')] if enabled else [])
                         for i,enabled in enumerate(enabled_sides)])
            steps=[dict(type='Mixer',name='measurement_stereo'),*prefix,routing]
        else:
            steps=[routing]
        output_records = []
        for row in active:
            index = row['physical_channel']-1
            coefficient = weights[row['id']]
            if stereo_input:
                source_weights=manifest['outputs'][index]['route']
                mixer['mapping'][index]=dict(dest=index,mute=False,sources=[
                    dict(channel=i,gain=abs(value),inverted=value<0,scale='linear')
                    for i,value in enumerate(source_weights) if value])
                input_norm=sum(abs(value)*bound for value,bound,enabled in
                    zip(source_weights,manifest.get('input_eq_l1_bounds',[1.,1.]),enabled_sides) if enabled)
            else:
                mixer['mapping'][index] = dict(dest=index, mute=False, sources=[
                    dict(channel=0, gain=abs(coefficient), inverted=coefficient<0, scale='linear')])
                input_norm=abs(coefficient)
            step = output_step(route,index)
            gain = route['filters'][step['names'][0]]['parameters']['gain']
            if adaptive_stimulus:
                require(np.isfinite(gain) and gain == start_offset and gain <= 0., '合成測定ゲイン不正')
                route['filters'][step['names'][0]]['parameters']['gain'] = 0.
                gain = 0.
            limiter = route['filters'][step['names'][-1]]
            require(limiter['type'] == 'Limiter', '最終リミッター構成不正')
            limiter['parameters']['clip_limit'] = cap
            lo, hi = row['measurement_hz']
            protection_lo, protection_hi = row['protection_hz']
            extra = []
            if lo > protection_lo:
                extra.extend(butter(row['order'], lo, fs=config['sample_rate'], btype='highpass', output='sos'))
            if hi < protection_hi:
                extra.extend(butter(row['order'], hi, fs=config['sample_rate'], btype='lowpass', output='sos'))
            for n, section in enumerate(extra):
                b0,b1,b2,a0,a1,a2 = map(float, section)
                name = step['names'][0]+f'_measurement_guard_{n+1}'
                route['filters'][name] = dict(type='Biquad',parameters=dict(type='Free', b0=b0/a0,b1=b1/a0,b2=b2/a0,a1=a1/a0,a2=a2/a0))
                step['names'].insert(-1, name)
            sos = []
            fir = None
            for name in step['names']:
                filt = route['filters'][name]
                if filt['type'] == 'Biquad':
                    p = filt['parameters']
                    sos.append([p['b0'],p['b1'],p['b2'],1.,p['a1'],p['a2']])
                elif filt['type'] == 'Conv':
                    fir = filt['parameters']['values']
            if waveforms:
                # The level test and full marked sweep are known in advance.
                # Include settling and the entire FIR tail in their peak estimate.
                peak = 0.
                for waveform in waveforms:
                    response = sosfilt(sos, np.pad(waveform, (0, core.FS)))
                    if fir is not None:
                        response = fftconvolve(response, fir)
                    peak = max(peak, float(np.max(np.abs(response))))
                require(np.isfinite(peak) and peak > 0, '合成測定信号のピーク予測不正')
                bound = peak
            else:
                bound = impulse_l1_bound(sos, fir)
            peak_bound = gain+20*np.log10(max(1e-15,bound*input_norm))
            bounds.append(peak_bound)
            # Confirm the normal signed routing from the serialized pipeline.
            normal_details = manifest['outputs'][index]
            expected_stage = electrical_response(normal,index+1)
            sides=[]
            for input_index in range(normal['devices']['capture']['channels']):
                coefficient_expected = sum(value for idx,value in zip(normal_inputs,normal_details['route']) if idx==input_index)
                before_mix=np.ones(len(core.GRID),complex)
                for prefix in input_steps(normal):
                    if input_index in prefix['channels']:
                        before_mix*=_filter_response(normal,prefix['names'],core.GRID)
                expected=expected_stage*coefficient_expected*before_mix
                check = compare_electrical_paths(electrical_response(normal,index+1,input_channel=input_index+1),expected)
                require(check['accepted'], '通常再生と出力割当・電気応答不一致')
            guard_response = sosfreqz(extra,worN=core.GRID,fs=config['sample_rate'])[1] if len(extra) else 1.
            if stereo_input:
                expected=sum((electrical_response(normal,index+1,input_channel=ch+1) for ch,enabled in
                              zip(normal_inputs,enabled_sides) if enabled),np.zeros(len(core.GRID),complex))
                if adaptive_stimulus:
                    expected = expected / (10**(start_offset/20))
                # Evaluate the complete candidate route including the split mixer.
                comparison_route={**route,'pipeline':[*steps,step]}
                comparison=compare_electrical_paths(electrical_response(comparison_route,index+1,input_channel=1),
                                                    expected*guard_response)
            else:
                if adaptive_stimulus:
                    expected_stage = expected_stage / (10**(start_offset/20))
                comparison = compare_electrical_paths(electrical_response(route,index+1,input_channel=1),
                                                     expected_stage*coefficient*guard_response)
            require(comparison['accepted'], '合成測定と通常再生の電気応答不一致')
            output_records.append(dict(id=row['id'], physical_channel=index+1,
                                       input_coefficient=coefficient, headroom_gain_db=gain, comparison=comparison,
                                       guard_filters=step['names'][-1-len(extra):-1] if len(extra) else [],
                                       peak_bound_before_group_dbfs=float(peak_bound)))
            steps.append(step)
        route['pipeline'] = steps
        if stereo_input and adaptive_stimulus:
            # Cross-check the input L1 bound against the full split stereo sweep.
            from .measurement_model import render_linear
            for waveform in waveforms:
                mono=np.pad(waveform,(0,core.FS))
                signal=render_linear(route,np.column_stack((mono,np.zeros_like(mono))))
                for record in output_records:
                    peak=np.max(np.abs(signal[:,record['physical_channel']-1]))
                    require(0 < peak <= 10**(record['peak_bound_before_group_dbfs']/20)+1e-8,
                            '入力FIR合成測定のピーク上限不一致')
        names = {name for step in steps if step['type']=='Filter' for name in step['names']}
        route['filters'] = {name: filt for name, filt in route['filters'].items() if name in names}
        routes.append(route)
        path_records.append(dict(normal_configuration_hash=manifest['configuration_hash'],
                                 outputs=output_records))
    # A/B/A2 use the same gain and keep 3 dB below the unchanged hard cap.
    # A tiny reserve covers rounding in the independently predicted peak.
    attenuation = float(min(0., cap-3-max(bounds)-(0.05 if waveforms else 0.)))
    if adaptive_stimulus:
        # Full-scale peaks are bounds, not permitted stimulus levels.
        # HatProbe also checks each actual waveform before unmuting.
        # The route is now unity gain. Both the original headroom and the
        # sweep bound limit the same generator, so the lower one is binding.
        # Keep the extra attenuation of existing starts wherever representable.
        # Never round a binding ceiling up to the generator's minimum level.
        start = start_offset + attenuation + initial - cap
        if start < -90.:
            start_ceiling = min(start_offset, attenuation) + (initial - cap)
            start = min(-90., start_ceiling)
        attenuation = 0.
        # Compute one safe stimulus ceiling across A and every B. Never
        # let the baseline alone determine the level of a louder candidate.
        for item in path_records:
            item.update(adaptive_stimulus=True,initial_input_ceiling_dbfs=start,
                        input_ceiling_dbfs=float(min(0.,cap-3.05-max(bounds))))
    for route in routes:
        for row in active:
            step=output_step(route,row['physical_channel']-1)
            route['filters'][step['names'][0]]['parameters']['gain'] += attenuation
    for route, record in zip(routes, path_records):
        record['measurement_configuration_hash'] = fingerprint(route)
        record['group_attenuation_db'] = attenuation
        for output in record['outputs']:
            output['predicted_peak_bound_dbfs'] = output['peak_bound_before_group_dbfs']+attenuation
    return routes, dict(cap_dbfs=cap, initial_dbfs=initial, attenuation_db=attenuation,
                        path_records=path_records, input_side_eq=stereo_input, group_name=group_name,
                        level_ceiling_method='approved' if use_approved_cap else 'confirmed',
                        guarded_outputs=guarded, measurement_hz=measurement_hz,
                        peak_bound_method='sweep' if waveforms else 'impulse_l1')


def trim_band(band):
    band = band.copy()
    for lo, hi in ranges(band):
        if hi/lo < 1.4:
            band &= ~((core.GRID >= lo) & (core.GRID <= hi))
    return band


def baseline_band(config, rows, baseline):
    eligible = np.zeros(len(core.GRID), dtype=bool)
    for row in rows:
        lo, hi = row['measurement_hz']
        eligible |= (core.GRID >= lo) & (core.GRID <= hi)
    return trim_band(eligible & baseline[1] & (baseline[2] <= min(config['quality']['repeat_p95_db'],config['quality']['repeat_rms_db'])))


def compare(config, rows, captured, filters, has_advanced=False, common_band=None):
    """Freeze A's reference; partial-band display is exploratory only."""
    baseline, trial, restored = captured
    band = baseline_band(config, rows, baseline) if common_band is None else np.asarray(common_band,bool)
    require(band.any() and core.rms(baseline[2][band]) <= config['quality']['repeat_rms_db'],
            '合成基準測定の連続有効帯域・反復品質不足')
    _,anchor=core.errors(np.atleast_2d(baseline[0]),band,config)
    available=common_reliable_band(band,captured,config)
    missing=band & ~available
    centers_valid=all(band[int(np.argmin(abs(core.GRID-f['frequency_hz'])))] for f in filters)
    # For formal acceptance the full original A mask is required. Invalid B/A2
    # bins can still be displayed as a separately labelled exploratory comparison.
    quality_ok=not missing.any() and all(core.rms(m[2][band])<=config['quality']['repeat_rms_db'] for m in captured)
    result=evaluate(baseline[0],trial[0],restored[0],band,config,anchor,filters or has_advanced,
                   quality_masks=[np.ones(len(band),bool) if quality_ok else ~band])
    if not centers_valid:
        result.update(accepted=False,status='remeasure',reason='合成測定でPEQ中心周波数の品質を確認できません')
    result.update(centers_verified=centers_valid,missing_bins=int(missing.sum()),missing_ranges_hz=ranges(missing),
                  required_ranges_hz=ranges(band),required_frequency_hz=core.GRID[band].tolist(),
                  valid_ranges_hz=ranges(available),frequency_hz=core.GRID[available].tolist(),
                  before=(baseline[0][available]-anchor[0]).tolist(),after=(trial[0][available]-anchor[0]).tolist(),
                  restored=(restored[0][available]-anchor[0]).tolist(),anchor_db=float(anchor[0]),
                  target=core.target(config)[available].tolist())
    if not quality_ok and available.any():
        result['exploratory']=evaluate(baseline[0],trial[0],restored[0],available,config,anchor,filters or has_advanced)
        result['exploratory']['accepted']=False
        result['exploratory']['status']='exploratory'
    return result


def stereo_balance(results, config):
    """Compare L/R at the normal routing gain, removing only known test attenuation."""
    left = next((row for row in results if row['id'] == 'left'), None)
    right = next((row for row in results if row['id'] == 'right'), None)
    if left is None or right is None or not left['frequency_hz'] or not right['frequency_hz']:
        return None
    grid, li, ri = np.intersect1d(left['frequency_hz'], right['frequency_hz'], return_indices=True)
    if not any(hi/lo >= 1.4 for lo, hi in ranges(np.isin(core.GRID, grid))):
        return None
    offset = left['anchor_db']-left['attenuation_db']-right['anchor_db']+right['attenuation_db']
    differences = [np.asarray(left[key])[li]-np.asarray(right[key])[ri]+offset for key in ('before','after','restored')]
    before, after, restored = differences
    drift = core.rms(before-restored)
    improvement = core.rms(before)-core.rms(after)
    level_band=(grid>=500)&(grid<=2000)
    level_metrics=dict()
    if level_band.any():
        level_metrics=dict(level_before_db=float(np.mean(before[level_band])),
                           level_after_db=float(np.mean(after[level_band])),
                           level_restored_db=float(np.mean(restored[level_band])),
                           level_bins=int(level_band.sum()),
                           shape_before_db=core.rms(before-before.mean()),
                           shape_after_db=core.rms(after-after.mean()),
                           level_uncertainty_db=abs(float(np.mean((before-restored)[level_band]))),
                           shape_uncertainty_db=core.rms((before-restored)-(before-restored).mean()))
    return dict(before_db=core.rms(before), after_db=core.rms(after), improvement_db=improvement,
                **level_metrics, baseline_drift_db=drift, accepted=(drift <= min(1.,config['quality']['baseline_rms_db'])+1e-9
                    and improvement >= -drift-1e-9
                    and (not level_metrics or (abs(level_metrics['level_after_db'])<=abs(level_metrics['level_before_db'])+level_metrics['level_uncertainty_db']+1e-9
                         and level_metrics['shape_after_db']<=level_metrics['shape_before_db']+level_metrics['shape_uncertainty_db']+1e-9))),
                frequency_hz=grid.tolist())


def group_decision(results, config, *, required_groups=None):
    """L/R are the primary paths; every required group must remain non-degraded."""
    names={row['id'] for row in results}
    if required_groups is None and config.get('hat_workflow',{}).get('combined_measurement_groups'):
        from .measurement import output_plan
        required_groups=[name for name,_ in groups(output_plan(config),config['hat_workflow']['combined_measurement_groups'])]
    required=set(required_groups or names)
    missing=(not results or names!=required or 'all' not in required or
             any(row.get('baseline_drift_db') is None or row.get('improvement_db') is None or
                 row.get('missing_bins',0) or not row.get('centers_verified',True) for row in results))
    stereo={'left','right'}<=required
    balance=stereo_balance(results,config) if stereo and not missing else None
    if missing or (stereo and balance is None):
        return acceptance(None,None,[],config,missing=True)
    primary=[row for row in results if row['id'] in ('left','right')] if stereo else results
    improvements=[row['improvement_db'] for row in results]
    drift=max(row['baseline_drift_db'] for row in results)
    constraints={'lr_balance':bool(balance and balance['accepted'])} if stereo else {}
    loads=[row['dsp_load_peak_percent'] for row in results if row.get('dsp_load_peak_percent') is not None]
    if loads:
        constraints['load']=bool(all(np.isfinite(load) and 0<=load<=config.get('hat_workflow',{}).get('max_dsp_load_percent',90.)
                                     for load in loads))
    # Check crossover neighbourhoods from the fixed output settings. A group
    # must retain the complete A comparison band in each applicable overlap.
    configured={row['id']:row for row in config.get('outputs',[]) if row.get('enabled') and not row.get('muted')}
    cross=[]
    for row in results:
        ids=row.get('outputs',list(configured))
        sections=[section for output in ids if output in configured for section in configured[output].get('crossover',[])]
        low={section['frequency_hz'] for section in sections if section['type']=='lowpass'}
        high={section['frequency_hz'] for section in sections if section['type']=='highpass'}
        f=np.asarray(row.get('frequency_hz',[]))
        for fc in sorted(low&high):
            required_band=(core.GRID>=fc/2**.25)&(core.GRID<=fc*2**.25)
            complete=np.all(np.isin(core.GRID[required_band],f))
            mask=(f>=fc/2**.25)&(f<=fc*2**.25)
            item=dict(group=row['id'],frequency_hz=fc,complete=bool(complete))
            if mask.any():
                before=np.asarray(row['before'])[mask]-np.asarray(row['target'])[mask]
                after=np.asarray(row['after'])[mask]-np.asarray(row['target'])[mask]
                item['improvement_db']=core.rms(before)-core.rms(after)
            cross.append(item)
    if cross:
        constraints['crossover']=all(x['complete'] and x.get('improvement_db',-np.inf)>=-1e-9 for x in cross)
    result=acceptance(float(np.mean([row['improvement_db'] for row in primary])),drift,improvements,
                      config,constraints=constraints)
    result.update(primary_improvement_db=float(np.mean([row['improvement_db'] for row in primary])),
                  paths={row['id']:row['improvement_db'] for row in results},crossover=cross,baseline_drift_db=drift)
    return result


def accept_groups(results, config, *, required_groups=None):
    return group_decision(results,config,required_groups=required_groups)['accepted']


def design_balanced_peq(config, rows, individual, previous_filters, results):
    """Rank cut-only candidates using measured side/sum residuals and stereo error.

    The acoustic sum is uncertain without reliable relative phase. A nominal
    protection-response mixture, calibrated by the previous A/B difference, is
    only a design estimate. Every resulting candidate needs a new A/B/A2 test.
    """
    group_map = {group['id']: group for group in results}
    require(set(group_map) == {'all', 'left', 'right'}, '左右バランス設計には全体・左右の実測が必要です')
    group_routes = dict(groups(rows, ['all', 'left', 'right']))
    grid = core.GRID
    masks, errors, absolute, actual_delta, weights = {}, {}, {}, {}, {}
    for name, group in group_map.items():
        band = np.isin(grid, group['frequency_hz'])
        require(band.any() and group['baseline_drift_db'] is not None
                and group['baseline_drift_db'] <= config['quality']['baseline_rms_db'], '左右設計の基準品質不足')
        before, after, target = [np.asarray(group[key], dtype=float) for key in ('before','after','target')]
        require(all(value.shape == (np.count_nonzero(band),) and np.isfinite(value).all()
                    for value in (before, after, target)), '左右設計の実測値不正')
        masks[name] = band
        errors[name] = np.zeros(len(grid))
        errors[name][band] = before-target
        absolute[name] = np.zeros(len(grid))
        absolute[name][band] = before+group['anchor_db']-group['attenuation_db']
        actual_delta[name] = np.zeros(len(grid))
        actual_delta[name][band] = after-before
        amplitudes = np.asarray([abs(group_routes[name].get(row['id'], 0)) *
            abs(sosfreqz(signal_sos(row, config['sample_rate']), worN=grid, fs=config['sample_rate'])[1])
            for row in rows])
        weights[name] = amplitudes/np.maximum(amplitudes.sum(axis=0), 1e-12)
    stereo_band = trim_band(masks['left'] & masks['right'])
    require(stereo_band.any(), '左右設計の共通有効帯域不足')
    difference = absolute['left']-absolute['right']
    baseline = {name: core.rms(errors[name][masks[name]]) for name in group_map}
    baseline_stereo = core.rms(difference[stereo_band])

    def model(curves):
        amplitude = 10**(curves/20)
        return {name: 20*np.log10(np.maximum((weight*amplitude).sum(axis=0), 1e-10))
                for name, weight in weights.items()}

    prior_curves = np.asarray([sum((core.peak_response(f['frequency_hz'], f['q'], f['gain_db'])
                                 for f in previous_filters[row['id']]), np.zeros(len(grid))) for row in rows])
    prior_model = model(prior_curves)
    calibration = {}
    for name, estimate in prior_model.items():
        # Regularization keeps nearly-zero estimated changes from amplifying noise.
        calibration[name] = np.clip((actual_delta[name]*estimate+.25)/(estimate**2+.25), -2., 3.)

    def score(curves):
        predicted = {name: response*calibration[name] for name, response in model(curves).items()}
        rms = {name: core.rms((errors[name]+predicted[name])[masks[name]]) for name in group_map}
        stereo = core.rms((difference+predicted['left']-predicted['right'])[stereo_band])
        return rms['all']+.5*(rms['left']+rms['right'])+stereo, rms, stereo

    result = {row['id']: [] for row in rows}
    individual_masks = {row['id']: np.isin(grid, row['frequency_hz']) for row in individual}
    candidates = []
    settings = config['peq']
    gains = np.arange(-.5, -settings['max_filter_cut_db']-.01, -.5)
    for index, row in enumerate(rows):
        output = row['id']
        allowed = individual_masks[output] & (grid >= row['correction_hz'][0]) & (grid <= row['correction_hz'][1])
        relevant = [name for name in group_map if output in group_routes[name]]
        for name in relevant:
            allowed &= masks[name]
        # Existing individual cuts may be retained only where every relevant sum
        # verified their center. New cuts use a dominant single output on one side.
        centers = {(f['frequency_hz'], f['q']) for f in previous_filters[output]
                   if allowed[np.argmin(abs(grid-f['frequency_hz']))]}
        sides = [name for name in ('left','right') if name in relevant]
        if len(sides) == 1:
            side = sides[0]
            scan = allowed & (weights[side][index] >= .75) & (errors[side] >= 1.)
            centers.update((float(round(f,1)), q) for f in grid[::20][scan[::20]] for q in settings['q_values'])
        for frequency, q in sorted(centers):
            for gain in gains:
                filt = dict(type='PK', frequency_hz=frequency, q=q, gain_db=float(gain))
                candidates.append((index, filt, core.peak_response(frequency, q, gain)))

    curves = np.zeros((len(rows), len(grid)))
    current = score(curves)
    for _ in range(len(rows)*settings['max_filters']):
        best = None
        for index, filt, response in candidates:
            output = rows[index]['id']
            if len(result[output]) >= settings['max_filters'] or np.min(curves[index]+response) < -settings['max_total_cut_db']-1e-8:
                continue
            trial = curves.copy()
            trial[index] += response
            cost, rms, stereo = score(trial)
            if (any(rms[name] > baseline[name]+1e-8 for name in baseline) or stereo > baseline_stereo+1e-8
                    or current[0]-cost < settings['min_improvement_db']*.5):
                continue
            if best is None or cost < best[0][0]:
                best = ((cost, rms, stereo), index, filt, response)
        if best is None:
            break
        current, index, filt, response = best
        result[rows[index]['id']].append(filt)
        curves[index] += response
    result = {output: validate_filters(config, output, filters) for output, filters in result.items()}
    return result, dict(predicted=True, baseline_error_db=baseline, predicted_error_db=current[1],
                        baseline_stereo_db=baseline_stereo, predicted_stereo_db=current[2])


def compare_design_results(hybrid, iir, config):
    """Rank two measured corrections only over their common valid bins."""
    if hybrid['accepted'] != iir['accepted']:
        return dict(selected='hybrid' if hybrid['accepted'] else 'iir', reason='合成実測合格候補を優先')
    if not hybrid['accepted']:
        return dict(selected='baseline',reason='両候補とも合成実測不合格')
    a={g['id']:g for g in hybrid['groups']}
    b={g['id']:g for g in iir['groups']}
    if set(a)!=set(b):
        return dict(selected='iir',reason='比較経路不一致・IIRを優先')
    improvements={'hybrid':0., 'iir':0.}
    primary=['left','right'] if a.keys()>={'left','right'} else list(a)
    for name in a:
        first,second=b[name],a[name]
        if first['frequency_hz']!=second['frequency_hz'] or first['target']!=second['target'] or not first['frequency_hz']:
            return dict(selected='iir',reason='固定評価帯域不一致・既存合格IIRを維持')
        target=np.asarray(first['target'])
        before=np.asarray(first['before'])
        offset=second['anchor_db']-second.get('attenuation_db',0.)-first['anchor_db']+first.get('attenuation_db',0.)
        if core.rms(np.asarray(second['before'])+offset-before)>min(1.,config['quality']['baseline_rms_db'])+1e-9:
            return dict(selected='iir',reason='固定基準Aの再現性不足・既存合格IIRを維持')
        if name in primary:
            improvements['iir']+=(core.rms(before-target)-core.rms(np.asarray(first['after'])-target))/len(primary)
            improvements['hybrid']+=(core.rms(before-target)-core.rms(np.asarray(second['after'])+offset-target))/len(primary)

    threshold=max(config['quality']['improvement_db'], max(g['baseline_drift_db'] for group in (a,b) for g in group.values()))
    selected='hybrid' if improvements['hybrid']-improvements['iir']>=threshold else 'iir'
    return dict(selected=selected,reason='共通有効帯域の実測誤差・左右差で比較',
                improvements_db=improvements,threshold_db=threshold)
