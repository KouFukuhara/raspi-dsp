"""Bounded level search shared by measurement and hardware diagnostics."""
import math
import time

from .model import number


def validate_limits(limits):
    number(limits['step_db'], 0.1, 8, '増音幅')
    if 'direct_step_db' in limits:
        number(limits['direct_step_db'],0.1,1,'直結・不明出力の増音幅')
    if 'target_snr_db' in limits:
        number(limits['target_snr_db'], 0, 100, 'レベル試験SNR目標')
    if type(limits['max_attempts']) is not int:
        raise ValueError('試行上限は整数で指定してください')
    number(limits['max_attempts'], 1, 90, '試行上限')
    number(limits['max_signal_seconds'], 0.45, 90, '累積音出し時間')
    number(limits['max_elapsed_seconds'], 1, 600, '試験時間上限')
    number(limits['mic_peak_max_dbfs'], -90, -1, 'マイク入力上限')
    number(limits['response_tolerance_db'], 0.1, 2, '音響増分許容差')
    number(limits['noise_tolerance_db'], 0.1, 3, '暗騒音変動許容差')
    return limits


def measurement_limits(config, rows):
    """Use the same approved search rules; an optional direct-output step only tightens them."""
    limits = dict(config['measurement']['level_search'])
    # A successful first repeat must be eligible for full measurement.
    validate_limits(limits)
    minimum = config['quality']['snr_db']
    limits['target_snr_db'] = max(minimum, limits.get('target_snr_db', minimum))
    if 'direct_step_db' in limits and any(row.get('network') in (None,'unknown','none') for row in rows):
        limits['step_db'] = min(limits['step_db'],limits['direct_step_db'])
    return limits


def search_level(probe, initial_dbfs, max_input_dbfs, output_limit_dbfs, target_snr_db,
                 limits, signal_seconds, progress=lambda data: None, *, allow_band_snr=False,
                 fallback_snr_db=None, allow_noise_recheck=False, input_goal_dbfs=None, cabin_noise=False):
    """Probe must enforce the output cap before playing, and stop/mute on failure."""
    validate_limits(limits)
    number(initial_dbfs, -90, max_input_dbfs, '初期レベル')
    number(max_input_dbfs, -90, 0, '信号レベル上限')
    number(output_limit_dbfs, -90, 0, '最終出力上限')
    number(target_snr_db, 0, 100, 'SNR目標')
    if fallback_snr_db is not None:
        number(fallback_snr_db, 0, target_snr_db, '代替SNR目標')
    number(signal_seconds, 0.01, limits['max_signal_seconds'], '試験信号長')
    start = time.monotonic()
    previous = None
    level = initial_dbfs
    noise_rechecked = False
    pre_transient = None
    for attempt in range(1, limits['max_attempts']+1):
        if attempt*signal_seconds > limits['max_signal_seconds']+1e-9 or time.monotonic()-start >= limits['max_elapsed_seconds']:
            raise ValueError('レベル試験の時間上限に到達')
        progress(dict(attempt=attempt, input_dbfs=level, max_input_dbfs=max_input_dbfs,
                      output_limit_dbfs=output_limit_dbfs, target_snr_db=target_snr_db, state='testing'))
        result = probe(level)
        status = dict(result, attempt=attempt, input_dbfs=level, max_input_dbfs=max_input_dbfs,
                      output_limit_dbfs=output_limit_dbfs, target_snr_db=target_snr_db, state='evaluating')
        def stop(reason):
            progress(dict(status, state='stopped', reason=reason))
            raise ValueError(reason)
        if not all(isinstance(result.get(key), (float, int)) and math.isfinite(result[key])
                   for key in ('output_peak_dbfs','peak_dbfs','response_dbfs','noise_rms_dbfs','snr_db')):
            stop('録音または出力の数値が不正')
        if result['output_peak_dbfs'] > output_limit_dbfs or result['peak_dbfs'] >= limits['mic_peak_max_dbfs']:
            stop('出力またはマイク入力のレベル上限に到達')
        if result.get('response_confirmed') is not True:
            stop('音響反応を確認できないため停止')
        if time.monotonic()-start >= limits['max_elapsed_seconds']:
            stop('レベル試験の時間上限に到達')
        noise_changed = result.get('noise_changed', False)
        if previous is not None:
            delta = level-previous['input_dbfs']
            if abs(result['output_peak_dbfs']-previous['output_peak_dbfs']-delta) > 0.75:
                stop('DSP出力増分が不正')
            if abs(result['response_dbfs']-previous['response_dbfs']-delta) > limits['response_tolerance_db']:
                stop('音響応答の増分が不安定')
            noise_changed |= abs(result['noise_rms_dbfs']-previous['noise_rms_dbfs']) > limits['noise_tolerance_db']
        if (cabin_noise and allow_noise_recheck and previous is not None and noise_changed
                and not result.get('noise_changed') and not previous.get('noise_changed')):
            # Compare a quiet-mode probe with its own post-decay floor. A brief
            # unusually quiet baseline must not inflate SNR or block a clean repeat.
            tail=result.get('quiet_tail_dbfs',[])
            floor=result['noise_rms_dbfs']
            if len(tail)==3 and all(math.isfinite(n) and -110<=n<=-60 for n in [floor,*tail]):
                tol=limits['noise_tolerance_db']
                worst=max(floor,*tail)
                ratio=(10**(result['snr_db']/10)+1)*10**((floor-worst)/10)-1
                conservative=10*math.log10(max(ratio,1e-15))
                # A short burst in the tail need not cancel a confirmed level.
                # Require 3 dB reserve even against the loudest window and
                # finish the search without another gain step.
                if (conservative>=target_snr_db+3 and
                        (input_goal_dbfs is None or level>=input_goal_dbfs-.1
                         or (attempt+1)*signal_seconds>limits['max_signal_seconds']+1e-9)):
                    progress(dict(status,state='ready',cabin_noise_verified=True,
                                  conservative_snr_db=conservative,
                                  target_met=input_goal_dbfs is None or level>=input_goal_dbfs-.1,
                                  reason='最大暗騒音でもSNR余裕あり・増音終了'))
                    return level
                if (max(tail)-min(tail)<=tol and max(tail)<=floor+tol
                        and conservative>=target_snr_db):
                    noise_changed=False
                    status.update(cabin_noise_verified=True,conservative_snr_db=conservative)
                    progress(dict(status,state='noise_verified',reason='車内暗騒音・前後の信号対雑音比確認'))
        if noise_changed:
            # A transient between probes may have cleared while muted. Require
            # three stable half-second windows and the original full SNR target.
            # Never increase level using this exception or ignore a failed post check.
            tail=result.get('quiet_tail_dbfs',[])
            tol=limits['noise_tolerance_db']
            # Do not compare a successful repeat only against the contaminated probe.
            # Require recovery to the pre-event floor, three stable tail windows,
            # and the full SNR target. Never use this branch to raise the level.
            if (allow_noise_recheck and noise_rechecked and pre_transient is not None
                    and not result.get('noise_changed') and previous['input_dbfs']==level
                    and previous['noise_rms_dbfs']>pre_transient+tol
                    and result['noise_rms_dbfs']<previous['noise_rms_dbfs']-tol
                    and abs(result['noise_rms_dbfs']-pre_transient)<=tol
                    and result['snr_db']>=target_snr_db
                    and len(tail)==3 and all(math.isfinite(n) and -140<n<=0 for n in tail)
                    and abs(10*math.log10(sum(10**(n/10) for n in tail)/3)-pre_transient)<=tol
                    and max(tail+[result['noise_rms_dbfs']])-min(tail+[result['noise_rms_dbfs']])<=tol):
                progress(dict(status,state='ready',noise_recovered=True,
                              target_met=input_goal_dbfs is None or level>=input_goal_dbfs-.1,
                              reason='同一レベル再試験・変動前の暗騒音に復帰'))
                return level
            if (allow_noise_recheck and previous is not None and not noise_rechecked
                    and not result.get('noise_changed') and not previous.get('noise_changed')
                    and result['noise_rms_dbfs']>previous['noise_rms_dbfs']+tol
                    and result['snr_db']>=target_snr_db
                    and (input_goal_dbfs is None or level>=input_goal_dbfs-.1
                         or (attempt+1)*signal_seconds>limits['max_signal_seconds']+1e-9)
                    and len(tail)==3 and all(math.isfinite(n) and -140<n<=previous['noise_rms_dbfs']+tol
                                             and n<=result['noise_rms_dbfs']-tol for n in tail)
                    and max(tail)-min(tail)<=tol):
                progress(dict(status,state='ready',noise_recovered=True,
                              target_met=input_goal_dbfs is None or level>=input_goal_dbfs-.1,
                              reason='暗騒音復帰確認・増音なし'))
                return level
            if (allow_noise_recheck and not noise_rechecked and attempt < limits['max_attempts']
                    and (attempt+1)*signal_seconds <= limits['max_signal_seconds']+1e-9):
                # The probe returns muted. Repeat once at the same level.
                noise_rechecked = True
                pre_transient = previous['noise_rms_dbfs'] if previous is not None and not previous.get('noise_changed') else None
                previous = status
                progress(dict(status, state='noise_recheck', reason='暗騒音変動・同一レベルで再確認'))
                continue
            stop('暗騒音が変動')
        # A short sweep may find a usable sub-band long before the full
        # measurement is viable. Only use a fallback after the last safe step.
        need_gain = input_goal_dbfs is not None and input_goal_dbfs-level >= 0.1
        if result['snr_db'] >= target_snr_db and not need_gain:
            progress(dict(status, state='ready', target_met=True))
            return level
        next_level = min(level+limits['step_db'], max_input_dbfs,
                         level+output_limit_dbfs-result['output_peak_dbfs'],
                         level+limits['mic_peak_max_dbfs']-result['peak_dbfs']-0.1)
        if need_gain:
            next_level = min(next_level,input_goal_dbfs)
        exhausted = (next_level-level < 0.1-1e-9 or attempt == limits['max_attempts']
                     or (attempt+1)*signal_seconds > limits['max_signal_seconds']+1e-9)
        if exhausted:
            if fallback_snr_db is not None and result['snr_db'] >= fallback_snr_db:
                progress(dict(status, state='ready', target_met=False, fallback_snr_db=fallback_snr_db,
                              reason='SNR目標未達・全体SNRの最低基準を確認'))
                return level
            if allow_band_snr and result.get('band_snr_ready') is True:
                progress(dict(status, state='ready', target_met=False,
                              reason='SNR目標未達・帯域別判定で本測定へ移行'))
                return level
        if next_level-level < 0.1-1e-9 or attempt == limits['max_attempts']:
            stop('測定レベル上限に到達してもSNR不足')
        if (attempt+1)*signal_seconds > limits['max_signal_seconds']+1e-9:
            stop('レベル試験の時間上限に到達')
        progress(dict(status, state='increasing'))
        previous = status
        # A new gain may encounter a different passing car. Require a fresh
        # stable pair there too, within the same job and signal budgets.
        noise_rechecked = False
        level = next_level
    raise ValueError('レベル試験の試行上限に到達')
