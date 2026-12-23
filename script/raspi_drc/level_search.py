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
    validate_limits(limits)
    if 'direct_step_db' in limits and any(row.get('network') in (None,'unknown','none') for row in rows):
        limits['step_db'] = min(limits['step_db'],limits['direct_step_db'])
    return limits


def search_level(probe, initial_dbfs, max_input_dbfs, output_limit_dbfs, target_snr_db,
                 limits, signal_seconds, progress=lambda data: None, *, allow_band_snr=False,
                 fallback_snr_db=None, allow_noise_recheck=False):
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
        if previous is not None:
            delta = level-previous['input_dbfs']
            if abs(result['output_peak_dbfs']-previous['output_peak_dbfs']-delta) > 0.75:
                stop('DSP出力増分が不正')
            if abs(result['response_dbfs']-previous['response_dbfs']-delta) > limits['response_tolerance_db']:
                stop('音響応答の増分が不安定')
            if abs(result['noise_rms_dbfs']-previous['noise_rms_dbfs']) > limits['noise_tolerance_db']:
                if (allow_noise_recheck and not noise_rechecked
                        and attempt < limits['max_attempts']
                        and (attempt+1)*signal_seconds <= limits['max_signal_seconds']+1e-9):
                    # Probe returns muted. Reconfirm at the same level; no increase
                    # is allowed unless response and background are stable again.
                    noise_rechecked = True
                    previous = status
                    progress(dict(status,state='noise_recheck',reason='暗騒音変動・同一レベルで再確認'))
                    continue
                stop('暗騒音が変動')
        band_ready = allow_band_snr and result.get('band_snr_ready') is True
        if result['snr_db'] >= target_snr_db or (fallback_snr_db is None and band_ready):
            progress(dict(status, state='ready'))
            return level
        next_level = min(level+limits['step_db'], max_input_dbfs,
                         level+output_limit_dbfs-result['output_peak_dbfs'])
        exhausted = (next_level-level < 0.1-1e-9 or attempt == limits['max_attempts']
                     or (attempt+1)*signal_seconds > limits['max_signal_seconds']+1e-9)
        if exhausted and fallback_snr_db is not None and (band_ready or result['snr_db'] >= fallback_snr_db):
            progress(dict(status, state='ready', fallback_snr_db=fallback_snr_db,
                          reason='合成用SNR目標未達・確認済み測定レベルを使用'))
            return level
        if next_level-level < 0.1-1e-9 or attempt == limits['max_attempts']:
            stop('測定レベル上限に到達してもSNR不足')
        if (attempt+1)*signal_seconds > limits['max_signal_seconds']+1e-9:
            stop('レベル試験の時間上限に到達')
        progress(dict(status, state='increasing'))
        previous = status
        level = next_level
    raise ValueError('レベル試験の試行上限に到達')
