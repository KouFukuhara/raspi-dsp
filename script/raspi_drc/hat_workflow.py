"""Attended HAT individual-output measurement and measured PEQ selection."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
import socket
import subprocess
import time
import uuid
import wave
from datetime import date
from copy import deepcopy

import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile

from . import parallel_input
from .camilla import protected_preview, check_configuration, output_step, input_steps
from .feedback import optimize, InsufficientBand
from . import combined, advanced, crossover, diagnostics, recovery, baseline_review, baseline_retry, development_baseline, collection_quality
from .measurement import measure_repeats, output_plan
from .model import atomic_json, fingerprint, load, number
from .numerics import core
from .paths import CALIBRATION_DIR, CONFIG_DIR, RUNS_DIR
from .usb_level_check import UsbProbe, require, FS
from .usb_measurement import Monitor
from .usb_trial import CamillaControl, TrialTransition
from .level_search import search_level, measurement_limits
from .level_review import approval, position_peaks


def skippable_baseline_quality(error):
    return isinstance(error, core.QualityError) and str(error).startswith((
        '同期不良:', '同期マーカーが探索端にある', 'SNR不足', '帯域別SNRモード',
    ))


def partial_group_peak(folder, row, quality, error):
    """A single good sweep may bound group A only, never supply a missing repeat."""
    if not (isinstance(error, InsufficientBand) or
            (skippable_baseline_quality(error) and str(error).startswith(('SNR不足','帯域別SNRモード')))):
        return None
    # Each fresh individual pass creates a new ch directory at the current position.
    # No old position or failed sweep is eligible to establish an acoustic path.
    from .measurement_model import _repeat, _load_repeat
    try:
        path, meters = _repeat(folder, 1)
    except ValueError:
        return None
    peak = meters['output_peak_dbfs']
    require(np.isfinite(peak) and -100 < peak <= row['measurement_max_dbfs'],
            '合成基準の個別ピーク不正')
    if (meters.get('partial_band_after_retry') or meters.get('partial_band_snr') or
            not np.isfinite(meters['snr_db']) or meters['snr_db'] < quality['snr_db']):
        return None
    _, valid, _, _ = _load_repeat(path)
    lo, hi = row['correction_hz']
    if not combined.trim_band(valid & (core.GRID >= lo) & (core.GRID <= hi)).any():
        return None
    return float(peak)


def measurement_positions(config):
    positions = config['measurement']['positions']
    require(isinstance(positions, list) and 1 <= len(positions) <= 8
            and all(isinstance(position, str) and re.fullmatch(r'[a-z][a-z0-9_-]{0,31}', position)
                    for position in positions)
            and len(set(positions)) == len(positions), '測定位置の設定が不正です')
    return positions


def multipoint_comparison_settings():
    values = json.loads((CONFIG_DIR/'multipoint_comparison.json').read_text())
    number(values['comparison_duration_s'], 2, 12, '方式比較スイープ時間')
    number(values['max_total_signal_seconds'], 1, 1800, '累積測定時間')
    number(values['max_job_seconds'], 1, 3600, 'ジョブ上限時間')
    return values


def saved_electrical_diagnostics(config, run_id):
    """Reuse a prior dedicated line diagnostic, without changing measurement budgets."""
    require(isinstance(run_id,str) and re.fullmatch(r'[0-9a-f]{32}',run_id),'電気測定元ID不正')
    root=RUNS_DIR/'hat_measurement'
    folder=root/run_id
    require(folder.is_dir() and folder.resolve().parent==root.resolve(),'電気測定元がありません')
    report=json.loads((folder/'report.json').read_text())
    resolution=json.loads((folder/'resolution.json').read_text())
    require(report.get('simulated') is False and report.get('settings_hash')==fingerprint(config)
            and resolution.get('state') in ('restored','adopted'),'電気測定元の設定・復元状態不一致')
    records=report.get('electrical_diagnostics',[])
    require({r.get('output'):r.get('input_channel') for r in records}==diagnostics.LOOPBACK_PORTS and all(
        len([item for item in r['levels'] if item.get('valid')])>=2 and any(item.get('valid') for item in r['thd']) for r in records),
        '再利用可能な電気測定がありません')
    return records


def continuation_source(config, options):
    """Reuse completed electrical diagnostics after a safe, time-limited return."""
    run_id = options.get('retry_from')
    require(isinstance(run_id,str) and re.fullmatch(r'[0-9a-f]{32}',run_id), '再試行元ID不正')
    root = RUNS_DIR/'hat_measurement'
    folder = root/run_id
    require(folder.is_dir() and folder.resolve().parent==root.resolve(), '再試行元がありません')
    prior = json.loads((folder/'report.json').read_text())
    resolution = json.loads((folder/'resolution.json').read_text())
    baseline_only_retry = options.get('measurement_only') is True and prior.get('measurement_only') is True
    partial_retry = (baseline_only_retry and prior.get('baseline_collection_complete') is True
        and prior.get('complete') is False and bool(prior.get('skipped_baselines'))
        and prior.get('snr_mode')==options.get('snr_mode')
        and prior.get('recovery_policy')==recovery.settings())
    reference_retry = baseline_only_retry and prior.get('complete') is True and bool(prior.get('initial_positions')) and (
        not prior.get('virtual_references',{}).get(options.get('position'),{}).get('group_baseline_measured'))
    bass_retry = 'bass_groups' in options or 'bass_outputs' in options
    if bass_retry:
        require(baseline_only_retry and prior.get('complete') is True
                and prior.get('recovery_policy') == recovery.settings(), '合成補足条件不一致')
        partial_retry = True
    require((prior.get('complete') is False or reference_retry or bass_retry) and prior.get('simulated') is False and
            resolution.get('state')=='restored' and prior.get('settings_hash')==fingerprint(config),
            '再試行元の復元・設定条件不一致')
    failure = {} if reference_retry or partial_retry else json.loads((folder/'failure.json').read_text())
    if (baseline_only_retry and not prior.get('electrical_diagnostics')
            and failure.get('reason') == '暗騒音が変動'
            and prior.get('snr_mode') == options.get('snr_mode')
            and prior.get('recovery_policy') == recovery.settings()):
        partial_retry = True
    independent_retry=options.get('independent_outputs') is True
    if independent_retry:
        from .four_branch import resumable_baseline
        if failure.get('reason')=='マイク入力上限超過':
            stopped=json.loads((folder/'progress.json').read_text())
            require(stopped.get('stage')=='合成レベル試験' and stopped.get('level',{}).get('attempt')==1
                    and stopped.get('output') in ('left','right','all'), '初回合成試験以外の入力過大は再利用不可')
        require(resumable_baseline(prior,options,failure.get('reason'))
                and prior['feedback_transaction']['conditions_hash']==fingerprint(json.loads((folder/'conditions.json').read_text())),
                '4ch基準の再利用条件不一致')
    require(independent_retry or reference_retry or partial_retry or failure.get('reason')=='補正設計に使用できる実測帯域がありません' or
            (baseline_only_retry and failure.get('reason') in ('暗騒音が変動','音響応答の増分が不安定')),
            '再試行対象外の停止理由')
    requested = selected_positions(config,'single',options.get('position'))
    if partial_retry:
        baseline_retry.check_position(folder,prior,config,options,requested[0])
    require(options.get('layout')=='single' and (partial_retry or prior.get('positions')==requested) and
            options.get('snr_mode') in ('quiet','engine_running') and not options.get('electrical_diagnostics'),
            '再試行の位置・環境・電気測定条件不一致')
    require(options.get('target_points')==prior.get('target_points'), '再試行のターゲット不一致')
    selected = crossover.selected_sections(crossover.fixed_config(config,options.get('fixed_crossover_plan')))
    if prior.get('baseline_crossovers') is not None or selected:
        require(prior.get('baseline_crossovers')==selected, '再試行の固定クロスオーバー不一致')

    phase_retry = bool(reference_retry and prior['options'].get('bass_outputs'))
    polarity = options.get('polarity_trial_output')
    cut = options.get('common_cut_trial')
    if cut:
        require(not polarity and options.get('timing') and not options.get('input_eq_source'), '比較条件の重複')
        validate_common_cut(config, output_plan(config), cut)
    if polarity or cut:
        require(reference_retry and not options.get('reference_output') and not options.get('crossover')
                and set(prior['options'].get('bass_groups',[]))=={'left','all'}
                and set(prior['combined_baseline_paths'][requested[0]])=={'left','all'}
                and options.get('position')=='driver_center' and not options.get('development')
                and (cut or any(r['id']==polarity and r['route']==[1,0] for r in output_plan(config))),
                '左系統極性試験の条件不一致')
    if phase_retry or polarity or cut:
        require(not bass_retry and (polarity or cut or options.get('reference_output')) and options.get('timing')
                and options.get('same_conditions_confirmed') is True and options.get('virtual_design')
                and options.get('compare_filters') and prior['options'].get('virtual_design')
                and not prior.get('skipped_baselines') and not prior.get('electrical_diagnostics')
                and options['snr_mode']==prior['snr_mode']=='quiet'
                and options.get('microphone_orientation_deg')==prior['microphone_orientation_deg']
                and prior['measurement_duration_s']==min(4,config['measurement']['duration_s'])
                and prior['measurement_level_search']==config['measurement']['level_search']
                and prior['recovery_policy']==recovery.settings()
                and prior['feedback_transaction']['state']=='restored'
                and prior['feedback_transaction']['conditions_hash']==fingerprint(json.loads((folder/'conditions.json').read_text())),
                '個別補足後の位相測定条件不一致')
    require(phase_retry or polarity or cut or (partial_retry and not prior.get('electrical_diagnostics')) or
            {r.get('output'):r.get('input_channel') for r in prior.get('electrical_diagnostics',[])} == diagnostics.LOOPBACK_PORTS and all(
            len([item for item in result['levels'] if item.get('valid')])>=2 and
            any(item.get('valid') for item in result['thd']) for result in prior['electrical_diagnostics']),
            '再利用可能な電気測定がありません')
    # Only completed recordings are counted; include the whole emitted
    # waveform including silence/markers as a conservative upper bound.
    folders = [folder]
    for conditions in root.glob('*/conditions.json'):
        if conditions.parent == folder:
            continue
        try:
            if json.loads(conditions.read_text()).get('options',{}).get('retry_from')==run_id:
                folders.append(conditions.parent)
        except (OSError,ValueError,TypeError):
            continue
    used=0.
    for measured in folders:
        for path in measured.rglob('*-signal.wav'):
            with wave.open(str(path),'rb') as audio:
                used += audio.getnframes()/audio.getframerate()
    budget = config['hat_workflow']['max_total_signal_seconds']
    if bass_retry or phase_retry or polarity or cut:
        budget = min(budget, prior['feedback_transaction']['max_signal_seconds'])
    remaining=int(budget-used)
    require(remaining>=1,'累積測定時間上限')
    return prior,remaining


def measurement_budget(config, options):
    hw = config['hat_workflow']
    if options.get('retry_from') is not None:
        _, remaining=continuation_source(config,options)
        seconds=hw['max_job_seconds'] if options.get('independent_outputs') else multipoint_comparison_settings()['max_job_seconds']
        return dict(max_total_signal_seconds=remaining, max_job_seconds=seconds)
    approved = options.get('multipoint_budget')
    if approved is None:
        return {key: hw[key] for key in ('max_total_signal_seconds','max_job_seconds')}
    require(options.get('layout')=='multi' and options.get('compare_filters'), '多点方式比較専用の時間条件です')
    expected = multipoint_comparison_settings()
    require(approved == expected, '承認済み多点比較時間条件が変更されました')
    return {key: expected[key] for key in ('max_total_signal_seconds','max_job_seconds')}


def selected_positions(config, layout, position=None):
    require(layout in ('single', 'multi'), '測定位置モードが不正です')
    positions = measurement_positions(config)
    if layout == 'single':
        require(position is None or position in positions, '指定測定位置が不正です')
        return positions[:1] if position is None else [position]
    require(position is None, '多点測定では個別位置を指定できません')
    require(len(positions) > 1, '設定ファイルに複数の測定位置が必要です')
    rows = output_plan(config)
    paths = verification_paths(config, rows)
    groups = len(positions)*len(paths)
    measurement = config['measurement']
    hw = config['hat_workflow']
    minimum_signal = ((len(rows)+3*groups)*measurement['repeats']*(measurement['duration_s']+.9)
                      + (len(rows)+groups)*hw['signal_seconds'])
    require(minimum_signal <= hw['max_total_signal_seconds'] and minimum_signal <= hw['max_job_seconds'],
            '多点測定に必要な最小時間が現在の測定時間上限を超えています')
    return positions


def verification_paths(config, rows):
    if len(rows) == 1:
        return [('all', {rows[0]['id']: 1.})]
    paths = combined.groups(rows, config['hat_workflow'].get('combined_measurement_groups', []))
    require(any(name == 'all' for name, _ in paths), '多点測定には全体の合成測定が必要です')
    return paths


class HatProbe(UsbProbe):
    def __init__(self, config, rows, destination, client, monitor):
        self.config = config
        self.destination = destination
        self.channels = [row['physical_channel']-1 for row in rows]
        self.channel = self.channels[0]
        self.input_channel = 0
        self.output_channels = 8
        self.measurement_min_hz = 1
        self.attempt = 0
        self._maximum_input = None
        self.monitor = monitor
        self.cam = client
        self.initial_clips = client.command('GetClippedSamples')
        self.load_peak_percent=None
        self.last_load_check=0.
        self.live_config = client.command('GetConfigJson')
        native = json.loads(self.live_config)
        self.paths = {}
        mapping = native['mixers']['routing']['mapping']
        self.input_native = native if input_steps(native) or any(len(m['sources'])>1 for m in mapping) else None
        for channel in self.channels:
            step = output_step(native,channel)
            source = mapping[channel]['sources'][0]
            require((self.input_native is not None or len(mapping[channel]['sources']) == 1)
                    and source['channel'] in (0,1) and source['scale'] == 'linear', '測定入力経路不正')
            gain = source['gain'] * (-1 if source.get('inverted') else 1)
            sos = []
            fir = None
            delay = 0
            for name in step['names']:
                filt = native['filters'][name]
                p = filt['parameters']
                if filt['type'] == 'Biquad':
                    sos.append([p['b0'], p['b1'], p['b2'], 1., p['a1'], p['a2']])
                elif filt['type'] == 'Gain':
                    gain *= 10**(p['gain']/20)
                elif filt['type'] == 'Conv':
                    fir = np.asarray(p['values'])
                elif filt['type'] == 'Delay':
                    require(p['unit'] == 'samples' and not p.get('subsample'), '測定ディレイ形式不正')
                    delay = round(p['delay'])
            self.paths[channel] = (np.asarray(sos), gain, fir, delay, source['channel'])
        self.check_state()

    def channel_responses(self, waveform):
        if self.input_native is not None:
            from .measurement_model import render_linear
            frames=self.playback_frames(waveform)
            rendered=render_linear(self.input_native,frames)
            return [rendered[:,channel] for channel in self.channels]
        result=[]
        for sos,gain,fir,delay,source in self.paths.values():
            signal = waveform[:,source] if waveform.ndim==2 else waveform
            response = sosfilt(sos,signal)*gain
            if fir is not None:
                response=fftconvolve(response,fir)[:len(signal)]
            if delay:
                response=np.pad(response,(delay,0))[:len(signal)]
            result.append(response)
        return result

    def playback_frames(self, waveform):
        return waveform if waveform.ndim==2 else super().playback_frames(waveform)

    def electrical_response(self, waveform):
        return np.sum(self.channel_responses(waveform), axis=0)

    def predicted_peak(self, waveform):
        return float(core.db(max(np.max(abs(response)) for response in self.channel_responses(waveform))))

    def active_output_peaks(self, peaks):
        return [peaks[channel] for channel in self.channels]

    def other_outputs_quiet(self, peaks):
        return all(peak < -100 for channel, peak in enumerate(peaks) if channel not in self.paths)

    def check_state(self, playing=False):
        self.monitor()
        require(self.cam.command('GetState') == 'Running'
                and self.cam.command('GetVolume') == 0
                and self.cam.command('GetMute') is (not playing), 'DSP動作・ミュート状態異常')
        require(self.cam.command('GetClippedSamples') == self.initial_clips, 'DSPクリップ')
        if playing and time.monotonic()-self.last_load_check>=1. and callable(getattr(type(self.cam),'processing_load',None)):
            load_percent=self.cam.processing_load()
            require(np.isfinite(load_percent) and 0<=load_percent<=self.config.get('max_dsp_load_percent',90.),
                    'DSP処理負荷上限超過または取得失敗')
            self.load_peak_percent=max(self.load_peak_percent or 0.,load_percent)
            self.last_load_check=time.monotonic()
        peaks = self.cam.command('GetPlaybackSignalPeak')
        require(len(peaks) == 8 and np.isfinite(peaks).all()
                and max(peaks) <= (self.cap if playing else -100)
                and self.other_outputs_quiet(peaks), '出力メーター・上限異常')
        return peaks

    def begin_playback(self):
        self.monitor()
        self.cam.set_mute(False)

    def end_playback(self):
        self.cam.set_mute(True)


def prepared_config(config, output_ids=None):
    rows = output_plan(config, output_ids)
    hw = config['hat_workflow']
    number(hw['max_iterations'], 1, 5, '最大反復')
    number(hw.get('max_dsp_load_percent',90.),1.,100.,'DSP処理負荷上限')
    number(config['measurement']['duration_s'], 2, 12, '測定長')
    require(type(config['measurement']['repeats']) is int and 1 <= config['measurement']['repeats'] <= 3, '反復数不正')
    for row in rows:
        lo, hi = row['measurement_hz']
        require(hi <= 20000 and hi/lo >= 2.5, '測定帯域が対応範囲外または狭すぎます')
    number(hw['max_total_signal_seconds'], 1, 1800, '累積音出し時間')
    number(hw['max_job_seconds'], 1, 3600, 'ジョブ時間')
    number(hw['monitor_timeout_s'], 1, 5, '監視時間')
    number(hw['signal_seconds'], .45, 1, 'レベル試験時間')
    require(type(hw['max_iterations']) is int, '反復回数不正')
    group_names = hw.get('combined_measurement_groups', [])
    require(type(hw.get('combined_level_reserve', False)) is bool, '合成用レベル目標設定不正')
    advanced.validate_options(config)
    require(isinstance(group_names, list) and all(isinstance(name, str) and name in ('all','left','right') for name in group_names)
            and len(set(group_names)) == len(group_names) and (not group_names or 'all' in group_names),
            '合成測定経路設定不正')
    if len(rows) > 1 and group_names:
        require(any(name == 'all' for name, _ in combined.groups(rows, group_names)),
                'L+R同相信号で出力される経路がないため合成測定できません')
    return config


def check_microphone(hw):
    card_id = hw['microphone_device'].split('CARD=')[1].split(',')[0]
    matches = [path.parent for path in Path('/proc/asound').glob('card*/id')
               if path.read_text().strip() == card_id]
    require(len(matches) == 1 and (matches[0]/'usbid').read_text().strip() == hw['microphone_usb_id'],
            '指定UMIK-1が確認できません')
    path = Path('/sys/class/sound')/matches[0].name/'device'
    serial_path = path.resolve().parent/'serial'
    serial = serial_path.read_text().strip() if serial_path.is_file() else None
    calibration_path = CALIBRATION_DIR/hw['calibration_file']
    header = calibration_path.read_text(encoding='utf-8-sig').splitlines()[0]
    match = re.search(r'SERNO:\s*([0-9-]+)', header)
    require(match is not None, '校正ファイルのシリアル番号が確認できません')
    expected = match.group(1).replace('-', '')
    # Some UMIK-1 units expose a generic USB serial. The start approval
    # must then be based on the physical microphone label.
    generic = not serial or not serial.replace('-', '').strip('0')
    require(generic or serial.replace('-', '') == expected, 'UMIK-1と校正ファイルのシリアル番号不一致')
    return dict(card=card_id, usb_id=hw['microphone_usb_id'], usb_serial=serial,
                calibration_serial=expected, serial_verified=not generic)


def resume_combined_group(config, folder, routes, details, weights, selected, best, saved):
    """Re-evaluate completed, configuration-matched A/B/A2 recordings from a restored job."""
    from .measurement import ranges
    visited = set()
    while (folder/'resumed.json').is_file():
        require(folder.resolve() not in visited, '合成再開元の履歴が循環しています')
        visited.add(folder.resolve())
        reference = json.loads((folder/'resumed.json').read_text())
        folder = Path(reference['source']).resolve()
        require(folder.is_relative_to((RUNS_DIR/'hat_measurement').resolve())
                and reference['id'] == saved['id'] and folder.name == 'combined-'+saved['id'],
                '合成再開元の履歴が不正です')
    level = json.loads((folder/'level.json').read_text())
    require(all(level.get(key) == value for key, value in details.items()) and level['weights'] == weights,
            '合成再開元の測定レベル・上限不一致')
    number(level['input_dbfs'], -90, 0, '合成再開元入力レベル')
    captured = []
    for label, route in zip(('A','B','A2'), (routes[0],routes[1],routes[0])):
        require(fingerprint(json.loads((folder/f'{label}-configuration.json').read_text())) == fingerprint(route),
                '合成再開元構成不一致')
        magnitudes, masks, qualities = [], [], []
        for repeat in range(1, config['measurement']['repeats']+1):
            paths = [path for path in folder.glob(f'{label}-{repeat}*.npz')
                     if re.fullmatch(rf'{label}-{repeat}(?:-retry-\d+)?', path.stem)]
            require(len(paths) == 1, '合成再開元の合格反復不正')
            quality = json.loads(paths[0].with_suffix('.json').read_text())
            peaks = quality['output_peak_dbfs']
            require(quality.get('passed') is not False and len(peaks) == config['physical_outputs']
                    and np.isfinite(peaks).all() and max(peaks) <= details['cap_dbfs']
                    and quality['peak_dbfs'] < config['measurement']['level_search']['mic_peak_max_dbfs'],
                    '合成再開元の出力・録音品質不正')
            with np.load(paths[0], allow_pickle=False) as data:
                magnitude, valid = core.expand_measurement_grid(data['frequency'], data['magnitude'], data['valid'])
                require(ranges(valid) == quality['valid_ranges_hz'], '合成再開元の測定データ不一致')
                magnitudes.append(magnitude)
                masks.append(valid)
                qualities.append(quality)
        values = np.asarray(magnitudes)
        captured.append((values.mean(axis=0), np.logical_and.reduce(masks), np.ptp(values, axis=0), qualities))
    comparison = combined.compare(config, selected, captured, [filt for row in selected for filt in best[row['id']]])
    require(all(saved.get(key) == value for key,value in comparison.items()), '合成再開元の採否結果不一致')
    if saved.get('candidate_id') is not None:
        require(saved['candidate_id']==fingerprint(routes[1]) and saved['baseline_id']==saved['restored_id']==fingerprint(routes[0]),
                '合成再開元の候補ID不一致')
    return saved


def phase_probe_goal(initial, maximum, step):
    """Do not spend a whole probe for a final fraction of a dB when SNR is sufficient."""
    steps=np.floor((maximum-initial)/step)
    last=initial+steps*step
    return float(last) if steps>=1 and 0 < maximum-last < min(.5,step) else maximum


def trial_coverage(states, config, options):
    from .measurement import ranges
    low,high=crossover.evaluation_band(options['fixed_crossover_plan'])
    band=(core.GRID>=low)&(core.GRID<=high)
    require(band.any() and len(states)==3,'比較の評価帯域不正')
    valid=band.copy()
    missing={}
    for label,(curve,mask,spread,_) in zip(('A','B','A2'),states):
        usable=mask & np.isfinite(curve) & (spread<=config['quality']['repeat_rms_db'])
        missing[label]=ranges(band & ~usable)
        valid &= usable
    drift=float(core.rms((states[0][0]-states[2][0])[valid])) if valid.any() else None
    stable=drift is not None and drift<=min(1.,config['quality']['baseline_rms_db'])
    return dict(evaluation_hz=[low,high],missing_hz=missing,valid_hz=ranges(valid),
                common_bins=int(valid.sum()),required_bins=int(band.sum()),drift_rms_db=drift,
                complete=bool(stable and valid.sum()==band.sum()))


def validate_common_cut(config, rows, cut):
    from .filters import validate_filters
    for row in rows:
        validate_filters(config,row['id'],[cut])
    require(cut['gain_db']<0 and cut['q'] in config['peq']['q_values'], '減衰専用PEQの指定不正')


def common_cut_pair(config, route, rows, cut):
    from .filters import peak_coefficients
    from .measurement_model import electrical_response
    from scipy.signal import freqz
    validate_common_cut(config,rows,cut)
    b,a=peak_coefficients(cut,config['sample_rate'])
    response=freqz(b,a,worN=core.GRID,fs=config['sample_rate'])[1]
    require(np.max(abs(response))<=1.000001,'増幅は禁止です')
    trial=deepcopy(route)
    key='temporary_common_cut'
    require(key not in trial['filters'],'試験フィルター名重複')
    trial['filters'][key]=dict(type='Biquad',parameters=dict(type='Free',
        b0=b[0]/a[0],b1=b[1]/a[0],b2=b[2]/a[0],a1=a[1]/a[0],a2=a[2]/a[0]))
    for row in rows:
        channel=row['physical_channel']
        step=output_step(trial,channel-1)
        require(trial['filters'][step['names'][-1]]['type']=='Limiter','最終保護の不一致')
        step['names'].insert(-1,key)
        original=electrical_response(route,channel,input_channel=1)
        actual=electrical_response(trial,channel,input_channel=1)
        require(np.allclose(actual,original*response,rtol=1e-8,atol=1e-10),'共通PEQの電気応答不一致')
    return [route,trial]


def polarity_pair(route, rows, output):
    from .measurement_model import electrical_response
    trial = deepcopy(route)
    index = next(r['physical_channel']-1 for r in rows if r['id']==output)
    mapping = trial['mixers']['routing']['mapping'][index]
    require(mapping['dest']==index and not mapping['mute'] and len(mapping['sources'])==1
            and mapping['sources'][0]['inverted'] is False, '極性比較の経路不一致')
    mapping['sources'][0]['inverted']=True
    for row in rows:
        channel=row['physical_channel']
        a=electrical_response(route,channel,input_channel=1)
        b=electrical_response(trial,channel,input_channel=1)
        require(np.any(abs(a)>1e-6) and np.allclose(b,-a if row['id']==output else a,rtol=1e-9,atol=1e-10),
                '反転試験の電気応答不一致')
    return [route,trial]


def apply_door_trial(v, stage):
    """Allow one additional cut per door and a short relative delay, center test only."""
    doors=stage['doors']
    require(isinstance(doors,dict) and set(doors)=={'out1','out2'}
            and stage['sub_samples']==0 and len(stage['peq'])==2,'ドア比較の対象不正')
    for name, entry in doors.items():
        require(isinstance(entry,dict) and set(entry)=={'delay_samples','peq'}
                and type(entry['delay_samples']) is int and 0<=entry['delay_samples']<=24,
                'ドア遅延指定不正')
        band=entry['peq']
        require(isinstance(band,dict) and set(band)=={'frequency_hz','gain_db','q'}
                and all(type(x) in (float,int) and np.isfinite(x) for x in band.values())
                and 300<=band['frequency_hz']<=10000 and -3<=band['gain_db']<0
                and .7<=band['q']<=2.8,'ドアカット指定不正')
        v['manual_delays'][name]=entry['delay_samples']
        v['manual_filters'][name].append(dict(type='PK',**band))


def door_phase_pair(pair, rows):
    """Pinned diagnostic all-pass trial, before the final channel limiters."""
    from .camilla import impulse_l1_bound
    from .measurement_model import electrical_response
    from scipy.signal import freqz
    pair=deepcopy(pair)
    native,manifest=pair[1]
    require(manifest['configuration_hash']==fingerprint(native),'位相試験元不一致')
    gain=manifest['common_safety_db']
    for output,hz in [('out1',228),('out2',865)]:
        channel=next(r['physical_channel'] for r in rows if r['id']==output)
        step=output_step(native,channel-1)
        require(native['filters'][step['names'][-1]]['type']=='Limiter','最終保護不一致')
        w=2*np.pi*hz/core.FS
        alpha=np.sin(w)/16
        a1=float(-2*np.cos(w)/(1+alpha))
        a2=float((1-alpha)/(1+alpha))
        b=[a2,a1,1.]
        a=[1.,a1,a2]
        response=freqz(b,a,worN=core.GRID,fs=core.FS)[1]
        require(np.allclose(abs(response),1,rtol=1e-9),'オールパス特性不正')
        before=electrical_response(native,channel)
        key='door_phase_'+output
        require(key not in native['filters'],'位相試験重複')
        native['filters'][key]=dict(type='Biquad',parameters=dict(type='Free',
            b0=a2,b1=a1,b2=1.,a1=a1,a2=a2))
        step['names'].insert(-1,key)
        require(np.allclose(electrical_response(native,channel),before*response,
                rtol=1e-8,atol=1e-10),'位相試験電気経路不一致')
        factor=max(1.,impulse_l1_bound([b+a]))
        record=manifest['outputs'][channel-1]
        record['impulse_l1_bound']*=factor
        record['predicted_peak_bound_dbfs']+=float(20*np.log10(factor))
        gain=min(gain,manifest['common_safety_db']-float(20*np.log10(factor)))
    manifest['configuration_hash']=fingerprint(native)
    return combined.match_playback_paths(pair,fixed_gain=gain)


def phase_fir_comparison(config, options, capture):
    """Center A/B/A. Validate the pinned stereo FIR and the saved baseline."""
    import hashlib
    from .measurement_model import electrical_response
    from .hat_profile import saved_candidate, directory
    from .camilla import check_configuration
    from .input_design import validate_input_eq
    opts=deepcopy(options)
    require(opts['center_stage'].pop('phase_fir')=='phase-lr-v1' and opts.get('door_phase_trial')
            and config['source']=='airplay','FIR比較指定不正')
    reg='260afe533b724f4aa45ee0fdc7064350'
    require((saved_candidate() or {}).get('id')==reg,'常用設定不一致')
    folder=RUNS_DIR/'offline-door-v1'/'phase-lr-v1'
    def pinned(name,checksum):
        raw=(folder/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==checksum,'FIR候補の変更')
        return json.loads(raw)
    eq=pinned('phase-lr.json','159af5ed601f87a637a9f70b44015a7adcaae9b5c982bc628bc794c7e6a4a420')
    ref=pinned('offline-candidate.json','5365cca26845acadcd61fa38b2477798627ef03559b5c0896af961829306a119')
    baseline=center_v2_pair(config,opts,capture)[1]
    active=[r for r in baseline[1]['outputs'] if not r['muted']]
    require([r['route'] for r in active]==[[1,0],[0,1]]*2,'FIR左右割当不一致')
    filters={r['id']:r['peq'] for r in active}
    validate_input_eq(config,eq,filters)
    plan=opts['fixed_crossover_plan']
    target=crossover.candidate_config(config,dict(plan['trials'][0],frequency_hz=95),plan)
    pair=combined.matched_playback(config,capture,config['hat_workflow']['playback_device'],filters,
        input_eq=eq,
        delays={r['id']:r['delay_samples'] for r in active},candidate_config=target)
    alternative=door_phase_pair(pair,output_plan(config))[1]
    for path, expected in [(baseline,json.loads((directory(reg)/'candidate.json').read_text())),(alternative,ref)]:
        native,_=combined.unity_playback(*deepcopy(path))
        check_configuration(native)
        for ch in range(1,5):
            for side in (1,2):
                require(np.allclose(electrical_response(native,ch,input_channel=side),
                    electrical_response(expected,ch,input_channel=side),rtol=1e-7,atol=1e-9),'FIR常用電気応答不一致')
    return baseline,alternative


def center_v2_pair(config, options, capture):
    # Keep the pinned comparison capped even with full-scale playback.
    config = deepcopy(config)
    for row in config['outputs']:
        if row.get('enabled') and not row.get('muted'):
            row['cap_dbfs'] = min(row['cap_dbfs'], row['measurement_max_dbfs'])
    if isinstance(options.get('center_stage'),dict) and 'phase_fir' in options['center_stage']:
        return phase_fir_comparison(config,options,capture)
    """Pinned, measurement-only low-frequency design. Never install as playback."""
    from .filters import validate_filters
    raw=(RUNS_DIR/'offline-driver-design-v2'/'candidate-v2.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest()=='8d658578211b58214aead9510bde742c932382100a1b508ed00d1ea948872962',
            '中央比較候補の変更')
    v=json.loads(raw)['options']
    if 'center_stage' in options:
        stage=options['center_stage']
        require(isinstance(stage,dict) and set(stage) in ({'sub_samples','peq'},{'sub_samples','peq','doors'})
                and type(stage['sub_samples']) is int and 0<=stage['sub_samples']<=54
                and isinstance(stage['peq'],list) and len(stage['peq'])<=2,
                '中央比較の段階指定不正')
        for band in stage['peq']:
            require(isinstance(band,dict) and set(band)=={'frequency_hz','gain_db','q'}
                    and all(type(x) in (float,int) and np.isfinite(x) for x in band.values())
                    and 80<=band['frequency_hz']<=155 and -3<=band['gain_db']<0
                    and .7<=band['q']<=2.8,'中央比較の共通カット不正')
        for output in v['manual_delays']:
            v['manual_delays'][output]=stage['sub_samples'] if output in ('out3','out4') else 0
            v['manual_filters'][output]=[dict(type='PK',**band) for band in stage['peq']]
        if 'doors' in stage:
            apply_door_trial(v,stage)
    plan=options['fixed_crossover_plan']
    rows=output_plan(config)
    require(options.get('position')=='driver_center' and options.get('microphone_orientation_deg')==90
            and not options.get('phase_door_reserve_step') and not options.get('phase_targets')
            and config['sample_rate']==48000 and plan['high_outputs']==['out1','out2']
            and plan['low_outputs']==['out3','out4']
            and plan['trials']==[dict(v['crossover_trial'],frequency_hz=80)]
            and [r['id'] for r in rows]==list(v['manual_delays'])
            and all(r['measurement_max_dbfs']<=-5 and r['cap_dbfs']<=-5 and r.get('polarity',1)==1
                    and r['protection_hz']==([33,20000] if r['id'] in plan['high_outputs'] else [30,160])
                    and r['measurement_hz']==r['protection_hz'] for r in rows)
            and 'all' in config['hat_workflow']['combined_measurement_groups']
            and max(v['manual_delays'].values())<=48*config['hat_workflow']['advanced']['timing_max_ms'],
            '中央比較の出力・保護条件不一致')
    filters={k:validate_filters(config,k,x) for k,x in v['manual_filters'].items()}
    candidate=crossover.candidate_config(config,v['crossover_trial'],plan)
    pair=combined.matched_playback(config,capture,config['hat_workflow']['playback_device'],
            filters,delays=v['manual_delays'],candidate_config=candidate)
    if options.get('door_phase_trial'):
        require('doors' in options.get('center_stage',{}),'ドア個別設定が必要です')
        return door_phase_pair(pair,rows)
    return pair


def measure_combined(config, rows, playback_pair, best, confirmed_peaks, destination,
                     client, transition, monitor, calibration, spend, progress, record, firs=None, delays=None,
                     paths=None, captured_groups=None, retry_measurement=None, resume_groups=None, crossover_changed=False,
                     candidate_captures=None, baseline_only=False, group_diagnostics=None, limit_to_confirmed=False, adaptive_stimulus=True, bass_goal=None, comparison_trial=None, center_v2=False, repeat_all=False, fixed_reference=None):
    hw = config['hat_workflow']
    result = []
    duration = config['measurement']['duration_s']
    repeats = config['measurement']['repeats']
    require(not limit_to_confirmed or (baseline_only and len(playback_pair)==1 and captured_groups is not None),
            '個別確認ピーク限定は合成基準A専用です')
    if paths is None:
        paths = combined.groups(rows, hw['combined_measurement_groups'],
                                input_side=any(manifest.get('input_eq') for _,manifest in playback_pair))
    for name, weights in paths:
        selected = [row for row in rows if row['id'] in weights]
        limits = measurement_limits(config, selected)
        level_snr_target = limits.get('target_snr_db',config['quality']['snr_db'])
        group_dir = destination/('combined-'+name)
        group_dir.mkdir()
        routes, details = combined.measurement_pair(config, playback_pair[:1] if center_v2 else playback_pair, weights, rows, confirmed_peaks,
                                                   use_sweep_peak=True, use_approved_cap=not limit_to_confirmed, group_name=name,
                                                   adaptive_stimulus=adaptive_stimulus)
        reference=None
        if fixed_reference is not None:
            reference=fixed_reference[name]
            require(fingerprint(routes[0])==reference['baseline_id'],'反復で基準経路が変わりました')
        if center_v2:
            require(name=='all' and adaptive_stimulus and len(routes)==1 and len(playback_pair)==2
                    and len(selected)==4 and repeats==2 and captured_groups is not None,'中央比較経路不正')
            alternative, other=combined.measurement_pair(config,playback_pair[1:],weights,rows,confirmed_peaks,
                use_sweep_peak=True,use_approved_cap=True,group_name=name,adaptive_stimulus=True)
            require(len(alternative)==1 and all(details[k]==other[k] for k in details if k not in ('path_records','input_side_eq')),
                    '比較保護条件不一致')
            details['comparison_input_eq']=other['input_side_eq']
            routes.extend(alternative)
            details['path_records'].extend(other['path_records'])
        if comparison_trial:
            output, source, cut = comparison_trial
            require(adaptive_stimulus and not baseline_only and len(routes)==1 and captured_groups is not None
                    and not bass_goal and (weights.get(output)==1 or (cut and name=='all' and len(selected)==len(rows))) and repeats==2, '比較方式不正')
            saved=baseline_retry.read(source/'level.json')
            previous=saved['input_dbfs']
            require(saved['weights']==weights and saved['final_state']['response_confirmed'] is True
                    and saved['final_state']['output_peak_dbfs']<=details['cap_dbfs']
                    and -90<=previous<=details['cap_dbfs']
                    and routes[0]==dict(baseline_retry.read(source/'A-configuration.json'),description=routes[0]['description']), '合成経路の再現失敗')
            baseline_retry.verify_stimulus(source,config,details['measurement_hz'],previous)
            if cut:
                routes=common_cut_pair(config,routes[0],selected,cut)
                details['common_cut']=cut
            else:
                routes=polarity_pair(routes[0],selected,output)
                details['temporary_inversion']=output
        for route in routes:
            check_configuration(route)
        atomic_json(group_dir/'measurement-manifest.json', dict(group=name, weights=weights, **details))
        if resume_groups and name in resume_groups:
            source, saved = resume_groups[name]
            result.append(resume_combined_group(config, source, routes, details, weights, selected, best, saved))
            atomic_json(group_dir/'resumed.json', dict(source=str(source), id=name))
            progress('合成検証済み結果を引継ぎ', output=name)
            record(result)
            continue
        lo, hi = details['measurement_hz']
        settings = dict(measurement_hz=[lo, hi], duration_s=duration, output_limit_dbfs=details['cap_dbfs'],
                        capture_device=hw['microphone_device'], playback_device=hw['measurement_playback_device'],
                        signal_seconds=hw['signal_seconds'], level_search=limits, snr_mode=config['quality']['snr_mode'],
                        band_snr_target_db=max(level_snr_target, config['quality']['band_snr_db']),
                        max_dsp_load_percent=hw.get('max_dsp_load_percent',90.),
                        check_post_noise=config['quality'].get('check_post_noise', False),
                        allow_partial_band=config['quality'].get('partial_band_retries') is not None)
        level = None
        final_level_state = {}
        captured = []
        group_diagnostic_results = {}
        deferred_reason = None
        labels = ['A', 'B', 'A2'] if candidate_captures is None else [
            'A', *('B-'+kind for kind in candidate_captures), 'A2']
        measurement_routes = [*routes, routes[0]]
        if baseline_only:
            require(captured_groups is not None, '合成Aの収録先がありません')
            labels,measurement_routes=['A'],[routes[0]]
        for label, route in zip(labels, measurement_routes):
            progress('合成 '+label, output=name)
            check_microphone(hw)
            transition.switch(route, 'combined_measurement_muted')
            atomic_json(group_dir/f'{label}-configuration.json', route)
            probe = HatProbe(settings, selected, group_dir, client, monitor)
            if level is None:
                # The pair shares a conservative peak bound before either emits sound.
                maximum = probe.max_input()
                initial = min(maximum, maximum + details['initial_dbfs']-details['cap_dbfs'])
                if adaptive_stimulus:
                    maximum=min(maximum,*(record['input_ceiling_dbfs'] for record in details['path_records']))
                    initial=min(initial,maximum,*(record['initial_input_ceiling_dbfs'] for record in details['path_records']))
                if repeat_all:
                    require(name=='all' and adaptive_stimulus and len(routes)==2 and captured_groups is not None,
                            '全体の追加比較条件不正')
                    maximum=min(maximum,initial+3*limits['step_db'],-43.)
                    initial=min(initial,maximum)
                if center_v2:
                    maximum=min(maximum,-36.2)
                    # Four 5 dB steps fit the five-second group budget. Keep
                    # the normal probe ceiling and start below the prior -47 dBFS test.
                    initial=min(-56.2,maximum-limits['step_db'],
                                probe.max_input()+details['initial_dbfs']-details['cap_dbfs'])
                if comparison_trial:
                    maximum=min(maximum,previous)
                    # Same confirmed route and stimulus as the bass supplement.
                    # Keep the initial output limit and one full step below the saved level.
                    initial=min(maximum-limits['step_db'],
                                probe.max_input()+details['initial_dbfs']-details['cap_dbfs'])
                if bass_goal:
                    require(adaptive_stimulus and baseline_only, '合成補足は基準A専用')
                    previous = bass_goal['previous_dbfs']
                    maximum = min(maximum, bass_goal['input_goal_dbfs']+limits['step_db'])
                    initial = min(maximum, previous-limits['step_db'],
                                  details['initial_dbfs']-details['cap_dbfs']+probe.max_input())
                if reference is not None:
                    require(-90<=reference['input_dbfs']<=maximum,'前回の合成レベルを安全に再現できません')
                    maximum=reference['input_dbfs']
                    initial=min(initial,maximum)
                require(initial >= -90, '合成測定の初期入力レベルが対応範囲外です')
                def level_progress(state):
                    final_level_state.update(state)
                    if state['state'] == 'testing':
                        check_microphone(hw)
                        spend(hw['signal_seconds'])
                    progress('合成レベル試験', output=name, level=state)
                try:
                    level = search_level(probe.probe, initial, maximum, probe.cap, level_snr_target,
                                         limits, hw['signal_seconds'], level_progress,
                                         input_goal_dbfs=bass_goal['input_goal_dbfs'] if bass_goal else (maximum if comparison_trial or center_v2 or repeat_all else None),
                                         allow_band_snr=config['quality']['snr_mode']=='engine_running',
                                         fallback_snr_db=config['quality']['snr_db'],
                                         allow_noise_recheck=limits.get('allow_noise_recheck', True))
                except ValueError as error:
                    if not settings['allow_partial_band'] or str(error) != '測定レベル上限に到達してもSNR不足':
                        raise
                    transition.quiet_mute()
                    deferred_reason = str(error)
                    break
                if reference is not None:
                    require(level==reference['input_dbfs'],'前回と合成レベルが異なるため再比較中止')
                atomic_json(group_dir/'level.json', dict(details, input_dbfs=level, weights=weights, final_state=final_level_state))
            require(level <= probe.max_input()+1e-8, '合成比較信号の出力余裕不足')
            x, marker, p1, p2 = core.make_signal(lo, hi, duration, level)
            def capture(repeat, stem):
                spend(duration+.9)
                progress('合成 '+label, output=name, repeat=repeat, repeats=repeats)
                check_microphone(hw)
                recorded, peaks, predicted, _, trigger = probe.capture_signal(x, stem, lo, hi)
                return recorded[trigger:,0], dict(trigger_sample=int(trigger),output_peak_dbfs=peaks, predicted_peak_dbfs=predicted,
                    dsp_load_peak_percent=probe.load_peak_percent if isinstance(getattr(probe,'load_peak_percent',None),(int,float)) else None)
            required_band = combined.baseline_band(config, selected, captured[0]) if captured and captured_groups is None and candidate_captures is None else None
            if required_band is not None and not required_band.any() and config['quality'].get('partial_band_retries') is None:
                raise InsufficientBand('合成基準測定の連続有効帯域不足')
            if required_band is not None and not required_band.any():
                required_band = None
            captured.append(measure_repeats(group_dir, label, x, marker, p1, p2, [lo, hi], duration,
                                            calibration, dict(config['quality'], snr_band_hz=[lo, hi]), repeats, capture,
                                            retry=None if retry_measurement is None else
                                            lambda repeat, error: retry_measurement('合成 '+label, name, repeat, error),
                                            required_band=required_band))
            if isinstance(client,CamillaControl):
                require(probe.load_peak_percent is not None,'DSP処理負荷が未計測です')
            if group_diagnostics is not None and label in ('A','B'):
                group_diagnostic_results[label]=group_diagnostics(name,selected,probe,level,group_dir,label,
                    captured[-1],group_diagnostic_results.get('A'))
        name_label = selected[0]['name'] if len(rows) == 1 else {'all':'全体（L+R）','left':'左系統','right':'右系統'}[name]
        metadata = dict(id=name, name=name_label,
                        outputs=list(weights), input_dbfs=level, requested_snr_db=level_snr_target,
                        level_state=final_level_state, duration_s=duration, **details)
        if group_diagnostics is not None:
            metadata['input_eq_diagnostics']=group_diagnostic_results
        loads=[q.get('dsp_load_peak_percent') for state in captured if len(state)>3 for q in state[3]
               if isinstance(q.get('dsp_load_peak_percent'),(int,float))]
        if loads:
            metadata['dsp_load_peak_percent']=max(loads)
        atomic_json(group_dir/'measurement-manifest.json', metadata)
        if candidate_captures is not None:
            for index, captures in enumerate(candidate_captures.values()):
                ids=dict(baseline_id=fingerprint(routes[0]),candidate_id=fingerprint(routes[index+1]),
                         restored_id=fingerprint(routes[0]))
                captures[name] = (None, dict(metadata, **ids,reason=deferred_reason)) if deferred_reason else (
                    [captured[0], captured[index+1], captured[-1]], dict(metadata,**ids))
            continue
        if deferred_reason is not None:
            if captured_groups is not None:
                captured_groups[name] = (None, dict(metadata, reason=deferred_reason))
            else:
                result.append(dict(metadata, deferred=True, accepted=False, reason=deferred_reason,
                                   frequency_hz=[], valid_ranges_hz=[], before=[], after=[], target=[],
                                   baseline_drift_db=None, improvement_db=None))
                record(result)
            continue
        if len(routes)>1:
            metadata.update(baseline_id=fingerprint(routes[0]),candidate_id=fingerprint(routes[1]),restored_id=fingerprint(routes[0]))
        if captured_groups is not None:
            captured_groups[name] = (captured, metadata)
            continue
        comparison = combined.compare(config, selected, captured, [filt for row in selected for filt in best[row['id']]],
                                      has_advanced=crossover_changed or any(row['id'] in (firs or {}) or (delays or {}).get(row['id'],0) for row in selected))
        result.append(dict(comparison, **metadata))
        record(result)
    return result


def verify_input_only_paths(baseline, candidate):
    """Check that a stereo EQ iteration has exactly the same fixed output branches."""
    def identity(path):
        native,manifest=path
        output={}
        for row in manifest['outputs']:
            if row['muted']:continue
            channel=row['physical_channel']-1
            step=output_step(native,channel)
            output[row['id']]=dict(physical_channel=channel,route=row['route'],
                filters=[native['filters'][name] for name in step['names'][1:]],
                cap=row['cap_dbfs'])
        return fingerprint(dict(outputs=output,source=manifest['source'],sample_rate=manifest['sample_rate']))
    before,after=identity(baseline),identity(candidate)
    require(before==after,'入力EQのみの反復には出力枝の一致が必要です')
    return before


def measure_input_eq_iteration(config,rows,positions,playback_pair,confirmed_peaks,destination,
                               client,transition,monitor,calibration,spend,progress,move_position,
                               *, retry_measurement=None,required_ranges=None,group_diagnostics=None,slot_pair=False,prior=None):
    """Measure L/R/sum for fixed-branch EQ or a separately pinned full-slot pair."""
    from .input_design import measurement_plan
    positions=list(positions)
    require(len(positions)==3 and len(set(positions))==3,'入力EQ採否は3地点の独立実測が必要です')
    require(len(playback_pair)==2 and playback_pair[1][1].get('input_eq'),'入力EQ候補が必要です')
    if slot_pair:
        require(group_diagnostics is not None,'スロット比較に歪み診断が必要です')
        branch_hash=None
    else:
        branch_hash=verify_input_only_paths(*playback_pair)
    paths=combined.groups(rows,['all','left','right'],input_side=True)
    require(len(paths)==3,'入力EQ検証にはL/R/同時の3経路が必要です')
    plan=measurement_plan(len(rows),len(positions),config['measurement']['repeats'])
    recordings={}
    best={row['id']:[] for row in rows}
    destination.mkdir()
    for position in positions:
        move_position(position)
        folder=destination/position
        folder.mkdir()
        data={}
        extra={}
        if slot_pair and prior:
            point=next(pt for pt in prior['points'] if pt['position']==position)
            extra['fixed_reference']={g['id']:g for g in point['groups']}
        measure_combined(config,rows,playback_pair,best,confirmed_peaks,folder,client,transition,monitor,
                         calibration,spend,progress,lambda _:None,paths=paths,captured_groups=data,
                         retry_measurement=retry_measurement,crossover_changed=True,group_diagnostics=group_diagnostics,**extra)
        recordings[position]=data
        point=compare_positions(config,rows,paths,{position:data},best,{},advanced_changed=True)['points'][0]
        # Abort early if a path lost quality or degraded significantly.
        if any(g.get('after_db') is None or g.get('before_db') is None or
               g['after_db']>g['before_db']+.5 for g in point['groups']):
            return dict(complete=False,accepted=False,points=[point],measurement_plan=plan,
                        measured_positions=list(recordings),fixed_branch_hash=branch_hash,
                        reason='重大な悪化・品質不足により残りの地点を中止')
    result=compare_positions(config,rows,paths,recordings,best,{},advanced_changed=True)
    required=np.zeros(len(core.GRID),bool)
    for lo,hi in required_ranges or []:required |= (core.GRID>=lo)&(core.GRID<=hi)
    # Use the design's frozen target/correction mask; an omitted band cannot
    # turn a failed comparison into a pass.
    for point in result['points']:
        group_ok=all(np.all(np.isin(core.GRID[required],g.get('frequency_hz',[])))
                     for g in point['groups'])
        balance=point.get('stereo_balance') or {}
        level_ok=(balance.get('level_bins',0)>=120 and balance.get('accepted') is True)
        point['accepted']=bool(point['accepted'] and group_ok and level_ok)
    result.update(accepted=(not slot_pair or result['accepted']) and all(p['accepted'] for p in result['points']),measurement_plan=plan,
                  fixed_branch_hash=branch_hash, measured_positions=list(recordings),
                  required_ranges_hz=required_ranges or [],input_eq_comparison=not slot_pair)
    result['diagnostics_verified']=bool(group_diagnostics is not None and all(
        meta.get('input_eq_diagnostics',{}).get('A',{}).get('accepted') is True and
        meta.get('input_eq_diagnostics',{}).get('B',{}).get('accepted') is True
        for data in recordings.values() for _,meta in data.values()))
    return result

def wait_for_position(position, destination, transition, monitor, wait_monitor, revalidate):
    """Leave the verified original muted throughout a browser-independent position pause."""
    restored_hash = transition.restore()
    request = dict(stage='マイク位置の移動待ち', position=position, confirmation=uuid.uuid4().hex)
    wait_for_confirmation(destination, transition, monitor, wait_monitor, revalidate, request, restored_hash)


def wait_for_confirmation(destination, transition, monitor, wait_monitor, revalidate, request, configuration_hash):
    client = transition.client
    client.set_volume(-60)
    atomic_json(destination/'progress.json', request)
    acknowledgement = destination/'position-confirmation.json'
    while True:
        wait_monitor()
        require(client.command('GetMute') is True and client.command('GetState') == 'Running'
                and client.command('GetVolume') == -60, '再開待機中にDSP状態が変わりました')
        if acknowledgement.is_file() and json.loads(acknowledgement.read_text()) == request:
            monitor()
            require(fingerprint(json.loads(client.command('GetConfigJson'))) == configuration_hash
                    and client.command('GetClippedSamples') == transition.clips,
                    '再開待機中にDSP構成またはクリップ状態が変わりました')
            revalidate()
            acknowledgement.unlink()
            atomic_json(destination/'progress.json', dict(stage='測定再開', position=request['position']))
            client.set_volume(0)
            return
        time.sleep(.25)


def fixed_repeat_paths(config, rows, paths, source, trial_pair, fixed, peaks):
    """Reject a changed reference before requesting any new group sweeps."""
    if trial_pair[0][1]['common_safety_db']<fixed-1e-8:
        return None
    pair=combined.match_playback_paths(trial_pair,fixed_gain=fixed)
    for point in source['points']:
        previous={g['id']:g.get('baseline_id') for g in point['groups']}
        for name,weights in paths:
            routes,_=combined.measurement_pair(config,pair,weights,rows,peaks(point['position']),
                use_sweep_peak=True,use_approved_cap=True,group_name=name,adaptive_stimulus=True)
            if previous.get(name)!=fingerprint(routes[0]):
                return None
    return pair


def compare_positions(config, rows, paths, recordings, best, firs, *, advanced_changed=False):
    """Evaluate the same verified frequency bins at every measured position."""
    if not recordings:
        return dict(points=[],complete=False,accepted=False,reason='全測定位置の比較データ不足')
    point_results = {position: [] for position in recordings}
    for name, weights in paths:
        selected = [row for row in rows if row['id'] in weights]
        if any(name not in groups or groups[name][0] is None for groups in recordings.values()):
            for position, groups in recordings.items():
                _, metadata = groups.get(name,(None,dict(id=name,name=name)))
                point_results[position].append(dict(metadata, deferred=True, accepted=False,
                    reason='全測定位置で合成レベルの品質を確保できません', frequency_hz=[], valid_ranges_hz=[],
                    before=[], after=[], target=[], baseline_drift_db=None, improvement_db=None))
            continue
        band = combined.trim_band(np.logical_and.reduce([
            combined.baseline_band(config, selected, groups[name][0][0]) for groups in recordings.values()]))
        filters = [filt for row in selected for filt in best[row['id']]]
        for row in selected:
            if row['id'] in firs:
                limit = config['hat_workflow']['advanced']['fir_outside_tolerance_db']
                affected = np.abs(advanced.fir_response(firs[row['id']])) > limit
                require(np.all(band[affected]), '全測定位置でFIR補正帯域の品質を確認できません')
        for position, groups in recordings.items():
            captured, metadata = groups[name]
            comparison = combined.compare(config, selected, captured, filters,
                                          has_advanced=advanced_changed or any(row['id'] in firs for row in selected), common_band=band)
            point_results[position].append(dict(comparison, **metadata))
    from .feedback import acceptance
    points = []
    for position, groups in point_results.items():
        decision=combined.group_decision(groups,config,required_groups=[name for name,_ in paths])
        nondegraded=decision['status'] in ('accepted','insufficient_improvement') and min(decision.get('paths',{}).values(),default=-1.)>=-1e-9
        points.append(dict(position=position,groups=groups,accepted=nondegraded,decision=decision,
                           stereo_balance=combined.stereo_balance(groups, config)))
    if all(point['accepted'] for point in points):
        primary=[p['decision']['primary_improvement_db'] for p in points]
        drift=max(p['decision']['baseline_drift_db'] for p in points)
        decision=acceptance(float(np.mean(primary)),drift,primary,config)
    else:
        decision=dict(accepted=False,reason='全測定位置の品質・非悪化条件を満たしません',status='point_failed')
    return dict(points=points,complete=True,accepted=decision['accepted'],decision=decision,reason=decision['reason'])


def multipoint_mean_groups(points):
    """Create a design reference from bins common to every physical position."""
    by_group = {}
    for point in points:
        for group in point['groups']:
            by_group.setdefault(group['id'], []).append(group)
    result = []
    for name, groups in by_group.items():
        require(len(groups)==len(points) and all(g.get('baseline_drift_db') is not None for g in groups),
                '全位置の残差設計用基準データ不足')
        grid = np.asarray(core.GRID)
        for group in groups:
            grid = np.intersect1d(grid, group['frequency_hz'])
        require(combined.trim_band(np.isin(core.GRID,grid)).any(), '全位置の残差設計用共通帯域不足')
        indices = [np.searchsorted(group['frequency_hz'], grid) for group in groups]
        row = dict(groups[0])
        row['frequency_hz'] = grid.tolist()
        for key in ('before','after','target'):
            row[key] = np.mean([np.asarray(group[key])[index] for group,index in zip(groups,indices)],axis=0).tolist()
        row['anchor_db'] = float(np.mean([g['anchor_db']-g['attenuation_db'] for g in groups]))
        row['attenuation_db'] = 0.
        row['baseline_drift_db'] = max(g['baseline_drift_db'] for g in groups)
        result.append(row)
    return result


def search_target_curves(config, points):
    """Rank small target-shape changes against the same measured response."""
    groups=[group for point in points for group in point.get('groups',[]) if group.get('id')=='all' and group.get('frequency_hz')]
    if not groups:
        return []
    grid=np.asarray(core.GRID)
    for group in groups:
        grid=np.intersect1d(grid,group['frequency_hz'])
    if not combined.trim_band(np.isin(core.GRID,grid)).any():
        return []
    base=np.asarray(config['target_points'],dtype=float)
    frequency=np.unique(np.r_[base[:,0],20.,100.,300.,3000.,10000.,20000.])
    original=np.interp(np.log(frequency),np.log(base[:,0]),base[:,1])
    curves=[]
    for low, high in ((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1)):
        offset=np.interp(np.log(frequency),np.log([20,100,300,3000,10000,20000]),[low,low,0,0,high,high])
        values=np.clip(original+offset,-12,12)
        comparison=np.interp(np.log(grid),np.log(frequency),values)
        err=[]
        for group in groups:
            index=np.searchsorted(group['frequency_hz'],grid)
            err.append(core.rms(np.asarray(group['after'])[index]-comparison))
        deviation=core.rms(values-original)
        curves.append(dict(target_points=np.column_stack((frequency,values)).tolist(),low_db=low,high_db=high,
            error_db=float(np.mean(err)),worst_error_db=float(max(err)),target_deviation_db=deviation,
            score=float(np.mean(err)+.5*max(err)+deviation)))
    return sorted(curves,key=lambda curve:curve['score'])


def rank_multipoint_modes(results, config):
    accepted = {kind: result for kind, result in results.items() if result.get('accepted')}
    if not accepted:
        return dict(selected='baseline', reason='全測定位置の改善基準を満たす方式なし')
    if len(accepted) == 1:
        return dict(selected=next(iter(accepted)), reason='全測定位置で合格した方式')
    scores = {kind: [] for kind in accepted}
    indexed = {kind: {(point['position'], group['id']): group
                       for point in result['points'] for group in point['groups']}
               for kind, result in accepted.items()}
    first=next(iter(indexed.values()))
    if not first or any(set(groups)!=set(first) for groups in indexed.values()):
        return dict(selected='baseline',reason='方式間の固定測定経路不足')
    stereo=any(key[1] in ('left','right') for key in first)
    for key,initial in first.items():
        for kind,groups in indexed.items():
            group=groups[key]
            if (group['frequency_hz']!=initial['frequency_hz'] or group['target']!=initial['target']
                    or not group['frequency_hz']):
                return dict(selected='baseline',reason='方式間の固定評価帯域不一致')
            offset=group['anchor_db']-group.get('attenuation_db',0.)-initial['anchor_db']+initial.get('attenuation_db',0.)
            target=np.asarray(initial['target'])
            before=np.asarray(initial['before'])-target
            changed=np.asarray(group['before'])+offset-np.asarray(initial['before'])
            if core.rms(changed)>min(1.,config['quality']['baseline_rms_db'])+1e-9:
                return dict(selected='baseline',reason='方式間の固定基準Aの再現性不足')
            if not stereo or key[1] in ('left','right'):
                scores[kind].append(core.rms(before)-core.rms(np.asarray(group['after'])+offset-target))
    means = {kind: float(np.mean(values)) for kind, values in scores.items()}
    winner = max(means, key=means.get)
    threshold = max(config['quality']['improvement_db'], max(group['baseline_drift_db']
                    for groups in indexed.values() for group in groups.values()))
    for kind in ('iir','fir','hybrid'):
        if kind in means and means[winner]-means[kind] <= threshold:
            winner = kind
            break
    return dict(selected=winner, reason='全位置・共通有効帯域の実測改善を比較', improvements_db=means, threshold_db=threshold)


def reference_group_guard(route,row):
    """Use the group's measurement-band guards on the fixed reference output."""
    step=output_step(route,row['physical_channel']-1)
    lo,hi=row['measurement_hz'];protect_lo,protect_hi=row['protection_hz']
    sections=[]
    if lo>protect_lo:sections.extend(butter(row['order'],lo,fs=FS,btype='highpass',output='sos'))
    if hi<protect_hi:sections.extend(butter(row['order'],hi,fs=FS,btype='lowpass',output='sos'))
    for i,(b0,b1,b2,a0,a1,a2) in enumerate(sections):
        name=step['names'][0]+f'_reference_guard_{i+1}'
        route['filters'][name]=dict(type='Biquad',parameters=dict(type='Free',
            b0=float(b0/a0),b1=float(b1/a0),b2=float(b2/a0),a1=float(a1/a0),a2=float(a2/a0)))
        step['names'].insert(-1,name)


def preserve_failed_reference(stem):
    # Common-reference readers use canonical names. Archive the failed take before a retry.
    for suffix in ('.json','-signal.wav','-recording.wav'):
        path=stem.with_name(stem.name+suffix)
        if path.exists():
            failed=stem.with_name(stem.name+'-failed-1'+suffix)
            require(not failed.exists(),'失敗した基準録音の上書き禁止')
            path.rename(failed)


def supplement_phase(config,stem,archive,phase,retry,label,output,repeat):
    if (not retry or not config['quality'].get('check_post_noise')
            or not collection_quality.phase_noise_gap(config,phase,archive)):
        return False
    if not retry(label,output,repeat,core.QualityError('SNR不足: クロス候補の位相帯域')):
        return False
    # Keep the entire original repeat, including its quality and raw recording.
    saved=stem.parent/'low-snr'/stem.name
    saved.mkdir(parents=True)
    for suffix in ('.json','.npz','-signal.wav','-recording.wav'):
        path=stem.with_name(stem.name+suffix)
        if path.exists():
            path.rename(saved/path.name)
    return True


def measure_virtual_reference(config, rows, confirmed_peaks, destination, client, transition,
                              monitor, calibration, spend, progress, *, baseline_root=None, reuse_roots=(), reference_output=None, reference_band=None, target_bands=None,group_phase_reference=False,retry_measurement=None,diagnostic_target=None):
    """Record independent reference markers and target sweeps in one DAC clock."""
    from . import reference_measurement
    from .measurement_model import electrical_response
    hw=config['hat_workflow']; quality=dict(config['quality'],allow_partial_band=not config["quality"].get("check_post_noise"))
    if reference_output is None:
        reference = max(rows, key=lambda row: min(row['measurement_hz'][1],8000)/max(row['measurement_hz'][0],1000))
    else:
        reference=next((row for row in rows if row['id']==reference_output),None)
        require(reference is not None,'共通時間基準の出力が不正です')
    low=max(reference['measurement_hz'][0]*1.1,1000)
    high=min(reference['measurement_hz'][1]/1.1,8000)
    if reference_band is not None:
        require(isinstance(reference_band,list) and len(reference_band)==2
                and all(type(f) in (int,float) for f in reference_band)
                and low<=reference_band[0]<reference_band[1]<=high
                and reference_band[1]/reference_band[0]>=2,'基準マーカー帯域が承認済み範囲外')
        low,high=reference_band
    if high/low<2:
        return dict(accepted=False,reason='広帯域の固定基準出力がありません')
    if not (destination/'groups').is_dir():
        destination.mkdir(exist_ok=diagnostic_target is not None)
    baseline_root = destination.parent if baseline_root is None else Path(baseline_root)
    target_bands=target_bands or {}
    baseline_gains=[]
    for output in rows:
        baseline_route=json.loads((baseline_root/f'ch{output["physical_channel"]}'/'A-configuration.json').read_text())
        step=output_step(baseline_route,output['physical_channel']-1)
        stage=baseline_route['filters'][step['names'][0]]
        require(stage['type']=='Gain','固定基準Aの安全ゲイン不正')
        baseline_gains.append(stage['parameters']['gain'])
    common_gain=min(baseline_gains)
    result=dict(common_headroom_gain_db=common_gain,reference=reference['id'],band_hz=[low,high],outputs=[],accepted=False,target_bands=target_bands,group_phase_reference=group_phase_reference)
    if diagnostic_target is not None and (destination/'report.json').is_file():
        previous=json.loads((destination/'report.json').read_text())
        require(previous['reference']==result['reference'] and previous['band_hz']==result['band_hz']
                and previous['common_headroom_gain_db']==common_gain, '位相基準経路の不一致')
        result['outputs']=previous['outputs']
    for row in rows:
        if diagnostic_target is not None and row['id']!=diagnostic_target:
            continue
        same=row['id']==reference['id']
        selected=[reference] if same else [reference,row]
        # Reuse the actual isolated A routes and their corroborated input levels.
        # Reference and target signals never overlap in the digital input.
        def isolated(output):
            folder=baseline_root/f'ch{output["physical_channel"]}'
            return json.loads((folder/'A-configuration.json').read_text()),json.loads((folder/'level.json').read_text())['input_dbfs']
        route,reference_level=isolated(reference)
        target_route,target_level=isolated(row)
        if group_phase_reference:
            reference_group_guard(route,reference)
        cap=float(min(r['measurement_max_dbfs'] for r in selected)-20*np.log10(len(selected)))
        for mapping in route['mixers']['routing']['mapping']:
            if mapping['dest']==reference['physical_channel']-1:
                mapping['sources'][0]['channel']=0
        if not same:
            index=row['physical_channel']-1
            mapping=deepcopy(target_route['mixers']['routing']['mapping'][index])
            mapping['sources'][0]['channel']=1
            route['mixers']['routing']['mapping'][index]=mapping
            step=next(s for s in target_route['pipeline'] if s.get('channels')==[index])
            route['pipeline'].append(step)
            route['filters'].update(target_route['filters'])
        for step in route['pipeline'][1:]:
            gain=route['filters'][step['names'][0]]
            require(gain['type']=='Gain' and common_gain<=gain['parameters']['gain']+1e-8,
                    '共通基準の安全ゲイン不正')
            gain['parameters']['gain']=common_gain
            route['filters'][step['names'][-1]]['parameters']['clip_limit']=cap
        details=dict(cap_dbfs=cap,measurement_hz=[min(r['measurement_hz'][0] for r in selected),
                                                   max(r['measurement_hz'][1] for r in selected)])
        duration=config['measurement']['duration_s']
        target_band=target_bands.get(row['id'],row['measurement_hz'])
        require(isinstance(target_band,list) and len(target_band)==2
                and row['measurement_hz'][0]<=target_band[0]<target_band[1]<=row['measurement_hz'][1]
                and target_band[1]/target_band[0]>=2.5,'補足基準スイープ帯域が不正です')
        frames,target,marker,p1,p2=reference_measurement.reference_frames(
            (low,high),target_band,duration,reference_level,target_level,same_output=same)
        check_configuration(route)
        check_microphone(hw)
        folder=destination/row['id'];folder.mkdir()
        atomic_json(folder/'configuration.json',route)
        # Reuse only a complete, previously successful set of acoustic reference
        # repeats from the same reference/output configuration. Group A will
        # independently verify the merged model before any coherent design.
        reused=False
        for previous in reuse_roots:
            previous=Path(previous)
            reference_report=json.loads((previous/'report.json').read_text())
            if (reference_report.get('reference')!=reference['id'] or reference_report.get('band_hz')!=[low,high]
                    or reference_report.get('target_bands',{}).get(row['id'],row['measurement_hz'])!=target_band):
                continue
            source=previous/row['id']
            if not (source/'configuration.json').is_file():
                continue
            if fingerprint(json.loads((source/'configuration.json').read_text())) != fingerprint(route):
                continue
            saved=[]
            for repeat in range(1,config['measurement']['repeats']+1):
                stem=source/f'A-{repeat}'
                if not stem.with_suffix('.npz').is_file() or not stem.with_suffix('.json').is_file():
                    break
                info=json.loads(stem.with_suffix('.json').read_text())
                sync=info.get('common_reference',{})
                if (info.get('passed') is False or sync.get('reference_rematch_correlation',0)<max(.6,hw['advanced']['timing_correlation'])
                        or abs(sync.get('drift_ppm',float('inf')))>quality['drift_ppm']):
                    break
                with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
                    if (str(data['reference_id'])!=reference['id'] or str(data['phase_reference'])!='common_reference'
                            or not np.array_equal(data['frequency'],core.GRID) or not np.any(data['phase_valid']&data['valid'])
                            or data['valid'].shape!=core.GRID.shape or data['phase_valid'].shape!=core.GRID.shape
                            or data['transfer_real'].shape!=core.GRID.shape or data['transfer_imag'].shape!=core.GRID.shape
                            or not np.isfinite(data['transfer_real']).all() or not np.isfinite(data['transfer_imag']).all()):
                        break
                    phase_bins=int(np.count_nonzero(data['phase_valid']&data['valid']))
                saved.append((stem,info,phase_bins))
            if len(saved)!=config['measurement']['repeats']:
                continue
            trials=[]
            for stem,info,phase_bins in saved:
                data=stem.with_suffix('.npz').read_bytes()
                (folder/stem.with_suffix('.npz').name).write_bytes(data)
                info.update(reused_from=str(stem.relative_to(RUNS_DIR)),source_npz_sha256=hashlib.sha256(data).hexdigest())
                atomic_json(folder/stem.with_suffix('.json').name,info)
                trials.append(dict(phase_bins=phase_bins,sync=info['common_reference'],reused_from=info['reused_from']))
            result['outputs'].append(dict(id=row['id'],trials=trials))
            progress('固定広帯域時間基準の確認済み反復を再利用',output=row['id'])
            reused=True
            break
        if reused:
            atomic_json(destination/'report.json',result)
            continue
        transition.switch(route,'virtual_reference_muted')
        settings=dict(measurement_hz=details['measurement_hz'], output_limit_dbfs=details['cap_dbfs'],
                      capture_device=hw['microphone_device'],playback_device=hw['measurement_playback_device'],
                      signal_seconds=hw['signal_seconds'],level_search=config['measurement']['level_search'])
        probe=HatProbe(settings,selected,folder,client,monitor)
        probe._maximum_input=0.
        # The independent markers must remain within both the approved cap and
        # the level already verified by the isolated acoustic response.
        peaks=[float(core.db(np.max(abs(response)))) for response in probe.channel_responses(frames)]
        attenuation=min([0., *(min(cap-3,confirmed_peaks[r['id']])-peak for r,peak in zip(selected,peaks))])
        if attenuation<0:
            gain=10**(attenuation/20)
            frames*=gain;target*=gain;marker*=gain
        trials=[]
        while len(trials)<config['measurement']['repeats']:
            repeat=len(trials)
            spend(duration+.9)
            stem=folder/f'A-{repeat+1}'
            progress('固定広帯域時間基準 A',output=row['id'],repeat=repeat+1,repeats=config['measurement']['repeats'])
            recorded,peaks,predicted,_,trigger=probe.capture_signal(frames,stem,*details['measurement_hz'])
            try:
                archive={}
                magnitude,valid,transfer,phase,info=reference_measurement.analyze(recorded[trigger:,0],
                    target,marker,p1,p2,target_band,duration, calibration,
                    dict(quality,snr_band_hz=target_band),hw['advanced'],reference_band=(low,high),archive=archive)
                electrical=electrical_response(route,row['physical_channel'],input_channel=1 if same else 2)
                np.savez_compressed(stem.with_suffix('.npz'),frequency=core.GRID,magnitude=magnitude,valid=valid,
                    transfer_real=transfer.real,transfer_imag=transfer.imag,phase_valid=phase,
                    electrical_real=electrical.real,electrical_imag=electrical.imag,
                    phase_reference='common_reference',reference_verified=False,reference_id=reference['id'],**archive)
                info.update(trigger_sample=int(trigger),output_peak_dbfs=peaks,predicted_peak_dbfs=predicted)
                atomic_json(stem.with_suffix('.json'),info)
                if supplement_phase(config,stem,archive,phase,retry_measurement,'共通基準',row['id'],repeat+1):
                    continue
                trials.append(dict(phase_bins=int(np.count_nonzero(phase)),sync=info['common_reference']))
            except core.QualityError as error:
                atomic_json(stem.with_suffix('.json'),dict(passed=False,reason=str(error),**error.info))
                if retry_measurement and retry_measurement('共通基準',row['id'],repeat+1,error):
                    preserve_failed_reference(stem)
                    continue
                if config['quality'].get('check_post_noise') and str(error) in ('録音クリップ','共通基準録音欠落','共通基準録音不正'):
                    raise
                trials.append(dict(reason=str(error)))
                break
        result['outputs'].append(dict(id=row['id'],trials=trials))
        atomic_json(destination/'report.json',result)
    result['reason']='固定基準の収録を保存・合成実測による独立検証待ち'
    atomic_json(destination/'report.json',result)
    return result


def measure_group_reference_phase(config,rows,confirmed_peaks,root,baseline_root,reference_id,reference_band,
                                  client,transition,monitor,calibration,spend,progress,*,retry_measurement=None):
    """Attach independent common-reference phase to the ordinary L/R/group A. Safe levels are bounded by both A paths."""
    from . import reference_measurement
    from .measurement_model import electrical_response,compare_electrical_paths
    hw=config['hat_workflow']
    reference=next(row for row in rows if row['id']==reference_id)
    channel=reference['physical_channel']-1
    ref_folder=baseline_root/f'ch{channel+1}'
    isolated=json.loads((ref_folder/'A-configuration.json').read_text())
    reference_group_guard(isolated,reference)
    ref_level=json.loads((ref_folder/'level.json').read_text())['input_dbfs']
    ref_response=electrical_response(isolated,channel+1,input_channel=1)
    outcomes={}
    for name,weights in verification_paths(config,rows):
        folder=root/'groups'/('combined-'+name)
        if not (folder/'level.json').is_file() or not (folder/'A-configuration.json').is_file():
            continue
        info=json.loads((folder/'level.json').read_text())
        original=json.loads((folder/'A-configuration.json').read_text())
        route=deepcopy(original)
        active=[r for r in rows if r['id'] in weights]
        selected=active if reference in active else [*active,reference]
        cap=min(info['cap_dbfs'],min(r['measurement_max_dbfs'] for r in selected)-20*np.log10(len(selected)))
        mapping=route['mixers']['routing']['mapping']
        for row in active:
            for source in mapping[row['physical_channel']-1]['sources']:
                source['channel']=1
        if reference not in active:
            mapping[channel]=deepcopy(isolated['mixers']['routing']['mapping'][channel])
            reference_step=output_step(isolated,channel)
            route['pipeline'].append(deepcopy(reference_step))
            route['filters'].update({n:deepcopy(isolated['filters'][n]) for n in reference_step['names']})
            mapping[channel]['sources'][0]['channel']=0
        else:
            mapping[channel]['sources'].append(dict(channel=0,gain=1.,scale='linear'))
        for row in selected:
            step=output_step(route,row['physical_channel']-1)
            route['filters'][step['names'][-1]]['parameters']['clip_limit']=cap
        # The same reference's transfer may differ by a real gain only, and
        # every group target transfer must be identical to the ordinary A.
        ref_check=electrical_response(route,channel+1,input_channel=1)
        band=(core.GRID>=reference_band[0])&(core.GRID<=reference_band[1])
        ratio=ref_check[band]/ref_response[band]
        if not np.isfinite(ratio).all() or np.any(ratio.real<=0) or np.max(abs(np.angle(ratio,deg=True)))>.1:
            outcomes[name]=dict(accepted=False,reason='共通基準の電気経路不一致')
            continue
        require(all(compare_electrical_paths(electrical_response(route,r['physical_channel'],input_channel=2),
                    electrical_response(original,r['physical_channel'],input_channel=1))['accepted'] for r in active),
                '合成時間基準の電気経路不一致')
        duration=config['measurement']['duration_s']
        lo,hi=info['measurement_hz']
        frames,target,marker,p1,p2=reference_measurement.reference_frames(reference_band,[lo,hi],duration,
                                                                           ref_level,info['input_dbfs'])
        check_configuration(route)
        check_microphone(hw)
        atomic_json(folder/'phase-A-configuration.json',route)
        transition.switch(route,'virtual_group_reference_muted')
        settings=dict(measurement_hz=[min(lo,reference_band[0]),max(hi,reference_band[1])],
            output_limit_dbfs=cap,capture_device=hw['microphone_device'],playback_device=hw['measurement_playback_device'],
            signal_seconds=hw['signal_seconds'],level_search=measurement_limits(config,selected))
        probe=HatProbe(settings,selected,folder,client,monitor)
        probe._maximum_input=0.
        peaks=[float(core.db(np.max(abs(response)))) for response in probe.channel_responses(frames)]
        gain=10**(min([0.,*(min(cap-3,confirmed_peaks[r['id']])-v for r,v in zip(selected,peaks))])/20)
        frames*=gain;target*=gain;marker*=gain
        trials=[]
        while len(trials)<config['measurement']['repeats']:
            repeat=len(trials)
            spend(duration+.9)
            progress('合成独立時間基準 A',output=name,repeat=repeat+1,repeats=config['measurement']['repeats'])
            stem=folder/f'phase-A-{repeat+1}'
            recorded,peaks,predicted,_,trigger=probe.capture_signal(frames,stem,*settings['measurement_hz'])
            try:
                archive={}
                magnitude,valid,transfer,phase,quality=reference_measurement.analyze(recorded[trigger:,0],target,marker,p1,p2,
                    [lo,hi],duration,calibration,dict(config['quality'],allow_partial_band=not config["quality"].get("check_post_noise"),snr_band_hz=[lo,hi]),
                    hw['advanced'],reference_band=reference_band,archive=archive)
                np.savez_compressed(stem.with_suffix('.npz'),frequency=core.GRID,magnitude=magnitude,valid=valid,
                    transfer_real=transfer.real,transfer_imag=transfer.imag,phase_valid=phase,
                    reference_id=reference_id,phase_reference='common_reference',reference_verified=True,
                    group_configuration_hash=fingerprint(original),**archive)
                quality.update(trigger_sample=int(trigger),output_peak_dbfs=peaks,predicted_peak_dbfs=predicted)
                atomic_json(stem.with_suffix('.json'),quality)
                if supplement_phase(config,stem,archive,phase,retry_measurement,'独立位相',name,repeat+1):
                    continue
                trials.append(dict(phase_bins=int(phase.sum())))
            except core.QualityError as error:
                atomic_json(stem.with_suffix('.json'),dict(passed=False,reason=str(error),**error.info))
                if retry_measurement and retry_measurement('独立位相',name,repeat+1,error):
                    preserve_failed_reference(stem)
                    continue
                if config['quality'].get('check_post_noise') and str(error) in ('録音クリップ','共通基準録音欠落','共通基準録音不正'):
                    raise
                trials.append(dict(reason=str(error)))
                break
        outcomes[name]=dict(trials=trials,accepted=len(trials)==config['measurement']['repeats'] and all(t.get('phase_bins',0)>0 for t in trials))
    return outcomes


def measure_timing(config, rows, best, firs, confirmed_peaks, destination, capture_device,
                   client, transition, monitor, spend, progress, phase_hz=None, initial_delays=None, reference_only=False):
    """Interleave a constant acoustic reference and each target in one recording."""
    hw=config['hat_workflow']; options=hw['advanced']
    reference=max(rows,key=lambda row:row['measurement_hz'][1]/row['measurement_hz'][0])
    lo=max(row['measurement_hz'][0] for row in rows)*1.1
    hi=min(row['measurement_hz'][1] for row in rows)/1.1
    report=dict(reference=reference['id'],band_hz=[lo,hi],accepted=False,before={},after={})
    if hi/lo<1.4:
        report['reason']='全出力の共通時間基準帯域不足'
        return {},report
    positions=[2,4,6,8,10]
    timing_dir=destination/'timing';timing_dir.mkdir()
    phase_records = {}
    def persist_model(label):
        from .acoustics import shared_reference_model
        model = shared_reference_model(timing_dir,label,reference['id'],[r['id'] for r in rows],
            [r['route'] for r in rows],options['timing_repeats'])
        if model is not None:
            report['complex_model']=model
    def measure(delays, label):
        phase_records[label] = {reference['id']:0.}
        normal=protected_preview(config,capture_device,hw['playback_device'],filters=best,firs=firs,delays=delays)
        records={reference['id']:0.}
        for row in rows:
            if row['id']==reference['id']:continue
            weights={reference['id']:1.,row['id']:1.}
            routes,details=combined.measurement_pair(config,(normal,normal),weights,rows,confirmed_peaks)
            route=routes[0]
            route['mixers']['routing']['mapping'][row['physical_channel']-1]['sources'][0]['channel']=1
            # No increase is needed: all paths were level-checked individually.
            level=min(0.,details['initial_dbfs']-details['cap_dbfs'])
            # Keep the previously verified marker peak and shift attenuation
            # to the known timing signal instead of the DSP chain.
            gains=[route['filters'][step['names'][0]] for step in route['pipeline'] if step['type']=='Filter']
            require(gains and all(g['type']=='Gain' and g['parameters']==gains[0]['parameters']
                                  for g in gains) and gains[0]['parameters']['gain']<=0.,'時間基準ゲイン不一致')
            level+=gains[0]['parameters']['gain']
            for gain in gains:
                gain['parameters']['gain']=0.
            marker=core.sweep(lo,hi,.45,level,.025)
            frames=np.zeros((12*FS,2))
            for i,position in enumerate(positions):
                start=round(position*FS);frames[start:start+len(marker),i%2]=marker
            check_configuration(route)
            check_microphone(hw)
            progress('時間基準 '+label,output=row['id'])
            transition.switch(route,'timing_measurement_muted')
            atomic_json(timing_dir/f'{label}-{row["id"]}-configuration.json',route)
            settings=dict(measurement_hz=[lo,hi],output_limit_dbfs=details['cap_dbfs'],
                          capture_device=hw['microphone_device'],playback_device=hw['measurement_playback_device'],
                          signal_seconds=hw['signal_seconds'],level_search=config['measurement']['level_search'])
            probe=HatProbe(settings,[reference,row],timing_dir,client,monitor)
            # The native route's impulse bound guarantees the declared peak ceiling
            # at full scale for both independent input channels.
            probe._maximum_input=0.
            trials=[]
            for repeat in range(options['timing_repeats']):
                spend(5*.45)
                progress('時間基準 '+label,output=row['id'],repeat=repeat+1,repeats=options['timing_repeats'])
                check_microphone(hw)
                recorded,peaks,predicted,_,trigger=probe.capture_signal(frames,timing_dir/f'{label}-{row["id"]}-{repeat+1}',lo,hi)
                relative = {}
                timing=advanced.timing_arrivals(recorded[trigger:,0],marker,positions,options,config['quality'],[lo,hi],
                    phase_hz=phase_hz,complex_result=relative)
                if relative:
                    np.savez_compressed(timing_dir/f'{label}-{row["id"]}-{repeat+1}-relative.npz',**relative)
                    timing['relative_transfer_valid_bins']=int(np.count_nonzero(relative['valid']))
                trials.append(timing)
                atomic_json(timing_dir/f'{label}-{row["id"]}-{repeat+1}.json',dict(timing,output_peak_dbfs=peaks,predicted_peak_dbfs=predicted))
            arrivals=[t['relative_samples'] for t in trials]
            if np.ptp(arrivals)>options['timing_repeat_ms']*FS/1000 or len({t['polarity'] for t in trials})!=1:
                raise advanced.TimingQualityError('時間基準の反復測定が一致しません')
            records[row['id']]=float(np.mean(arrivals))
            phases=[t.get('phase_degrees') for t in trials]
            if all(value is not None for value in phases):
                phasors=np.exp(1j*np.deg2rad(phases))
                if abs(np.mean(phasors))>=.98:
                    phase_records[label][row['id']]=float(np.angle(np.mean(phasors),deg=True))
        return records
    try:
        before=measure(initial_delays or {},'A');report['before']=before
        report['reference_verified']=True
        if phase_hz is not None and len(phase_records['A'])==len(rows):
            report['phase_hz']=phase_hz
            report['phase_before_degrees']=phase_records['A']
        if reference_only:
            persist_model('A')
            report['reason']='共通音響基準の位相を再測定'
            return dict(initial_delays or {}),report
        delays=advanced.delay_samples(config,before)
        if not any(delays.values()):
            persist_model('A')
            report['reason']='時間差は補正分解能内'
            return {},report
        after=measure(delays,'B');report['after']=after
        restored=measure({},'A2');report['restored']=restored
        if max(abs(restored[output]-before[output]) for output in before)>options['timing_repeat_ms']*FS/1000:
            raise advanced.TimingQualityError('時間補正前の基準再現性不足')
        if max(abs(value) for value in after.values())>options['timing_repeat_ms']*FS/1000 or core.rms(list(after.values()))>=core.rms(list(before.values())):
            raise advanced.TimingQualityError('時間補正後の相対到達時間改善が確認できません')
        if phase_hz is not None and all(len(phase_records[label])==len(rows) for label in ('A','B','A2')):
            if all(abs(np.angle(np.exp(1j*np.deg2rad(phase_records['A'][o]-phase_records['A2'][o])),deg=True))<=15 for o in phase_records['A']):
                report['phase_after_degrees']=phase_records['B']
        if 'phase_after_degrees' in report:
            persist_model('B')
        report.update(accepted=True,reason='共通音響基準の再測定で時間補正を確認',delay_samples=delays)
        return delays,report
    except advanced.TimingQualityError as error:
        report['reference_verified']=False
        report['reason']=str(error)
        return {},report


def resume_individual(config, rows, report, source, *, allow_quality_stop=False):
    """Recover only completed individual comparisons from a restored, timed-out job."""
    from .filters import validate_filters
    def load_prior(run_id):
        require(isinstance(run_id, str) and re.fullmatch(r'[0-9a-f]{32}', run_id) is not None, '再開元ID不正')
        directory = RUNS_DIR/'hat_measurement'/run_id
        require(directory.resolve().parent == (RUNS_DIR/'hat_measurement').resolve(), '再開元不正')
        def read(name):
            return json.loads((directory/name).read_text())
        prior = read('report.json')
        require(not prior.get('options',{}).get('crossover') and not prior.get('options',{}).get('diagnostic_optimization'), '高度補正は新規測定が必要です')
        reasons = ('測定時間上限', '停止要求')
        if allow_quality_stop:
            reasons += ('測定レベル上限に到達してもSNR不足', '合成比較の有効帯域不足・個別検証結果を保存', '暗騒音が変動')
        rejected = (allow_quality_stop and prior.get('complete') is True
                    and ((prior.get('combined', {}).get('complete') is True
                          and prior['combined'].get('accepted') is False)
                         or (prior.get('manual_full_comparison',{}).get('complete') is True
                             and prior['manual_full_comparison'].get('eligible_for_adoption') is False)))
        stopped = prior.get('complete') is False and (directory/'failure.json').is_file() and read('failure.json').get('reason') in reasons
        require((rejected or stopped) and read('resolution.json').get('state') == 'restored', '再開元は正常復元済みの測定に限定')
        if report.get('baseline_crossovers') or prior.get('baseline_crossovers'):
            require(report.get('baseline_crossovers')==prior.get('baseline_crossovers'),'再開元の固定クロス不一致')
        require(prior.get('simulated') is False and report['positions'] == prior['positions'] and len(report['positions']) == 1, '再開元の測定条件不正')
        if report['settings_hash'] != prior['settings_hash']:
            # Only the explicitly approved monitoring timeout may differ from the
            # acoustic configuration used for the completed measurements.
            original_settings = read('conditions.json')['config']
            require(fingerprint(original_settings) == prior['settings_hash'], '再開元設定ハッシュ不一致')
            original_settings['hat_workflow']['monitor_timeout_s'] = config['hat_workflow']['monitor_timeout_s']
            require(fingerprint(original_settings) == report['settings_hash'], '再開元の条件が一致しません: settings_hash')
        current_options, prior_options = report['options'], prior['options']
        if current_options != prior_options:
            # Allow a measured subset only when every already completed output
            # uses its previously accepted filters (or its measured baseline).
            requested=current_options.get('manual_filters')
            previous=prior_options.get('manual_filters')
            require(allow_quality_stop and requested is not None and previous is not None
                    and {k:v for k,v in current_options.items() if k!='manual_filters'}
                        == {k:v for k,v in prior_options.items() if k!='manual_filters'}
                    and all(requested.get(row['id'])==row['best_filters'] for row in prior['outputs']),
                    '再開元の条件が一致しません: options')
        for key in ('calibration_sha256', 'microphone', 'original_configuration_hash'):
            require(report[key] == prior[key], '再開元の条件が一致しません: '+key)
        return directory, prior

    directory, prior = load_prior(source)
    completed = prior['outputs']
    require(0 < len(completed) <= len(rows) and [item['id'] for item in completed] == [row['id'] for row in rows[:len(completed)]], '再開元の完了出力が不正')
    best, firs, peaks = {}, {}, {}
    for row, item in zip(rows, completed):
        output = row['id']
        best[output] = validate_filters(config, output, item['best_filters'])
        folder = directory/f'ch{row["physical_channel"]}'
        ancestor = prior
        visited = {source}
        while not folder.is_dir():
            previous_id = ancestor.get('resumed_from')
            require(previous_id not in visited, '再開元の履歴が循環しています')
            parent, ancestor = load_prior(previous_id)
            visited.add(previous_id)
            require(item in ancestor['outputs'], '再開元の個別測定結果が一致しません')
            folder = parent/f'ch{row["physical_channel"]}'
        accepted_peaks = []
        for repeat in range(1, config['measurement']['repeats']+1):
            matches = []
            for path in folder.glob(f'A-{repeat}*.json'):
                if not re.fullmatch(rf'A-{repeat}(?:-retry-\d+)?', path.stem) or not path.with_suffix('.npz').is_file():
                    continue
                quality = json.loads(path.read_text())
                if quality.get('passed') is not False:
                    matches.append(number(quality['output_peak_dbfs'], -100, row['measurement_max_dbfs'], '再開元出力ピーク'))
            require(len(matches) == 1, '再開元の合格反復が確認できません')
            accepted_peaks.extend(matches)
        peaks[output] = min(accepted_peaks)
        if item.get('fir_trial', {}).get('accepted') is True:
            native = json.loads((folder/'FIR-B-configuration.json').read_text())
            coefficients = [f['parameters']['values'] for f in native['filters'].values() if f['type'] == 'Conv']
            require(len(coefficients) == 1, '再開元FIR構成不正')
            advanced.validate_fir(config, row, coefficients[0], best[output])
            firs[output] = coefficients[0]
    return deepcopy(completed), best, firs, peaks


def run(config, destination, monitor, client_factory=CamillaControl, options=None, *,
        wait_monitor=None, current_settings=None, resume_from=None):
    job_started=time.monotonic()
    config = prepared_config(config)
    settings_hash = fingerprint(config)
    options = options or {}
    from .optimization import settings as search_settings
    optimization_policy=search_settings() if options.get('virtual_design') else None
    if 'optimization_revision' in options:
        require(options['optimization_revision']==fingerprint(optimization_policy),'承認後に探索条件が変更されました')
    slot_request=options.get('slot_feedback')
    if slot_request is not None:
        from . import slot_feedback
        require(not resume_from and slot_feedback.selection(config,options,slot_request)==slot_request,
                'スロット比較の承認が無効です')
        slot_config=deepcopy(config)
        slot_feedback.paths(slot_config,*slot_feedback.profiles(slot_config,slot_request))
    development=options.get('development')
    if 'development' in options:
        development_baseline.verify(config,options,destination)
    independent = options.get('independent_outputs') is True
    if independent:
        from .four_branch import validate_request
        validate_request(config,options)
    virtual_requested = options.get('virtual_design') is True
    measurement_only = options.get('measurement_only') is True
    input_eq_only = options.get('input_eq_only') is True
    require(not input_eq_only or (virtual_requested and options.get('layout')=='multi' and options.get('timing')
                                  and not measurement_only and not options.get('crossover')
                                  and not options.get('retry_from')), '入力EQ反復には固定クロス・3地点の仮想測定が必要です')
    require(options.get('input_eq_source') is None or input_eq_only,'入力EQ基準指定条件不正')
    require(not measurement_only or (virtual_requested and options.get('timing') and not resume_from), '基準測定専用モードの条件不正')
    phase_diagnostic=options.get('phase_diagnostic') is True
    if phase_diagnostic:
        require(measurement_only and not development and options.get('layout')=='single'
                and options.get('snr_mode')=='quiet' and options.get('fixed_crossover_plan')
                and options.get('reference_output') and options.get('reference_band')
                and not any(options.get(k) for k in ('retry_from','diagnostic_request','electrical_diagnostics',
                    'diagnostic_optimization','electrical_source_run','crossover','fir','fir_only','input_eq_only'))
                and config['measurement']['repeats']==2, '位相診断の条件不正')
    require(options.get('reference_output') is None or (measurement_only and (phase_diagnostic or options.get('retry_from') is not None)),'固定基準出力の指定条件不正')
    require(not virtual_requested or (options.get('compare_filters') and not resume_from and not options.get('manual_filters') and not options.get('manual_delays') and not options.get('manual_output_adjustments')), '仮想設計の条件不正')
    diagnostic_request = options.get('diagnostic_request')
    if diagnostic_request is not None:
        diagnostic_request=diagnostics.request(config,**diagnostic_request)
    require(isinstance(options,dict) and all(type(options.get(key,False)) is bool for key in ('fir','fir_only','timing','crossover','compare_filters','diagnostic_optimization','electrical_diagnostics')),
            '高度補正条件不正')
    require(not options.get('fir_only') or options.get('fir'),'FIRのみの設計条件不正')
    positions = selected_positions(config, options.get('layout', 'single'), options.get('position'))
    require(not input_eq_only or (len(positions)==3 and set(config['hat_workflow'].get('combined_measurement_groups',[]))=={'left','right','all'}),
            '入力EQ設計には3地点のL/R/同時経路が必要です')
    multipoint = len(positions) > 1
    require(options.get('snr_mode',config['quality']['snr_mode']) in ('quiet','engine_running'),'測定環境設定不正')
    require(not (options.get('fir') or options.get('timing')) or config['hat_workflow'].get('advanced') is not None,
            '高度補正設定がありません')
    require(not options.get('diagnostic_optimization') or (not resume_from), '歪み制約付き設計は新規測定で実行してください')
    continuation = continuation_source(config,options) if options.get('retry_from') is not None else None
    reused_electrical=None
    if options.get('electrical_source_run') is not None:
        require(continuation is None and not options.get('electrical_diagnostics'),'電気診断条件の重複')
        reused_electrical=saved_electrical_diagnostics(config,options['electrical_source_run'])
    budget=measurement_budget(config, options)
    config = crossover.fixed_config(config, options.get('fixed_crossover_plan'))
    require(not (options.get('fixed_crossover_plan') and options.get('crossover')),
            '固定クロスと探索は同時に指定できません')
    if 'target_points' in options:
        config['target_points'] = options['target_points']
    if 'snr_mode' in options:
        config['quality']['snr_mode'] = options['snr_mode']
    config['hat_workflow'].update(budget)
    if continuation is not None or virtual_requested or options.get('manual_filters') is not None:
        stage=options.get('center_stage')
        door_check=(phase_diagnostic and options.get('center_v2')
                    and isinstance(stage,dict) and 'doors' in stage)
        config['measurement']['duration_s']=min(config['measurement']['duration_s'],8 if door_check else 4)
    if options.get('manual_filters') is not None:
        config['quality']['full_band_measurement']=True
    if options.get('compare_filters'):
        config['quality']['full_band_measurement']=True
    if development:
        config['quality']['check_post_noise']=True
    if options.get('fir_only'):
        config['peq']['max_filters']=0
    hw = config['hat_workflow']
    rows = output_plan(config)
    manual_filters = options.get('manual_filters')
    if manual_filters is not None:
        from .filters import validate_filters
        require(not options.get('fir_only') and isinstance(manual_filters,dict) and set(manual_filters)=={row['id'] for row in rows}, '手動PEQの出力指定不正')
        manual_filters = {output:validate_filters(config,output,filters) for output,filters in manual_filters.items()}
    baseline_config = deepcopy(config)
    search = None
    if options.get('crossover') and not virtual_requested:
        require(not resume_from, 'クロスオーバー探索は新規測定で実行してください')
        require(set(hw.get('combined_measurement_groups', [])) == {'all','left','right'} and hw.get('advanced'),
                'クロスオーバー探索には全体・左右測定と高度補正設定が必要です')
        search = deepcopy(crossover.search_options(config, rows, options.get('crossover_plan')))
        if options.get('crossover_trial') is not None:
            search['trials'] = [options['crossover_trial']]
            crossover.search_options(config, rows, search)
        manual_delays = options.get('manual_delays')
        if manual_delays is not None:
            require(isinstance(manual_delays,dict) and set(manual_delays)=={row['id'] for row in rows}, '手動遅延の出力指定不正')
            for value in manual_delays.values():
                require(type(value) is int and 0<=value<=hw['advanced']['timing_max_ms']*config['sample_rate']/1000,'手動遅延上限不正')
        adjustments = options.get('manual_output_adjustments')
        if adjustments is not None:
            require(isinstance(adjustments,dict) and set(adjustments)=={row['id'] for row in rows}, '手動ゲイン・極性の出力指定不正')
            for adjustment in adjustments.values():
                require(isinstance(adjustment,dict) and set(adjustment)=={'trim_db','polarity'}, '手動出力調整形式不正')
                number(adjustment['trim_db'],-12,0,'出力ゲイントリム')
                require(type(adjustment['polarity']) is int and adjustment['polarity'] in (-1,1),'手動極性不正')


    destination = Path(destination)
    model_source=destination
    prior_virtual=None
    partial_baseline=None
    if virtual_requested and continuation is not None:
        source_report=continuation[0]
        if ('bass_groups' not in options and 'bass_outputs' not in options and (independent or not source_report.get('skipped_baselines')) and source_report.get('options',{}).get('virtual_design') and source_report.get('initial_positions')
                and (source_report.get('complete') or source_report.get('electrical_diagnostics'))
                and source_report.get('snr_mode')==config['quality']['snr_mode']):
            prior_virtual=source_report
            model_source=RUNS_DIR/'hat_measurement'/options['retry_from']
        elif measurement_only and source_report.get('measurement_only') and source_report.get('snr_mode')==config['quality']['snr_mode']:
            partial_baseline=source_report
    if continuation and continuation[0].get('collection'):
        config['quality']['check_post_noise']=True
    if options.get('input_eq_source') is not None:
        source_id=options['input_eq_source']
        require(isinstance(source_id,str) and re.fullmatch(r'[0-9a-f]{32}',source_id), '入力EQ基準ID不正')
        model_source=RUNS_DIR/'hat_measurement'/source_id
        prior_virtual=json.loads((model_source/'report.json').read_text())
        if prior_virtual.get('collection'):
            development_baseline.verify_inventory(model_source,prior_virtual)
            config['quality']['check_post_noise']=True
        resolution=json.loads((model_source/'resolution.json').read_text())
        require(prior_virtual.get('measurement_only') and prior_virtual.get('complete')
                and prior_virtual.get('simulated') is False and resolution.get('state')=='restored'
                and prior_virtual.get('positions')==positions and len(positions)==3
                and prior_virtual.get('settings_hash')==settings_hash
                and prior_virtual.get('baseline_crossovers')==crossover.selected_sections(config)
                and prior_virtual.get('target_points')==config['target_points']
                and prior_virtual.get('snr_mode')==config['quality']['snr_mode']
                and all(prior_virtual.get('virtual_references',{}).get(pos,{}).get('group_baseline_measured') for pos in positions),
                '入力EQ反復の基準Aが未完了または固定出力条件が変更されています')
    calibration_path = CALIBRATION_DIR/hw['calibration_file']
    calibration = (np.array([1.,FS/2]),np.zeros(2)) if diagnostic_request and diagnostic_request['mode']=='loopback' else core.cal_read(calibration_path)
    report = dict(simulated=False, complete=False, position=positions[0], positions=positions, outputs=[],
                  settings_hash=settings_hash, options=options,
                  baseline_crossovers=crossover.selected_sections(config),
                  baseline_crossover_hash=fingerprint(crossover.selected_sections(config)),
                  measurement_duration_s=config['measurement']['duration_s'],
                  measurement_level_search=deepcopy(config['measurement']['level_search']),
                  target_points=config['target_points'], snr_mode=config['quality']['snr_mode'],
                  calibration_sha256=None if diagnostic_request and diagnostic_request['mode']=='loopback' else hashlib.sha256(calibration_path.read_bytes()).hexdigest())
    angle=re.search(r'(\d+)deg',hw['calibration_file'],re.IGNORECASE)
    recovery_policy = recovery.settings()
    report['recovery_policy'] = recovery_policy
    if optimization_policy:
        report['optimization_policy']=optimization_policy
    report['calibration_file']=hw['calibration_file']
    report['calibration_orientation_deg']=int(angle.group(1)) if angle else None
    report['microphone_orientation_deg']=options.get('microphone_orientation_deg')
    if measurement_only:
        report['measurement_only']=True
    if development:
        report.update(collection=dict(plan=development,positions={},retries=[],complete=False),
                      measurement_duration_s=config['measurement']['duration_s'])
    current_diagnostics=diagnostics.settings() if diagnostic_request is not None or options.get('diagnostic_optimization') or options.get('electrical_diagnostics') else None
    if current_diagnostics is not None:
        report['diagnostics_settings']=current_diagnostics
    if diagnostic_request is not None:
        report['diagnostic_only']=True
    if reused_electrical is not None:
        report['electrical_diagnostics']=reused_electrical
        report['electrical_source_run']=options['electrical_source_run']
    if continuation is not None:
        prior, remaining=continuation
        if prior.get('electrical_diagnostics'):
            report['electrical_diagnostics']=prior['electrical_diagnostics']
            report['electrical_source_run']=prior.get('electrical_source_run',options['retry_from'])
        report['continuation_budget']=budget
        report['measurement_duration_s']=config['measurement']['duration_s']
    conditions_path=destination/'conditions.json'
    conditions_hash=fingerprint(json.loads(conditions_path.read_text())) if conditions_path.is_file() else None
    report['feedback_transaction']=dict(schema_version=1,state='preflight',conditions_hash=conditions_hash,
        settings_hash=settings_hash,positions=positions.copy(),max_trials=min(hw['max_iterations'],2),
        initial_trial_included=True,max_job_seconds=hw['max_job_seconds'],max_signal_seconds=hw['max_total_signal_seconds'],
        baseline_drift_limit_db=min(1.,config['quality']['baseline_rms_db']),
        minimum_improvement_db=max(.35,config['quality']['improvement_db']))
    atomic_json(destination/'report.json', report)
    position = positions[0]
    remaining=hw['max_total_signal_seconds']

    def progress(stage, **extra):
        atomic_json(destination/'progress.json', dict(stage=stage,position=position,
            remaining_job_seconds=max(0,int(hw['max_job_seconds']-(time.monotonic()-job_started))),
            remaining_signal_seconds=max(0.,float(remaining)),**extra))
        monitor()

    lock_path = RUNS_DIR/'hardware_check'/'.usb-level.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = client_factory()
        transition = None
        original_volume = None
        try:
            progress('事前診断')
            if current_diagnostics is not None and options.get('diagnostics_revision') is not None:
                require(fingerprint(current_diagnostics)==options['diagnostics_revision'],'承認後の診断条件変更')
            report['microphone'] = None if diagnostic_request and diagnostic_request['mode']=='loopback' else check_microphone(hw)
            atomic_json(destination/'report.json', report)
            original = json.loads(client.command('GetConfigJson'))
            require(original['devices']['playback']['device'] == hw['playback_device']
                    and original['devices']['playback']['channels'] == 8, 'HAT DAC構成不一致')
            expected_capture = hw['playback_device'] if config['source'] == 'rca' else config['airplay_capture_device']
            require(original['devices']['capture']['device'] == expected_capture, '設定と実際の入力源が一致しません')
            require(client.command('GetState') == 'Running' and client.command('GetMute') is True,
                    '開始前にDSPをミュートしてください')
            original_volume = client.command('GetVolume')
            report['original_configuration_hash'] = fingerprint(original)
            report['feedback_transaction'].update(start_configuration_hash=fingerprint(original),state='measuring')
            if conditions_hash is not None:
                from .hat_profile import startup_path
                startup_file=startup_path()
                report['feedback_transaction']['startup_file_sha256']=hashlib.sha256(startup_file.read_bytes()).hexdigest() if startup_file.is_file() else None
            reuse_report=prior_virtual or partial_baseline
            if reuse_report is not None:
                original_matches=reuse_report.get('original_configuration_hash')==report['original_configuration_hash']
                if input_eq_only and options.get('input_eq_source') and not original_matches:
                    from . import hat_profile
                    registered=hat_profile.saved_candidate()
                    if (registered and registered.get('settings_hash')==settings_hash and
                            registered.get('configuration_hash')==report['original_configuration_hash']):
                        saved_folder=hat_profile.directory(registered['id'])
                        saved_manifest=hat_profile.read(saved_folder/'manifest.json')
                        if saved_manifest.get('input_eq') and saved_manifest.get('configuration_hash')==fingerprint(hat_profile.read(saved_folder/'candidate.json')):
                            normal=protected_preview(config,expected_capture,hw['playback_device'])
                            report['reused_fixed_branch_hash']=verify_input_only_paths(normal,(original,saved_manifest))
                            original_matches=True
                require(original_matches
                        and reuse_report.get('recovery_policy',recovery_policy)==recovery_policy
                        and reuse_report.get('microphone')==report['microphone']
                        and reuse_report.get('calibration_sha256')==report['calibration_sha256']
                        and reuse_report.get('diagnostics_settings')==current_diagnostics,
                        '仮想再試行元のDSP・マイク・診断条件不一致')
            atomic_json(destination/'report.json', report)
            atomic_json(destination/'original_volume.json', original_volume)
            atomic_json(destination/'original.json', original)
            client.set_volume(0)
            transition = TrialTransition(client, destination, original, monitor)
            if slot_request:
                from .hat_profile import restore_source, saved_candidate
                report['simulated']=not isinstance(client,CamillaControl)
                source=restore_source(client,original,saved_candidate())
                require(fingerprint(client.validate_config(source))==report['original_configuration_hash'],
                        '比較前の構成を正確に復元できません')
                transition.original=source
            remaining = hw['max_total_signal_seconds']
            final_sweep_cost=config['measurement']['repeats']*(config['measurement']['duration_s']+.9)
            all_modes = bool(options.get('compare_filters'))
            continue_on_quality = bool(all_modes and virtual_requested and (multipoint or measurement_only)
                                       and (not options.get('retry_from') or partial_baseline is not None)
                                       and not options.get('input_eq_source'))
            skipped_baselines = []
            pending_diagnostics = []
            prioritize = (continue_on_quality and recovery_policy['protect_future_baselines'])
            comparison_config = deepcopy(config)
            if all_modes:
                comparison_config['measurement']['duration_s'] = min(config['measurement']['duration_s'], multipoint_comparison_settings()['comparison_duration_s'])
            group_sweep_cost = config['measurement']['repeats']*(comparison_config['measurement']['duration_s']+.9)
            group_count = len(verification_paths(config, rows))
            final_group_cost=((5 if all_modes and not virtual_requested else 3)*group_count*group_sweep_cost+
                              group_count*hw['signal_seconds']*config['measurement']['level_search']['max_attempts'])
            if multipoint:
                final_group_cost *= len(positions)
            final_reserve=(len(rows)*3*final_sweep_cost+final_group_cost+
                           len(rows)*hw['signal_seconds']*config['measurement']['level_search']['max_attempts'])
            optimizer_diagnostic_options = dict(current_diagnostics,auto=True) if options.get('diagnostic_optimization') else None
            if independent:
                from .four_branch import diagnostic_tones
                optimizer_diagnostic_options=diagnostic_tones(optimizer_diagnostic_options)
                report['independent_diagnostic_settings']=optimizer_diagnostic_options
            diagnostic_mic_signature=diagnostics.mic_signature(hw,report['microphone'],require_controls=False) if optimizer_diagnostic_options else None
            if diagnostic_mic_signature is not None:
                if reuse_report is not None:
                    require(reuse_report.get('diagnostic_mic_signature')==diagnostic_mic_signature,'仮想再試行元のマイク入力条件不一致')
                report['diagnostic_mic_signature']=diagnostic_mic_signature

            diagnostic_costs={r['id']:diagnostics.profile_signal_cost(r,optimizer_diagnostic_options,config)
                              for r in rows} if optimizer_diagnostic_options else {}
            final_reserve+=2*sum(diagnostic_costs.values())
            diagnostic_wall_costs={r['id']:diagnostics.profile_wall_cost(r,optimizer_diagnostic_options,config)
                                   for r in rows} if optimizer_diagnostic_options else {}
            final_sweep_wall=config['measurement']['repeats']*(config['measurement']['duration_s']+15)
            final_group_wall=group_count*((5 if all_modes and not virtual_requested else 3)*config['measurement']['repeats']*(comparison_config['measurement']['duration_s']+15)+8)
            if multipoint:
                final_group_wall *= len(positions)
            final_wall_reserve=len(rows)*(final_sweep_wall+8)+final_group_wall+sum(diagnostic_wall_costs.values())
            reference_requested=bool(virtual_requested and options.get('timing') and len(rows)>1)
            reference_cost=len(rows)*final_sweep_cost
            reference_wall=len(rows)*final_sweep_wall
            reference_group_cost=group_count*(final_sweep_cost+hw['signal_seconds']*config['measurement']['level_search']['max_attempts'])
            reference_group_wall=group_count*(final_sweep_wall+8)
            def future_reserve(n):
                # One ordinary + one common-reference pass per path. No B/A2 in baseline-only mode.
                paths=n*(len(rows)+group_count)
                return (paths*(2*final_sweep_cost+hw['signal_seconds']*config['measurement']['level_search']['max_attempts']),
                        paths*(2*final_sweep_wall+8))

            def wall_remaining():
                return hw['max_job_seconds']-(time.monotonic()-job_started)



            def spend(seconds):
                nonlocal remaining
                remaining -= seconds
                require(remaining >= 0, '累積信号時間上限')

            if diagnostic_request is not None:
                atomic_json(destination/'diagnostic-summary.json',dict(mode=diagnostic_request['mode'],created_date=date.today().isoformat(),output=diagnostic_request['output']))
                data=diagnostics.run(config,diagnostic_request,destination,client,transition,monitor,spend,progress,
                                     report['microphone'],calibration,diagnostic_settings=current_diagnostics)
                report['diagnostics']=data
                transition.restore(resume=False)
                report['feedback_transaction']['state']='restored'
                client.set_volume(original_volume)
                report['complete']=True
                atomic_json(destination/'report.json',report)
                atomic_json(destination/'progress.json',dict(stage='診断測定完了・元の構成へ復元'))
                return

            if options.get('electrical_diagnostics'):
                report['electrical_diagnostics'] = []
                for output, adc in diagnostics.LOOPBACK_PORTS.items():
                    progress('専用ループバック測定', output=output)
                    folder = destination/('electrical-'+output)
                    folder.mkdir()
                    request = diagnostics.request(config,'loopback',output,adc)
                    result = diagnostics.run(config,request,folder,client,transition,monitor,spend,progress,
                        None,calibration,diagnostic_settings=dict(current_diagnostics,auto=True))
                    report['electrical_diagnostics'].append(result)
                    atomic_json(destination/'report.json',report)
                transition.quiet_mute()
            spl_reference = None
            if optimizer_diagnostic_options is not None:
                try:
                    spl_reference = diagnostics.read_spl_reference(hw,report['microphone'])
                    report['spl_reference_status'] = '基準校正済み'
                except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                    report['spl_reference_status'] = str(error)

            def revalidate():
                if slot_request is not None:
                    from .hat_profile import slots
                    require(fingerprint(slots())==slot_request['revision'],'比較スロットが変わりました')
                require(recovery.settings()==recovery_policy,'測定解析条件が変わりました')
                if conditions_hash is not None:
                    require(fingerprint(json.loads(conditions_path.read_text()))==conditions_hash,'開始時の測定承認条件が変わりました')
                if current_settings is not None:
                    require(fingerprint(current_settings()) == settings_hash, '再開待機中に設定が変わりました')
                require(check_microphone(hw) == report['microphone']
                        and hashlib.sha256(calibration_path.read_bytes()).hexdigest() == report['calibration_sha256'],
                        '再開待機中にマイクまたは校正ファイルが変わりました')

            def retry_measurement(label, output, repeat, error, *, cost=None):
                if development:
                    log=report['collection']['retries']
                    key=dict(position=position,stage=label,output=output,repeat=repeat)
                    limit=development['retries_per_repeat']
                    sync_failure=label in ('共通基準','独立位相') and str(error) in (
                        '共通基準マーカーのSNR不足','共通基準の再照合不足','共通基準の録音波形再照合不足')
                    if (not (skippable_baseline_quality(error) or sync_failure) or
                            sum(all(item[k]==v for k,v in key.items()) for item in log)>=limit):
                        return False
                    signal,wall=future_reserve(len(positions)-positions.index(position)-1)
                    costs=cost or (development['duration_s']+.9,development['duration_s']+15)
                    if not collection_quality.retry_room(development,remaining,wall_remaining(),(signal,wall),*costs):
                        return False
                    transition.quiet_mute()
                    monitor()
                    revalidate()
                    require(client.command('GetState')=='Running' and client.command('GetMute') is True
                            and client.command('GetVolume')==0 and client.command('GetClippedSamples')==transition.clips,
                            '同レベル再測定前に安全状態が変わりました')
                    log.append(dict(key,reason=str(error)))
                    atomic_json(destination/'report.json',report)
                    return True
                if (wait_monitor is None or remaining < config['measurement']['duration_s']+.9
                        or not str(error).startswith(('SNR不足', '同期不良', '同期マーカー', '比較測定の有効帯域不足', '比較測定の反復品質不足'))):
                    return False
                transition.quiet_mute()
                configuration_hash = fingerprint(json.loads(client.command('GetConfigJson')))
                request = dict(stage='測定の再試行待ち', position=position, output=output, repeat=repeat,
                               measurement_stage=label, reason=str(error), confirmation=uuid.uuid4().hex)
                wait_for_confirmation(destination, transition, monitor, wait_monitor, revalidate, request, configuration_hash)
                return True

            best = {}
            firs = {}
            pure_firs = {}
            phase_firs = {'linear':{},'mixed':{}}
            delays = {}
            confirmed_peaks = {}
            peaks_by_position = report['confirmed_individual_peaks_dbfs'] = {}
            report['approved_levels'] = approval(config, rows)
            if resume_from:
                report['outputs'], best, firs, confirmed_peaks = resume_individual(config, rows, report, resume_from,
                                                                                  allow_quality_stop=True)
                report['resumed_from'] = resume_from
                prior_report = json.loads((RUNS_DIR/'hat_measurement'/resume_from/'report.json').read_text())
                if len(report['outputs']) == len(rows) and 'timing' in prior_report:
                    report['timing'] = prior_report['timing']
                    if report['timing'].get('accepted') is True:
                        delays = report['timing']['delay_samples']
                atomic_json(destination/'report.json', report)
            def individual_pass(folder, output_results, baseline_only=False, *, manual_override=None, design_advanced=True, virtual_trial=None, reused=None, supplement=None):
                nonlocal remaining
                for row in rows[len(output_results):]:
                    if reused and row['id'] in reused:
                        output_results.append(reused[row['id']])
                        progress('基準A再利用',output=row['id'])
                        continue
                    if supplement is not None and row['id'] not in supplement:
                        continue
                    chdir = folder/f'ch{row["physical_channel"]}'
                    chdir.mkdir()
                    output = row['id']
                    duration = config['measurement']['duration_s']
                    repeats = config['measurement']['repeats']
                    lo, hi = row['measurement_hz']
                    limits = measurement_limits(config,[row])
                    level_snr_target = limits.get('target_snr_db', config['quality']['snr_db'])
                    reserve = hw.get('combined_level_reserve', False) and config['quality']['snr_mode'] == 'quiet'
                    group_size = max((len(weights) for _, weights in combined.groups(rows, hw.get('combined_measurement_groups', []))
                                      if output in weights), default=1) if reserve else 1
                    individual_snr_target = level_snr_target + 20*np.log10(group_size) if reserve else level_snr_target
                    if independent:
                        from .four_branch import diagnostic_snr
                        individual_snr_target=max(individual_snr_target,diagnostic_snr(optimizer_diagnostic_options))
                    settings = dict(measurement_hz=[lo,hi], duration_s=duration,
                                    output_limit_dbfs=row['measurement_max_dbfs'],
                                    capture_device=hw['microphone_device'],
                                    playback_device=hw['measurement_playback_device'],
                                    signal_seconds=hw['signal_seconds'], level_search=limits,snr_mode=config['quality']['snr_mode'],
                                    band_snr_target_db=max(level_snr_target,config['quality']['band_snr_db']),
                                    max_dsp_load_percent=hw.get('max_dsp_load_percent',90.),
                                    check_post_noise=config['quality'].get('check_post_noise', False),
                                    allow_partial_band=config['quality'].get('partial_band_retries') is not None)
                    marker_hz = recovery.marker_band([lo,hi],recovery_policy)
                    settings['marker_hz'] = marker_hz
                    if phase_diagnostic and output in options['fixed_crossover_plan']['low_outputs']:
                        settings['prefer_quiet_bass']=True
                    level = None
                    baseline_gain = None
                    decay_by_stage = {}
                    diagnostic_data={}
                    failed_sweep = None
                    diagnostic_options=optimizer_diagnostic_options if not baseline_only or (
                        virtual_requested) else None
                    if supplement is not None:
                        from .partial_run_design import get_repeats
                        saved=model_source/'initial-positions'/position/chdir.name
                        values,masks,gain=get_repeats(saved,config,row,include_gain=True)
                        level=baseline_retry.read(saved/'level.json')['input_dbfs']
                        baseline_retry.verify_stimulus(saved,config,[lo,hi],level)
                        require(gain==0.,'診断補足元のゲイン不一致')
                        route,_=protected_preview(recorded_config,hw['measurement_capture_device'],
                            hw['playback_device'],measurement_output=output)
                        for filt in route['filters'].values():
                            if filt['type']=='Gain':
                                filt['parameters']['gain']=0.
                        require(route==baseline_retry.read(saved/'A-configuration.json'),'診断補足元の経路不一致')
                        initial=(values.mean(axis=0),masks.all(axis=0),np.ptp(values,axis=0),level)
                        pending_diagnostics.append((row,route,settings,level,chdir/'diagnostic-A',
                            initial,supplement[output]['diagnostics']))
                        continue
                    if virtual_trial is not None and not (virtual_trial['filters'].get(output) or virtual_trial['firs'].get(output)):
                        best[output]=[]
                        output_results.append(dict(id=output,name=row['name'],accepted=False,best_filters=[],frequency_hz=[],reason='独立反復の改善候補なし'))
                        atomic_json(destination/'report.json',report)
                        continue


                    def measure(label, filters, fir=None, required_band=None):
                        nonlocal level, remaining, baseline_gain, failed_sweep
                        progress(label, output=output)
                        check_microphone(hw)
                        route, manifest = protected_preview(config, hw['measurement_capture_device'],
                            hw['playback_device'], measurement_output=output, filters={output:filters},
                            firs={output:fir} if fir is not None else None)
                        details = manifest['outputs'][row['physical_channel']-1]
                        # Baseline sweeps use a dedicated muted input. Keep the old
                        # starting SPL by scaling the generator before its level search.
                        adaptive = baseline_gain is None or baseline_gain == 0.
                        start_offset = details['headroom_gain_db'] - 3
                        if baseline_gain is None:
                            baseline_gain = 0. if adaptive else start_offset
                        if adaptive:
                            require(baseline_gain == 0. and start_offset <= 0., '基準Aの入力余裕不正')
                            manifest['adaptive_stimulus'] = True
                            manifest['initial_input_offset_db'] = start_offset
                        else:
                            require(baseline_gain <= details['headroom_gain_db']+1e-8, '候補のピーク余裕不足')
                        details['predicted_peak_bound_dbfs'] += baseline_gain-details['headroom_gain_db']
                        details['headroom_gain_db'] = baseline_gain
                        for filt in route['filters'].values():
                            if filt['type'] == 'Gain':
                                filt['parameters']['gain'] = baseline_gain
                        check_configuration(route)
                        transition.switch(route, 'measurement_muted')
                        atomic_json(chdir/f'{label}-configuration.json', route)
                        manifest['configuration_hash'] = fingerprint(route)
                        manifest['common_safety_db'] = baseline_gain
                        atomic_json(chdir/f'{label}-manifest.json', manifest)
                        probe = HatProbe(settings, [row], chdir, client, monitor)
                        if level is None:
                            maximum = probe.max_input()
                            # initial_dbfs is a final-output ceiling, translated using
                            # the worst predicted waveform at full scale.
                            initial = min(maximum, maximum + row['initial_dbfs']-row['measurement_max_dbfs'])
                            if adaptive:
                                initial = min(initial, start_offset + row['initial_dbfs'] - row['measurement_max_dbfs'])
                            goal = bass_goals.get(output) if 'bass_outputs' in options else None
                            if goal:
                                require(adaptive, '測定専用レベル探索が必要です')
                                maximum = min(maximum, goal['input_goal_dbfs'])
                                initial = min(maximum,goal['previous_dbfs']-limits['step_db'],
                                              probe.max_input()+row['initial_dbfs']-row['measurement_max_dbfs'])
                            if phase_diagnostic:
                                # Peak goal below the individual limit. Start at the normal quiet level.
                                marker_only=output==options['reference_output'] and output not in targets
                                reserve_db=30 if marker_only or output in options['fixed_crossover_plan']['low_outputs'] else 25
                                if options.get('phase_door_reserve_step') and not marker_only:
                                    reserve_db-=min(5.,limits['step_db'])
                                maximum=min(maximum,row['measurement_max_dbfs']-reserve_db)
                                initial=min(initial,maximum-limits['step_db'])
                                goal=dict(input_goal_dbfs=phase_probe_goal(initial,maximum,limits['step_db']))
                            require(initial >= -90, '初期レベルが機器の設定範囲外です')
                            final_level_state = {}
                            def level_progress(state):
                                final_level_state.update(state)
                                if state['state'] == 'testing':
                                    check_microphone(hw)
                                    spend(hw['signal_seconds'])
                                progress('レベル試験', output=output, level=state)
                            level = search_level(probe.probe, initial, maximum, probe.cap, individual_snr_target,
                                                 limits, hw['signal_seconds'], level_progress,
                                                 input_goal_dbfs=goal['input_goal_dbfs'] if goal else None, cabin_noise=phase_diagnostic,
                                                 allow_band_snr=config['quality']['snr_mode']=='engine_running',
                                                 fallback_snr_db=config['quality']['snr_db'],
                                                 allow_noise_recheck=limits.get('allow_noise_recheck', True))
                            atomic_json(chdir/'level.json', dict(input_dbfs=level, target_snr_db=individual_snr_target,
                                requested_snr_db=level_snr_target, final_state=final_level_state,
                                measurement_hz=[lo,hi], duration_s=duration,
                                snr_mode=config['quality']['snr_mode'], position=position,
                                combined_group_size=group_size if reserve else 1))
                        require(level <= probe.max_input()+1e-8, '比較信号の出力余裕不足')
                        if phase_diagnostic:
                            require(adaptive and final_level_state['response_confirmed']
                                    and final_level_state['snr_db']>=config['quality']['snr_db']
                                    and (not isinstance(client,CamillaControl) or probe.load_peak_percent is not None),
                                    '位相診断前のレベル確認不足')
                            confirmed_peaks[output]=final_level_state['output_peak_dbfs']
                            return
                        x, marker, p1, p2 = core.make_signal(lo, hi, duration, level, marker_hz=marker_hz)
                        # The electrical response remains part of the measured transfer.
                        def capture(repeat, stem):
                            spend(duration+.9)
                            progress(label, output=output, repeat=repeat, repeats=repeats)
                            check_microphone(hw)
                            recorded, peaks, predicted, _, trigger = probe.capture_signal(x, stem, lo, hi)
                            if label=='A':
                                confirmed_peaks[output]=min(confirmed_peaks.get(output,peaks[probe.channel]),peaks[probe.channel])
                            return recorded[trigger:,0], dict(output_peak_dbfs=peaks[probe.channel], predicted_peak_dbfs=predicted,
                                marker_hz=marker_hz,trigger_sample=int(trigger),
                                dsp_load_peak_percent=probe.load_peak_percent if isinstance(getattr(probe,'load_peak_percent',None),(int,float)) else None)
                        def retry_individual(repeat, error):
                            nonlocal failed_sweep
                            if continue_on_quality and baseline_only and label=='A' and skippable_baseline_quality(error):
                                if development and retry_measurement(label,output,repeat,error):
                                    return True
                                failed_sweep = error
                                return False
                            return retry_measurement(label, output, repeat, error)

                        average, valid, spread, qualities = measure_repeats(chdir, label, x, marker, p1, p2,
                            [lo,hi], duration, calibration, dict(config['quality'], snr_band_hz=[lo, hi],
                                marker_recovery=recovery_policy if marker_hz else None), repeats, capture,
                            retry=retry_individual, required_band=required_band)
                        if isinstance(client,CamillaControl):
                            require(probe.load_peak_percent is not None,'DSP処理負荷が未計測です')
                        decay_by_stage[label] = [q['impulse_decay'] for q in qualities if 'impulse_decay' in q]
                        if diagnostic_options is not None and (label=='A' or label.startswith('B') or label in ('FIR-B','FIR-ONLY-B') or label.startswith('FIR-PHASE-B')):
                            folder=chdir/('diagnostic-'+label)
                            if prioritize and baseline_only and label=='A':
                                # Stay at this microphone location. Recreate and check the isolated path
                                # only after individual A and authorized group A have had priority.
                                pending_diagnostics.append((row,route,settings,level,folder,
                                    (average,valid,spread,level),diagnostic_data))
                                diagnostic_data['A']=dict(accepted=False,valid_frequency_hz=[],
                                                           reason='個別・合成基準を優先し診断待ち')
                                confirmed_peaks[output]=min(q['output_peak_dbfs'] for q in qualities)
                                return average,valid,spread
                            initial=diagnostic_data.get('A')
                            if label=='A' or initial and initial['accepted']:
                                following_rows=rows[len(output_results)+1:]
                                if virtual_trial is not None:
                                    following_rows=[r for r in following_rows if virtual_trial['filters'].get(r['id']) or virtual_trial['firs'].get(r['id'])]
                                reserve_wall=final_group_wall+sum(final_sweep_wall+8+diagnostic_wall_costs[r['id']] for r in following_rows)
                                reserve_signal=final_group_cost+sum(final_sweep_cost+hw['signal_seconds']+diagnostic_costs[r['id']] for r in following_rows)
                                if baseline_only and reference_requested:
                                    # The reusable common-reference model has priority over optional
                                    # diagnostics and candidate verification. Reserve the remaining A
                                    # measurements and all requested reference recordings first.
                                    remaining_positions=len(positions)-len(report['initial_positions'])
                                    future_outputs=len(following_rows)+(remaining_positions-1)*len(rows)
                                    reserve_wall=future_outputs*(final_sweep_wall+8)+remaining_positions*(reference_wall+reference_group_wall)
                                    reserve_signal=future_outputs*(final_sweep_cost+hw['signal_seconds']*config['measurement']['level_search']['max_attempts'])+remaining_positions*(reference_cost+reference_group_cost)
                                if wall_remaining()<reserve_wall+diagnostic_wall_costs[output] or remaining<reserve_signal+diagnostic_costs[output]:
                                    diagnostic_data[label]=dict(accepted=False,reason='残りの測定時間不足・診断制約付き候補を保留',valid_frequency_hz=[])
                                    atomic_json(chdir/f'diagnostic-{label}-budget.json',diagnostic_data[label])
                                    if label=='A':
                                        confirmed_peaks[output]=min(q['output_peak_dbfs'] for q in qualities)
                                    return average,valid,spread
                                # The paired diagnostic uses this exact isolated route and fixed level.
                                def diagnostic_progress(stage,**extra):
                                    require(check_microphone(hw)==report['microphone'] and
                                            diagnostics.mic_signature(hw,report['microphone'],require_controls=False)==diagnostic_mic_signature,
                                            '測定中にマイクID・入力ゲイン・校正条件が変化しました')
                                    progress(stage,**extra)
                                diagnostic_data[label]=diagnostics.optimizer_diagnostics(probe,row,level,diagnostic_options,config,
                                    calibration,folder,spend,diagnostic_progress,baseline=initial if label!='A' else None,
                                    initial_measurement=(average,valid,spread,level))
                                if spl_reference is not None:
                                    cf,cg=calibration
                                    reference_frequency=spl_reference['reference_frequency_hz']
                                    reference_gain=np.interp(np.log(reference_frequency),np.log(cf),cg)
                                    for tone in diagnostic_data[label].get('thd',[]):
                                        if tone.get('valid') and 'recorded_rms_dbfs' in tone:
                                            relative_gain=np.interp(np.log(tone['frequency_hz']),np.log(cf),cg)-reference_gain
                                            tone['spl_db']=float(tone['recorded_rms_dbfs']-spl_reference['reference_rms_dbfs']+
                                                spl_reference['reference_spl_db']-relative_gain)
                                    atomic_json(folder/'report.json',diagnostic_data[label])
                                # The optimizer evaluates this separately from the acoustic response mask.

                        if label == 'A':
                            confirmed_peaks[output] = min(q['output_peak_dbfs'] for q in qualities)
                        return average, valid, spread

                    if phase_diagnostic:
                        measure('A',[])
                        output_results.append(dict(id=output,level_only=True,peak_dbfs=confirmed_peaks[output]))
                        atomic_json(destination/'report.json',report)
                        if options.get('center_v2') or output not in targets:
                            continue
                        ref=options['reference_output']
                        selected=[r for r in rows if r['id'] in (ref,output)]
                        report['phase_diagnostic']=measure_virtual_reference(config,selected,confirmed_peaks,
                            folder/'shared-reference',client,transition,monitor,calibration,spend,progress,
                            baseline_root=folder,reference_output=ref,reference_band=options['reference_band'],
                            target_bands=options['reference_target_bands'],group_phase_reference=True,
                            diagnostic_target=output)
                        atomic_json(destination/'report.json',report)
                        continue
                    iterations=0 if baseline_only else hw['max_iterations']
                    following=len(rows)-len(output_results)-1
                    reserved=final_group_cost+following*(final_sweep_cost+hw['signal_seconds']*config['measurement']['level_search']['max_attempts'])
                    if not baseline_only and (search is not None or diagnostic_options is not None):
                        diag_cost=diagnostic_costs.get(output,0.)
                        if diagnostic_options is not None:
                            reserved+=sum(diagnostic_costs[r['id']] for r in rows[len(output_results)+1:])
                        iterations=min(iterations,max(0,int((remaining-reserved-final_sweep_cost-diag_cost)//(2*final_sweep_cost+diag_cost))))
                        if diagnostic_options is not None:
                            reserved_wall=final_group_wall+sum(final_sweep_wall+8+diagnostic_wall_costs[r['id']] for r in rows[len(output_results)+1:])
                            baseline_wall=final_sweep_wall+8+diagnostic_wall_costs[output]
                            iteration_wall=2*final_sweep_wall+diagnostic_wall_costs[output]
                            iterations=min(iterations,max(0,int((wall_remaining()-reserved_wall-baseline_wall)//iteration_wall)))

                    def usable_band():
                        band = np.ones(len(core.GRID), dtype=bool)
                        if not baseline_only:
                            for point in report.get('initial_positions', []):
                                measured = next(item for item in point['outputs'] if item['id']==output)
                                band &= np.isin(core.GRID, measured['frequency_hz'])
                        if diagnostic_options is not None:
                            band &= np.isin(core.GRID, diagnostic_data.get('A',{}).get('valid_frequency_hz',[]))
                        return band

                    try:
                        if virtual_trial is not None:
                            from .feedback import evaluate, common_reliable_band
                            from .measurement import ranges
                            from .measurement_model import _repeat, _load_repeat, electrical_response
                            baseline_folder=model_source/'initial-positions'/positions[0]/f'ch{row["physical_channel"]}'
                            saved_route=json.loads((baseline_folder/'A-configuration.json').read_text())
                            level=json.loads((baseline_folder/'level.json').read_text())['input_dbfs']
                            require(np.isfinite(level) and level<=0,'仮想基準Aの入力レベル不正')
                            expected_route,expected_manifest=protected_preview(config,hw['measurement_capture_device'],
                                hw['playback_device'],measurement_output=output)
                            saved_gain=next(f['parameters']['gain'] for f in saved_route['filters'].values() if f['type']=='Gain')
                            baseline_gain=saved_gain
                            if saved_gain==0.:
                                from .partial_run_design import check_route
                                require(check_route(baseline_folder,config,row)==saved_gain==0.,
                                        '4ch基準Aの測定ゲイン不一致')
                            require(saved_gain==0. or saved_gain<=expected_manifest['outputs'][row['physical_channel']-1]['headroom_gain_db']+1e-8,
                                    '仮想基準Aの出力余裕不足')
                            for filt in expected_route['filters'].values():
                                if filt['type']=='Gain':
                                    filt['parameters']['gain']=saved_gain
                            require(saved_route['mixers']['routing']==expected_route['mixers']['routing']
                                and np.allclose(electrical_response(saved_route,row['physical_channel']),
                                    electrical_response(expected_route,row['physical_channel']),rtol=1e-8,atol=1e-10),
                                '仮想基準Aの保護・電気経路不一致')
                            measurements=[]; masks=[]; qualities=[]
                            for index in range(1,repeats+1):
                                path,quality=_repeat(baseline_folder,index)
                                mag,valid,_,_=_load_repeat(path)
                                measurements.append(mag);masks.append(valid);qualities.append(quality)
                            confirmed_peaks[output]=min(float(q['output_peak_dbfs']) for q in qualities)
                            require(-100<confirmed_peaks[output]<=row['measurement_max_dbfs'],'仮想基準Aの確認済み出力レベル不正')
                            values=np.asarray(measurements)
                            baseline=(values.mean(axis=0),np.logical_and.reduce(masks),np.ptp(values,axis=0))
                            initial=next(r for r in report['initial_outputs'] if r['id']==output)
                            if diagnostic_options is not None:
                                diagnostic_data['A']=initial.get('diagnostics',{}).get('A',{})
                                require(diagnostic_data['A'].get('accepted') is True,'仮想基準Aの診断未合格')
                                require(abs(diagnostic_data['A']['levels'][0]['input_dbfs']-level)<1e-8,'仮想基準Aと診断レベル不一致')
                            atomic_json(chdir/'reused-baseline.json',dict(source_run=model_source.name,
                                position=positions[0],output=output,configuration_hash=fingerprint(saved_route),input_dbfs=level))
                            band = usable_band() & baseline[1]
                            lo_c, hi_c = row['correction_hz']
                            band &= (core.GRID>=lo_c)&(core.GRID<=hi_c)
                            band = common_reliable_band(band,[baseline],config)
                            if not band.any():
                                raise InsufficientBand('仮想候補の実測・診断共通帯域不足')
                            trial_filters = virtual_trial['filters'].get(output,[])
                            trial_fir = virtual_trial['firs'].get(output)
                            if any(not band[np.argmin(abs(core.GRID-f['frequency_hz']))] for f in trial_filters):
                                raise InsufficientBand('仮想PEQ中心帯域の診断品質不足')
                            if trial_fir is not None and not np.all(band[np.abs(advanced.fir_response(trial_fir))>hw['advanced']['fir_outside_tolerance_db']]):
                                raise InsufficientBand('仮想FIR補正帯域の診断品質不足')
                            trial = measure('B1',trial_filters,trial_fir,band)
                            restored = measure('A2-1',[],required_band=band)
                            common = common_reliable_band(band,[baseline,trial,restored],config)
                            if not np.array_equal(common,band) or any(not band[np.argmin(abs(core.GRID-f['frequency_hz']))] for f in trial_filters):
                                raise InsufficientBand('仮想候補A/B/A2の共通帯域不足')
                            if trial_fir is not None and not np.all(band[np.abs(advanced.fir_response(trial_fir))>hw['advanced']['fir_outside_tolerance_db']]):
                                raise InsufficientBand('仮想FIR候補A/B/A2の共通帯域不足')
                            if independent:
                                anchor=np.asarray(virtual_trial['outputs'][output]['reference_db'][:1],float)
                            else:
                                _,anchor=core.errors(np.atleast_2d(baseline[0]),band,config)
                            result=evaluate(baseline[0],trial[0],restored[0],band,config,anchor,True)
                            if diagnostic_options is not None and not diagnostic_data.get('B1',{}).get('accepted'):
                                result.update(accepted=False,reason='仮想候補の歪み・音量別応答の検証不合格')
                            if diagnostic_options is not None and trial_fir is not None:
                                diagnostic_data['FIR-B']=diagnostic_data.get('B1',{})
                            result.update(best_filters=trial_filters if result['accepted'] else [],
                                iterations=[dict(iteration=1,accepted=result['accepted'],filters=trial_filters,
                                                 reason=result['reason'])],frequency_hz=core.GRID[band].tolist(),valid_ranges_hz=ranges(band),
                                before=(baseline[0][band]-anchor[0]).tolist(),
                                after=(trial[0][band]-anchor[0]).tolist(),target=core.target(config)[band].tolist(),
                                anchor_db=float(anchor[0]))
                            if result['accepted'] and trial_fir is not None:
                                firs[output]=trial_fir
                        else:
                            result = optimize(config, row, measure, iterations,
                                          lambda event: atomic_json(chdir/f'iteration-{event["iteration"]}.json', event),
                                          measure_with_band=lambda label, filters, band: measure(label, filters, required_band=band),
                                          manual_filters=manual_override[output] if manual_override is not None else manual_filters[output] if manual_filters is not None and not baseline_only else None,
                                          constraint_mask=usable_band if not baseline_only and (diagnostic_options is not None or report.get('initial_positions')) else None,
                                          candidate_check=(lambda label: diagnostic_data.get(label,{}).get('accepted',False)) if diagnostic_options is not None else None)
                    except (InsufficientBand,core.QualityError) as error:
                        if (continue_on_quality and baseline_only and virtual_trial is None
                                and (skippable_baseline_quality(error) or
                                     (isinstance(error, InsufficientBand) and output in confirmed_peaks))):
                            transition.quiet_mute()
                            revalidate()
                            require(client.command('GetState') == 'Running'
                                    and client.command('GetClippedSamples') == transition.clips,
                                    '同期不良後にDSPの安全状態を確認できません')
                            entry = dict(position=position, output=output, reason=str(error))
                            observed = confirmed_peaks.pop(output, None)
                            if (reference_requested and observed is not None and
                                    (error is failed_sweep or isinstance(error, InsufficientBand))):
                                bound = partial_group_peak(chdir, row, config['quality'], error)
                                if bound is not None:
                                    require(np.isfinite(observed) and -100 < observed <= row['measurement_max_dbfs'],
                                            '欠測出力の経路ピーク不正')
                                    entry['group_only_peak_dbfs'] = float(min(bound, observed))
                            skipped_baselines.append(entry)
                            report['skipped_baselines'] = skipped_baselines
                            output_results.append(dict(id=output, name=row['name'], accepted=False,
                                deferred=True, reason=str(error), best_filters=[], frequency_hz=[]))
                            atomic_json(destination/'report.json', report)
                            progress('基準測定を欠測として継続', output=output, reason=str(error))
                            continue
                        if (config['quality'].get('partial_band_retries') is not None and isinstance(error, InsufficientBand)
                                and output in confirmed_peaks):
                            pass
                        elif (config['quality']['snr_mode']!='engine_running' or output not in confirmed_peaks
                                or (isinstance(error,core.QualityError) and not str(error).startswith('帯域別SNRモード'))):
                            raise
                        reason='測定品質により補正保留: '+str(error)
                        if diagnostic_options is not None and diagnostic_data.get('A'):
                            reason='歪み・音量別応答の制約により補正保留: '+diagnostic_data['A']['reason']
                        result=dict(accepted=False,best_filters=[],iterations=[],reason=reason,
                                    deferred=True,frequency_hz=[],valid_ranges_hz=[],before=[],after=[],target=[])
                    if diagnostic_options is not None:
                        result['diagnostics']=diagnostic_data
                    best[output] = result['best_filters']

                    def fit_measured_fir(peq, result):
                        from .measurement_model import _repeat, _load_repeat
                        from .filters import equalizer_response
                        from .measurement import ranges
                        path,_ = _repeat(chdir,1)
                        raw,valid,_,_ = _load_repeat(path)
                        band=valid & np.isin(core.GRID,result['frequency_hz'])
                        if not band.any():
                            return None,dict(selected_taps=None,reason='第1反復の学習帯域不足')
                        target=core.target(config)
                        anchor=float(np.median(raw[band]-target[band]))
                        _,eq=equalizer_response(peq,config['sample_rate'],core.GRID)
                        residual=raw[band]+eq[band]-anchor-target[band]
                        data=dict(frequency_hz=core.GRID[band].tolist(),valid_ranges_hz=ranges(band),
                                  after=residual.tolist(),target=np.zeros(band.sum()).tolist(),best_filters=peq)
                        return advanced.select_fir_length(config,row,data,residual)

                    if not baseline_only and design_advanced and options.get('fir') and result['frequency_hz'] and ((search is None and diagnostic_options is None) or remaining>=reserved+3*final_sweep_cost+diagnostic_costs.get(output,0.)) and (diagnostic_options is None or wall_remaining()>=reserved_wall+3*final_sweep_wall+diagnostic_wall_costs[output]):
                        fir,result['fir_length_comparison'] = fit_measured_fir(best[output],result)
                        if fir is not None:
                            # Check headroom before emitting the candidate; the comparison
                            # uses the original fixed gain, baseline anchor and signal level.
                            _, preview = protected_preview(config,hw['measurement_capture_device'],hw['playback_device'],
                                measurement_output=output,filters={output:best[output]},firs={output:fir})
                            if baseline_gain==0. or baseline_gain <= preview['outputs'][row['physical_channel']-1]['headroom_gain_db']:
                                band = np.isin(core.GRID,result['frequency_hz'])
                                a = measure('FIR-A',best[output],required_band=band)
                                b = measure('FIR-B',best[output],fir,required_band=band)
                                a2 = measure('FIR-A2',best[output],required_band=band)
                                from .feedback import evaluate, common_reliable_band
                                from .measurement import ranges
                                if config['quality'].get('partial_band_retries') is not None:
                                    band = common_reliable_band(band, [a,b,a2], config)
                                affected = np.abs(advanced.fir_response(fir)) > hw['advanced']['fir_outside_tolerance_db']
                                if diagnostic_options is not None and not diagnostic_data.get('FIR-B',{}).get('accepted'):
                                    comparison = dict(accepted=False, reason='歪み・音量別応答のFIR候補検証不合格',valid_ranges_hz=ranges(band))
                                elif config['quality'].get('partial_band_retries') is not None and (not band.any() or not np.all(band[affected])):
                                    comparison = dict(accepted=False, reason='FIR補正帯域の品質不足',valid_ranges_hz=ranges(band))
                                else:
                                    require(all(np.all(m[1][band]) and np.max(m[2][band])<=config['quality']['repeat_p95_db']
                                                and core.rms(m[2][band])<=config['quality']['repeat_rms_db'] for m in (a,b,a2)),
                                            'FIR比較の有効帯域・反復品質不足')
                                    comparison = evaluate(a[0],b[0],a2[0],band,config,[result['anchor_db']],True)
                                    comparison.update(frequency_hz=core.GRID[band].tolist(),valid_ranges_hz=ranges(band),
                                                      before=(a[0][band]-result['anchor_db']).tolist(),
                                                      after=(b[0][band]-result['anchor_db']).tolist(),target=core.target(config)[band].tolist())
                                result['fir_trial']=comparison
                                if comparison['accepted']:
                                    firs[output]=fir
                            else:
                                result['fir_trial']=dict(accepted=False,reason='FIR候補のピーク余裕不足')
                        if 'fir_trial' not in result:
                            result['fir_trial']=dict(accepted=False,reason='有効帯域・制約内のFIR改善候補なし')
                    if not baseline_only and design_advanced and options.get('compare_filters') and result['frequency_hz']:
                        pure_result = dict(result,after=result['before'],best_filters=[])
                        pure,result['pure_fir_length_comparison'] = fit_measured_fir([],pure_result)
                        if pure is not None:
                            _, preview = protected_preview(config,hw['measurement_capture_device'],hw['playback_device'],
                                measurement_output=output,firs={output:pure})
                            if baseline_gain==0. or baseline_gain<=preview['outputs'][row['physical_channel']-1]['headroom_gain_db']:
                                frequencies=np.asarray(result['frequency_hz'])
                                residual=np.asarray(result['before'])-np.asarray(result['target'])
                                result['pure_fir_prediction']=dict(predicted=True,
                                    before_db=core.rms(residual),after_db=core.rms(residual+advanced.fir_response(pure,frequencies)))
                                if diagnostic_options is None:
                                    pure_firs[output]=pure
                                elif remaining>=reserved+final_sweep_cost+diagnostic_costs.get(output,0) and wall_remaining()>=reserved_wall+final_sweep_wall+diagnostic_wall_costs[output]:
                                    required=np.isin(core.GRID,frequencies)
                                    _,valid,_=measure('FIR-ONLY-B',[],pure,required_band=required)
                                    if diagnostic_data.get('FIR-ONLY-B',{}).get('accepted') and np.all(valid[required]):
                                        pure_firs[output]=pure
                        for phase in ('linear','mixed'):
                            phase_fir = advanced.design_fir(config,row,pure_result,phase=phase)
                            if phase_fir is not None:
                                frequencies=np.asarray(result['frequency_hz'])
                                residual=np.asarray(result['before'])-np.asarray(result['target'])
                                result[phase+'_fir_prediction']=dict(predicted=True,
                                    before_db=core.rms(residual),after_db=core.rms(residual+advanced.fir_response(phase_fir,frequencies)),
                                    group_delay_samples=(len(phase_fir)-2)//2,
                                    reason='全出力の遅延整合と実測確認が必要')
                                timing_verified = report.get('timing',{}).get('reference_verified')
                                extra_signal=len(positions)*group_count*group_sweep_cost
                                extra_wall=len(positions)*group_count*config['measurement']['repeats']*(comparison_config['measurement']['duration_s']+15)
                                if all_modes and timing_verified and remaining>=reserved+final_sweep_cost+diagnostic_costs.get(output,0)+extra_signal and (
                                        diagnostic_options is None or wall_remaining()>=reserved_wall+final_sweep_wall+diagnostic_wall_costs[output]+extra_wall):
                                    _, preview = protected_preview(config,hw['measurement_capture_device'],hw['playback_device'],
                                        measurement_output=output,firs={output:phase_fir})
                                    if baseline_gain==0. or baseline_gain<=preview['outputs'][row['physical_channel']-1]['headroom_gain_db']:
                                        label='FIR-PHASE-B-'+phase
                                        required=np.isin(core.GRID,frequencies)
                                        _,valid,_=measure(label,[],phase_fir,required_band=required)
                                        if np.all(valid[required]) and (diagnostic_options is None or diagnostic_data.get(label,{}).get('accepted')):
                                            phase_firs[phase][output]=phase_fir
                                            result[phase+'_fir_prediction']['individual_verified']=True


                    if any(decay_by_stage.values()):
                        result['impulse_decay'] = decay_by_stage
                    output_results.append(dict(result, id=output, name=row['name']))

                    atomic_json(destination/'report.json', report)

            def finish_diagnostics():
                future = len(positions)-len(report['initial_positions'])
                reserve_signal = future*(len(rows)*(final_sweep_cost+hw['signal_seconds']*
                    config['measurement']['level_search']['max_attempts'])+reference_group_cost+reference_cost)
                reserve_wall = future*(len(rows)*(final_sweep_wall+8)+reference_group_wall+reference_wall)
                if development:
                    reserve_signal,reserve_wall=future_reserve(future)
                if development:
                    reserve_wall+=future*development['move_reserve_seconds']
                    # Fit shorter diagnostics first when time is tight, after all baseline paths.
                    if wall_remaining()-reserve_wall<sum(diagnostic_wall_costs.values()):
                        pending_diagnostics.sort(key=lambda entry:diagnostic_wall_costs[entry[0]['id']])
                for row,route,settings,level,folder,initial,data in pending_diagnostics:
                    key=row['id']
                    if (remaining<reserve_signal+diagnostic_costs[key] or
                            wall_remaining()<reserve_wall+diagnostic_wall_costs[key]):
                        data['A'].update(reason='後続地点の基準測定時間を優先・診断保留')
                        atomic_json(folder.parent/'diagnostic-A-budget.json',data['A'])
                        continue
                    transition.quiet_mute()
                    revalidate()
                    check_configuration(route)
                    transition.switch(route,'measurement_muted')
                    probe=HatProbe(settings,[row],folder.parent,client,monitor)
                    require(level <= probe.max_input()+1e-8,'診断の出力余裕不足')
                    def diagnostic_progress(stage,**extra):
                        require(check_microphone(hw)==report['microphone'] and
                            diagnostics.mic_signature(hw,report['microphone'],require_controls=False)==diagnostic_mic_signature,
                            '診断時のマイク条件不一致')
                        progress(stage,**extra)
                    diagnostic_progress('基準Aの音量別・歪み診断',output=key)
                    def retry_tone(hz,failed):
                        seconds=optimizer_diagnostic_options['tone_seconds']
                        return retry_measurement('歪み診断',key,hz,core.QualityError('SNR不足: '+failed['reason']),
                            cost=(seconds+.9,seconds+10))
                    data['A']=diagnostics.optimizer_diagnostics(probe,row,level,optimizer_diagnostic_options,
                        config,calibration,folder,spend,diagnostic_progress,initial_measurement=initial,
                        retry_tone=retry_tone if development else None)
                    if spl_reference is not None:
                        cf,cg=calibration
                        ref=np.interp(np.log(spl_reference['reference_frequency_hz']),np.log(cf),cg)
                        for tone in data['A'].get('thd',[]):
                            if tone.get('valid') and 'recorded_rms_dbfs' in tone:
                                relative=np.interp(np.log(tone['frequency_hz']),np.log(cf),cg)-ref
                                tone['spl_db']=float(tone['recorded_rms_dbfs']-spl_reference['reference_rms_dbfs']
                                                    +spl_reference['reference_spl_db']-relative)
                        atomic_json(folder/'report.json',data['A'])
                    atomic_json(destination/'report.json',report)
                pending_diagnostics.clear()

            def acquire_reference(position, folder, baseline_folder):
                """Spend available time on a reusable phase model before a candidate trial."""
                future_positions=len(positions)-len(report['initial_positions'])
                future_signal=future_positions*len(rows)*(final_sweep_cost+hw['signal_seconds']*config['measurement']['level_search']['max_attempts'])
                future_wall=future_positions*len(rows)*(final_sweep_wall+8)
                if development:
                    future_signal,future_wall=future_reserve(future_positions)
                group_done=False
                missing = {e['output']:e for e in skipped_baselines if e['position']==position}
                if missing or partial_baseline is not None or ((prioritize or independent) and remaining>=reference_group_cost+future_signal and
                               wall_remaining()>=reference_group_wall+future_wall):
                    # Keep the exact configured routing, including signs and cancelled sources.
                    # A quality failure on a different path never removes a verified route.
                    group_folder=folder/'shared-reference'/'groups'
                    group_folder.mkdir(parents=True,exist_ok=True)
                    normal=protected_preview(config,expected_capture,hw['playback_device'])
                    routes=verification_paths(config,rows)
                    if bass_goals:
                        routes = [(name,w) for name,w in routes if name in bass_goals]
                    costs=final_sweep_cost+hw['signal_seconds']*config['measurement']['level_search']['max_attempts']
                    completed=report.setdefault('combined_baseline_paths',{}).setdefault(position,[])
                    decisions=report.setdefault('combined_baseline_decisions',{}).setdefault(position,{})
                    for name,weights in routes:
                        subset={k:confirmed_peaks[k] for k in weights if k in confirmed_peaks}
                        recovered=[k for k in weights if k in missing and 'group_only_peak_dbfs' in missing[k]]
                        subset.update({k:missing[k]['group_only_peak_dbfs'] for k in recovered})
                        absent=[k for k in weights if k not in subset]
                        detail=dict(outputs=list(weights),missing_peaks=absent,group_only_outputs=recovered)
                        decisions[name]=detail
                        if name in reused_groups:
                            detail.update(status='recorded', reused_from=options['retry_from'],
                                          cap_dbfs=reused_groups[name]['cap_dbfs'])
                            completed.append(name)
                        elif absent:
                            detail.update(status='skipped',reason='個別応答・ピーク未確認')
                        elif remaining<costs+future_signal or wall_remaining()<final_sweep_wall+8+future_wall:
                            detail.update(status='skipped',reason='後続地点の基準測定時間を確保')
                            if partial_baseline is not None:
                                skipped_baselines.append(dict(position=position,output='combined-'+name,reason=detail['reason']))
                                report['skipped_baselines']=skipped_baselines
                        else:
                            try:
                                captures={}
                                measure_combined(config,rows,(normal,),{},subset,group_folder,
                                    client,transition,monitor,calibration,spend,progress,lambda _:None,
                                    paths=[(name,weights)],captured_groups=captures,baseline_only=True,
                                    retry_measurement=retry_measurement if development else None,
                                    limit_to_confirmed=bool(recovered),adaptive_stimulus=True,
                                    bass_goal=bass_goals.get(name))
                                pair,metadata=captures[name]
                                if pair is None:
                                    raise core.QualityError('SNR不足: '+metadata['reason'])
                                _,mask,spread,_ = pair[0]
                                valid = mask & (spread<=min(config['quality']['repeat_p95_db'],config['quality']['repeat_rms_db']))
                                detail.update(status='recorded',cap_dbfs=metadata['cap_dbfs'],
                                              phase_verified=False,**baseline_review.coverage(valid))
                                completed.append(name)
                                if not valid.any():
                                    detail['reason']='反復共通帯域なし'
                                    skipped_baselines.append(dict(position=position,output='combined-'+name,reason=detail['reason']))
                                    report['skipped_baselines']=skipped_baselines
                            except core.QualityError as err:
                                if not skippable_baseline_quality(err):
                                    raise
                                transition.quiet_mute()
                                revalidate()
                                require(client.command('GetState')=='Running' and
                                    client.command('GetClippedSamples')==transition.clips,'合成基準の安全確認失敗')
                                detail.update(status='deferred',reason=str(err))
                                skipped_baselines.append(dict(position=position,output='combined-'+name,reason=str(err)))
                                report['skipped_baselines']=skipped_baselines
                        atomic_json(destination/'report.json',report)
                    if bass_goals:
                        report.setdefault('virtual_references',{})[position]=dict(
                            accepted=False,group_baseline_measured=False,reason='合成振幅の補足のみ')
                        return
                    group_done=len(completed)==len(routes)
                if any(e['position']==position and (not development or e['output'] in {r['id'] for r in rows})
                       for e in skipped_baselines) or (partial_baseline and not group_done):
                    report.setdefault('virtual_references',{})[position]=dict(accepted=False,
                        group_baseline_measured=group_done,reason='基準欠測・位相補正保留')
                    return
                if remaining<reference_cost+future_signal or wall_remaining()<reference_wall+future_wall:
                    report.setdefault('virtual_references',{})[position]=dict(accepted=False,
                        group_baseline_measured=group_done,reason='固定広帯域基準の測定時間不足')
                    return
                reuse_roots=[]
                if prior_virtual is not None:
                    for previous_report in sorted((RUNS_DIR/'hat_measurement').glob('*/report.json'),key=lambda path:path.stat().st_mtime,reverse=True):
                        previous=previous_report.parent
                        if previous==destination:
                            continue
                        old=json.loads(previous_report.read_text())
                        if (old.get('initial_source_run')!=model_source.name or old.get('simulated') is not False
                                or old.get('positions')!=positions
                                or not all(old.get(key)==report.get(key) for key in ('settings_hash','snr_mode','calibration_sha256','microphone','original_configuration_hash','diagnostic_mic_signature','baseline_crossover_hash'))):
                            continue
                        resolution=previous/'resolution.json'
                        if not resolution.is_file() or json.loads(resolution.read_text()).get('state')!='restored':
                            continue
                        shared=previous/'initial-positions'/position/'shared-reference'
                        if (shared/'report.json').is_file():
                            reuse_roots.append(shared)
                ref_result=measure_virtual_reference(config,rows,confirmed_peaks,folder/'shared-reference',
                    client,transition,monitor,calibration,spend,progress,baseline_root=baseline_folder,reuse_roots=reuse_roots,reference_output=options.get('reference_output'),reference_band=options.get('reference_band'),target_bands=options.get('reference_target_bands'),
                    group_phase_reference=input_eq_only or measurement_only or independent,
                    retry_measurement=retry_measurement if development else None)
                report.setdefault('virtual_references',{})[position]=ref_result
                if prior_virtual and prior_virtual.get('options',{}).get('bass_outputs'):
                    # Use independent group recordings separately. Never infer verification.
                    atomic_json(destination/'report.json',report)
                    return
                if (ref_result.get('outputs') and all(len(o['trials'])==config['measurement']['repeats'] and all(t.get('phase_bins',0)>0 for t in o['trials']) for o in ref_result['outputs'])
                        and not (folder/'shared-reference'/'groups').exists() and remaining>=reference_group_cost+future_signal and wall_remaining()>=reference_group_wall+future_wall):
                    group_folder=folder/'shared-reference'/'groups'
                    group_folder.mkdir()
                    normal=protected_preview(config,expected_capture,hw['playback_device'])
                    captures={}
                    measure_combined(config,rows,(normal,),{},confirmed_peaks,group_folder,client,
                        transition,monitor,calibration,spend,progress,lambda _:None,
                        paths=verification_paths(config,rows),captured_groups=captures,
                        retry_measurement=retry_measurement,baseline_only=True,adaptive_stimulus=True)
                    group_done=True
                if group_done or (development and report.get('combined_baseline_paths',{}).get(position)):
                    ref_result['group_baseline_measured']=group_done
                    extra_cost=group_count*final_sweep_cost
                    extra_wall=group_count*final_sweep_wall
                    if (ref_result.get('outputs') and 'reference' in ref_result and 'band_hz' in ref_result
                            and all(len(o['trials'])==config['measurement']['repeats'] and all(t.get('phase_bins',0)>0
                                for t in o['trials']) for o in ref_result['outputs'])
                            and (input_eq_only or measurement_only or independent) and remaining>=extra_cost+future_signal+(0 if measurement_only else final_group_cost)
                            and wall_remaining()>=extra_wall+future_wall+(0 if measurement_only else final_group_wall)):
                        ref_result['independent_group_phase']=measure_group_reference_phase(config,rows,confirmed_peaks,
                            folder/'shared-reference',baseline_folder,ref_result['reference'],ref_result['band_hz'],
                            client,transition,monitor,calibration,spend,progress,
                            retry_measurement=retry_measurement if development else None)
                atomic_json(destination/'report.json',report)

            bass_goals = {}
            reused_groups={}
            coherent_source=model_source
            if phase_diagnostic:
                bands=options.get('reference_target_bands',{})
                low,high=baseline_retry.bass_span(options)
                require(set(bands)=={r['id'] for r in rows} and all(
                        r['measurement_hz'][0]<=bands[r['id']][0]<low<high<bands[r['id']][1]<=r['measurement_hz'][1]
                        and bands[r['id']][1]/bands[r['id']][0]>=2.5 for r in rows),'位相診断帯域の不一致')
                folder=destination/'initial-positions'/position
                folder.mkdir(parents=True)
                from .cabin_review import review_phase
                report['diagnostic_only']=True
                report['level_checks']=[]
                require(options['reference_output'] in bands,'位相基準出力不正')
                targets=options.get('phase_targets',list(bands))
                require(targets and len(set(targets))==len(targets) and set(targets)<=set(bands),'位相測定の対象不正')
                if options.get('phase_door_reserve_step'):
                    require(len(targets)==1 and targets[0] in options['fixed_crossover_plan']['high_outputs']
                            and targets[0]!=options['reference_output'] and bands[targets[0]]==[45,150]
                            and options['reference_band']==[1000,4000] and position=='driver_center'
                            and any(r['id']==targets[0] and r['measurement_hz']==[33,20000]
                                    and r['measurement_max_dbfs']<=-5 for r in rows),
                            '低域位相の追加探索条件不一致')
                rows=[r for r in rows if r['id'] in targets or r['id']==options['reference_output']]
                rows=sorted(rows,key=lambda r:(r['id']!=options['reference_output'],
                    r['id'] not in options['fixed_crossover_plan']['low_outputs']))
                stage=options.get('center_stage')
                group_trial=bool(options.get('center_v2') and isinstance(stage,dict) and set(stage) in ({'group_trial'},{'group_trial','repeat_all_from'}))
                if group_trial:
                    from .group_search import trial_pair
                    require(position=='driver_center' and len(rows)==len(targets)==4 and not options.get('phase_door_reserve_step')
                            and not options.get('door_phase_trial'),'中央4ch試験の指定不正')
                    trial=baseline_retry.read(RUNS_DIR/'group-trial.json')
                    require(fingerprint(trial)==stage['group_trial'] and re.fullmatch(r'[0-9a-f]{32}',trial['source']),
                            '合成試験候補の変更')
                    source=RUNS_DIR/'hat_measurement'/trial['source']
                    previous=baseline_retry.read(source/'report.json')
                    require(baseline_retry.read(source/'resolution.json')['state']=='restored'
                            and previous['microphone']==report['microphone']
                            and previous['calibration_sha256']==report['calibration_sha256']
                            and previous['original_configuration_hash']==report['original_configuration_hash'],
                            '合成試験元の復元・マイク・DSP照合不一致')
                    rows=output_plan(config)
                    pair=trial_pair(config,trial,stage['group_trial'],previous,settings_hash,expected_capture)
                    report['group_trial']=trial
                elif options.get('center_v2'):
                    pair=center_v2_pair(config,options,expected_capture)
                individual_pass(folder,report['level_checks'],baseline_only=True)
                if group_trial:
                    groups={}
                    report['group_comparisons']=[]
                    paths=dict(verification_paths(config,rows))
                    repeat_all='repeat_all_from' in stage
                    if repeat_all:
                        old_id=stage['repeat_all_from']
                        require(isinstance(old_id,str) and re.fullmatch(r'[0-9a-f]{32}',old_id),'再測定ID不正')
                        old_path=RUNS_DIR/'hat_measurement'/old_id
                        old=baseline_retry.read(old_path/'report.json')
                        require(old.get('complete') and old.get('group_trial')==trial and
                            baseline_retry.read(old_path/'resolution.json')['state']=='restored' and
                            all(old.get(k)==report[k] for k in ('original_configuration_hash','microphone','settings_hash','calibration_sha256'))
                            and any(x['id']=='all' and x['missing_bins'] for x in old['group_comparisons']),
                            '全体の補足元不一致')
                    for name in (('all',) if repeat_all else ('left','right','all')):
                        measure_combined(config,rows,pair,trial['filters'],confirmed_peaks,folder,client,transition,monitor,
                            calibration,spend,progress,lambda _:None,paths=[(name,paths[name])],captured_groups=groups,
                            retry_measurement=retry_measurement,adaptive_stimulus=True,repeat_all=repeat_all)
                        data,meta=groups[name]
                        require(data is not None and len(data)==3,'合成比較の収録不足')
                        selected=[row for row in rows if row['id'] in paths[name]]
                        eq=[f for key in paths[name] for f in trial['filters'][key]]
                        assessment=combined.compare(config,selected,data,eq,has_advanced=True)
                        report['group_comparisons'].append(dict(assessment,**meta))
                        atomic_json(destination/'report.json',report)
                    transition.restore(resume=False)
                    client.set_volume(original_volume)
                    report['feedback_transaction']['state']='restored'
                    report['group_decision']=combined.group_decision(report['group_comparisons'],config)
                    report['complete']=True
                    atomic_json(destination/'report.json',report)
                    atomic_json(destination/'progress.json',dict(stage='中央の左右・全体の比較終了・元の構成へ復元'))
                    return
                if options.get('center_v2'):
                    groups={}
                    measure_combined(config,rows,pair,{},confirmed_peaks,folder,client,transition,monitor,
                        calibration,spend,progress,lambda _:None,paths=combined.groups(rows,['all']),
                        captured_groups=groups,retry_measurement=retry_measurement,
                        adaptive_stimulus=True,center_v2=True)
                    require(groups['all'][0] is not None and len(groups['all'][0])==3,'中央比較収録不足')
                    transition.restore(resume=False)
                    client.set_volume(original_volume)
                    report['feedback_transaction']['state']='restored'
                    report['center_comparison']=groups['all'][1]
                    report['complete']=True
                    atomic_json(destination/'report.json',report)
                    atomic_json(destination/'progress.json',dict(stage='中央合成比較収録終了・復元済み',position=position))
                    return
                transition.restore(resume=False)
                client.set_volume(original_volume)
                report['feedback_transaction']['state']='restored'
                report['phase_review']=review_phase(folder/'shared-reference',config,options)
                report['complete']=True
                atomic_json(destination/'report.json',report)
                stage='位相診断終了・再測定対象あり・復元済み' if report['phase_review']['retry_targets'] else '位相診断収録終了・元の構成へ復元'
                atomic_json(destination/'progress.json',dict(stage=stage,position=position))
                return
            if all_modes and prior_virtual is not None:
                report['initial_positions']=prior_virtual['initial_positions']
                report['initial_outputs']=report['initial_positions'][0]['outputs'] if independent else prior_virtual['initial_outputs']
                report['initial_source_run']=model_source.name
                report['virtual_references']=deepcopy(prior_virtual.get('virtual_references',{}))
                peaks_by_position.update(deepcopy(prior_virtual.get('confirmed_individual_peaks_dbfs',{})))
                if independent:
                    # The saved DSP description hashes the original job budget.
                    # Reconstruct exactly that metadata for identity checks only.
                    recorded_config=deepcopy(config)
                    recorded_config['hat_workflow'].update(max_total_signal_seconds=prior_virtual['feedback_transaction']['max_signal_seconds'],
                        max_job_seconds=prior_virtual['feedback_transaction']['max_job_seconds'])
                    from .four_branch import interrupted_diagnostic
                    require(prior_virtual.get('independent_diagnostic_settings')==optimizer_diagnostic_options,
                            '補足元の歪み診断条件不一致')
                    supplement={item['id']:item for item in report['initial_outputs'] if interrupted_diagnostic(item)}
                    if supplement:
                        folder=destination/'supplement'
                        folder.mkdir()
                        report['supplemented_diagnostics']=list(supplement)
                        individual_pass(folder,[],baseline_only=True,supplement=supplement)
                        finish_diagnostics()
                if reference_requested and not report['virtual_references'].get(positions[0],{}).get('group_baseline_measured'):
                    from .measurement_model import load_model, _repeat, electrical_response
                    load_model(model_source,config,positions=positions,settings_hash=settings_hash)
                    baseline_folder=model_source/'initial-positions'/positions[0]
                    for row in rows:
                        saved_folder=baseline_folder/f'ch{row["physical_channel"]}'
                        route=json.loads((saved_folder/'A-configuration.json').read_text())
                        expected, manifest=protected_preview(config,hw['measurement_capture_device'],hw['playback_device'],measurement_output=row['id'])
                        gain=next(f['parameters']['gain'] for f in route['filters'].values() if f['type']=='Gain')
                        from .partial_run_design import check_route
                        check_route(saved_folder, config, row)
                        if prior_virtual['options'].get('bass_outputs'):
                            saved_level=baseline_retry.read(saved_folder/'level.json')
                            baseline_retry.verify_stimulus(saved_folder,config,row['measurement_hz'],saved_level['input_dbfs'])
                        for filt in expected['filters'].values():
                            if filt['type']=='Gain':filt['parameters']['gain']=gain
                        require(route['mixers']['routing']==expected['mixers']['routing'] and np.allclose(
                            electrical_response(route,row['physical_channel']),electrical_response(expected,row['physical_channel']),rtol=1e-8,atol=1e-10),'仮想基準Aの保護・電気経路不一致')
                        confirmed_peaks[row['id']]=min(float(_repeat(saved_folder,index)[1]['output_peak_dbfs']) for index in range(1,config['measurement']['repeats']+1))
                        require(-100<confirmed_peaks[row['id']]<=row['measurement_max_dbfs'],'仮想基準Aの確認済み出力レベル不正')
                    folder=destination/'initial-positions'/positions[0]
                    folder.mkdir(parents=True)
                    if independent:
                        for name,weights in verification_paths(config,rows):
                            if name not in prior_virtual.get('combined_baseline_paths',{}).get(position,[]):
                                continue
                            group=baseline_folder/'shared-reference'/'groups'/('combined-'+name)
                            created=baseline_retry.read(baseline_folder/f'ch{rows[0]["physical_channel"]}'/'A-manifest.json')['created_date']
                            reused_groups[name]=baseline_retry.verify_group(group,recorded_config,rows,name,weights,confirmed_peaks,created)
                            shutil.copytree(group,folder/'shared-reference'/'groups'/group.name,
                                            ignore=shutil.ignore_patterns('phase-*'))
                    cut=options.get('common_cut_trial')
                    if options.get('polarity_trial_output') or cut:
                        normal=protected_preview(config,expected_capture,hw['playback_device'])
                        paths=dict(verification_paths(config,rows))
                        comparison='common_cut_comparison' if cut else 'polarity_comparison'
                        report[comparison]={}
                        for name in (('all',) if cut else ('left','all')):
                            source=baseline_folder/'shared-reference'/'groups'/('combined-'+name)
                            captures={}
                            measure_combined(config,rows,(normal,),{},confirmed_peaks,folder,client,
                                transition,monitor,calibration,spend,progress,lambda _:None,
                                paths=[(name,paths[name])],captured_groups=captures,adaptive_stimulus=True,
                                comparison_trial=(options.get('polarity_trial_output'),source,cut))
                            states,meta=captures[name]
                            require(states is not None and len(states)==3, '比較試験の収録不足')
                            coverage=trial_coverage(states,config,options)
                            if not coverage['complete']:
                                report['comparison_incomplete']=True
                            report[comparison][name]=dict(input_dbfs=meta['input_dbfs'],
                                coverage=coverage,output=meta.get('temporary_inversion','all'),stages=['A','B','A2'])
                            atomic_json(destination/'report.json',report)
                    else:
                        acquire_reference(positions[0],folder,baseline_folder)
                    coherent_source=destination
                atomic_json(destination/'report.json',report)
            elif all_modes:
                report['initial_positions'] = []
                baseline_dir = destination/'initial-positions'
                baseline_dir.mkdir()
                for position in positions:
                    if position != positions[0]:
                        wait_for_position(position, destination, transition, monitor, wait_monitor or monitor, revalidate)
                    folder = baseline_dir/position
                    folder.mkdir()
                    # Never borrow a loudspeaker peak from a different microphone location.
                    confirmed_peaks.clear()
                    outputs = []
                    reused={}
                    if partial_baseline is not None:
                        from .measurement_model import _repeat
                        source=RUNS_DIR/'hat_measurement'/options['retry_from']/'initial-positions'/position
                        omissions=partial_baseline.get('skipped_baselines',[])
                        missing_ids={e['output'] for e in omissions if e['position']==position}
                        for row in rows:
                            if row['id'] in missing_ids:
                                continue
                            chdir=source/f'ch{row["physical_channel"]}'
                            try:
                                from .partial_run_design import get_repeats
                                array,masks,gain=get_repeats(chdir,config,row,include_gain=True)
                                _,manifest=protected_preview(config,hw['measurement_capture_device'],hw['playback_device'],measurement_output=row['id'])
                                baseline_retry.verify_individual(chdir,config,row,position,gain,
                                    manifest['outputs'][row['physical_channel']-1]['headroom_gain_db']-3)
                                qualities=[_repeat(chdir,index)[1] for index in range(1,config['measurement']['repeats']+1)]
                                peak=min(float(q['output_peak_dbfs']) for q in qualities)
                                require(-100<peak<=row['measurement_max_dbfs'],'基準A再利用ピーク不正')
                                result=optimize(config,row,lambda *_:(array.mean(axis=0),np.logical_and.reduce(masks),np.ptp(array,axis=0)),0)
                                diagnostic=chdir/'diagnostic-A'/'diagnostic.json'
                                if diagnostic.is_file():
                                    result['diagnostics']={'A':json.loads(diagnostic.read_text())}
                                decay=[q['impulse_decay'] for q in qualities if 'impulse_decay' in q]
                                if decay:
                                    result['impulse_decay']={'A':decay}
                            except (OSError,ValueError,KeyError,TypeError,StopIteration) as error:
                                if not omissions and partial_baseline.get('baseline_collection_complete'):
                                    continue
                                raise ValueError('補足元の合格経路を検証できません: '+row['id']) from error
                            if row['id'] in options.get('bass_outputs',[]):
                                bass_goals[row['id']] = baseline_retry.bass_goal(chdir,config,options)
                                continue
                            # Link immutable completed recordings to avoid expensive SD writes.
                            # A later retry still counts the recorded audio conservatively.
                            target=folder/chdir.name
                            shutil.copytree(chdir,target,copy_function=os.link)
                            atomic_json(target/'reused-baseline.json',dict(source_run=options['retry_from'],position=position,output=row['id']))
                            confirmed_peaks[row['id']]=peak
                            reused[row['id']]=dict(result,id=row['id'],name=row['name'])
                        prior_config=deepcopy(config)
                        if omissions:
                            original_budget=partial_baseline['feedback_transaction']
                            prior_config['hat_workflow'].update(max_total_signal_seconds=original_budget['max_signal_seconds'],
                                                                max_job_seconds=original_budget['max_job_seconds'])
                        for name,weights in verification_paths(config,rows):
                            if 'bass_outputs' in options:
                                continue
                            if 'bass_groups' in options:
                                if name in options['bass_groups']:
                                    group = source/'shared-reference'/'groups'/('combined-'+name)
                                    bass_goals[name] = baseline_retry.bass_goal(group,config,options,weights)
                                continue
                            decision=partial_baseline.get('combined_baseline_decisions',{}).get(position,{}).get(name,{})
                            if decision.get('status')!='recorded' or 'combined-'+name in missing_ids:
                                continue
                            group=source/'shared-reference'/'groups'/('combined-'+name)
                            peaks=confirmed_peaks.copy()
                            peaks.update({e['output']:e['group_only_peak_dbfs'] for e in omissions
                                          if e['position']==position and 'group_only_peak_dbfs' in e})
                            created=json.loads((source/f'ch{rows[0]["physical_channel"]}'/'A-manifest.json').read_text())['created_date']
                            reused_groups[name]=baseline_retry.verify_group(group,prior_config,rows,name,weights,peaks,created)
                            shutil.copytree(group,folder/'shared-reference'/'groups'/group.name,
                                            copy_function=os.link,ignore=shutil.ignore_patterns('phase-*'))
                    if 'bass_groups' in options:
                        require(set(bass_goals)==set(options['bass_groups']) and len(reused)==len(rows),
                                '合成補足元の再利用条件不一致')
                        report['bass_goals'] = bass_goals
                    if 'bass_outputs' in options:
                        require(set(bass_goals)==set(options['bass_outputs']) and len(reused)+len(bass_goals)==len(rows),
                                '個別補足元の再利用条件不一致')
                        report['bass_goals'] = bass_goals
                    individual_pass(folder, outputs, baseline_only=True, reused=reused)
                    peaks_by_position[position] = confirmed_peaks.copy()
                    report['initial_positions'].append(dict(position=position, outputs=outputs))
                    atomic_json(destination/'report.json',report)
                    if reference_requested and 'bass_outputs' not in options:
                        acquire_reference(position,folder,folder)
                        report.setdefault('combined_evidence',{})[position]=baseline_review.read_position(destination,config,position)
                    if pending_diagnostics:
                        finish_diagnostics()
                    if development:
                        transition.quiet_mute()
                        progress('測定地点の保存・独立位相検証')
                        evidence=report['combined_evidence'][position]
                        audit=development_baseline.audit(destination,config,position,outputs,evidence)
                        atomic_json(folder/'collection.json',audit)
                        collection=report['collection']
                        collection['positions'][position]=dict(
                            {k:v for k,v in audit.items() if k not in ('records','excluded','repeat_ranges_hz','metadata','raw_sizes')},
                            forecast=collection_quality.forecast(development,len(report['initial_positions']),wall_remaining(),remaining),
                            saved=len(audit['records']),inventory_hash=fingerprint(audit))
                        collection['complete']=(len(collection['positions'])==len(positions) and not skipped_baselines and
                            all(not point['missing'] and not point['warnings'] for point in collection['positions'].values()))
                        if any(audit['phase_verified_ranges_hz'].values()):
                            evidence['timing_decision']='独立位相の検証は表示帯域内のみ。時間補正の採否は未判定'
                        monitor()
                    atomic_json(folder/'checkpoint.json',dict(position=position,settings_hash=settings_hash,
                        calibration_sha256=report['calibration_sha256'],recovery_policy=recovery_policy,
                        outputs=[x['id'] for x in outputs if not x.get('deferred')],
                        skipped=[e for e in skipped_baselines if e['position']==position]))
                    atomic_json(destination/'report.json', report)
                if skipped_baselines:
                    from .partial_run_design import write_design
                    restored_hash = transition.restore(resume=False)
                    client.set_volume(original_volume)
                    report['feedback_transaction']['state'] = 'restored'
                    report['baseline_collection_complete'] = True
                    atomic_json(destination/'resolution.json',
                                dict(state='restored', configuration_hash=restored_hash))
                    atomic_json(destination/'report.json', report)
                    atomic_json(destination/'virtual-run-summary.json',dict(created_date=date.today().isoformat(),
                        outputs=len(rows),partial=True,measurement_only=measurement_only,
                        retry_positions=[p for p in positions if measurement_only and not continuation
                                         and any(e['position']==p for e in skipped_baselines)]))
                    path, partial = write_design(destination)
                    report['partial_design'] = dict(id=path.parent.name, **partial)
                    atomic_json(destination/'report.json', report)
                    progress('基準測定終了・欠測あり・暫定設計完了')
                    return
                position = positions[0]
                if multipoint and not measurement_only:
                    wait_for_position(position, destination, transition, monitor, wait_monitor or monitor, revalidate)
                confirmed_peaks = position_peaks(peaks_by_position, position, rows)
                report['initial_outputs'] = report['initial_positions'][0]['outputs']
                best.clear()
                firs.clear()
                if not virtual_requested and search is None and options.get('timing') and len(rows)>1:
                    empty = {row['id']: [] for row in rows}
                    if confirmed_peaks:
                        delays, report['timing'] = measure_timing(config, rows, empty, {}, confirmed_peaks,
                            destination, expected_capture, client, transition, monitor, spend, progress)
                    else:
                        report['timing'] = dict(accepted=False, reason='復帰地点の個別確認ピーク不足')
            if measurement_only:
                transition.restore(resume=False)
                report['feedback_transaction']['state']='restored'
                client.set_volume(original_volume)
                report['complete']=True
                atomic_json(destination/'virtual-run-summary.json',dict(created_date=date.today().isoformat(),outputs=len(rows),
                    partial=bool(report.get('comparison_incomplete') or (development and not report['collection']['complete'])),measurement_only=True))
                atomic_json(destination/'report.json',report)
                atomic_json(destination/'progress.json',dict(stage=('基準測定終了・要確認項目あり・元の構成へ復元'
                    if report.get('comparison_incomplete') or (development and not report['collection']['complete']) else '基準測定完了・元の構成へ復元'),position=positions[-1]))
                return
            if search is not None:
                report['crossover'] = dict(trials=[], initial_outputs=[], accepted=False)
                baseline_folder = destination/'crossover-baseline'
                baseline_folder.mkdir()
                progress('クロスオーバー探索・個別基準')
                if all_modes:
                    report['crossover']['initial_outputs'] = report['initial_outputs']
                else:
                    individual_pass(baseline_folder, report['crossover']['initial_outputs'], baseline_only=True)
                empty = {row['id']: [] for row in rows}
                low, high = crossover.evaluation_band(search)
                winner = None
                search_folder = destination/'crossover-trials'
                search_folder.mkdir()
                trial_measure_config=deepcopy(config)
                trial_measure_config['measurement']['duration_s']=search.get('trial_duration_s',3)
                trial_cost=9*config['measurement']['repeats']*(trial_measure_config['measurement']['duration_s']+.9)+3*hw['signal_seconds']*config['measurement']['level_search']['max_attempts']
                for index, trial in enumerate(search['trials']):
                    if remaining<final_reserve+trial_cost or (optimizer_diagnostic_options and wall_remaining()<final_wall_reserve+9*config['measurement']['repeats']*(trial_measure_config['measurement']['duration_s']+15)+24):
                        report['crossover']['budget_limited']=True
                        break
                    progress('クロスオーバー候補の実測', trial=index+1, total=len(search['trials']))
                    design_config = crossover.candidate_config(config,trial,search)
                    pair = combined.matched_playback(config, expected_capture, hw['playback_device'], empty,
                                                     candidate_config=design_config)
                    trial_folder = search_folder/str(index+1)
                    trial_folder.mkdir()
                    groups = measure_combined(trial_measure_config, rows, pair, empty, confirmed_peaks, trial_folder,
                        client, transition, monitor, calibration, spend, progress, lambda _: None,
                        retry_measurement=retry_measurement, crossover_changed=True)
                    evaluation = crossover.measured_score(groups,config,low,high)
                    event = dict(trial=trial, evaluation=evaluation, data=f'crossover-trials/{index+1}/comparison.json')
                    atomic_json(trial_folder/'comparison.json',dict(event,groups=groups))
                    report['crossover']['trials'].append(event)
                    if evaluation['accepted'] and (winner is None or evaluation['improvement_db']>winner[0]):
                        winner = (evaluation['improvement_db'],design_config,trial)
                    atomic_json(destination/'report.json',report)
                if winner is not None:
                    config = winner[1]
                    rows = output_plan(config)
                    report['crossover'].update(accepted=True, selected=winner[2], reason='共同実測で最良候補を選択')
                else:
                    report['crossover']['reason'] = '品質・改善基準を満たす候補なし・既存クロスオーバーを維持'
                # Time alignment is measured before correction, using the selected crossover.
                if optimizer_diagnostic_options and wall_remaining()<final_wall_reserve+max(1,len(rows)-1)*hw['advanced']['timing_repeats']*3*18:
                    delays,timing_report={},dict(accepted=False,reason='診断と最終測定の時間確保のため時間差の追加試験を保留')
                else:
                    delays, timing_report = measure_timing(config,rows,empty,{},confirmed_peaks,destination,
                        expected_capture,client,transition,monitor,spend,progress,
                        phase_hz=winner[2]['frequency_hz'] if winner is not None else None)
                report['timing'] = timing_report
                # Refine delay at the crossover using a separately measured candidate.
                if timing_report.get('reference_verified') and winner is not None and (timing_report.get('phase_after_degrees') or (not delays and timing_report.get('phase_before_degrees'))):
                    phase_folder = destination/'phase-trials'
                    phase_folder.mkdir()
                    phase_candidates = []
                    phases=timing_report.get('phase_after_degrees') or timing_report['phase_before_degrees']
                    report['phase'] = dict(accepted=False, phase_hz=winner[2]['frequency_hz'], reference_degrees=phases)
                    baseline_phase = crossover.phase_error(rows, search, phases)
                    proposed = []
                    phase_designs = {}
                    manual_adjustments=options.get('manual_output_adjustments')
                    if options.get('manual_delays') is not None or manual_adjustments is not None:
                        candidate_design=deepcopy(config)
                        if manual_adjustments:
                            for row in candidate_design['outputs']:
                                if row['id'] in manual_adjustments:
                                    row.update(manual_adjustments[row['id']])
                        proposed.append((options.get('manual_delays',dict(delays)),candidate_design))
                    else:
                        # Convert the regularized complex model near the crossover
                        # into a bounded native delay/trim candidate. The existing
                        # phase and A/B/A2 gates decide whether it can be used.
                        model_label='B' if timing_report.get('phase_after_degrees') else 'A'
                        model_path=destination/'timing'/(model_label+'-shared-reference-model.npz')
                        if model_path.is_file():
                            from .acoustics import regularized_relative_inverse
                            with np.load(model_path,allow_pickle=False) as data:
                                frequency=np.asarray(data['frequency'])
                                transfer=data['transfer_real']+1j*data['transfer_imag']
                                correction, metrics=regularized_relative_inverse(transfer,data['routing'])
                                nearest=int(np.argmin(abs(frequency-winner[2]['frequency_hz'])))
                                f=float(frequency[nearest])
                                if abs(np.log2(f/winner[2]['frequency_hz']))<=1/6:
                                    shift=-np.angle(correction[:,nearest])*config['sample_rate']/(2*np.pi*f)
                                    output_ids=data['output_ids'].tolist()
                                    raw={output:int(round(delays.get(output,0)+value)) for output,value in zip(output_ids,shift)}
                                    offset=min(0,min(raw.values()))
                                    proposed_delays={output:value-offset for output,value in raw.items()}
                                    candidate_design=deepcopy(config)
                                    gains={output:float(20*np.log10(abs(value))) for output,value in zip(output_ids,correction[:,nearest])}
                                    for row in candidate_design['outputs']:
                                        if row['id'] in gains:
                                            row['trim_db']=float(max(-12,row.get('trim_db',0)+gains[row['id']]))
                                    report['phase']['mimo_prediction']=dict(metrics,frequency_hz=f,delays=proposed_delays,trims_db=gains)
                                    if max(proposed_delays.values())<=hw['advanced']['timing_max_ms']*config['sample_rate']/1000:
                                        proposed.append((proposed_delays,candidate_design))
                        for outputs in (search['high_outputs'],search['low_outputs']):
                            trial_delays = dict(delays)
                            step = round(search['phase_step_ms']*config['sample_rate']/1000)
                            for output in outputs:
                                trial_delays[output] = trial_delays.get(output,0)+step
                            proposed.append((trial_delays,config))
                        # Relative phase near the crossover may favor reversed
                        # polarity. It is an empirical candidate, never inferred
                        # as a wiring fault from marker polarity alone.
                        reversed_design=deepcopy(config)
                        for row in reversed_design['outputs']:
                            if row['id'] in search['low_outputs']:
                                row['polarity']=-row.get('polarity',1)
                        proposed.append((dict(delays),reversed_design))
                    old_rows={row['id']:row for row in rows}
                    for index, (trial_delays,trial_config) in enumerate(proposed):
                        if remaining<final_reserve+trial_cost+40 or (optimizer_diagnostic_options and wall_remaining()<final_wall_reserve+9*config['measurement']['repeats']*(trial_measure_config['measurement']['duration_s']+15)+120):
                            report['phase']['budget_limited']=True
                            break
                        if trial_delays and max(trial_delays.values())>hw['advanced']['timing_max_ms']*config['sample_rate']/1000:
                            continue
                        trial_rows=output_plan(trial_config)
                        new_rows={row['id']:row for row in trial_rows}
                        gain_changed=any(new_rows[o].get('trim_db',0)!=old_rows[o].get('trim_db',0) for o in old_rows)
                        predicted_phase={o:p-360*winner[2]['frequency_hz']*(trial_delays.get(o,0)-delays.get(o,0))/config['sample_rate']+
                            (180 if new_rows[o].get('polarity',1)!=old_rows[o].get('polarity',1) else 0) for o,p in phases.items()}
                        predicted_error=crossover.phase_error(rows,search,predicted_phase)
                        if predicted_error>=baseline_phase and not (gain_changed and predicted_error<=baseline_phase+1e-8):
                            continue
                        progress('クロスオーバー位相差・極性・遅延調整',trial=index+1)
                        pair = combined.matched_playback(config,expected_capture,hw['playback_device'],empty,
                            delays=trial_delays,baseline_delays=delays,candidate_config=trial_config)
                        folder = phase_folder/str(index+1)
                        folder.mkdir()
                        groups = measure_combined(trial_measure_config,rows,pair,empty,confirmed_peaks,folder,
                            client,transition,monitor,calibration,spend,progress,lambda _:None,
                            delays=trial_delays,retry_measurement=retry_measurement,crossover_changed=True)
                        evaluation = crossover.measured_score(groups,config,low,high)
                        if evaluation['accepted']:
                            _, check = measure_timing(trial_config,trial_rows,empty,{},confirmed_peaks,folder,
                                expected_capture,client,transition,monitor,spend,progress,
                                phase_hz=winner[2]['frequency_hz'],initial_delays=trial_delays,reference_only=True)
                            phase_after=check.get('phase_before_degrees')
                            measured_error=crossover.phase_error(rows,search,phase_after) if phase_after else None
                            if measured_error is None or (measured_error>=baseline_phase-3 and not (gain_changed and measured_error<=baseline_phase+3)):
                                evaluation.update(accepted=False,reason='クロス周辺の位相改善を再測定で確認できません')
                            else:
                                evaluation.update(phase_before_deg=baseline_phase,phase_after_deg=measured_error)
                        phase_designs[index]=trial_config
                        event=dict(index=index,delays=trial_delays,
                            trims_db={o:r.get('trim_db',0) for o,r in new_rows.items()},
                            polarities={o:r.get('polarity',1) for o,r in new_rows.items()},evaluation=evaluation,
                            data=f'phase-trials/{index+1}/comparison.json')
                        atomic_json(folder/'comparison.json',dict(event,groups=groups))
                        phase_candidates.append(event)
                    accepted_phase = [p for p in phase_candidates if p['evaluation']['accepted']]
                    if accepted_phase:
                        selected_phase=max(accepted_phase,key=lambda p:p['evaluation']['improvement_db'])
                        delays=selected_phase['delays']
                        config=phase_designs[selected_phase['index']]
                        rows=output_plan(config)
                    report['phase'].update(accepted=bool(accepted_phase),trials=phase_candidates,
                        delay_samples=delays,reason='クロス周辺合成実測で遅延候補を評価')
                else:
                    report['phase'] = dict(accepted=False,reason='共通音響時間基準またはクロスオーバー候補の品質不足')
                atomic_json(destination/'report.json',report)
                best.clear()
                firs.clear()
                confirmed_peaks.clear()
            if search is None and options.get('diagnostic_optimization') and not resume_from and not all_modes:
                report['initial_outputs'] = []
                baseline_folder = destination/'initial-baseline'
                baseline_folder.mkdir()
                progress('全スピーカーの補正前基準測定')
                individual_pass(baseline_folder, report['initial_outputs'], baseline_only=True)
                if options.get('timing') and len(rows)>1:
                    empty = {row['id']: [] for row in rows}
                    delays, report['timing'] = measure_timing(config, rows, empty, {}, confirmed_peaks,
                        destination, expected_capture, client, transition, monitor, spend, progress)
                best.clear()
                firs.clear()
                confirmed_peaks.clear()
                atomic_json(destination/'report.json', report)
            if virtual_requested:
                transition.quiet_mute()
                progress('4ch別のIIR・FIRと合成応答を探索' if independent else '仮想モデル構築・候補探索')
                from .virtual_design import from_run
                constraints=None
                if optimizer_diagnostic_options is not None:
                    constraints={row['id']:np.isin(core.GRID,row.get('diagnostics',{}).get('A',{}).get('valid_frequency_hz',[]))
                                 for row in report['initial_outputs']}
                prediction={} if slot_request else from_run(model_source,config,positions=positions,settings_hash=settings_hash,
                                    constraints=constraints,destination=destination/'virtual-design',coherent_source=coherent_source,
                                    **({'independent':True} if independent else {}))
                require(optimization_policy==search_settings(),'仮想設計中に探索条件が変更されました')
                if not slot_request:
                    report['virtual_design']=prediction
                atomic_json(destination/'virtual-run-summary.json',dict(created_date=date.today().isoformat(),outputs=len(rows)))
                atomic_json(destination/'report.json',report)
                if input_eq_only:
                    from .input_design import branch_fingerprint
                    proposed=prediction.get('input_eq_design',{})
                    if not slot_request:
                        require(proposed.get('eligible') and proposed.get('selected'), proposed.get('reason','入力EQ候補なし'))
                        require(proposed['fixed_branch_hash']==branch_fingerprint(config),'入力EQの固定枝が変わりました')
                    require(len(positions)==3,'入力EQ候補の実測には3地点が必要です')
                    from .measurement_model import _repeat
                    empty={row['id']:[] for row in rows}
                    for row in rows:
                        confirmed_peaks[row['id']]=min(float(_repeat(model_source/'initial-positions'/pos/f'ch{row["physical_channel"]}',index)[1]['output_peak_dbfs'])
                            for pos in positions for index in range(1,config['measurement']['repeats']+1))
                        require(-100<confirmed_peaks[row['id']]<=row['measurement_max_dbfs'],'入力EQ基準Aの確認済みピーク不正')
                    def move_input_position(new_position):
                        nonlocal position
                        if new_position!=position:
                            wait_for_position(new_position,destination,transition,monitor,wait_monitor or monitor,revalidate)
                        position=new_position
                    def input_diagnostics(name, selected, probe, level, folder, label, captured, initial):
                        if label=='B' and not (initial and initial.get('accepted')):
                            return dict(accepted=False,reason='入力EQ診断Aの品質不足')
                        limits_row=dict(id=name,measurement_hz=probe.config['measurement_hz'],
                                        network='unknown' if any(r.get('network') in (None,'unknown','none') for r in selected) else 'passive')
                        if (remaining<diagnostics.profile_signal_cost(limits_row,optimizer_diagnostic_options,comparison_config)
                                or wall_remaining()<diagnostics.profile_wall_cost(limits_row,optimizer_diagnostic_options,comparison_config)):
                            return dict(accepted=False,reason='入力EQ診断の残り時間不足')
                        def diagnostic_progress(stage,**extra):
                            revalidate()
                            require(diagnostics.mic_signature(hw,report['microphone'],require_controls=False)==diagnostic_mic_signature,
                                    '測定中にマイク入力条件が変化しました')
                            progress(stage,**extra)
                        return diagnostics.optimizer_diagnostics(probe,limits_row,level,optimizer_diagnostic_options,
                            comparison_config,calibration,folder/('diagnostic-'+label),spend,diagnostic_progress,
                            baseline=initial if label=='B' else None,initial_measurement=(*captured[:3],level))
                    if slot_request:
                        require(optimizer_diagnostic_options is not None,'スロット実測の診断設定がありません')
                        require(all(o.get('diagnostics',{}).get('A',{}).get('accepted') is True
                                    for point in report['initial_positions'] for o in point['outputs']),
                                '個別出力の診断未合格・比較中止')
                        def slot_guard():
                            monitor()
                            revalidate()
                            transition.quiet_mute()
                        def compare_slots(index,paths,prior):
                            require(remaining>=final_group_cost and wall_remaining()>=final_group_wall,
                                    'スロット比較の残り時間不足')
                            progress('スロット実測 '+str(index)+' 回目')
                            return measure_input_eq_iteration(comparison_config,rows,positions,paths,
                                confirmed_peaks,destination/f'slot-{index}',client,transition,monitor,
                                calibration,spend,progress,move_input_position,retry_measurement=retry_measurement,
                                group_diagnostics=input_diagnostics,slot_pair=True,prior=prior)
                        def save_slot_result(state):
                            report['slot_feedback']=state
                            atomic_json(destination/'report.json',report)
                        state=slot_feedback.run(slot_config,slot_request,positions,destination,
                                                compare_slots,slot_guard,save_slot_result)
                        restored=transition.restore(resume=False)
                        client.set_volume(original_volume)
                        selected=state['best_iteration'] or len(state['iterations'])
                        report.update(complete=True,slot_feedback=state,reason=state['reason'],
                                      multipoint=state['iterations'][selected-1]['result'])
                        report['feedback_transaction'].update(state='restored',best_iteration=state['best_iteration'])
                        require(restored==report['original_configuration_hash'] and
                                client.command('GetMute') is True,'比較終了時の復元を確認できません')
                        atomic_json(destination/'virtual-run-summary.json',dict(created_date=date.today().isoformat(),
                            outputs=len(rows),slot_feedback=True,verified=bool(state['best_iteration'])))
                        atomic_json(destination/'resolution.json',dict(state='restored',configuration_hash=restored))
                        atomic_json(destination/'report.json',report)
                        progress('スロット比較終了・元の構成に復元・ミュート中')
                        return
                    eq=proposed['selected']['input_eq']
                    pair=combined.matched_playback(config,expected_capture,hw['playback_device'],empty,input_eq=eq)
                    comparison=measure_input_eq_iteration(comparison_config,rows,positions,pair,confirmed_peaks,
                        destination/'input-eq-comparison',client,transition,monitor,calibration,spend,progress,
                        move_input_position,retry_measurement=retry_measurement,required_ranges=proposed['valid_ranges_hz'],
                        group_diagnostics=input_diagnostics if optimizer_diagnostic_options else None)
                    report['input_eq_feedback']=[]
                    initial_accepted=(comparison['complete'] and comparison['accepted'] and
                        (not optimizer_diagnostic_options or comparison.get('diagnostics_verified')))
                    report['input_eq_feedback'].append(dict(iteration=1,configuration_hash=pair[1][1]['configuration_hash'],
                        accepted=bool(initial_accepted),result=comparison))
                    report['best_input_eq_iteration']=1 if initial_accepted else None
                    if initial_accepted:
                        atomic_json(destination/'best-measured.json',dict(candidate=pair[1][0],manifest=pair[1][1],iteration=1))
                    atomic_json(destination/'report.json',report)
                    diagnostic_signal=diagnostic_wall=0.
                    if optimizer_diagnostic_options:
                        for name,weights in combined.groups(rows,['all','left','right'],input_side=True):
                            selected=[r for r in rows if r['id'] in weights]
                            group_row=dict(measurement_hz=[min(r['measurement_hz'][0] for r in selected),
                                                           max(r['measurement_hz'][1] for r in selected)])
                            diagnostic_signal+=2*len(positions)*diagnostics.profile_signal_cost(group_row,optimizer_diagnostic_options,comparison_config)
                            diagnostic_wall+=2*len(positions)*diagnostics.profile_wall_cost(group_row,optimizer_diagnostic_options,comparison_config)
                    if initial_accepted and hw['max_iterations']>1:
                        if remaining<final_group_cost+diagnostic_signal or wall_remaining()<final_group_wall+diagnostic_wall:
                            report['input_eq_termination']='次候補の測定時間不足'
                        else:
                            from .input_design import read_group_measurements,residual_input_eq
                            from .feedback import compare_rounds
                            transition.quiet_mute()
                            progress('入力EQの実測残差による総補正再設計')
                            direct=read_group_measurements(coherent_source,config,positions,{})
                            update=residual_input_eq(config,direct,positions,comparison,proposed,diagnostic_masks=constraints)
                            atomic_json(destination/'input-eq-residual.json',update)
                            if update.get('eligible'):
                                next_eq=update['selected']['input_eq']
                                next_pair=combined.matched_playback(config,expected_capture,hw['playback_device'],empty,input_eq=next_eq)
                                fixed_gain=pair[0][1]['common_safety_db']
                                same_reference=False
                                if next_pair[0][1]['common_safety_db']>=fixed_gain-1e-8:
                                    next_pair=combined.match_playback_paths(next_pair,fixed_gain=fixed_gain)
                                    reference_ids={}
                                    for name,weights in combined.groups(rows,['all','left','right'],input_side=True):
                                        routes,_=combined.measurement_pair(comparison_config,next_pair,weights,rows,confirmed_peaks,
                                            use_sweep_peak=True,use_approved_cap=True,group_name=name,adaptive_stimulus=True)
                                        reference_ids[name]=fingerprint(routes[0])
                                    same_reference=all(reference_ids.get(group['id'])==group.get('baseline_id')
                                        for point in comparison['points'] for group in point['groups'])
                                if same_reference:
                                    next_result=measure_input_eq_iteration(comparison_config,rows,positions,next_pair,confirmed_peaks,
                                        destination/'input-eq-feedback',client,transition,monitor,calibration,spend,progress,
                                        move_input_position,retry_measurement=retry_measurement,required_ranges=proposed['valid_ranges_hz'],
                                        group_diagnostics=input_diagnostics if optimizer_diagnostic_options else None)
                                    selection=compare_rounds(comparison,next_result,config,positions=positions,groups=('all','left','right'))
                                    improved=selection['accepted'] and (not optimizer_diagnostic_options or next_result.get('diagnostics_verified'))
                                    report['input_eq_feedback'].append(dict(iteration=2,configuration_hash=next_pair[1][1]['configuration_hash'],
                                        accepted=bool(improved),result=next_result,decision=selection))
                                    if improved:
                                        comparison,pair,eq=next_result,next_pair,next_eq
                                        report['best_input_eq_iteration']=2
                                        atomic_json(destination/'best-measured.json',dict(candidate=pair[1][0],manifest=pair[1][1],iteration=2))
                                    report['input_eq_termination']='試行回数上限（初回を含む）' if improved else selection['reason']
                                else:
                                    report['input_eq_termination']='候補Bの安全余裕または固定基準Aの経路が変わるため再測定保留'
                            else:
                                report['input_eq_termination']=update.get('reason','残差収束')
                    else:
                        report['input_eq_termination']='初回試行完了' if initial_accepted else '初回候補不合格'
                    report['input_eq_comparison']=comparison
                    report['multipoint']=comparison
                    report['outputs']=deepcopy(report['initial_outputs'])
                    report['selected_filters']=empty
                    report['selected_firs']={}
                    report['selected_delays']={}
                    report['selected_crossovers']=crossover.selected_sections(config)
                    report['selected_trims_db']={r['id']:r['trim_db'] for r in rows if r.get('trim_db')}
                    report['selected_polarities']={r['id']:r['polarity'] for r in rows if r.get('polarity',1)!=1}
                    report['input_eq_diagnostics_verified']=comparison.get('diagnostics_verified',False)
                    eligible=(comparison['complete'] and comparison['accepted'] and
                              (not optimizer_diagnostic_options or report['input_eq_diagnostics_verified']))
                    report['input_eq_adoption_allowed']=bool(eligible)
                    if not eligible:
                        transition.restore(resume=False)
                        client.set_volume(original_volume)
                        report.update(complete=True,reason='入力EQ比較記録を保存・実測採用条件不足')
                        report['feedback_transaction']['state']='restored'
                        atomic_json(destination/'report.json',report)
                        atomic_json(destination/'resolution.json',dict(state='restored'))
                        atomic_json(destination/'progress.json',dict(stage='入力EQ比較終了・復元済み'))
                        return
                    report['feedback_transaction'].update(measured_path_id=pair[1][1]['configuration_hash'],
                        best_iteration=report['best_input_eq_iteration'])
                    candidate,manifest=parallel_input.playback(config,*combined.unity_playback(*pair[1]))
                    report['selected_input_eq']=eq
                    report['combined']=dict(complete=True,accepted=True,reason='全9経路の入力EQ比較合格')
                    manifest['settings_hash']=settings_hash
                    check_configuration(candidate)
                    atomic_json(destination/'candidate.json',candidate)
                    atomic_json(destination/'manifest.json',manifest)
                    transition.switch(candidate,'candidate_muted')
                    report.update(configuration_hash=fingerprint(json.loads(client.command('GetConfigJson'))),
                                  clipped_samples=client.command('GetClippedSamples'),complete=True)
                    report['feedback_transaction'].update(state='candidate_muted',candidate_id=manifest['configuration_hash'],
                        best_measured_candidate_id=manifest['configuration_hash'],accepted=True)
                    client.set_volume(original_volume)
                    atomic_json(destination/'report.json',report)
                    atomic_json(destination/'progress.json',dict(stage='入力EQ候補・実測確認済み（ミュート）'))
                    return
                require(prediction['selected'] is not None,'独立反復で改善する仮想候補がありません')
                candidate=prediction['modes'][prediction['selected']]
                from .measurement_model import _repeat
                for row in rows:
                    folder=model_source/'initial-positions'/positions[0]/f'ch{row["physical_channel"]}'
                    confirmed_peaks[row['id']]=min(float(_repeat(folder,index)[1]['output_peak_dbfs'])
                        for index in range(1,config['measurement']['repeats']+1))
                    require(-100<confirmed_peaks[row['id']]<=row['measurement_max_dbfs'],'仮想基準Aの出力レベル不正')
                report['timing']=dict(accepted=False,reason='共通時間基準の独立検証が必要')
                report['crossover']=dict(accepted=False,reason='共通位相品質が未検証のため既存設定を維持')
                individual_pass(destination,report['outputs'],design_advanced=False,virtual_trial=candidate)
                if independent:
                    require(best==candidate['filters'] and firs==candidate['firs'],
                            '4ch個別比較で不合格の補正があるため組み合わせを保留')
            else:
                individual_pass(destination, report['outputs'])
            require(any(row['frequency_hz'] for row in report['outputs']), '補正設計に使用できる実測帯域がありません')
            if not virtual_requested and options.get('timing') and len(rows)>1 and 'timing' not in report:
                delays, timing_report = measure_timing(config, rows, best, firs, confirmed_peaks, destination,
                    expected_capture, client, transition, monitor, spend, progress)
                report['timing'] = timing_report
                atomic_json(destination/'report.json',report)
            # Once a delay has passed its separate time-reference A/B/A2,
            # keep it in the fixed comparison A for final EQ design.
            verified_baseline_delays=dict(delays) if search is None and report.get('timing',{}).get('accepted') is True else {}
            joint_timing=bool(independent and candidate.get('timing_verification_required'))
            if joint_timing:
                from .four_branch import timed_config
                config=timed_config(config,candidate['polarities'])
                delays=dict(candidate['delays'])
                rows=output_plan(config)
                report['joint_timing']=dict(delays=delays,polarities=candidate['polarities'],verified=False)
            base_delays=dict(delays) if search is not None else verified_baseline_delays.copy()
            report['feedback_transaction']['baseline_delays_samples']=verified_baseline_delays
            if all_modes:
                # Every candidate is measured between the same A and A2 at every
                # position, with identical level and verified peak bounds.
                designs = {}
                empty = {row['id']: [] for row in rows}
                if any(best.values()) or delays or config != baseline_config:
                    designs['iir'] = (dict(best), {}, dict(delays))
                if firs and any(best.values()):
                    designs['hybrid'] = (dict(best), dict(firs), dict(delays))
                elif firs:
                    designs['fir'] = (empty, dict(firs), dict(delays))
                if virtual_requested:
                    kind='hybrid' if firs and any(best.values()) else 'fir' if firs else 'iir'
                    designs={kind:(dict(best),dict(firs),dict(delays))} if any(best.values()) or firs else {}
                if pure_firs:
                    designs['fir'] = (empty, dict(pure_firs), dict(delays))
                phase_mode_names = [kind] if joint_timing else []
                for phase, coefficients in phase_firs.items():
                    if set(coefficients)==set(empty):
                        extra_signal = len(positions)*group_count*group_sweep_cost*(len(phase_mode_names)+1)
                        extra_wall = len(positions)*group_count*config['measurement']['repeats']*(comparison_config['measurement']['duration_s']+15)*(len(phase_mode_names)+1)
                        if remaining>=final_group_cost+extra_signal and wall_remaining()>=final_group_wall+extra_wall:
                            name='fir_'+phase
                            designs[name]=(empty,dict(coefficients),dict(delays))
                            phase_mode_names.append(name)
                require(designs, '多点で検証できる補正候補がありません')
                native_paths = [protected_preview(baseline_config, expected_capture, hw['playback_device'],delays=verified_baseline_delays)]
                native_paths.extend(protected_preview(config, expected_capture, hw['playback_device'],
                    filters=filters, firs=coefficients, delays=alignment) for filters, coefficients, alignment in designs.values())
                native_paths = combined.match_playback_paths(native_paths)
                paths = verification_paths(config, rows)
                def comparison_peaks(point):
                    if not multipoint:
                        return confirmed_peaks
                    peaks=position_peaks(peaks_by_position,point,rows)
                    require(bool(peaks),'合成測定地点の個別確認ピーク不足')
                    return peaks
                captures = {kind: {} for kind in designs}
                report['multipoint'] = dict(complete=False, measured_positions=[], comparison_duration_s=comparison_config['measurement']['duration_s'])
                report['multipoint_modes'] = {kind: dict(complete=False, reason='測定待ち' if kind in designs else '安全・品質制約内の候補なし')
                                              for kind in ('iir','fir','hybrid',*phase_mode_names)}
                points_dir = destination/'positions'
                points_dir.mkdir()
                comparison_config = deepcopy(config)
                comparison_config['measurement']['duration_s'] = min(config['measurement']['duration_s'], multipoint_comparison_settings()['comparison_duration_s'])
                for position in positions:
                    if position != positions[0]:
                        wait_for_position(position, destination, transition, monitor, wait_monitor or monitor, revalidate)
                    point_dir = points_dir/position
                    point_dir.mkdir()
                    point_captures = {kind: {} for kind in designs}
                    measure_combined(comparison_config, rows, native_paths, best, comparison_peaks(position), point_dir,
                        client, transition, monitor, calibration, spend, progress, lambda _: None,
                        paths=paths, candidate_captures=point_captures, retry_measurement=retry_measurement)
                    for kind in designs:
                        captures[kind][position] = point_captures[kind]
                    report['multipoint']['measured_positions'].append(position)
                    atomic_json(destination/'report.json', report)
                for kind, (filters, coefficients, alignment) in designs.items():
                    try:
                        result = compare_positions(config, rows, paths, captures[kind], filters, coefficients,
                            advanced_changed=bool(alignment) or config != baseline_config)
                    except InsufficientBand as error:
                        result = dict(complete=False, accepted=False, reason=str(error))
                    except ValueError as error:
                        result = dict(complete=False, accepted=False, reason=str(error))
                    report['multipoint_modes'][kind] = result
                selection = rank_multipoint_modes(report['multipoint_modes'], config)
                report['multipoint_feedback'] = []
                measured_iterations={mode:1 for mode in designs}
                if selection['selected'] in designs:
                    initial_index=list(designs).index(selection['selected'])+1
                    atomic_json(destination/'best-measured.json',dict(candidate=native_paths[initial_index][0],
                        manifest=native_paths[initial_index][1],iteration=1,mode=selection['selected']))
                atomic_json(destination/'report.json',report)
                if virtual_requested and not joint_timing and hw['max_iterations']>1:
                    kind=next(iter(designs))
                    source=report['multipoint_modes'][kind]
                    from .feedback import repeat_budget
                    budget=repeat_budget(final_group_cost,final_group_wall,len(rows),final_sweep_cost,
                                         final_sweep_wall,diagnostic_costs,diagnostic_wall_costs)
                    report['feedback_transaction']['repeat_budget']=budget
                    if (not source.get('complete') or remaining<budget['signal_seconds']
                            or wall_remaining()<budget['wall_seconds']):
                        report['multipoint_feedback'].append(dict(iteration=1,accepted=False,reason='次候補の品質または測定時間余裕不足'))
                    else:
                        from .virtual_design import residual_feedback
                        transition.quiet_mute()
                        progress('実測残差による仮想モデル更新')
                        update=residual_feedback(model_source,config,settings_hash,report['outputs'],
                            dict(filters=designs[kind][0],firs=designs[kind][1]),destination/'virtual-feedback',
                            constraints=constraints,**({'independent':True,'coherent_source':coherent_source} if independent else {}))
                        updated=update.get('selected')
                        next_candidate=update['modes'][updated] if updated else None
                        if (next_candidate is not None and (remaining<budget['signal_seconds'] or
                                wall_remaining()<budget['wall_seconds'])):
                            report['multipoint_feedback'].append(dict(iteration=2,accepted=False,reason='残差設計後の測定時間不足'))
                        elif next_candidate and next_candidate.get('timing_verification_required'):
                            report['multipoint_feedback'].append(dict(iteration=1,accepted=False,reason='残差候補の遅延・極性は新たな時間検証が必要'))
                        elif (next_candidate is None or (next_candidate['filters']==designs[kind][0] and next_candidate['firs']==designs[kind][1])):
                            report['multipoint_feedback'].append(dict(iteration=1,accepted=False,reason='残差更新後の改善候補なし・収束',prediction=update))
                        else:
                            if position!=positions[0]:
                                position=positions[0]
                                wait_for_position(position,destination,transition,monitor,wait_monitor or monitor,revalidate)
                            folder=destination/'virtual-feedback'/'measurement'
                            folder.mkdir()
                            saved_best,saved_firs=dict(best),dict(firs)
                            best,firs={},{}
                            outputs=[]
                            individual_pass(folder,outputs,design_advanced=False,virtual_trial=next_candidate)
                            verified,verified_firs=dict(best),dict(firs)
                            best,firs=saved_best,saved_firs
                            from .feedback import total_filter_change
                            delta=total_filter_change(config,designs[kind][0],verified,designs[kind][1],verified_firs)
                            trial_pair=None
                            reason='残差候補の個別実測・診断・総変更幅の制約で見送り'
                            if ((any(verified.values()) or verified_firs) and max(delta.values(),default=0.)<=1.+1e-8
                                    and verified=={**empty,**next_candidate['filters']} and verified_firs==next_candidate['firs']):
                                trial_pair=combined.matched_playback(baseline_config,expected_capture,hw['playback_device'],
                                    verified,verified_firs,designs[kind][2],candidate_config=config,baseline_delays=verified_baseline_delays)
                                trial_pair=fixed_repeat_paths(comparison_config,rows,paths,source,trial_pair,
                                    native_paths[0][1]['common_safety_db'],comparison_peaks)
                                reason='固定基準Aを維持できないため合成再測定を見送り'
                            if trial_pair is not None:
                                feedback_captures={}
                                for position in positions:
                                    if position!=positions[0]:
                                        wait_for_position(position,destination,transition,monitor,wait_monitor or monitor,revalidate)
                                    point_dir=folder/position
                                    point_dir.mkdir()
                                    feedback_captures[position]={}
                                    measure_combined(comparison_config,rows,trial_pair,verified,comparison_peaks(position),point_dir,
                                        client,transition,monitor,calibration,spend,progress,lambda _:None,
                                        paths=paths,captured_groups=feedback_captures[position],retry_measurement=retry_measurement)
                                try:
                                    trial_result=compare_positions(config,rows,paths,feedback_captures,verified,verified_firs)
                                except ValueError as error:
                                    trial_result=dict(complete=False,accepted=False,reason=str(error))
                                from .feedback import compare_rounds
                                rank=compare_rounds(source,trial_result,config,positions=positions,groups=[name for name,_ in paths])
                                improved=rank['accepted']
                                report['multipoint_feedback'].append(dict(iteration=2,accepted=improved,reason=rank['reason'],decision=rank,
                                    prediction=update,individual_outputs=outputs,result=trial_result))
                                if improved:
                                    actual='hybrid' if verified_firs and any(verified.values()) else 'fir' if verified_firs else 'iir'
                                    designs={actual:(verified,verified_firs,designs[kind][2])}
                                    measured_iterations[actual]=2
                                    report['outputs']=outputs
                                    native_paths=trial_pair
                                    report['multipoint_modes'][actual]=trial_result
                                    if actual!=kind:
                                        report['multipoint_modes'][kind].update(accepted=False,reason='実測残差更新候補を採用')
                                    selection=rank_multipoint_modes(report['multipoint_modes'],config)
                                    atomic_json(destination/'best-measured.json',dict(candidate=trial_pair[1][0],
                                        manifest=trial_pair[1][1],iteration=2,mode=actual))
                            else:
                                report['multipoint_feedback'].append(dict(iteration=2,accepted=False,reason=reason))
                    atomic_json(destination/'report.json',report)
                if 'iir' in designs and len(rows)>1 and manual_filters is None and not virtual_requested:
                    for iteration in range(2,min(hw['max_iterations'],2)+1):
                        source = report['multipoint_modes']['iir']
                        if not source.get('complete'):
                            break
                        # Reserve a full individual A/B/A2 and a new all-position
                        # joint A/B/A2 before allowing another design to emit sound.
                        feedback_group_cost = len(positions)*group_count*(3*group_sweep_cost+hw['signal_seconds']*config['measurement']['level_search']['max_attempts'])
                        feedback_signal_cost = feedback_group_cost+len(rows)*3*final_sweep_cost+2*sum(diagnostic_costs.values())
                        feedback_wall_cost = len(positions)*group_count*(3*config['measurement']['repeats']*(comparison_config['measurement']['duration_s']+15)+8)+len(rows)*3*final_sweep_wall+2*sum(diagnostic_wall_costs.values())
                        report['feedback_transaction']['repeat_budget']=dict(signal_seconds=feedback_signal_cost,
                            wall_seconds=feedback_wall_cost)
                        if remaining < feedback_signal_cost or wall_remaining() < feedback_wall_cost:
                            report['multipoint_feedback'].append(dict(iteration=iteration, accepted=False, reason='次の全位置検証に必要な時間余裕不足'))
                            break
                        try:
                            joint_filters, prediction = combined.design_balanced_peq(config, rows, report['outputs'],
                                designs['iir'][0], multipoint_mean_groups(source['points']))
                        except ValueError as error:
                            report['multipoint_feedback'].append(dict(iteration=iteration, accepted=False, reason=str(error)))
                            break
                        from .feedback import total_filter_change
                        prediction['filter_change_max_db']=total_filter_change(config,designs['iir'][0],joint_filters)
                        if max(prediction['filter_change_max_db'].values(),default=0.)>1.+1e-8:
                            report['multipoint_feedback'].append(dict(iteration=iteration,accepted=False,reason='総補正変更幅が1 dBを超過',prediction=prediction))
                            break
                        if joint_filters == designs['iir'][0] or not any(joint_filters.values()):
                            report['multipoint_feedback'].append(dict(iteration=iteration, accepted=False, reason='全位置の残差改善候補なし・収束'))
                            break
                        iteration_dir = destination/('multipoint-feedback-'+str(iteration))
                        iteration_dir.mkdir()
                        if position != positions[0]:
                            position = positions[0]
                            wait_for_position(position, destination, transition, monitor, wait_monitor or monitor, revalidate)
                        saved_best, saved_firs, saved_pure = dict(best), dict(firs), dict(pure_firs)
                        individual_dir = iteration_dir/'individual'
                        individual_dir.mkdir()
                        outputs = []
                        individual_pass(individual_dir, outputs, manual_override=joint_filters, design_advanced=False)
                        verified = dict(best)
                        best, firs, pure_firs = saved_best, saved_firs, saved_pure
                        if not any(verified.values()) or verified == designs['iir'][0] or verified != joint_filters:
                            report['multipoint_feedback'].append(dict(iteration=iteration, accepted=False, reason='個別候補の実測・診断制約で見送り'))
                            break
                        trial_pair = combined.matched_playback(baseline_config, expected_capture, hw['playback_device'],
                            verified, delays=delays, candidate_config=config,baseline_delays=verified_baseline_delays)
                        trial_pair=fixed_repeat_paths(comparison_config,rows,paths,source,trial_pair,
                            native_paths[0][1]['common_safety_db'],comparison_peaks)
                        if trial_pair is None:
                            report['multipoint_feedback'].append(dict(iteration=iteration,accepted=False,
                                reason='固定基準Aを維持できないため合成再測定を見送り'))
                            break
                        feedback_captures = {}
                        for position in positions:
                            if position != positions[0]:
                                wait_for_position(position, destination, transition, monitor, wait_monitor or monitor, revalidate)
                            point_dir = iteration_dir/position
                            point_dir.mkdir()
                            feedback_captures[position] = {}
                            measure_combined(comparison_config, rows, trial_pair, verified, comparison_peaks(position), point_dir,
                                client, transition, monitor, calibration, spend, progress, lambda _: None,
                                paths=paths, captured_groups=feedback_captures[position], retry_measurement=retry_measurement)
                        try:
                            trial_result = compare_positions(config, rows, paths, feedback_captures, verified, {},
                                advanced_changed=bool(delays) or config != baseline_config)
                        except ValueError as error:
                            report['multipoint_feedback'].append(dict(iteration=iteration, accepted=False, reason=str(error)))
                            break
                        from .feedback import compare_rounds
                        feedback_rank=compare_rounds(source,trial_result,config,positions=positions,groups=[name for name,_ in paths])
                        improved=feedback_rank['accepted']
                        report['multipoint_feedback'].append(dict(iteration=iteration, accepted=improved,
                            reason=feedback_rank['reason'], decision=feedback_rank, prediction=prediction, individual_outputs=outputs, result=trial_result))
                        if not improved:
                            break
                        designs['iir'] = (verified, {}, dict(delays))
                        measured_iterations['iir']=iteration
                        report['outputs']=outputs
                        native_paths = list(native_paths)
                        native_paths[list(designs).index('iir')+1] = trial_pair[1]
                        report['multipoint_modes']['iir'] = trial_result
                        selection = rank_multipoint_modes(report['multipoint_modes'], config)
                        if selection['selected']=='iir':
                            atomic_json(destination/'best-measured.json',dict(candidate=trial_pair[1][0],
                                manifest=trial_pair[1][1],iteration=iteration,mode='iir'))
                        atomic_json(destination/'report.json', report)
                while selection['selected'] in phase_mode_names:
                    kind = selection['selected']
                    filters, coefficients, alignment = designs[kind]
                    timing_cost=max(1,len(rows)-1)*hw['advanced']['timing_repeats']*12
                    if remaining < timing_cost or wall_remaining() < timing_cost+20:
                        verification = dict(reference_verified=False,reason='最終時間基準再測定の余裕不足')
                    else:
                        if multipoint and position != positions[0]:
                            position=positions[0]
                            wait_for_position(position,destination,transition,monitor,wait_monitor or monitor,revalidate)
                        folder=destination/('verification-'+kind)
                        folder.mkdir()
                        _, verification=measure_timing(config,rows,filters,coefficients,confirmed_peaks,folder,
                            expected_capture,client,transition,monitor,spend,progress,
                            initial_delays=alignment,reference_only=True)
                    timing_ok=verification.get('reference_verified') and max(abs(value) for value in verification['before'].values())<=hw['advanced']['timing_repeat_ms']*FS/1000
                    report['multipoint_modes'][kind]['timing_verification']=verification
                    if timing_ok:
                        if joint_timing:
                            report['joint_timing']['verified']=True
                        break
                    report['multipoint_modes'][kind].update(accepted=False,reason='最終共通時間基準の品質・時間差制約不足')
                    selection=rank_multipoint_modes(report['multipoint_modes'],config)
                report['filter_comparison'] = selection
                history=report['multipoint_feedback']
                best_path=destination/'best-measured.json'
                chosen=selection['selected']
                if chosen in designs:
                    winner=native_paths[list(designs).index(chosen)+1]
                    atomic_json(best_path,dict(candidate=winner[0],manifest=winner[1],
                        mode=chosen,iteration=measured_iterations[chosen]))
                elif best_path.is_file():
                    atomic_json(best_path,dict(mode='baseline',iteration=None,reason=selection['reason']))
                report['feedback_transaction'].update(
                    best_iteration=measured_iterations.get(chosen),
                    termination=history[-1]['reason'] if history else selection['reason'])
                if selection['selected']=='baseline':
                    report['multipoint'].update(complete=True,accepted=False,reason=selection['reason'])
                    atomic_json(destination/'multipoint-rejected.json',dict(outputs=len(rows)))
                atomic_json(destination/'report.json', report)
                require(selection['selected'] != 'baseline', selection['reason'])
                kind = selection['selected']
                report['multipoint'] = report['multipoint_modes'][kind]
                report['multipoint']['comparison_duration_s'] = comparison_config['measurement']['duration_s']
                if len(rows)>1:
                    report['combined'] = dict(report['multipoint']['points'][0], complete=True,
                        reason='全測定位置で選択方式の改善を確認')
                best, firs, delays = designs[kind]
                candidate, manifest = native_paths[list(designs).index(kind)+1]
            elif multipoint:
                advanced_changed = bool(delays) or config != baseline_config
                require(any(best.values()) or bool(firs) or advanced_changed, '多点測定で検証する補正候補がありません')
                playback_pair = combined.matched_playback(baseline_config, expected_capture, hw['playback_device'], best, firs,
                    delays, candidate_config=config,baseline_delays=verified_baseline_delays)
                paths = verification_paths(config, rows)
                recordings = {}

                report['multipoint'] = dict(complete=False, measured_positions=[])
                points_dir = destination/'positions'
                points_dir.mkdir()
                for position in positions:
                    if position != positions[0]:
                        wait_for_position(position, destination, transition, monitor, wait_monitor or monitor, revalidate)
                    point_dir = points_dir/position
                    point_dir.mkdir()
                    recordings[position] = {}
                    measure_combined(config, rows, playback_pair, best, confirmed_peaks, point_dir,
                                     client, transition, monitor, calibration, spend, progress, lambda _: None,
                                     paths=paths, captured_groups=recordings[position], retry_measurement=retry_measurement)
                    report['multipoint']['measured_positions'].append(position)
                    atomic_json(destination/'report.json', report)
                report['multipoint'] = compare_positions(config, rows, paths, recordings, best, firs, advanced_changed=advanced_changed)
                atomic_json(destination/'report.json', report)
                if not report['multipoint']['accepted']:
                    atomic_json(destination/'multipoint-rejected.json', dict(outputs=len(rows)))
                require(report['multipoint']['accepted'], report['multipoint']['reason'])
                if len(rows) > 1:
                    report['combined'] = dict(report['multipoint']['points'][0], complete=True,
                                              reason='全測定位置で合成応答の改善を確認')
                candidate, manifest = playback_pair[1]
            elif len(rows) > 1 and hw.get('combined_measurement_groups'):
                resume_groups = None
                comparison_destination = destination
                if resume_from and prior_report.get('complete') is True and prior_report.get('combined', {}).get('accepted') is False:
                    # The completed rejected comparison is an independent design reference.
                    previous_filters = prior_report.get('balanced_design', {}).get('filters', best)
                    best, design = combined.design_balanced_peq(config, rows, report['outputs'], previous_filters,
                                                                 prior_report['combined']['groups'])
                    report['balanced_design'] = dict(design, source=resume_from, filters=best)
                    atomic_json(destination/'report.json', report)
                    require(any(best.values()), '左右バランス改善候補なし')
                    firs, delays = {}, {}
                elif resume_from and prior_report.get('advanced_combined', {}).get('complete') is True and prior_report['advanced_combined'].get('accepted') is False:
                    # The first comparison was completed and rejected. Resume the already
                    # selected IIR fallback, keeping completed path comparisons verbatim.
                    archive = RUNS_DIR/'hat_measurement'/resume_from/'iir-fallback'
                    if archive.is_dir() and not prior_report.get('combined', {}).get('complete'):
                        report['advanced_combined'] = prior_report['advanced_combined']
                        firs, delays = {}, {}
                        comparison_destination = destination/'iir-fallback'
                        comparison_destination.mkdir()
                        resume_groups = {group['id']: (archive/('combined-'+group['id']), group)
                                         for group in prior_report['combined']['groups'] if group.get('baseline_drift_db') is not None}
                final_baseline = baseline_config if search is not None else config
                cross_changed = final_baseline != config
                if (manual_filters is not None and not cross_changed
                        and not firs and not delays and manual_filters != best):
                    # Verify the exact requested cut-only candidate as a temporary
                    # A/B/A2 comparison even when individual quality/benefit gates
                    # rejected one or more of its outputs. Never promote it.
                    exact_pair = combined.matched_playback(final_baseline, expected_capture,
                        hw['playback_device'], manual_filters, candidate_config=config,baseline_delays=verified_baseline_delays)
                    def record_exact(groups):
                        report['manual_full_comparison'] = dict(filters=manual_filters, groups=groups,
                            complete=False, eligible_for_adoption=False)
                        atomic_json(destination/'report.json', report)
                    groups = measure_combined(config, rows, exact_pair, manual_filters, confirmed_peaks,
                        comparison_destination, client, transition, monitor, calibration, spend, progress,
                        record_exact, retry_measurement=retry_measurement)
                    complete = all(group.get('baseline_drift_db') is not None for group in groups)
                    report['manual_full_comparison'] = dict(filters=manual_filters,groups=groups,
                        complete=complete,eligible_for_adoption=False,reason='個別候補の採用基準未達・指定構成の合成応答を試験')
                    report['complete'] = complete
                    transition.restore(resume=False)
                    report['feedback_transaction']['state']='restored'
                    client.set_volume(original_volume)
                    atomic_json(destination/'report.json',report)
                    atomic_json(destination/'resolution.json',dict(state='restored'))
                    (RUNS_DIR/'hat_measurement'/'active.json').unlink(missing_ok=True)
                    atomic_json(destination/'progress.json',dict(stage='指定候補比較終了・元の構成へ復元',position=position))
                    return
                playback_pair = combined.matched_playback(final_baseline, expected_capture, hw['playback_device'],
                    best, firs, delays, candidate_config=config,baseline_delays=verified_baseline_delays)
                def record(groups):
                    report['combined'] = dict(groups=groups, complete=False)
                    atomic_json(destination/'report.json', report)
                groups = measure_combined(config, rows, playback_pair, best, confirmed_peaks, comparison_destination,
                                          client, transition, monitor, calibration, spend, progress, record, firs, delays,
                                          retry_measurement=retry_measurement, resume_groups=resume_groups, crossover_changed=cross_changed)
                if any(group['baseline_drift_db'] is None for group in groups):
                    report['combined'] = dict(groups=groups, complete=False, accepted=False,
                                              reason='合成比較の有効帯域不足・個別検証結果を保存')
                    atomic_json(destination/'report.json', report)
                    raise InsufficientBand('合成比較の有効帯域不足・個別検証結果を保存')
                # A drifting reference invalidates the whole comparison.
                require(all(group['baseline_drift_db'] is None or group['baseline_drift_db'] <= config['quality']['baseline_rms_db'] for group in groups),
                        '合成測定の基準再現性不足')
                balance = combined.stereo_balance(groups, config)
                require(balance is None or balance['baseline_drift_db'] <= config['quality']['baseline_rms_db'],
                        '左右差の基準再現性不足')
                accepted = combined.accept_groups(groups, config,required_groups=[name for name,_ in verification_paths(config,rows)])
                report['combined'] = dict(groups=groups, complete=True, accepted=accepted,
                                          stereo_balance=balance,
                                          reason='合成応答改善基準達成' if accepted else '合成改善不足・基準Aを維持')
                if (not accepted or (options.get('compare_filters') and remaining>=final_group_cost)) and (firs or (delays and search is None)) and any(best.values()) and (search is None or remaining>=final_group_cost) and (not optimizer_diagnostic_options or wall_remaining()>=final_group_wall):
                    report['advanced_combined']=report['combined']
                    advanced_pair, advanced_firs, advanced_delays, advanced_accepted = playback_pair, dict(firs), dict(delays), accepted
                    fallback=destination/'iir-fallback';fallback.mkdir()
                    playback_pair=combined.matched_playback(final_baseline,expected_capture,hw['playback_device'],best,delays=base_delays,candidate_config=config,baseline_delays=verified_baseline_delays)
                    groups=measure_combined(config,rows,playback_pair,best,confirmed_peaks,fallback,
                        client,transition,monitor,calibration,spend,progress,record,delays=base_delays,retry_measurement=retry_measurement,crossover_changed=cross_changed)
                    quality_ok=all(group['baseline_drift_db'] is not None and group['baseline_drift_db']<=config['quality']['baseline_rms_db'] for group in groups)
                    balance=combined.stereo_balance(groups,config)
                    quality_ok=quality_ok and (balance is None or balance['baseline_drift_db']<=config['quality']['baseline_rms_db'])
                    if not quality_ok and not (options.get('compare_filters') and advanced_accepted):
                        report['combined'] = dict(groups=groups, complete=False, accepted=False,
                                                  reason='IIR比較の品質不足・個別検証結果を保存')
                        atomic_json(destination/'report.json', report)
                        raise InsufficientBand('合成比較の有効帯域不足・個別検証結果を保存')
                    accepted=quality_ok and combined.accept_groups(groups,config,required_groups=[name for name,_ in verification_paths(config,rows)])
                    report['combined']=dict(groups=groups,complete=True,accepted=accepted,stereo_balance=balance,
                        reason='IIR候補の合成実測合格' if accepted else 'IIR候補の改善・品質不足')
                    firs={};delays=dict(base_delays)
                    if options.get('compare_filters'):
                        report['iir_combined'] = report['combined']
                        preference = combined.compare_design_results(report['advanced_combined'],report['iir_combined'],config)
                        report['filter_comparison'] = preference
                        if advanced_accepted and (not accepted or preference['selected']=='hybrid'):
                            report['combined'] = report['advanced_combined']
                            playback_pair,firs,delays,accepted=advanced_pair,advanced_firs,advanced_delays,advanced_accepted
                if options.get('compare_filters') and pure_firs and remaining>=final_group_cost and (not optimizer_diagnostic_options or wall_remaining()>=final_group_wall):
                    empty = {row['id']:[] for row in rows}
                    pure_pair = combined.matched_playback(final_baseline,expected_capture,hw['playback_device'],empty,pure_firs,
                        delays=base_delays,candidate_config=config,baseline_delays=verified_baseline_delays)
                    pure_folder=destination/'pure-fir-comparison'
                    pure_folder.mkdir()
                    pure_groups=measure_combined(config,rows,pure_pair,empty,confirmed_peaks,pure_folder,
                        client,transition,monitor,calibration,spend,progress,lambda _:None,
                        firs=pure_firs,delays=base_delays,retry_measurement=retry_measurement,crossover_changed=cross_changed)
                    for group in pure_groups:
                        mask=np.isin(core.GRID,group['frequency_hz'])
                        for output in group['outputs']:
                            if output in pure_firs and not np.all(mask[np.abs(advanced.fir_response(pure_firs[output]))>hw['advanced']['fir_outside_tolerance_db']]):
                                group.update(accepted=False,centers_verified=False,reason='FIR補正帯域の合成測定品質不足')
                    pure_accepted=combined.accept_groups(pure_groups,config,required_groups=[name for name,_ in verification_paths(config,rows)])
                    pure_report=dict(groups=pure_groups,complete=True,accepted=pure_accepted,
                        stereo_balance=combined.stereo_balance(pure_groups,config),
                        reason='FIR単独合成実測合格' if pure_accepted else 'FIR単独合成実測不足')
                    report['pure_fir_combined']=pure_report
                    preference=combined.compare_design_results(pure_report,report['combined'],config)
                    report['pure_fir_comparison']=dict(preference,selected='fir' if preference['selected']=='hybrid' else 'previous' if preference['selected']=='iir' else 'baseline')
                    if pure_accepted and (not accepted or preference['selected']=='hybrid'):
                        playback_pair,best,firs,delays,accepted=pure_pair,empty,pure_firs,dict(base_delays),True
                        report['combined']=pure_report
                if hw['max_iterations']>1 and not firs and any(best.values()) and not manual_filters and not options.get('diagnostic_optimization') and remaining>=final_group_cost and wall_remaining()>=final_group_wall:
                    groups=report['combined']['groups']
                    if all(g.get('baseline_drift_db') is not None for g in groups):
                        try:
                            joint_filters, predicted = combined.design_balanced_peq(config,rows,report['outputs'],best,groups)
                        except ValueError:
                            joint_filters={};predicted={}
                        from .feedback import total_filter_change
                        change=total_filter_change(config,best,joint_filters)
                        if isinstance(predicted,dict):
                            predicted['filter_change_max_db']=change
                        if any(joint_filters.values()) and joint_filters!=best and max(change.values(),default=0.)<=1.+1e-8:
                            old_report=report['combined']
                            joint_folder=destination/'joint-residual'
                            joint_folder.mkdir()
                            joint_pair=combined.matched_playback(final_baseline,expected_capture,hw['playback_device'],joint_filters,
                                delays=base_delays,candidate_config=config,baseline_delays=verified_baseline_delays)
                            joint_groups=measure_combined(config,rows,joint_pair,joint_filters,confirmed_peaks,joint_folder,
                                client,transition,monitor,calibration,spend,progress,lambda _:None,
                                delays=base_delays,retry_measurement=retry_measurement,crossover_changed=cross_changed)
                            joint_accepted=combined.accept_groups(joint_groups,config,required_groups=[name for name,_ in verification_paths(config,rows)])
                            from .feedback import compare_rounds
                            comparison=compare_rounds(dict(complete=True,accepted=accepted,points=[dict(position=position,groups=old_report['groups'])]),
                                dict(complete=True,accepted=joint_accepted,points=[dict(position=position,groups=joint_groups)]),config)
                            joint_accepted=comparison['accepted']
                            report['joint_residual']=dict(prediction=predicted,groups=joint_groups,accepted=joint_accepted,decision=comparison)
                            if joint_accepted:
                                playback_pair,best,delays,accepted=joint_pair,joint_filters,dict(base_delays),True
                                report['combined']=dict(groups=joint_groups,complete=True,accepted=True,
                                    stereo_balance=combined.stereo_balance(joint_groups,config),reason='左右共同残差補正の再測定合格')
                if options.get('compare_filters') and 'filter_comparison' not in report:
                    report['filter_comparison']=dict(selected='hybrid' if firs and best and any(best.values()) else 'fir' if firs else 'iir',
                        reason='追加方式候補なし、または測定時間上限内の再比較余裕不足')
                candidate, manifest = playback_pair[1 if accepted else 0]
                if not accepted:
                    best = {row['id']: [] for row in rows}
                    firs = {}
                    delays = {}
                    config = final_baseline
                    rows = output_plan(config)
            else:
                candidate, manifest = protected_preview(config, expected_capture, hw['playback_device'], filters=best, firs=firs, delays=delays)
            measured_points=report.get('multipoint',{}).get('points')
            if not measured_points and report.get('combined',{}).get('groups'):
                measured_points=[dict(groups=report['combined']['groups'])]
            if measured_points:
                report['target_search']=search_target_curves(config,measured_points)
            if all_modes and report['feedback_transaction'].get('best_iteration'):
                report['feedback_transaction']['measured_path_id']=manifest['configuration_hash']
            candidate, manifest = parallel_input.playback(config,*combined.unity_playback(candidate, manifest))
            report['playback_gain_mode'] = manifest['playback_gain_mode']
            report['selected_filters'] = best
            report['selected_firs'] = firs
            report['selected_delays'] = delays
            report['selected_crossovers'] = crossover.selected_sections(config)
            report['selected_trims_db'] = {r['id']:r['trim_db'] for r in rows if r.get('trim_db')}
            report['selected_polarities'] = {r['id']:r['polarity'] for r in rows if r.get('polarity',1)!=1}
            manifest['settings_hash'] = settings_hash
            has_candidate=bool(any(best.values()) or firs or delays or config!=baseline_config)
            final_comparison=report.get('multipoint') if multipoint else report.get('combined')
            measured_accepted=bool(final_comparison.get('accepted')) if final_comparison else (
                has_candidate and all(row.get('accepted') or row.get('fir_trial',{}).get('accepted') for row in report['outputs']
                                      if best.get(row['id']) or row['id'] in firs))
            if not has_candidate or not measured_accepted:
                transition.restore(resume=False)
                client.set_volume(original_volume)
                report['feedback_transaction'].update(state='restored',accepted=False)
                report['complete']=True
                atomic_json(destination/'report.json',report)
                atomic_json(destination/'resolution.json',dict(state='restored'))
                atomic_json(destination/'feedback-rejected.json',dict(outputs=len(rows),created_date=date.today().isoformat()))
                atomic_json(destination/'progress.json',dict(stage='改善候補なし・開始前の構成へ復元済み'))
                return
            for output, coefficients in firs.items():
                row=next(row for row in rows if row['id']==output)
                wavfile.write(destination/f'fir-out{row["physical_channel"]}-{date.today().isoformat()}.wav',FS,np.asarray(coefficients,dtype=np.float32))
            check_configuration(candidate)
            atomic_json(destination/f'filters-{date.today().isoformat()}.json', best)
            atomic_json(destination/f'design-{date.today().isoformat()}.json',dict(settings_hash=settings_hash,
                crossovers=report['selected_crossovers'],peq=best,firs=firs,delay_samples=delays,
                trim_db=report['selected_trims_db'],polarity=report['selected_polarities'],
                configuration_hash=manifest['configuration_hash']))
            atomic_json(destination/'candidate.json', candidate)
            atomic_json(destination/'manifest.json', manifest)
            # Leave the verified candidate installed but muted pending normal playback approval.
            transition.switch(candidate, 'candidate_muted')
            report['configuration_hash'] = fingerprint(json.loads(client.command('GetConfigJson')))
            report['clipped_samples'] = client.command('GetClippedSamples')
            client.set_volume(original_volume)
            report['complete'] = True
            report['feedback_transaction'].update(state='candidate_muted',candidate_id=manifest['configuration_hash'],
                best_measured_candidate_id=manifest['configuration_hash'],accepted=True)
            atomic_json(destination/'report.json', report)
            atomic_json(destination/'progress.json', dict(stage='完了・候補適用済み（ミュート）'))
        except BaseException as error:
            # Restoration must precede every fallible disk operation, including
            # error logging if the original interruption was ENOSPC.
            try:
                client.set_mute(True)
                if transition is not None:
                    transition.restore(resume=False)
                if original_volume is not None:
                    client.set_volume(original_volume)
                report['feedback_transaction']['state']='restored'
            except BaseException:
                report['feedback_transaction']['state']='restore_failed'
                raise
            finally:
                try:
                    atomic_json(destination/'failure.json',dict(reason=str(error),state=report['feedback_transaction']['state']))
                    atomic_json(destination/'report.json',report)
                except OSError:
                    pass
            raise
        finally:
            try:
                client.set_mute(True)
            finally:
                client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--monitor-fd', type=int, required=True)
    args = parser.parse_args()
    require(args.destination.resolve().parent == (RUNS_DIR/'hat_measurement').resolve(), '保存先不正')
    approval = json.loads((args.destination/'conditions.json').read_text())
    config = load()
    require(approval['settings_hash'] == fingerprint(config), '承認後の設定変更')
    approved_options=approval.get('options',{})
    require(not approved_options.get('virtual_design') or approved_options.get('measurement_only')
            or approved_options.get('diagnostic_optimization') is True,
            '自動補正の実測採否にはTHD・音量別周波数特性の検証が必要です')
    hw = config['hat_workflow']
    require(approval.get('options',{}).get('diagnostic_request') is not None or not hw.get('combined_measurement_groups') or len(output_plan(config)) == 1
            or approval.get('combined_confirmed') is True, '複数出力の合成測定承認が必要です')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('停止要求')))
    with socket.socket(fileno=args.monitor_fd) as connection:
        monitor = Monitor(connection, hw['monitor_timeout_s'], measurement_budget(config, approval.get('options',{}))['max_job_seconds'])
        run(config, args.destination, monitor, options=approval.get('options'),
            wait_monitor=lambda: monitor(allow_stale=True), current_settings=load, resume_from=approval.get('resume_from'))


if __name__ == '__main__':
    main()
