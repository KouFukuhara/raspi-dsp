"""Attended USB test-rig level check through the existing CamillaDSP pipeline."""
import argparse
import fcntl
import hashlib
from datetime import datetime
import json
import os
import shutil
import signal as os_signal
import subprocess
import tempfile
import threading
import time
import wave

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .camilla_readonly import Camilla
from .level_search import search_level
from .model import atomic_json, band, number
from .numerics import core
from .paths import CONFIG_DIR, RUNS_DIR

FS = 48000


def probe_match(obs, reference, length, trim=0):
    corr=signal.fftconvolve(obs,reference[::-1],mode='valid')
    # FFT roundoff in silent windows must never produce correlation > 1.
    power=np.r_[0.,np.cumsum(np.square(obs,dtype=float))]
    energy=power[len(reference):]-power[:-len(reference)]
    denom=np.sqrt(np.maximum(energy,0.)*np.dot(reference,reference))
    norm=np.divide(abs(corr),denom,out=np.zeros_like(denom),
                   where=(energy>max(1e-30,power[-1]*1e-12)) & (denom>0))
    np.minimum(norm,1.,out=norm)
    match=int(np.argmax(norm))
    post=norm[max(0,match-trim)+length+int(.15*FS):]
    return match,float(norm[match]),float(np.max(post)) if len(post) else 1.


def bass_identity(recording, ref, index, lo, hi):
    """Secondary channel identity test only. Never edit the recording or its SNR."""
    if not (lo<=40 and 140<=hi<=200):
        return None
    sos=signal.butter(4,[40,140],btype='bandpass',fs=FS,output='sos')
    match,corr,bg=probe_match(signal.sosfiltfilt(sos,recording),
                              signal.sosfiltfilt(sos,ref),len(ref))
    return dict(band_hz=[40,140],correlation=corr,background_correlation=bg,
                offset_delta_samples=match-index,
                confirmed=bool(corr>=.12 and corr>=2*bg and abs(match-index)<=round(.002*FS)))


def quiet_tail(recording, end, lo, hi):
    start=end+round(1.2*FS)
    width=FS//2
    blocks=(len(recording)-start)//width
    if blocks<3:
        return []
    sos=signal.butter(4,[lo,hi],btype='bandpass',fs=FS,output='sos')
    filtered=signal.sosfiltfilt(sos,recording)
    return [float(core.db(core.rms(filtered[i:i+width])))
            for i in range(start+(blocks-3)*width,start+blocks*width,width)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(data):
    b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 2, 3).astype(np.int32)
    value = b[:,:,0] | b[:,:,1] << 8 | b[:,:,2] << 16
    return ((value ^ 0x800000) - 0x800000)/8388608.


class UsbProbe:
    """Exclusive test input; no changes to the running DSP or its configuration."""
    def __init__(self, config, destination, channel, monitor=lambda: None):
        self.config = config
        self.destination = destination
        self.channel = channel
        self.input_channel = channel
        self.output_channels = 2
        self.measurement_min_hz = 100
        self.attempt = 0
        self._maximum_input = None
        self.monitor = monitor
        self.cam = Camilla()
        try:
            self.initial_clips = self.cam.command('GetClippedSamples')
            self.live_config = self.cam.command('GetConfigJson')
            self.firs = self.check_config()
            self.check_state()
        except BaseException:
            self.cam.close()
            raise

    @property
    def cap(self):
        return self.config['output_limit_dbfs']

    def check_config(self):
        config = json.loads(self.live_config)
        devices = config['devices']
        require(config['title'] == self.config['dsp_title'], 'DSP構成が異なる')
        require(devices['samplerate'] == FS and devices['capture']['device'] == self.config['dsp_capture_device']
                and devices['playback']['device'] == self.config['dsp_output_device']
                and devices['capture']['channels'] == devices['playback']['channels'] == 2
                and devices['capture']['format'] == devices['playback']['format'] == 'S32_LE'
                and devices.get('resampler') is None, '想定した2ch音声経路ではない')
        expected = [([0,1], ['safety_gain'])]
        fir_enabled = self.config.get('dsp_fir_enabled', True)
        require(type(fir_enabled) is bool, '基準FIR設定不正')
        if fir_enabled:
            expected.extend([([0], ['room_fir_left']), ([1], ['room_fir_right'])])
        pipeline = config['pipeline']
        require(len(pipeline) == len(expected) and all(
            step['type'] == 'Filter' and not step.get('bypassed') and (step['channels'], step['names']) == pair
            for step, pair in zip(pipeline, expected)), 'DSPフィルター経路変更')
        gain = config['filters']['safety_gain']
        params = gain['parameters']
        require(gain['type'] == 'Gain' and params['gain'] == -6 and not params.get('mute')
                and not params.get('inverted') and params.get('scale') in (None, 'dB'), 'DSPゲイン変更')
        if not fir_enabled:
            require(set(config['filters']) == {'safety_gain'}, '基準構成に意図しないフィルターがあります')
            return [np.array([10**(-6/20)]) for _ in range(2)]
        firs = []
        for name in ('room_fir_left', 'room_fir_right'):
            filt = config['filters'][name]
            params = filt['parameters']
            require(filt['type'] == 'Conv' and params['type'] == 'Wav' and params['channel'] == 0, 'FIR構成変更')
            rate, h = wavfile.read(params['filename'])
            require(rate == FS and h.ndim == 1 and np.issubdtype(h.dtype, np.floating)
                    and np.isfinite(h).all() and np.any(h), 'FIR係数不正')
            firs.append(h.astype(float)*10**(-6/20))
        return firs

    def route_fingerprint(self):
        """Bind saved measurements to the verified configuration and FIR contents."""
        digest = hashlib.sha256(self.live_config.encode())
        for coefficients in self.firs:
            digest.update(np.asarray(coefficients, dtype='<f8').tobytes())
        return digest.hexdigest()

    def check_state(self, playing=False):
        self.monitor()
        require(self.cam.command('GetState') == 'Running', 'DSP停止')
        require(self.cam.command('GetVolume') == 0 and self.cam.command('GetMute') is False, 'DSP音量・ミュート変更')
        require(self.cam.command('GetClippedSamples') == self.initial_clips, 'DSPクリップ')
        peaks = self.cam.command('GetPlaybackSignalPeak')
        require(len(peaks) == self.output_channels and np.isfinite(peaks).all(), 'DSPメーター異常')
        require(max(peaks) <= self.cap if playing else max(peaks) < -100, '出力上限超過または他の音源が稼働中')
        return peaks

    def check_unchanged(self):
        require(self.cam.command('GetConfigJson') == self.live_config, 'DSP構成変更')
        self.check_state()

    def max_input(self):
        # The exact protected level-test and measurement signals are known.
        # Bound both at full scale; each actual waveform is checked again before playback.
        if self._maximum_input is None:
            lo, hi = band(self.config['measurement_hz'], getattr(self, "measurement_min_hz", 100), 20000, 'テスト帯域')
            tone = self.level_tone(0)
            waves = [np.pad(tone, (FS//4, FS//4))]
            if 'duration_s' in self.config:
                waves.append(core.make_signal(lo, hi, self.config['duration_s'], 0)[0])
                if self.config.get('marker_hz'):
                    waves.append(core.make_signal(lo, hi, self.config['duration_s'], 0,
                                                  marker_hz=self.config['marker_hz'])[0])
            peaks = [self.predicted_peak(self.guard(waveform)) for waveform in waves]
            require(np.isfinite(peaks).all(), '予測出力が不正')
            self._maximum_input = min(0., self.cap-3-max(peaks))
        return self._maximum_input

    def level_tone(self, level):
        lo, hi = band(self.config['measurement_hz'], getattr(self, "measurement_min_hz", 100), 20000, 'テスト帯域')
        duration = number(self.config['signal_seconds'], .45, 1, '信号長')
        return core.sweep(lo, hi, duration, level, .15)

    def predicted_peak(self, guarded_waveform):
        return float(core.db(np.max(abs(self.electrical_response(guarded_waveform)))))

    def electrical_response(self, waveform):
        return signal.fftconvolve(waveform, self.firs[self.channel])

    def begin_playback(self):
        pass

    def end_playback(self):
        pass

    def other_outputs_quiet(self, peaks):
        return all(peak < -100 for index, peak in enumerate(peaks) if index != self.channel)

    def active_output_peaks(self, peaks):
        return [peaks[self.channel]]

    def playback_frames(self, waveform):
        frames = np.zeros((len(waveform), 2))
        frames[:, self.input_channel] = waveform
        return frames

    def guard(self, waveform):
        if 'signal_protection_hz' not in self.config:
            return waveform
        protection = self.config['signal_protection_hz']
        sos = signal.butter(self.config['signal_protection_order'], protection, btype='bandpass', fs=FS, output='sos')
        filtered = signal.sosfilt(sos, waveform)
        peak = np.max(abs(filtered))
        if peak > np.max(abs(waveform)):
            filtered *= np.max(abs(waveform))/peak
        return filtered

    record_channels = 2
    record_sample_width = 3
    record_format = 'S24_3LE'

    def decode_recording(self, data):
        return decode(data)

    def capture_signal(self, waveform, stem, lo, hi):
        self.check_unchanged()
        waveform = self.guard(waveform)
        predicted_peak = self.predicted_peak(waveform)
        require(predicted_peak <= self.cap-3, '試験波形の予測出力に余裕がない')
        frames = self.playback_frames(waveform)
        require(np.isfinite(frames).all() and np.max(abs(frames)) <= 10**(self.max_input()/20)+1e-8, '入力信号上限超過')
        record_seconds = int(np.ceil(len(waveform)/FS+4.5))
        # +1.0 rounds one count above the signed PCM maximum.
        pcm = np.clip(np.rint(frames*2**31), -2**31, 2**31-1).astype(np.int32)
        archive_bytes = pcm.nbytes + record_seconds*FS*self.record_channels*self.record_sample_width + 4096
        require(shutil.disk_usage(stem.parent).free >= archive_bytes, '測定データの保存容量不足')
        require(shutil.disk_usage('/dev/shm').free >= pcm.nbytes + 4096, '測定信号のRAM容量不足')
        # The anonymous tmpfs file is automatically reclaimed even if the worker exits.
        with tempfile.TemporaryFile(dir='/dev/shm') as playback:
            wavfile.write(playback, FS, pcm)
            playback.seek(0)
            try:
                return self._capture_pcm(playback, stem, lo, hi, len(waveform), record_seconds, predicted_peak)
            finally:
                playback.seek(0)
                with stem.with_name(stem.name+'-signal.wav').open('wb') as archive:
                    shutil.copyfileobj(playback, archive)
                    archive.flush()
                    os.fsync(archive.fileno())

    def _capture_pcm(self, playback, stem, lo, hi, signal_samples, record_seconds, predicted_peak):
        chunks = []
        rec = subprocess.Popen(['arecord','-q','--fatal-errors','-D',self.config['capture_device'],'-f',self.record_format,'-r',str(FS),
                                '-c',str(self.record_channels),'-d',str(record_seconds),'-t','raw'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        def collect():
            while True:
                data = rec.stdout.read(FS*self.record_channels*self.record_sample_width//10)
                if not data:
                    break
                chunks.append(data)
        thread = threading.Thread(target=collect, daemon=True)
        thread.start()
        player = None
        measured = [-1000.] * self.output_channels
        try:
            deadline = time.monotonic()+2.5
            sos = signal.butter(4, [lo*.9, min(hi*1.15, FS/2-1)], btype='bandpass', fs=FS, output='sos')
            candidate_count = 0
            while True:
                self.monitor()
                require(time.monotonic() < deadline and rec.poll() is None, '音出し前の暗騒音が不安定または録音途絶')
                count = len(chunks)
                if count < 7 or count == candidate_count:
                    time.sleep(.02)
                    continue
                candidate_count = count
                base = self.decode_recording(b''.join(chunks[count-5:count]))
                require(np.isfinite(base).all() and np.std(base[:,0]) > 1e-9 and np.max(abs(base)) < 10**(self.config.get('ambient_peak_max_dbfs', -35)/20), 'マイク暗騒音・無入力異常')
                background = signal.sosfiltfilt(sos, base[:,0])
                noise_blocks = [float(core.db(core.rms(background[a:b])))
                                for a, b in ((0, FS//5), (FS//5, 2*FS//5))]
                # Prefer a quieter start for a low-frequency probe when traffic passes.
                # Keep the original deadline, stability and microphone checks.
                if (self.config.get('prefer_quiet_bass') and max(noise_blocks)>-76
                        and count<16):
                    continue
                if np.ptp(noise_blocks) <= self.config['level_search']['noise_tolerance_db']:
                    baseline_start = (count-5)*FS//10
                    baseline_end = baseline_start+2*FS//5
                    break
            self.check_unchanged()
            trigger_sample = len(chunks)*FS//10
            self.begin_playback()
            player = subprocess.Popen(['aplay','-q','--fatal-errors','-D',self.config['playback_device'],
                                       '-t','wav'], stdin=playback, stderr=subprocess.PIPE)
            deadline = time.monotonic()+signal_samples/FS+2
            last_count = len(chunks)
            last_update = time.monotonic()
            while player.poll() is None:
                require(time.monotonic() < deadline and rec.poll() is None, '再生タイムアウトまたは録音途絶')
                if len(chunks) != last_count:
                    last_count = len(chunks)
                    last_update = time.monotonic()
                require(time.monotonic()-last_update < .4, 'マイクサンプル更新停止')
                peaks = self.check_state(True)
                measured = np.maximum(measured, peaks).tolist()
                require(self.other_outputs_quiet(peaks), '対象外chに出力')
                current = self.decode_recording(chunks[-1])
                require(np.std(current[:,0]) > 1e-9, 'マイク入力が固定値になった')
                require(np.max(abs(current)) < 10**(self.config['level_search']['mic_peak_max_dbfs']/20), 'マイク入力上限超過')
                time.sleep(.025)
            require(player.returncode == 0, 'ALSA再生失敗')
            for _ in range(8):
                peaks = self.check_state(True)
                measured = np.maximum(measured, peaks).tolist()
                require(self.other_outputs_quiet(peaks), '対象外chに出力')
                time.sleep(.025)
            self.end_playback()
            deadline = time.monotonic()+5
            while rec.poll() is None:
                self.monitor()
                require(time.monotonic() < deadline, 'マイク録音終了タイムアウト')
                time.sleep(.05)
            require(rec.returncode == 0, 'マイク録音失敗')
            thread.join(timeout=1)
        finally:
            try:
                self.end_playback()
            finally:
                for process in (player, rec):
                    if process and process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                thread.join(timeout=1)
                with stem.with_name(stem.name+'-recording.wav').open('wb') as archive:
                    with wave.open(archive, 'wb') as f:
                        f.setnchannels(self.record_channels); f.setsampwidth(self.record_sample_width); f.setframerate(FS); f.writeframes(b''.join(chunks))
                    archive.flush()
                    os.fsync(archive.fileno())
        x = self.decode_recording(b''.join(chunks))
        require(np.isfinite(x).all() and np.max(abs(x)) < 10**(self.config['level_search']['mic_peak_max_dbfs']/20), 'マイク入力上限超過')
        require(len(x) == record_seconds*FS and min(self.active_output_peaks(measured)) > -100 and self.other_outputs_quiet(measured), '録音欠落またはDSP出力経路異常')
        require(self.cam.command('GetConfigJson') == self.live_config, 'DSP構成変更')
        return x, measured, predicted_peak, (baseline_start, baseline_end), trigger_sample

    def probe(self, level):
        self.attempt += 1
        stem = self.destination/f'level-{self.attempt:02d}'
        lo, hi = band(self.config['measurement_hz'], getattr(self, "measurement_min_hz", 100), 20000, 'テスト帯域')
        duration = number(self.config['signal_seconds'], .45, 1, '信号長')
        tone = self.level_tone(level)
        waveform = np.pad(tone, (FS//4, FS//4))
        x, measured, predicted_peak, (baseline_start, baseline_end), _ = self.capture_signal(waveform, stem, lo, hi)
        ref = self.electrical_response(self.guard(tone))
        # On a wide sweep, independently verify the previously validated 500–2000 Hz
        # segment. Do not use weak full-band correlation as permission to raise level.
        sos = signal.butter(4, [lo*.9, min(hi*1.15, FS/2-1)], btype='bandpass', fs=FS, output='sos')
        wide = signal.sosfiltfilt(sos, x[:,0])
        matching_band = [lo, hi]
        trim_start = 0
        reference = signal.sosfiltfilt(sos, ref)
        obs = wide
        if lo < 500 and hi > 2000:
            matching_band = [500, 2000]
            matching_sos = signal.butter(4, matching_band, btype='bandpass', fs=FS, output='sos')
            obs = signal.sosfiltfilt(matching_sos, x[:,0])
            reference = signal.sosfiltfilt(matching_sos, ref)
            ratio = np.log(hi/lo)
            trim_start = max(0, int(FS*duration*np.log(500/lo)/ratio)-int(.03*FS))
            trim_end = min(len(ref), int(FS*duration*np.log(2000/lo)/ratio)+int(.12*FS))
            reference = reference[trim_start:trim_end]
        match,correlation,background=probe_match(obs,reference,len(ref),trim_start)
        index=match-trim_start
        identity=bass_identity(x[:,0],ref,index,lo,hi) if self.config.get('prefer_quiet_bass') else None
        noise = core.rms(obs[baseline_start:baseline_end])
        active = core.rms(obs[match:match+len(reference)])
        coherent_snr = float(core.db(active*correlation/max(noise, 1e-15)))
        valid_arrival = baseline_end/FS < index/FS < baseline_end/FS+1.5 and index+len(ref) <= len(wide)
        # Use the same measurement band as the full sweep. The wider
        # correlation filter above is for arrival and response checks only.
        power_snr = -300.
        noise_delta = 0.
        if valid_arrival:
            end = index+len(ref)
            after = None
            if self.config.get('check_post_noise'):
                after = x[end+round(1.2*FS):end+round(1.7*FS),0]
                require(len(after)==FS//2, 'レベル試験の後暗騒音区間が不足')
            noise, sweep_rms, noise_delta = core.sweep_rms(x[:,0], slice(index,end), [lo,hi],
                                              slice(baseline_start,baseline_end), after)
            power_snr = core.noise_subtracted_snr(noise, sweep_rms)
        result = dict(output_peak_dbfs=max(self.active_output_peaks(measured)), predicted_peak_dbfs=predicted_peak,
                      peak_dbfs=float(core.db(np.max(abs(x)))), noise_rms_dbfs=float(core.db(noise)),
                      response_dbfs=float(core.db(active*correlation)), snr_db=power_snr if 'snr_mode' in self.config else min(power_snr, coherent_snr),
                      noise_changed=abs(noise_delta) > self.config['level_search']['noise_tolerance_db'],
                      post_noise_delta_db=noise_delta,
                      snr_band_hz=[lo,hi], post_noise_checked=bool(self.config.get('check_post_noise')),
                      power_snr_db=power_snr, coherent_snr_db=coherent_snr, correlation=correlation,
                      matching_band_hz=matching_band, background_correlation=background,
                      offset_seconds=index/FS, baseline_start_seconds=baseline_start/FS,
                      response_confirmed=bool(valid_arrival and correlation >= .12 and correlation >= 2*background))
        if identity is not None:
            result['bass_identity']=identity
            # Diagnostic only. A secondary peak cannot authorize playback or gain.
            result['bass_match_review']=bool(valid_arrival and correlation>=.5 and coherent_snr>=6
                and power_snr>=self.config['band_snr_target_db'] and identity['confirmed'])
        if (self.config.get('snr_mode') == 'engine_running' or self.config.get('allow_partial_band')) and result['response_confirmed']:
            ranges = core.short_band_snr(x[baseline_start:baseline_end,0],x[index:index+len(ref),0],lo,hi,
                                         self.config['band_snr_target_db'])
            result.update(band_snr_ready=bool(ranges),band_snr_ranges_hz=ranges)
        if valid_arrival and self.config.get('snr_mode')=='quiet':
            # Use the already recorded tail after decay. Never replace the SNR noise floor.
            result['quiet_tail_dbfs']=quiet_tail(x[:,0],end,lo,hi)
        atomic_json(stem.with_suffix('.json'), result)
        return result


def main():
    parser = argparse.ArgumentParser(description='監視下のUSBテスト機器の測定レベル確認')
    parser.add_argument('--channel', type=int, choices=(1,2), required=True)
    parser.add_argument('--confirmed', action='store_true', help='設定した上限・アンプ音量・現場監視を承認済み')
    args = parser.parse_args()
    if not args.confirmed:
        parser.error('監視・音量・上限の明示確認が必要です')
    config = json.loads((CONFIG_DIR/'usb_level_test.json').read_text())
    require(config['schema_version'] == 1, '設定バージョン不正')
    destination = RUNS_DIR/'hardware_check'/datetime.now().strftime('level_%Y%m%d_%H%M%S_%f')
    destination.mkdir(parents=True)
    atomic_json(destination/'conditions.json', config)
    attempts = []
    def progress(state):
        if state['state'] != 'testing':
            attempts.append(state)
        atomic_json(destination/'progress.json', dict(state, attempts=attempts))
        print(json.dumps(state, ensure_ascii=False), flush=True)
    def stop(_signum, _frame):
        raise KeyboardInterrupt('停止要求')
    os_signal.signal(os_signal.SIGTERM, stop)
    probe = None
    lock = (destination.parent/'.usb-level.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe = UsbProbe(config, destination, args.channel-1)
        maximum_input = probe.max_input()
        initial = number(config['initial_input_dbfs'], -90, -1, '初期信号レベル')
        selected = search_level(probe.probe, min(initial, maximum_input), maximum_input, probe.cap,
                                config['target_snr_db'], config['level_search'], config['signal_seconds'], progress)
        result = dict(passed=True, selected_input_dbfs=selected)
    except (Exception, KeyboardInterrupt) as exc:
        result = dict(passed=False, reason=str(exc))
    finally:
        if probe is not None:
            probe.cam.close()
        lock.close()
    atomic_json(destination/'quality.json', dict(result, attempts=attempts, channel=args.channel))
    print(destination, json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
