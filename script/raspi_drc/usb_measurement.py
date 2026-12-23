"""Guarded real USB-rig response measurement, using the existing numerical core."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import signal
import socket
import struct
import time
from .level_search import search_level, validate_limits
from .measurement import measure_repeats, ranges
from .model import atomic_json, band, fingerprint, load, number
from .numerics import core
from .paths import CONFIG_DIR, CALIBRATION_DIR, RUNS_DIR
from .usb_level_check import UsbProbe, FS, require


def settings():
    rig = json.loads((CONFIG_DIR/'usb_level_test.json').read_text())
    measurement = json.loads((CONFIG_DIR/'usb_measurement.json').read_text())
    require(rig['schema_version'] == measurement['schema_version'] == 1, '測定設定バージョン不正')
    require(type(rig.get('dsp_fir_enabled', True)) is bool, '基準FIR設定不正')
    lo, hi = band(measurement['signal_protection_hz'], 100, 20000, '測定信号保護帯域')
    band(measurement['measurement_hz'], max(lo,200), min(hi,12000), '測定帯域')
    require(measurement['signal_protection_order'] == 4, '測定信号保護次数不正')
    number(measurement['duration_s'], 2, 8, 'スイープ長')
    require(type(measurement['repeats']) is int and 1 <= measurement['repeats'] <= 2, '反復回数不正')
    number(measurement['monitor_timeout_s'], 1, 5, '監視タイムアウト')
    number(measurement['filter_trial_seconds'], 1, 60, 'フィルター試験時間')
    number(measurement['max_job_seconds'], 1, 600, '測定時間上限')
    number(measurement['max_total_signal_seconds'], 1, 90, '累積音出し時間上限')
    validate_limits(rig['level_search'])
    require(measurement['output_limit_dbfs'] in measurement['output_limit_options_dbfs'], '既定出力上限不正')
    maximum_cap = number(rig['output_limit_dbfs'], -90, 0, '最終出力上限')
    number(rig['initial_input_dbfs'], -90, -1, '初期信号レベル')
    measurement.setdefault('filter_trial_output_limit_dbfs', measurement['output_limit_dbfs'])
    number(measurement['filter_trial_output_limit_dbfs'], -90, maximum_cap, '試聴用出力上限')
    for option in measurement['output_limit_options_dbfs']:
        number(option, -90, maximum_cap, '選択可能な出力上限')
    require(measurement['calibration_file'] == '7129322_90deg.txt', '校正ファイル不正')
    quality = dict(load()['quality'], snr_mode='quiet', snr_band_hz=measurement['measurement_hz'])
    return dict(rig, **measurement, quality=quality)


def conditions(config, channels, position, output_limit_dbfs=None):
    require(isinstance(channels, list) and channels in ([1], [2], [1,2]), '測定出力が不正')
    require(position in config['position_options'], '測定位置が不正')
    require(position in ('listening_center', 'listening_left', 'listening_right') or channels == [1 if position == 'near_left' else 2], '近接位置では対応する出力のみ測定可能')
    cap = config['output_limit_dbfs'] if output_limit_dbfs is None else output_limit_dbfs
    require(type(cap) in (int, float) and cap in config['output_limit_options_dbfs'], '測定出力上限が不正')
    return dict(config, channels=channels, position=position, output_limit_dbfs=cap)



def run(destination, config, monitor):
    destination = Path(destination)
    lo, hi = config['measurement_hz']
    duration, repeats = config['duration_s'], config['repeats']
    calibration_path = CALIBRATION_DIR/config['calibration_file']
    calibration = core.cal_read(calibration_path)
    metadata = dict(simulated=False, settings_hash=fingerprint(config), complete=False,
                    channels=config['channels'], position=config['position'],
                    calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest())
    atomic_json(destination/'run.json', metadata)
    report = dict(simulated=False, position=config['position'], measurement_hz=[lo,hi],
                  frequency_hz=core.GRID.tolist(), channels=[], complete=False,
                  unit='dB (校正済みマイク入力とDSP入力の振幅比)', smoothing='1/6 octave')
    sweep_seconds = duration + 2 * .45
    reserved = len(config['channels']) * repeats * sweep_seconds
    budget = min(config['level_search']['max_signal_seconds'],
                 config['max_total_signal_seconds'] - reserved)
    level_events = []
    def progress(stage, channel=None, **kwargs):
        atomic_json(destination/'progress.json', dict(simulated=False, stage=stage, channel=channel, **kwargs))
    lock = (RUNS_DIR/'hardware_check'/'.usb-level.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(budget >= len(config['channels']) * config['signal_seconds'], '累積音出し時間上限が不足')
        for channel in config['channels']:
            monitor()
            progress('マイク・DSP経路確認', channel)
            chdir = destination/f'ch{channel}'
            chdir.mkdir()
            probe = UsbProbe(config, chdir, channel-1, monitor)
            try:
                route_hash = probe.route_fingerprint()
                require(metadata.get('dsp_fingerprint', route_hash) == route_hash, '測定出力間でDSP構成変更')
                metadata['dsp_fingerprint'] = route_hash
                atomic_json(destination/'run.json', metadata)
                limits = dict(config['level_search'], max_signal_seconds=budget)
                def level_progress(state):
                    nonlocal budget
                    if state['state'] == 'testing':
                        budget -= config['signal_seconds']
                    else:
                        level_events.append(dict(state, channel=channel))
                        atomic_json(destination/'level.json', {'attempts': level_events})
                    progress('自動レベル探索', channel, level=state)
                maximum_input = probe.max_input()
                level = search_level(probe.probe, min(config['initial_input_dbfs'], maximum_input), maximum_input, probe.cap,
                                     config['target_snr_db'], limits, config['signal_seconds'], level_progress)
                x, marker, p1, p2 = core.make_signal(lo, hi, duration, level)
                # Use the same protected reference that is delivered to the DSP.
                reference = probe.guard(x)
                marker = reference[p1*FS:p1*FS+len(marker)]
                def capture(repeat, stem):
                    monitor()
                    progress('周波数応答測定', channel, repeat=repeat, repeats=repeats, selected_input_dbfs=level)
                    recorded, measured, predicted, _, trigger = probe.capture_signal(x, stem, lo, hi)
                    progress('同期・周波数応答解析', channel, repeat=repeat, repeats=repeats)
                    return recorded[trigger:,0], dict(output_peak_dbfs=measured[channel-1], predicted_peak_dbfs=predicted)
                average, valid, spread, qualities = measure_repeats(
                    chdir, 'sweep', reference, marker, p1, p2, [lo,hi], duration,
                    calibration, config['quality'], repeats, capture)
                valid &= spread <= config['quality']['repeat_p95_db']
                acceptable_ranges = ranges(valid)
                require(any(b/a >= 1.4 for a,b in acceptable_ranges), '反復・帯域別SNRを満たす連続帯域が不足')
                repeat_rms = core.rms(spread[valid])
                require(repeat_rms <= config['quality']['repeat_rms_db'], '反復測定のばらつきが大きい')
                report['channels'].append(dict(channel=channel, selected_input_dbfs=level,
                    quality=qualities, repeat_rms_db=repeat_rms, valid_ranges_hz=acceptable_ranges,
                    magnitude_db=[float(v) if valid[i] else None for i,v in enumerate(average)]))
                atomic_json(destination/'report.json', report)
            finally:
                probe.cam.close()
        report['complete'] = True
        atomic_json(destination/'report.json', report)
        metadata['complete'] = True
        atomic_json(destination/'run.json', metadata)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        atomic_json(destination/'failure.json', dict(simulated=False, reason=str(error)))
        return 1
    finally:
        lock.close()
        progress('完了' if report['complete'] else '停止')


class Monitor:
    """A local datagram heartbeat carries its original monotonic timestamp."""
    def __init__(self, connection, timeout, max_seconds):
        self.connection = connection
        self.connection.setblocking(False)
        self.timeout = timeout
        self.start = time.monotonic()
        self.max_seconds = max_seconds
        self.last = None

    def __call__(self, *, allow_stale=False):
        while True:
            try:
                message = self.connection.recv(8)
            except BlockingIOError:
                break
            if len(message) != 8:
                raise ValueError('監視接続が途絶しました')
            self.last = struct.unpack('d', message)[0]
        now = time.monotonic()
        if not allow_stale:
            require(self.last is not None and 0 <= now-self.last <= self.timeout, '監視接続が途絶しました')
        require(now-self.start <= self.max_seconds, '測定時間上限')


def main():
    parser = argparse.ArgumentParser(description='Web監視下のUSB実測測定')
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--monitor-fd', type=int, required=True)
    args = parser.parse_args()
    destination = args.destination.resolve()
    require(destination.parent == (RUNS_DIR/'usb_measurement').resolve() and destination.is_dir(), '測定先不正')
    approval = json.loads((destination/'conditions.json').read_text())
    current = conditions(settings(), approval['channels'], approval['position'], approval['output_limit_dbfs'])
    require(fingerprint(current) == fingerprint(approval), '承認後に測定条件変更')
    connection = socket.socket(fileno=args.monitor_fd)
    monitor = Monitor(connection, approval['monitor_timeout_s'], approval['max_job_seconds'])
    def stop(_signum, _frame):
        raise KeyboardInterrupt('停止要求')
    signal.signal(signal.SIGTERM, stop)
    require((RUNS_DIR/'hardware_check').is_dir(), '実機試験保存先がありません')
    try:
        return run(destination, approval, monitor)
    finally:
        connection.close()


if __name__ == '__main__':
    raise SystemExit(main())
