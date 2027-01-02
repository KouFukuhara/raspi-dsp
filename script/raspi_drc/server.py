"""Unauthenticated development Web server for the local LAN."""
import argparse
from copy import deepcopy
import ipaddress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import socket
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import urlsplit, parse_qs

from .model import atomic_json, capture_channels, fingerprint, load, select_source, validate
from .paths import CONFIG_DIR, PROJECT_ROOT, RUNS_DIR, WEB_DIR
from .filters import describe, load_profile, update_profile
from .backend import MockBackend, active_outputs
from .devices import inventory
from .camilla_readonly import Camilla
from .usb_measurement import settings as measurement_settings, conditions as measurement_conditions
from .usb_design import (candidate_route, candidate_variants, candidate_detail, candidate_options,
                         select_candidate, measurement_directory, measurement_history, matches_baseline,
                         target_editor_state, save_custom_target, load_target_profiles, target_configuration)
from .usb_filter_profile import from_candidate, imported_profile, import_profile, manual_profile, save_manual_profile
from .hat_workflow import measurement_positions, prepared_config, selected_positions
from . import hat_profile
from .usb_trial import CamillaControl, prepare_trial, trial_directory, latest_trial, resume_restored, recover_trial


LOCAL_NETWORKS = tuple(ipaddress.ip_network(value) for value in (
    '127.0.0.0/8', '10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16',
))


def hat_design_options(config):
    from .usb_design import target_editor_limits
    from .device_export import CURTAINS
    targets = [dict(id=profile['id'],name=profile['name'],target_points=target_configuration(config,profile)['target_points'])
               for profile in load_target_profiles()]
    limits = target_editor_limits()
    from . import crossover, diagnostics
    try:
        crossover_plan = crossover.search_options(config, active_outputs(config))
    except (ValueError, KeyError, TypeError, OSError):
        crossover_plan = None
    diagnostic_options=diagnostics.settings()
    from .hat_workflow import multipoint_comparison_settings
    from .level_review import approval
    multi_budget = multipoint_comparison_settings()
    from . import development_baseline
    try:
        development=development_baseline.plan(config)
        unavailable=None
    except (OSError,KeyError,TypeError,ValueError) as exc:
        development=None
        unavailable=str(exc)
    from .optimization import settings as search_settings
    optimization_revision=fingerprint(search_settings())
    return dict(optimization_revision=optimization_revision,development=development,development_unavailable=unavailable,approved_levels=approval(config,active_outputs(config)), dirac_limits_hz=CURTAINS, multipoint_budget=multi_budget,targets=targets, target_limits=limits, revision=fingerprint([targets,limits,crossover_plan,diagnostic_options,multi_budget,development,optimization_revision,approval(config,active_outputs(config))]), diagnostics=diagnostic_options,
                spl_reference_registered=diagnostics.spl_reference_path().is_file(), snr_mode=config['quality']['snr_mode'],
                crossover=crossover_plan,
                advanced=config['hat_workflow'].get('advanced'), positions=measurement_positions(config))


def hat_target_selection(ids, available):
    from .usb_design import validate_target_points
    if not isinstance(ids, list) or not ids or any(type(value) is not str for value in ids) or len(set(ids)) != len(ids):
        raise ValueError('音質ターゲットの指定不正')
    targets = {row['id']: row for row in available['targets']}
    if set(ids) - targets.keys() or ('standard' in ids and 'custom' in ids):
        raise ValueError('音質ターゲットの指定不正')
    if len(ids) == 1:
        return dict(targets[ids[0]], ids=ids)
    base_id = 'custom' if 'custom' in ids else 'standard'
    # The standard curve is included once; selected profiles contribute only offsets.
    import numpy as np
    standard = np.asarray(targets['standard']['target_points'])
    base = np.asarray(targets[base_id]['target_points'])
    additions = [np.asarray(targets[value]['target_points']) for value in ids if value not in ('standard', 'custom')]
    frequencies = np.unique(np.concatenate([base[:, 0], standard[:, 0], *(curve[:, 0] for curve in additions)]))
    def interpolate(curve):
        return np.interp(np.log(frequencies), np.log(curve[:, 0]), curve[:, 1])
    values = interpolate(base)
    for curve in additions:
        values += interpolate(curve) - interpolate(standard)
    points = validate_target_points(np.column_stack((frequencies, values)).tolist(), available['target_limits'])
    names = [targets[value]['name'] for value in ids if value != 'standard']
    return dict(id='+'.join(ids), name=' ＋ '.join(names), ids=ids, target_points=points)


def local_address(value):
    try:
        return any(ipaddress.ip_address(value) in network for network in LOCAL_NETWORKS)
    except ValueError:
        return False


def local_hostnames():
    hostname = socket.gethostname().lower().rstrip('.')
    short = hostname.split('.')[0]
    return {'localhost', hostname, short, short+'.local'}


def lan_addresses():
    """Discover interface IPv4 addresses without reaching an external service."""
    try:
        if sys.platform == 'darwin':
            result = subprocess.check_output(['/sbin/ifconfig'], text=True, timeout=2)
            candidates = [line.split()[1] for line in result.splitlines()
                          if line.strip().startswith('inet ')]
        elif sys.platform.startswith('linux'):
            result = subprocess.check_output(['hostname', '-I'], text=True, timeout=2)
            candidates = result.split()
        else:
            candidates = [entry[4][0] for entry in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted({address for address in candidates
                   if local_address(address) and not ipaddress.ip_address(address).is_loopback})


def request_origin(host, port, hostnames):
    """Accept numeric LAN addresses and this computer's local names."""
    if not host or any(c.isspace() for c in host):
        return None
    try:
        parsed = urlsplit('http://'+host)
        if (parsed.username is not None or parsed.password is not None or parsed.path
                or parsed.query or parsed.fragment or (80 if parsed.port is None else parsed.port) != port):
            return None
        name = parsed.hostname
        if name not in hostnames and not local_address(name):
            return None
    except (ValueError, TypeError):
        return None
    return 'http://'+host


def latest_usb_level():
    """Expose only the latest diagnostic summary, never raw WAV or arrays."""
    directory = RUNS_DIR/'hardware_check'
    latest = max((path for path in directory.glob('level_*') if path.is_dir()), default=None)
    if latest is None:
        return None
    result = {'id': latest.name}
    for filename in ('progress.json', 'quality.json'):
        try:
            data = json.loads((latest/filename).read_text())
        except (OSError, ValueError):
            continue
        result.update({key: data[key] for key in ('attempt','input_dbfs','output_peak_dbfs',
                       'output_limit_dbfs','snr_db','target_snr_db','state','reason',
                       'passed','selected_input_dbfs','channel') if key in data})
    return result


def live_dsp():
    client = None
    try:
        client = Camilla()
        config = json.loads(client.command('GetConfigJson'))
        devices = config['devices']
        active_inputs = list(range(1, devices['capture']['channels']+1))
        pipeline = config.get('pipeline') or []
        filters = config.get('filters') or {}
        output_routes = []
        routing=next((step for step in pipeline if step['type']=='Mixer' and step['name'] in ('routing','silence')),None)
        if routing is not None and not routing.get('bypassed'):
            mixer = config['mixers'][routing['name']]
            active_inputs = sorted({source['channel']+1 for row in mixer['mapping'] if not row.get('mute')
                                    for source in row['sources'] if not source.get('mute')})
            output_routes = [dict(channel=row['dest']+1, sources=row['sources'],
                                  muted=bool(row.get('mute') or not any(not source.get('mute') and
                                      (source.get('scale')!='linear' or source['gain']!=0) for source in row['sources'])))
                             for row in mixer['mapping']]
        comparison_inputs = []
        if 'comparison_sum' in (config.get('mixers') or {}):
            # Internal mixer buses are not physical DAC channels.
            expanded = {r['channel']-1:r for r in output_routes}
            output_routes = []
            for row in config['mixers']['comparison_sum']['mapping']:
                sources = []
                for bus in row['sources']:
                    if bus.get('mute') or expanded[bus['channel']]['muted']:
                        continue
                    for src in expanded[bus['channel']]['sources']:
                        dry = bus['channel']>=devices['playback']['channels']
                        if dry:
                            comparison_inputs.append(src['channel']+1)
                        sources.append(dict(src,comparison=dry))
                output_routes.append(dict(channel=row['dest']+1,sources=sources,muted=bool(row.get('mute') or not sources)))
        applied = []
        for step in pipeline:
            if step.get('type') != 'Filter' or step.get('bypassed'):
                continue
            for name in step['names']:
                filt = filters[name]
                params = filt.get('parameters', {})
                parameters={key:params[key] for key in ('type','freq','gain','q','clip_limit','delay','unit','subsample','b0','b1','b2','a1','a2') if key in params}
                if filt['type']=='Conv' and isinstance(params.get('values'),list):parameters['taps']=len(params['values'])
                applied.append(dict(name=name, type=filt['type'], channels=[channel+1 for channel in step['channels']],parameters=parameters))
        config_hash=fingerprint(config)
        output_details=[]
        filter_application = dict(mode='unknown')
        try:
            pending=hat_profile.pending()
            saved=hat_profile.saved_candidate()
            if pending and (pending/'trial_state.json').is_file() and hat_profile.read(pending/'trial_state.json').get('configuration_hash')==config_hash:
                manifest=hat_profile.read(pending/'manifest.json')
                output_details=manifest['outputs']
                filter_application=dict(mode='provisional' if manifest.get('provisional') else 'candidate', id=pending.name)
            elif saved and saved['configuration_hash']==config_hash:
                output_details=hat_profile.read(hat_profile.directory(saved['id'])/'manifest.json')['outputs']
                filter_application=dict(mode='registered_individual' if saved.get('provisional') else 'adopted', id=saved['id'])
            else:
                protected = hat_profile.protected_playback_record()
                if protected and protected['configuration_hash'] == config_hash:
                    output_details = protected['outputs']
                    filter_application=dict(mode='protected')
        except (OSError,ValueError,KeyError,TypeError):
            pass
        from .level_review import input_limiter
        volume, muted = client.command('GetVolume'), client.command('GetMute')
        peaks = client.command('GetCaptureSignalPeak')
        return dict(available=True, title=config.get('title'), state=client.command('GetState'),
                    volume_db=volume, muted=muted, input_limiter=input_limiter(config,peaks,volume,muted),
                    clipped_samples=client.command('GetClippedSamples'),
                    input_peak_dbfs=peaks,
                    active_input_channels=active_inputs, comparison_inputs=sorted(set(comparison_inputs)),
                    output_peak_dbfs=client.command('GetPlaybackSignalPeak'),
                    sample_rate=devices['samplerate'], capture=devices['capture']['device'],
                    playback=devices['playback']['device'], output_channels=devices['playback']['channels'],
                    filters=[{'name': name, 'type': row['type']} for name,row in filters.items()],
                    applied_filters=applied, configuration_hash=config_hash, output_routes=output_routes, output_details=output_details,
                    filter_application=filter_application)
    except (OSError, ValueError, KeyError, RuntimeError, ConnectionError):
        return {'available': False}
    finally:
        if client is not None:
            client.close()


def playback_response(server, expected_hash):
    """Only expose curves for the active configuration. Cache one set in RAM."""
    from .measurement_model import pipeline_responses
    import numpy as np
    with server.response_lock:
        client = Camilla()
        try:
            native = json.loads(client.command('GetConfigJson'))
            if client.command('GetState') != 'Running' or fingerprint(native) != expected_hash:
                raise ValueError('DSP構成が変更されました')
        finally:
            client.close()
        cached = server.response_cache
        from . import correction_view
        if (cached and cached['configuration_hash']==expected_hash and
                ('measurement_key' not in cached.get('cabin',{}) or
                 correction_view.compatible(load(),cached['cabin']))):
            return cached
        rate = native['devices']['samplerate']
        frequency = np.geomspace(20, min(20000, rate*.49), 1000)
        routing = native['mixers']['routing']['mapping']
        inputs = sorted({s['channel']+1 for row in routing if not row.get('mute')
                         for s in row['sources'] if not s.get('mute')})
        paths = []
        for channel in inputs:
            matrix = pipeline_responses(native, channel, frequency)
            for output, transfer in enumerate(matrix, 1):
                if not np.any(transfer):
                    continue
                gain = 20*np.log10(np.maximum(abs(transfer), 1e-12))
                if not np.isfinite(gain).all():
                    raise ValueError('周波数応答が不正です')
                paths.append(dict(input=channel, output=output, db=gain.round(3).tolist()))
        paths.sort(key=lambda row: (row['output'],row['input']))
        result = dict(configuration_hash=expected_hash, frequency_hz=frequency.tolist(), paths=paths)
        path = RUNS_DIR/'hardware_check'/'playback_curves'/(expected_hash+'.json')
        if path.is_file():
            curve = hat_profile.read(path)
            if curve['configuration_hash']==expected_hash:
                result['cabin'] = curve
        # Supplemental plots must never mask the active electrical response.
        try:
            cfg=load()
            primary=cfg['input_channels'] if cfg['source']=='rca' else [1,2]
            result['correction']=correction_view.electrical(native,primary,frequency)
            chart=result.get('cabin',{})
            if 'measurement_key' in chart and not correction_view.compatible(cfg,chart):
                result.pop('cabin')
            if 'cabin' not in result:
                chart=correction_view.current(cfg,native,expected_hash)
                if chart:
                    result['cabin']=chart
        except (OSError,ValueError,KeyError,IndexError,StopIteration):
            result['effect_unavailable']=True
        server.response_cache = result
        return result


def real_status(server):
    with server.lock:
        job, destination = server.job, server.destination
        kind = getattr(server, 'job_kind', None)
        real = kind == 'real'
        recovery = getattr(server, 'trial_recovery', False)
    active = (job is not None and job.poll() is None) or recovery
    root = RUNS_DIR/'usb_measurement'
    latest = destination if kind in ('real', 'design') else max((p for p in root.glob('*') if p.is_dir()), key=lambda p:p.stat().st_mtime_ns, default=None)
    result = dict(running=active and real, busy=active, id=latest.name if latest else None,
                  exit_code=job.poll() if real and job is not None else None, progress=None, report=None, failure=None, candidate=None,
                  candidate_options=[],
                  design_running=active and kind == 'design', design_failure=None,
                  trial_running=active and kind == 'trial', trial=None)
    try:
        result['trial'] = latest_trial(destination if kind == 'trial' and active else None)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if latest:
        result['report_current_baseline'] = False
        try:
            conditions = json.loads((latest/'conditions.json').read_text())
            result['position'] = conditions['position']
            result['channels'] = conditions['channels']
            result['report_current_baseline'] = matches_baseline(conditions, measurement_settings())
        except (OSError, ValueError, KeyError):
            pass
        for name in ('progress', 'report', 'failure', 'design_failure'):
            try:
                result[name] = json.loads((latest/(name+'.json')).read_text())
            except (OSError, ValueError):
                pass
        try:
            candidates = candidate_variants(latest) if result['report_current_baseline'] else []
            if candidates:
                result['candidate'] = candidate_detail(candidates[0])
                result['candidate_options'] = candidate_options(candidates)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if latest:
        try:
            events = json.loads((latest/'level.json').read_text())['attempts']
            result['last_level'] = events[-1] if events else None
        except (OSError, ValueError, KeyError):
            pass
    return result


def audio_booting(server):
    event = getattr(server, 'boot_pending', None)
    return event is not None and event.is_set() is True


class Server(ThreadingHTTPServer):
    def __init__(self, port, host='0.0.0.0'):
        super().__init__((host, port), Handler)
        self.lock = threading.Lock()
        self.response_lock = threading.Lock()
        self.response_cache = None
        self.boot_pending = threading.Event()
        self.boot_cancel = threading.Event()
        self.boot_complete = threading.Event()
        self.boot_complete.set()
        self.job = None
        self.destination = None
        self.job_kind = None
        self.trial_recovery = False
        self.monitor_token = None
        self.monitor_socket = None
        self.monitor_session = None
        self.hat_audition_token = None
        self.hat_audition_ramp = None
        self.hat_audition_deadline = 0
        self.hostnames = local_hostnames()
        self.mock_config = load(CONFIG_DIR/'mock_settings.json')
        self.mock_backend = MockBackend(self.mock_config)
        self.sync_mock_filters(load_profile(self.mock_config))
        marker = RUNS_DIR/'usb_filter_trials'/'active.json'
        if marker.is_file():
            try:
                destination = trial_directory(json.loads(marker.read_text())['id'])
                self.job_kind = 'trial'
                self.destination = destination
                self.trial_recovery = True
                threading.Thread(target=watch_trial,args=(self,None,destination),daemon=True).start()
            except (ValueError, OSError, KeyError):
                pass

        hat_marker = RUNS_DIR/'hat_measurement'/'active.json'
        if hat_marker.is_file() and not self.trial_recovery:
            try:
                run_id = json.loads(hat_marker.read_text())['id']
                if len(run_id) != 32 or any(c not in '0123456789abcdef' for c in run_id):
                    raise ValueError('車載測定ID不正')
                destination = RUNS_DIR/'hat_measurement'/run_id
                self.job_kind = 'hat'
                self.destination = destination
                self.trial_recovery = True
                threading.Thread(target=recover_hat, args=(self,None,destination), daemon=True).start()
            except (ValueError, OSError, KeyError):
                pass

    def sync_mock_filters(self, profile):
        self.mock_backend.filters.clear()
        for output, filters in profile['outputs'].items():
            self.mock_backend.apply_filters(output, filters)
        return describe(self.mock_config, profile)


def watch_trial(server, job, destination):
    if job is not None:
        job.wait()
    marker = RUNS_DIR/'usb_filter_trials'/'active.json'
    try:
        state = json.loads((destination/'trial_state.json').read_text()) if (destination/'trial_state.json').exists() else {}
        if state.get('state') == 'playback_active' and (job is None or job.returncode == 0):
            # Normal playback was explicitly approved and the transition completed.
            # Keep the durable original/marker for an explicit restore.
            return
        for attempt in range(12):
            try:
                recover_trial(destination)
                marker.unlink(missing_ok=True)
                break
            except BlockingIOError:
                if attempt == 11:
                    raise
                time.sleep(1)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        atomic_json(destination/'trial_state.json',dict(state='restore_failed',reason=str(error)))
    finally:
        with server.lock:
            server.trial_recovery = False



def recover_hat(server, job, destination):
    if job is not None:
        job.wait()
    try:
        report_path = destination/'report.json'
        if job is not None and job.returncode == 0 and report_path.exists():
            report=json.loads(report_path.read_text())
            # A completed report may describe a rejected candidate or a
            # measurement-only job. Keep a pending trial only after verified
            # candidate publication and its successful muted transition.
            if report.get('complete') is True and not report.get('diagnostic_only') and not report.get('measurement_only'):
                state_path=destination/'trial_state.json'
                manifest_path=destination/'manifest.json'
                candidate_path=destination/'candidate.json'
                if state_path.is_file() and manifest_path.is_file() and candidate_path.is_file():
                    state=json.loads(state_path.read_text())
                    manifest=json.loads(manifest_path.read_text())
                    transaction=report.get('feedback_transaction',{})
                    if (state.get('state')=='candidate_muted' and state.get('configuration_hash')==report.get('configuration_hash')
                            and manifest.get('configuration_hash')==fingerprint(json.loads(candidate_path.read_text()))
                            and (not transaction or transaction.get('accepted') is True and transaction.get('candidate_id')==manifest['configuration_hash'])):
                        return
        # Some intentional restores finish in the worker. If it has removed the
        # marker already, there is no pending trial for the recovery worker.
        if hat_profile.pending() is None:
            return
        for attempt in range(12):
            try:
                hat_profile.restore(destination, startup=job is None)
                break
            except BlockingIOError:
                if attempt == 11:
                    raise
                time.sleep(1)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        atomic_json(destination/'failure.json', dict(reason='復元失敗: '+str(error)))
    finally:
        with server.lock:
            server.trial_recovery = False


def watch_hat_audition(server, token, destination, report, caps):
    """The uncommitted candidate may play only while its browser is watching."""
    while True:
        time.sleep(.5)
        with server.lock:
            if server.hat_audition_token != token:
                return
            try:
                with hat_profile.hardware_lock():
                    client = CamillaControl()
                    try:
                        reason = None
                        if time.monotonic() >= server.hat_audition_deadline:
                            reason = '試聴監視接続が途絶したためミュート'
                        elif (client.command('GetState') != 'Running'
                              or client.command('GetClippedSamples') != report['clipped_samples']
                              or fingerprint(json.loads(client.command('GetConfigJson'))) != report['configuration_hash']):
                            reason = '試聴中にDSP状態が変化したためミュート'
                        else:
                            peaks = client.command('GetPlaybackSignalPeak')
                            if (len(peaks) != len(caps)
                                    or any(not math.isfinite(peak) or peak > cap for peak, cap in zip(peaks, caps))):
                                reason = '試聴中の出力上限異常のためミュート'
                        if reason:
                            client.set_mute(True)
                            atomic_json(destination/'progress.json', dict(stage=reason))
                        if client.command('GetMute') is True:
                            server.hat_audition_token = None
                            server.hat_audition_ramp = None
                            return
                        # The browser receives its token before the ramp. Each step
                        # is supervised by the same configuration, peak and timeout checks.
                        if getattr(server,'hat_audition_ramp',None)==token:
                            volume=client.command('GetVolume')
                            if not math.isfinite(volume) or not -60<=volume<=0:
                                client.set_mute(True)
                                server.hat_audition_token=None
                                server.hat_audition_ramp=None
                                atomic_json(destination/'progress.json',dict(stage='試聴ゲイン異常のためミュート'))
                                return
                            next_volume=min(0,volume+5)
                            if next_volume!=volume:
                                client.set_volume(next_volume)
                            if next_volume==0:
                                server.hat_audition_ramp=None
                    finally:
                        client.close()
            except (OSError, ValueError, RuntimeError, KeyError):
                # A control failure must cause mute as soon as the DSP responds again.
                server.hat_audition_deadline = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_bytes(self, payload, content_type, status=200, *, attachment=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        if attachment is not None:
            self.send_header('Content-Disposition', f'attachment; filename="{attachment}"')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def json(self, value, status=200):
        self.send_bytes(json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), 'application/json', status)

    def allowed_origin(self):
        host_headers = self.headers.get_all('Host', [])
        origin = (request_origin(host_headers[0], self.server.server_port, self.server.hostnames)
                  if len(host_headers) == 1 else None)
        if not local_address(self.client_address[0]) or origin is None:
            self.json({'error': 'ローカルLANのアドレスでアクセスしてください'}, 403)
            return None
        return origin

    def do_GET(self):
        if self.allowed_origin() is None:
            return
        files = {'/': ('index.html', 'text/html; charset=utf-8'), '/app.js': ('app.js', 'text/javascript'),
                 '/style.css': ('style.css', 'text/css'), '/mock': ('mock.html', 'text/html; charset=utf-8'),
                 '/mock.js': ('mock.js', 'text/javascript'),
                 '/language.js': ('language.js', 'text/javascript'),
                 '/en.js': ('en.js', 'text/javascript')}
        if self.path in files:
            name, kind = files[self.path]
            self.send_bytes((WEB_DIR/name).read_bytes(), kind)
        elif self.path == '/api/live':
            if audio_booting(self.server):
                self.json(dict(available=False, booting=True, state='Starting'))
            else:
                self.json(live_dsp())
        elif urlsplit(self.path).path == '/api/hat/response':
            try:
                query = parse_qs(urlsplit(self.path).query, max_num_fields=1)
                self.json(playback_response(self.server, query['hash'][0]))
            except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError):
                self.json({'error':'現在のDSP構成の周波数特性を取得できません'}, 409)
        elif self.path == '/api/measurement/settings':
            try:
                config = measurement_settings()
            except ValueError as error:
                self.json({'error': str(error)}, 500)
                return
            except (OSError, KeyError, TypeError):
                self.json({'error': '測定設定を読み込めません'}, 500)
                return
            self.json({'config': config, 'revision': fingerprint(config)})
        elif self.path == '/api/measurement/filter-profile':
            try:
                self.json({'imported': imported_profile(), 'trial': latest_trial()})
            except (ValueError, KeyError, OSError, TypeError) as error:
                self.json({'error': str(error)}, 400)
        elif self.path == '/api/measurement/filter-profile/manual':
            try:
                with self.server.lock:
                    self.json(manual_profile())
            except (ValueError, KeyError, OSError, TypeError) as error:
                self.json({'error': str(error)}, 400)
        elif self.path == '/api/measurement/history':
            self.json(measurement_history())
        elif self.path == '/api/measurement/target-editor':
            try:
                with self.server.lock:
                    self.json(target_editor_state())
            except (ValueError, KeyError, OSError, TypeError) as error:
                self.json({'error': str(error)}, 400)
        elif urlsplit(self.path).path == '/api/measurement/design-candidate':
            try:
                params = parse_qs(urlsplit(self.path).query, max_num_fields=3)
                destination = measurement_directory(params['id'][0])
                candidate = select_candidate(destination, params['target'][0], params['revision'][0])
                self.json(candidate_detail(candidate))
            except (ValueError, KeyError, OSError, TypeError, IndexError) as error:
                self.json({'error': str(error)}, 400)
        elif self.path == '/api/hat/options':
            from . import line_calibration, slot_feedback
            try:
                slot_revision=fingerprint(slot_feedback.policy())
            except (KeyError,ValueError,TypeError,OSError):
                slot_revision=None
            self.json(dict(hat_design_options(load()),line_references=line_calibration.status(),
                           slot_feedback_revision=slot_revision))
        elif urlsplit(self.path).path == '/api/hat/line-calibration':
            from . import line_calibration
            try:
                params = parse_qs(urlsplit(self.path).query, max_num_fields=1)
                folder = hat_profile.directory(params['id'][0])
                if not (folder/line_calibration.SNAPSHOT).is_file():
                    self.json({})
                    return
                report = hat_profile.read(folder/'report.json')
                self.json(line_calibration.results(folder,report))
            except line_calibration.INVALID:
                self.json({'error':'電気校正を確認できません。元の測定結果を表示します。'},400)
        elif urlsplit(self.path).path == '/api/hat/target-preview':
            try:
                params = parse_qs(urlsplit(self.path).query, max_num_fields=14)
                config = load()
                available = hat_design_options(config)
                if params.get('revision') != [available['revision']]:
                    raise ValueError('ターゲット設定が変更されました。再確認してください')
                self.json(hat_target_selection(params.get('target'), available))
            except (ValueError, KeyError, OSError, TypeError) as error:
                self.json({'error': str(error)}, 400)
        elif self.path == '/api/hat/slots':
            self.json(hat_profile.slots())
        elif urlsplit(self.path).path == '/api/hat/design-history':
            from . import web_design
            try:
                query = parse_qs(urlsplit(self.path).query,max_num_fields=1,strict_parsing=True)
                self.json(web_design.archive_detail(query['id'][0]) if query else web_design.library())
            except (ValueError,KeyError,OSError,TypeError):
                self.json({'error':'設計履歴または比較データを確認できません'},400)
        elif self.path == '/api/hat/optimization':
            from . import web_design
            self.json(web_design.status(self.server))
        elif self.path == '/api/hat/offline-sources':
            config = load()
            rows=active_outputs(config)
            sources=[]
            for folder in (RUNS_DIR/'hat_measurement').glob('*/initial-positions'):
                try:
                    run=hat_profile.directory(folder.parent.name)
                    conditions=hat_profile.read(run/'conditions.json')
                    if conditions.get('settings_hash')!=fingerprint(config):
                        continue
                    positions=[]
                    for point in folder.iterdir():
                        if point.is_dir() and all((point/f'ch{r["physical_channel"]}'/'A-configuration.json').is_file()
                            and all(any((point/f'ch{r["physical_channel"]}').glob(f'A-{i}*.npz'))
                                    for i in range(1,config['measurement']['repeats']+1)) for r in rows):
                            positions.append(point.name)
                    if positions:
                        sources.append(dict(id=run.name,positions=sorted(positions),created_at=run.stat().st_mtime))
                except (OSError,ValueError,KeyError,TypeError):
                    continue
            self.json(sorted(sources,key=lambda row:row['created_at'],reverse=True))
        elif self.path == '/api/hat/history':
            self.json(hat_profile.history())
        elif urlsplit(self.path).path == '/api/hat/exchange':
            from .device_export import download
            try:
                params = parse_qs(urlsplit(self.path).query, max_num_fields=4,
                                  strict_parsing=True, keep_blank_values=True)
                filename, mime, payload = download(params)
            except ValueError as error:
                self.json({'error': str(error)}, 400)
            except (OSError, KeyError, IndexError, AttributeError, TypeError, OverflowError):
                self.json({'error': '保存した設計の項目が不足しているか、形式が不正です'}, 400)
            else:
                self.send_bytes(payload, mime, attachment=filename)
        elif urlsplit(self.path).path == '/api/hat/offline-report':
            try:
                import re
                from .hat_report import render_offline
                params=parse_qs(urlsplit(self.path).query,max_num_fields=1)
                job=params['id'][0]
                root=(RUNS_DIR/'offline_design').resolve()
                path=root/job/'report.json'
                if (not re.fullmatch('[a-f0-9]{32}',job) or path.resolve()!=path
                        or not path.is_file()):
                    raise ValueError('保存した仮想設計がありません')
                prediction=hat_profile.read(path)
                if prediction['id']!=job or prediction.get('predicted') is not True:
                    raise ValueError('仮想設計のIDまたは種類が一致しません')
                payload=render_offline(prediction)
                self.send_bytes(payload.encode('utf-8'),'text/html; charset=utf-8',
                                attachment='offline-'+job+'.html')
            except (OSError,ValueError,KeyError,TypeError,IndexError):
                self.json({'error':'仮想比較レポートを生成できません'},400)
        elif urlsplit(self.path).path == '/api/hat/report-html':
            try:
                from .hat_report import render
                params = parse_qs(urlsplit(self.path).query, max_num_fields=1)
                destination = hat_profile.directory(params['id'][0])
                report = hat_profile.read(destination/'report.json')
                manifest = destination/'manifest.json'
                created = hat_profile.read(manifest).get('created_date','') if manifest.is_file() else ''
                payload = render(report, destination.name, created)
                self.send_bytes(payload.encode('utf-8'), 'text/html; charset=utf-8')
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                self.json({'error': str(error)}, 400)
        elif urlsplit(self.path).path == '/api/hat/slot-result':
            try:
                from .slot_feedback import download
                job=parse_qs(urlsplit(self.path).query,max_num_fields=1)['id'][0]
                content,name=download(hat_profile.directory(job),load())
                self.send_bytes(content,'application/json',attachment=name)
            except (KeyError,IndexError,OSError,ValueError,TypeError):
                self.json({'error':'復元済みの実測合格候補がありません'},400)
        elif urlsplit(self.path).path == '/api/hat/report':
            try:
                params = parse_qs(urlsplit(self.path).query, max_num_fields=1)
                destination = hat_profile.directory(params['id'][0])
                manifest = destination/'manifest.json'
                self.json(dict(id=destination.name, report=hat_profile.read(destination/'report.json'),
                               manifest=hat_profile.read(manifest) if manifest.is_file() else None))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                self.json({'error': str(error)}, 400)
        elif self.path == '/api/hat/status':
            try:
                with self.server.lock:
                    job = self.server.job
                    active = self.server.job_kind == 'hat' and ((job is not None and job.poll() is None) or self.server.trial_recovery)
                    pending = hat_profile.pending()
                    saved = hat_profile.saved_candidate()
                    directory = pending or (self.server.destination if self.server.job_kind == 'hat' else None)
                    if directory is None:
                        directory = max((p for p in (RUNS_DIR/'hat_measurement').glob('*') if p.is_dir()),
                                        key=lambda p:p.stat().st_mtime_ns, default=None)
                config = load()
                booting = audio_booting(self.server)
                result = dict(running=active, booting=booting, id=directory.name if directory else None, revision=fingerprint(config),
                              pending=pending.name if pending else None, saved=saved,
                              protected_available=bool(active_outputs(config)),
                              protected=hat_profile.protected_playback_record())
                if not active and pending is None and not booting:
                    result['provisional_source'] = hat_profile.provisional_source(directory, config)
                if directory:
                    for name in ('progress', 'report', 'failure', 'resolution', 'manifest'):
                        path = directory/(name+'.json')
                        if path.is_file():
                            result[name] = json.loads(path.read_text())
                self.json(result)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.json({'error': str(error)}, 400)
        elif self.path == '/api/measurement/status':
            self.json(real_status(self.server))
        elif self.path == '/api/devices':
            self.json(inventory())
        elif self.path == '/api/settings':
            self.json(load())
        elif self.path == '/api/source':
            with self.server.lock:
                config = load()
                live = {} if audio_booting(self.server) else live_dsp()
                capture = config['airplay_capture_device'] if config['source'] == 'airplay' else config.get('hat_workflow', {}).get('playback_device')
                self.json({'source': config['source'], 'capture_channels': capture_channels(config),
                           'live': bool(live.get('available') and live.get('state') == 'Running' and live.get('capture') == capture)})
        elif self.path == '/api/mock-outputs':
            self.json([dict(id=r['id'], name=r['name']) for r in load(CONFIG_DIR/'mock_settings.json')['outputs']
                       if r['enabled'] and not r['muted']])
        elif self.path == '/api/filters':
            with self.server.lock:
                self.json(self.server.sync_mock_filters(load_profile(self.server.mock_config)))
        elif self.path == '/api/status':
            with self.server.lock:
                job, destination = self.server.job, self.server.destination
                job_kind = getattr(self.server, 'job_kind', None)
            result = dict(running=job is not None and job.poll() is None,
                          exit_code=job.poll() if job else None, report=None,
                          hardware_level=latest_usb_level())
            if destination and job_kind == 'mock' and (destination/'progress.json').is_file():
                progress = json.loads((destination/'progress.json').read_text())
                result['stage'] = progress['stage']
                if 'level' in progress:
                    result['level'] = progress['level']
            if destination and job_kind == 'mock' and (destination/'report.json').is_file():
                result['report'] = json.loads((destination/'report.json').read_text())
            if destination and job_kind == 'mock' and (destination/'failure.json').is_file():
                result['failure'] = json.loads((destination/'failure.json').read_text())
            self.json(result)
        else:
            self.json({'error': '未対応の経路'}, 404)

    def do_POST(self):
        origin = self.allowed_origin()
        if origin is None:
            return
        if self.headers.get('Origin') != origin or self.headers.get('Content-Type') != 'application/json':
            self.json({'error': 'リクエスト元が不正'}, 403)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            limit = 32768
            if self.path == '/api/hat/slot-transfer':
                from .slot_transfer import MAX_BYTES
                limit = MAX_BYTES + 65536
            if not 0 < length <= limit:
                raise ValueError('入力サイズが不正')
            body = json.loads(self.rfile.read(length))
            if audio_booting(self.server):
                if self.path not in ('/api/hat/mute','/api/stop'):
                    self.json({'error': 'DSP起動確認中です。完了後に操作してください。'}, 409)
                    return
                self.server.boot_cancel.set()
                if not self.server.boot_complete.wait(3):
                    self.json({'ok':True,'message':'起動時再生復帰の中止を要求しました'})
                    return
            if self.path == '/api/measurement/heartbeat':
                # Publish each monitor token, socket and process as a single session.
                # A slow operation holding the hardware/API lock must not delay heartbeats.
                session = self.server.monitor_session
                if session is None or not isinstance(body.get('token'), str):
                    raise ValueError('測定監視セッションが終了しました')
                job, token, sender = session
                if body['token'] != token or job.poll() is not None:
                    raise ValueError('測定監視セッションが終了しました')
                try:
                    sender.send(struct.pack('d', time.monotonic()))
                except BlockingIOError:
                    pass
                self.json({'ok': True})
                return
            with self.server.lock:
                job = self.server.job
                running = (job is not None and job.poll() is None) or getattr(self.server, 'trial_recovery', False)
                if self.path == '/api/hat/line-calibration':
                    from . import line_calibration
                    if not isinstance(body,dict):
                        raise ValueError('電気校正の入力が不正です')
                    if running or hat_profile.pending() is not None:
                        raise ValueError('測定・適用ジョブの終了を待ってください')
                    if body.get('action')=='preview':
                        if body.get('confirmed') is not True:
                            raise ValueError('機器と配線の一致を確認してください')
                        folder=hat_profile.directory(body['id'])
                        report=hat_profile.read(folder/'report.json')
                        output=body['output']
                        records=line_calibration.snapshot({output:body['revision']},[output])
                        self.json(line_calibration.results(folder,report,records))
                    else:
                        self.json(line_calibration.update(body))
                    return
                elif self.path == '/api/hat/measure-mode':
                    if running:
                        raise ValueError('測定・適用ジョブの終了を待ってください')
                    with hat_profile.hardware_lock():
                        client = CamillaControl()
                        try:
                            client.set_mute(True)
                            if client.command('GetMute') is not True:
                                raise ValueError('DSPのミュートを確認できません')
                        finally:
                            client.close()
                    self.server.hat_audition_token = None
                elif self.path == '/api/hat/mute':
                    if job is not None and job.poll() is None:
                        job.terminate()
                    client = CamillaControl()
                    try:
                        client.set_mute(True)
                    finally:
                        client.close()
                    self.server.hat_audition_token = None
                elif self.path == '/api/hat/optimization' and body.get('action')=='cancel':
                    if (body.get('confirmed') is not True or not running or self.server.job_kind!='optimization'
                            or self.server.destination.name!=body.get('id') or job.poll() is not None):
                        raise ValueError('指定の最適化は実行中ではありません')
                    job.terminate()
                    from . import web_design
                    self.json(web_design.status(self.server))
                    return
                elif self.path == '/api/stop':
                    if job is not None and job.poll() is None:
                        job.terminate()
                elif self.path == '/api/hat/resume-position':
                    if (job is None or job.poll() is not None or self.server.job_kind != 'hat'
                            or not self.server.monitor_token or body.get('token') != self.server.monitor_token
                            or body.get('confirmed') is not True or body.get('id') != self.server.destination.name):
                        raise ValueError('位置変更の再開には測定を開始した画面からの確認が必要です')
                    directory = self.server.destination
                    progress = hat_profile.read(directory/'progress.json')
                    if (not progress.get('confirmation') or body.get('confirmation') != progress['confirmation']
                            or body.get('position') != progress.get('position')):
                        raise ValueError('現在のマイク位置変更を確認してください')
                    if hat_profile.read(directory/'conditions.json')['settings_hash'] != fingerprint(load()):
                        raise ValueError('位置変更待機中に設定が変わりました')
                    try:
                        self.server.monitor_socket.send(struct.pack('d', time.monotonic()))
                    except BlockingIOError:
                        raise ValueError('測定監視の更新を待ってから再開してください')
                    atomic_json(directory/'position-confirmation.json', progress)
                elif self.path == '/api/hat/audition-heartbeat':
                    token = getattr(self.server, 'hat_audition_token', None)
                    if not token or body.get('token') != token or time.monotonic() >= self.server.hat_audition_deadline:
                        raise ValueError('試聴監視セッションが終了しました')
                    self.server.hat_audition_deadline = time.monotonic()+load()['hat_workflow']['monitor_timeout_s']
                elif running:
                    raise ValueError('測定ジョブの実行中です')
                elif self.path in ('/api/settings', '/api/source', '/api/measurement/start',
                                    '/api/measurement/filter-profile/preview', '/api/measurement/filter-profile/trial') and hat_profile.pending() is not None:
                    raise ValueError('車載測定候補を保存または復元してから操作してください')
                elif self.path in ('/api/measurement/start', '/api/measurement/filter-profile/preview', '/api/source') and (
                        RUNS_DIR/'usb_filter_trials'/'active.json').exists():
                    raise ValueError('適用中のフィルターを基準構成へ復元してから操作してください')
                elif self.path == '/api/measurement/filter-profile/export':
                    destination = measurement_directory(body['id'])
                    candidate = select_candidate(destination, body.get('target_profile'), body.get('candidate_revision'))
                    self.json(from_candidate(candidate))
                    return
                elif self.path == '/api/measurement/filter-profile/import':
                    self.json(import_profile(body['profile']))
                    return
                elif self.path == '/api/measurement/filter-profile/manual':
                    self.json(save_manual_profile(body['outputs'], body['revision']))
                    return
                elif self.path == '/api/measurement/target-editor':
                    self.json(save_custom_target(body['points'], body['revision']))
                    return
                elif self.path == '/api/measurement/filter-profile/preview':
                    expected_route = None
                    if body.get('source') == 'candidate':
                        candidate = select_candidate(measurement_directory(body['id']), body.get('target_profile'),
                                                     body.get('candidate_revision'))
                        profile = from_candidate(candidate)
                        expected_route = candidate_route(candidate)
                    elif body.get('source') == 'imported':
                        imported = imported_profile()
                        if imported is None or body.get('revision') != imported['revision']:
                            raise ValueError('インポート候補が変更されました')
                        profile = imported['profile']
                    elif body.get('source') == 'manual':
                        manual = manual_profile()
                        if body.get('revision') != manual['revision']:
                            raise ValueError('手動設定が変更されました')
                        profile = manual['profile']
                    else:
                        raise ValueError('候補の種類が不正です')
                    destination = RUNS_DIR/'usb_filter_trials'/uuid.uuid4().hex
                    destination.mkdir(parents=True)
                    atomic_json(destination/'profile.json', profile)
                    manifest = prepare_trial(profile, destination, expected_route)
                    self.json(dict(manifest, id=destination.name, revision=fingerprint(manifest)))
                    return
                elif self.path == '/api/measurement/filter-profile/trial':
                    destination = trial_directory(body['id'])
                    manifest = json.loads((destination/'manifest.json').read_text())
                    if (body.get('confirmed') is not True or body.get('revision') != fingerprint(manifest)
                            or not any(row['filters'] for row in manifest['channels'])):
                        raise ValueError('試験適用条件の明示承認が必要です')
                    mode = body.get('mode', 'trial')
                    if mode not in ('trial', 'playback'):
                        raise ValueError('適用方法が不正です')
                    if (destination/'trial_state.json').exists():
                        raise ValueError('試験済み構成です。再検証してください')
                    marker = RUNS_DIR/'usb_filter_trials'/'active.json'
                    if marker.exists():
                        raise ValueError('前回の試験復元を確認してください')
                    atomic_json(destination/'approval.json', dict(confirmed=True, manifest_hash=fingerprint(manifest), mode=mode))
                    if self.server.monitor_socket is not None:
                        self.server.monitor_socket.close()
                    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
                    sender.setblocking(False)
                    receiver.setblocking(False)
                    try:
                        sender.send(struct.pack('d', time.monotonic()))
                        atomic_json(marker,dict(id=destination.name))
                        self.server.job = subprocess.Popen(
                            [sys.executable, '-m', 'script.raspi_drc.usb_trial', '--id', destination.name,
                             '--monitor-fd', str(receiver.fileno())], pass_fds=(receiver.fileno(),),
                            cwd=PROJECT_ROOT, env={**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1'},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    except OSError:
                        marker.unlink(missing_ok=True)
                        sender.close()
                        raise
                    finally:
                        receiver.close()
                    self.server.monitor_socket = sender
                    self.server.monitor_token = uuid.uuid4().hex
                    self.server.monitor_session = (self.server.job, self.server.monitor_token, sender)
                    self.server.destination = destination
                    self.server.job_kind = 'trial'
                    self.server.trial_recovery = True
                    threading.Thread(target=watch_trial,args=(self.server,self.server.job,destination),daemon=True).start()
                    self.json({'id':destination.name,'token':self.server.monitor_token})
                    return
                elif self.path == '/api/measurement/filter-profile/recover':
                    if body.get('confirmed') is not True:
                        raise ValueError('復元再試行の承認が必要です')
                    destination = trial_directory(body['id'])
                    marker = RUNS_DIR/'usb_filter_trials'/'active.json'
                    if not marker.is_file() or json.loads(marker.read_text())['id'] != destination.name:
                        raise ValueError('復元対象の試験がありません')
                    recover_trial(destination)
                    marker.unlink(missing_ok=True)
                elif self.path == '/api/measurement/filter-profile/resume':
                    if body.get('confirmed') is not True:
                        raise ValueError('通常再生復帰の承認が必要です')
                    resume_restored(trial_directory(body['id']))
                elif self.path == '/api/measurement/design':
                    destination = measurement_directory(body['id'])
                    conditions = json.loads((destination/'conditions.json').read_text())
                    if not matches_baseline(conditions, measurement_settings()):
                        raise ValueError('以前のDSP基準で測定されたデータです。現在の基準で再測定してください')
                    report = json.loads((destination/'report.json').read_text())
                    if (report.get('complete') is not True or report.get('position') != 'listening_center'
                            or [row['channel'] for row in report['channels']] != [1, 2]):
                        raise ValueError('完了済みの左右リスニング位置測定が必要')
                    additional = body.get('additional', [])
                    if not isinstance(additional, list) or len(additional) not in (0, 2):
                        raise ValueError('3点設計には左・右の測定IDが必要')
                    if additional and body.get('confirmed') is not True:
                        raise ValueError('測定点間でアンプ音量・配線・条件が同じことを確認してください')
                    arguments = []
                    if additional:
                        arguments = ['--additional', *[measurement_directory(run_id).name for run_id in additional]]
                    (destination/'design_failure.json').unlink(missing_ok=True)
                    self.server.job = subprocess.Popen(
                        [sys.executable, '-m', 'script.raspi_drc.usb_design', destination.name, *arguments], cwd=PROJECT_ROOT,
                        env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self.server.destination = destination
                    self.server.job_kind = 'design'
                elif self.path == '/api/hat/provisional':
                    config = load()
                    if body.get('confirmed') is not True or body.get('revision') != fingerprint(config):
                        raise ValueError('暫定適用条件の明示承認が必要です')
                    if (RUNS_DIR/'usb_filter_trials'/'active.json').exists():
                        raise ValueError('以前の試験構成を復元してください')
                    self.json(hat_profile.apply_provisional(hat_profile.directory(body['id']), config))
                    return
                elif self.path == '/api/hat/register-provisional':
                    if body.get('confirmed') is not True:
                        raise ValueError('合成応答未確認の常用登録には明示承認が必要です')
                    adoption = hat_profile.adopt(hat_profile.directory(body['id']), load(), register_provisional=True)
                    self.server.hat_audition_token = None
                    self.json(adoption)
                    return
                elif self.path == '/api/hat/slot-transfer':
                    from .slot_transfer import transfer
                    try:
                        self.json(transfer(body))
                    except (AttributeError, IndexError, OverflowError, RuntimeError, subprocess.SubprocessError):
                        self.json({'error':'フィルターの形式またはDSPの検証結果を確認してください'}, 400)
                    return
                elif self.path == '/api/hat/slot-save':
                    if body.get('confirmed') is not True:
                        raise ValueError('スロット登録の確認が必要です')
                    self.json(hat_profile.save_slot(body['slot'],body['id'],body['name'],load()))
                    return
                elif self.path == '/api/hat/slot-activate':
                    if body.get('confirmed') is not True:
                        raise ValueError('スロット切替の確認が必要です')
                    result=hat_profile.activate_slot(body['slot'],load())
                    self.server.hat_audition_token=None
                    self.json(result)
                    return
                elif self.path == '/api/hat/adopt':
                    if body.get('confirmed') is not True:
                        raise ValueError('恒久採用の明示承認が必要です')
                    adoption = hat_profile.adopt(hat_profile.directory(body['id']), load())
                    self.server.hat_audition_token = None
                    self.json(adoption)
                    return
                elif self.path == '/api/hat/restore':
                    if body.get('confirmed') is not True:
                        raise ValueError('復元の明示承認が必要です')
                    hat_profile.restore(hat_profile.directory(body['id']))
                    self.server.hat_audition_token = None
                elif self.path in ('/api/hat/volume', '/api/hat/playback'):
                    if body.get('confirmed') is not True:
                        raise ValueError('通常再生・音量変更の明示承認が必要です')
                    if body.get('mode') == 'protected':
                        config = load()
                        if body.get('revision') != fingerprint(config):
                            raise ValueError('設定が変更されました。再確認してください')
                        delta = body.get('delta') if self.path == '/api/hat/volume' else None
                        if self.path == '/api/hat/volume' and (type(delta) is not int or delta not in (-1, 1)):
                            raise ValueError('音量変更条件不正')
                        if (RUNS_DIR/'usb_filter_trials'/'active.json').exists():
                            raise ValueError('以前の試験構成を復元してください')
                        hat_profile.protected_playback(config, delta=delta)
                        self.json({'ok': True})
                        return
                    directory = hat_profile.directory(body['id'])
                    pending = hat_profile.pending()
                    saved = hat_profile.saved_candidate()
                    if directory != pending and (not saved or saved['id'] != directory.name):
                        raise ValueError('採用待ちまたは保存済みの構成を選択してください')
                    report = json.loads((directory/'report.json').read_text())
                    provisional = directory == pending and report.get('provisional') is True
                    registered = bool(saved and saved['id'] == directory.name and saved.get('provisional') and report.get('provisional') is True)
                    if not (report['complete'] or provisional or registered) or report['settings_hash'] != fingerprint(load()):
                        raise ValueError('設定変更または未完了の測定です')
                    with hat_profile.hardware_lock():
                        client = CamillaControl()
                        try:
                            if (client.command('GetState') != 'Running'
                                    or fingerprint(json.loads(client.command('GetConfigJson'))) != report['configuration_hash']):
                                raise ValueError('適用構成が変更されました')
                            if client.command('GetClippedSamples') not in (0, report.get('clipped_samples')):
                                raise ValueError('クリップ発生のためミュートしました')
                            if self.path == '/api/hat/playback':
                                idle_limit = hat_profile.PROVISIONAL_INPUT_IDLE_MAX_DBFS if provisional or registered else -100
                                peaks = client.command('GetCaptureSignalPeak')
                                if (client.command('GetMute') is not True or not peaks
                                        or not all(math.isfinite(peak) for peak in peaks) or max(peaks) >= idle_limit):
                                    raise ValueError('ミュート・音源停止を確認してください')
                                client.set_volume(-60 if directory == pending else 0)
                                client.set_mute(False)
                                if directory == pending:
                                    manifest = hat_profile.read(directory/'manifest.json')
                                    caps = [-100 if row['muted'] else row['cap_dbfs'] for row in manifest['outputs']]
                                    token = uuid.uuid4().hex
                                    self.server.hat_audition_token = token
                                    self.server.hat_audition_ramp = token
                                    self.server.hat_audition_deadline = time.monotonic()+load()['hat_workflow']['monitor_timeout_s']
                                    threading.Thread(target=watch_hat_audition,
                                        args=(self.server, token, directory, report, caps), daemon=True).start()
                                    self.json({'token':token})
                                    return
                            else:
                                delta = body.get('delta')
                                if directory == pending and (body.get('token') != self.server.hat_audition_token
                                        or not self.server.hat_audition_token or time.monotonic() >= self.server.hat_audition_deadline):
                                    raise ValueError('試聴監視セッションが終了しました')
                                if client.command('GetMute') is not False or type(delta) is not int or delta not in (-1,1):
                                    raise ValueError('音量変更条件不正')
                                if directory == pending:
                                    self.server.hat_audition_ramp = None
                                client.set_volume(max(-60, min(0, client.command('GetVolume')+delta)))
                        except BaseException:
                            client.set_mute(True)
                            raise
                        finally:
                            client.close()
                elif self.path == '/api/hat/design-history':
                    from . import web_design
                    self.json(web_design.archive_command(body))
                    return
                elif self.path == '/api/hat/optimization':
                    from . import web_design
                    self.json(web_design.command(self.server,body))
                    return
                elif self.path == '/api/hat/offline-design':
                    if running:
                        raise ValueError('測定・適用ジョブの終了を待ってください')
                    from .virtual_design import from_run
                    config=load()
                    settings_hash=fingerprint(config)
                    if body.get('revision')!=settings_hash:
                        raise ValueError('設定が変更されました。再確認してください')
                    available=hat_design_options(config)
                    if body.get('target_revision')!=available['revision']:
                        raise ValueError('ターゲット設定が変更されました')
                    target=hat_target_selection(body.get('targets',['standard']),available)
                    from . import development_baseline
                    source=hat_profile.directory(body['id'])
                    config=development_baseline.offline_config(config,source)
                    config['target_points']=target['target_points']
                    prediction=from_run(source,config,settings_hash=settings_hash,joint_study=True)
                    self.json(prediction)
                    return
                elif self.path == '/api/hat/start':
                    if body.get('confirmed') is not True:
                        raise ValueError('車載測定条件の承認が必要です')
                    if (RUNS_DIR/'hat_measurement'/'active.json').exists():
                        raise ValueError('前回の車載測定復元が未完了です')
                    config = prepared_config(load())
                    if body.get('revision') != fingerprint(config):
                        raise ValueError('設定が変更されました。再確認してください')
                    raw_options=body.get('options',{})
                    diagnostic_request=raw_options.get('diagnostic_request') if isinstance(raw_options,dict) else None
                    if diagnostic_request is not None:
                        from . import diagnostics
                        if not isinstance(diagnostic_request,dict):
                            raise ValueError('診断測定条件不正')
                        diagnostic_request=diagnostics.request(config,**diagnostic_request)
                        if diagnostic_request['mode']=='loopback' and diagnostic_request['output'] not in diagnostics.LOOPBACK_PORTS:
                            raise ValueError('電気測定は専用のOUT 7・8を選択してください')
                        if diagnostic_request['mode']=='loopback' and body.get('loopback_confirmed') is not True:
                            raise ValueError('アンプ切離し・ラインループバック配線の明示承認が必要です')
                        if diagnostic_request['mode']=='spl_reference' and body.get('reference_confirmed') is not True:
                            raise ValueError('既知の校正基準音圧と入力ゲインの承認が必要です')
                    if diagnostic_request is None and config['hat_workflow'].get('combined_measurement_groups') and len(active_outputs(config)) > 1 and body.get('combined_confirmed') is not True:
                        raise ValueError('複数出力の合成測定承認が必要です')
                    options = body.get('options', {})
                    if not isinstance(options, dict):
                        raise ValueError('設計条件不正')
                    available = hat_design_options(config)
                    if options and options.get('target_revision') != available['revision']:
                        raise ValueError('ターゲット設定が変更されました。再確認してください')
                    target = hat_target_selection(options.get('targets', [options.get('target', 'standard')]), available)
                    mode = options.get('snr_mode',config['quality']['snr_mode'])
                    if mode not in ('quiet','engine_running') or any(type(options.get(key,False)) is not bool for key in ('fir','fir_only','timing','crossover','compare_filters','diagnostic_optimization','electrical_diagnostics','virtual_design','measurement_only','input_eq_only')) or options.get('fir_only') and not options.get('fir'):
                        raise ValueError('測定・高度補正条件不正')
                    if (options.get('fir') or options.get('timing')) and not available['advanced']:
                        raise ValueError('高度補正設定がありません')
                    layout = options.get('layout', 'single')
                    positions = selected_positions(config, layout, options.get('position'))
                    if options.get('timing') and (len(active_outputs(config))<2 or not config['hat_workflow'].get('combined_measurement_groups')):
                        raise ValueError('時間補正には複数出力の合成測定が必要です')
                    fixed_crossover_plan = None
                    fixed_trial = options.get('fixed_crossover_trial')
                    if fixed_trial is not None:
                        from . import crossover
                        if options.get('crossover') or body.get('resume_from') is not None or not available['crossover']:
                            raise ValueError('固定クロスオーバーは新規基準測定で実行してください')
                        fixed_crossover_plan = deepcopy(available['crossover'])
                        fixed_crossover_plan['trials'] = [fixed_trial]
                        crossover.fixed_config(config, fixed_crossover_plan)
                    crossover_plan = None
                    crossover_trial = options.get('crossover_trial')
                    manual_delays = options.get('manual_delays')
                    manual_adjustments = options.get('manual_output_adjustments')
                    if options.get('crossover'):
                        from . import crossover
                        if body.get('resume_from') is not None or not available['crossover']:
                            raise ValueError('クロスオーバー探索は新規測定で実行してください')
                        crossover_plan = deepcopy(available['crossover'])
                        if manual_delays is not None:
                            if (not isinstance(manual_delays,dict) or set(manual_delays)!={r['id'] for r in active_outputs(config)}
                                    or any(type(v) is not int or not 0<=v<=config['hat_workflow']['advanced']['timing_max_ms']*config['sample_rate']/1000 for v in manual_delays.values())):
                                raise ValueError('手動遅延設定不正')
                        if crossover_trial is not None:
                            crossover_plan['trials'] = [crossover_trial]
                            crossover.search_options(config,active_outputs(config),crossover_plan)
                    elif crossover_trial is not None or manual_delays is not None or manual_adjustments is not None:
                        raise ValueError('手動クロスオーバー候補を有効にしてください')
                    if mode=='engine_running' and options.get('engine_confirmed') is not True:
                        raise ValueError('エンジン稼働時の測定条件を承認してください')
                    requested_manual_filters = options.get('manual_filters')
                    if requested_manual_filters is not None:
                        from .filters import validate_filters
                        if options.get('fir_only') or not isinstance(requested_manual_filters,dict) or set(requested_manual_filters)!={r['id'] for r in active_outputs(config)}:
                            raise ValueError('手動PEQの出力指定不正')
                        requested_manual_filters={o:validate_filters(config,o,values) for o,values in requested_manual_filters.items()}
                    options = dict(target=target['id'],target_ids=target['ids'],target_name=target['name'],target_points=target['target_points'],snr_mode=mode,layout=layout,
                                   fir=options.get('fir',False),fir_only=options.get('fir_only',False),timing=options.get('timing',False),
                                   crossover=options.get('crossover',False),crossover_plan=crossover_plan,
                                   compare_filters=options.get('compare_filters',False))
                    if fixed_crossover_plan is not None:
                        options['fixed_crossover_plan'] = fixed_crossover_plan
                    if raw_options.get('microphone_orientation_deg') is not None:
                        from .model import number
                        angle=raw_options['microphone_orientation_deg']
                        number(angle,0,180,'マイクの向き')
                        options['microphone_orientation_deg']=angle

                    if raw_options.get('position') is not None:
                        options['position']=raw_options['position']
                    if raw_options.get('input_eq_only'):
                        if layout!='multi' or not raw_options.get('virtual_design') or not options['timing'] or options.get('crossover') or raw_options.get('measurement_only'):
                            raise ValueError('入力EQ反復は固定クロスの3地点測定に限定します')
                        options['input_eq_only']=True
                        source=raw_options.get('input_eq_source')
                        if source is not None:
                            hat_profile.directory(source)
                            options['input_eq_source']=source
                    elif raw_options.get('input_eq_source') is not None:
                        raise ValueError('入力EQ基準の指定条件不正')
                    if raw_options.get('measurement_only'):
                        if not raw_options.get('virtual_design') or not options['timing'] or diagnostic_request is not None:
                            raise ValueError('基準測定専用モードの条件不正')
                        options['measurement_only']=True
                    if raw_options.get('virtual_design'):
                        if not raw_options.get('measurement_only') and raw_options.get('diagnostic_optimization') is not True:
                            raise ValueError('自動補正の実測採否にはTHD・音量別周波数特性の検証が必要です')
                        if diagnostic_request is not None or not options['compare_filters'] or requested_manual_filters is not None or manual_delays is not None or manual_adjustments is not None or crossover_trial is not None:
                            raise ValueError('仮想自動補正は個別手動指定と併用できません')
                        options['virtual_design']=True
                        options['optimization_revision']=available['optimization_revision']
                    if manual_delays is not None:
                        options['manual_delays']=manual_delays
                    if manual_adjustments is not None:
                        from .model import number
                        if not isinstance(manual_adjustments,dict) or set(manual_adjustments)!={r['id'] for r in active_outputs(config)}:
                            raise ValueError('手動出力調整不正')
                        for a in manual_adjustments.values():
                            if not isinstance(a,dict) or set(a)!={'trim_db','polarity'} or type(a['polarity']) is not int or a['polarity'] not in (-1,1):
                                raise ValueError('手動出力調整不正')
                            number(a['trim_db'],-12,0,'出力ゲイントリム')
                        options['manual_output_adjustments']=manual_adjustments

                    if requested_manual_filters is not None:
                        options['manual_filters']=requested_manual_filters
                    if diagnostic_request is not None:
                        options=dict(layout='single',snr_mode=mode,diagnostic_request=diagnostic_request,crossover=False,compare_filters=False,diagnostics_revision=fingerprint(available['diagnostics']))
                    elif raw_options.get('diagnostic_optimization'):
                        if body.get('resume_from') is not None:
                            raise ValueError('歪み制約付き設計は新規測定で実行してください')
                        options['diagnostic_optimization']=True
                        options['diagnostics_revision']=fingerprint(available['diagnostics'])

                    if raw_options.get('electrical_diagnostics'):
                        from . import diagnostics
                        if body.get('loopback_confirmed') is not True or diagnostic_request is not None:
                            raise ValueError('専用ループバック配線と測定の確認が必要です')
                        for output, adc in diagnostics.LOOPBACK_PORTS.items():
                            diagnostics.request(config,'loopback',output,adc)
                        options['electrical_diagnostics'] = True
                        options['diagnostics_revision'] = fingerprint(available['diagnostics'])
                    if raw_options.get('electrical_source_run') is not None:
                        from .hat_workflow import saved_electrical_diagnostics
                        if raw_options.get('electrical_diagnostics') or raw_options.get('retry_from') is not None:
                            raise ValueError('電気診断条件の重複')
                        saved_electrical_diagnostics(config,raw_options['electrical_source_run'])
                        options['electrical_source_run']=raw_options['electrical_source_run']
                    if raw_options.get('independent_outputs') is True:
                        from .four_branch import validate_request
                        validate_request(config,options)
                        options['independent_outputs']=True
                    if raw_options.get('phase_diagnostic') is True:
                        if not options.get('measurement_only') or raw_options.get('retry_from') is not None:
                            raise ValueError('独立位相診断の条件不正')
                        options['phase_diagnostic']=True
                        if raw_options.get('center_v2') is True:
                            options['center_v2']=True
                            if raw_options.get('door_phase_trial') is True:
                                options['door_phase_trial']=True
                            if 'center_stage' in raw_options:
                                options['center_stage']=raw_options['center_stage']
                        if 'phase_targets' in raw_options:
                            chosen=raw_options['phase_targets']
                            if not isinstance(chosen,list) or not chosen or any(not isinstance(k,str) for k in chosen):
                                raise ValueError('位相診断の対象不正')
                            options['phase_targets']=chosen
                            if raw_options.get('phase_door_reserve_step') is True:
                                options['phase_door_reserve_step']=True
                    if raw_options.get('reference_output') is not None:
                        if not raw_options.get('measurement_only') or (raw_options.get('retry_from') is None and not options.get('phase_diagnostic')) or raw_options['reference_output'] not in {r['id'] for r in active_outputs(config)}:
                            raise ValueError('固定基準出力の指定条件不正')
                        options['reference_output']=raw_options['reference_output']
                    if raw_options.get('reference_band') is not None:
                        from .model import band
                        if not options.get('reference_output'):
                            raise ValueError('基準マーカー帯域の指定条件不正')
                        row=next(r for r in active_outputs(config) if r['id']==options['reference_output'])
                        low,high=band(raw_options['reference_band'],max(row['measurement_hz'][0]*1.1,1000),
                                      min(row['measurement_hz'][1]/1.1,8000),'基準マーカー帯域')
                        if high/low<2:
                            raise ValueError('基準マーカー帯域が狭すぎます')
                        options['reference_band']=[low,high]
                    if raw_options.get('reference_target_bands') is not None:
                        from .model import band
                        requested=raw_options['reference_target_bands']
                        active={r['id']:r for r in active_outputs(config)}
                        if not options.get('reference_output') or not isinstance(requested,dict) or set(requested)-set(active):
                            raise ValueError('補足基準スイープ指定不正')
                        checked={}
                        for output,values in requested.items():
                            low,high=band(values,*active[output]['measurement_hz'],'補足基準スイープ帯域')
                            if high/low<2.5:
                                raise ValueError('補足基準スイープ帯域が狭すぎます')
                            checked[output]=[low,high]
                        options['reference_target_bands']=checked
                    if raw_options.get('retry_from') is not None:
                        from .hat_workflow import measurement_budget
                        options['retry_from'] = raw_options['retry_from']
                        if 'common_cut_trial' in raw_options:
                            if not isinstance(raw_options['common_cut_trial'],dict) or not raw_options['common_cut_trial']:
                                raise ValueError('共通カット比較の指定不正')
                            options['common_cut_trial']=raw_options['common_cut_trial']
                        if 'polarity_trial_output' in raw_options:
                            if not isinstance(raw_options['polarity_trial_output'],str) or not raw_options['polarity_trial_output']:
                                raise ValueError('極性比較の対象不正')
                            options['polarity_trial_output']=raw_options['polarity_trial_output']
                        if 'bass_outputs' in raw_options:
                            options['bass_outputs'] = raw_options['bass_outputs']
                        if 'bass_groups' in raw_options:
                            options['bass_groups'] = raw_options['bass_groups']
                        options['same_conditions_confirmed'] = raw_options.get('same_conditions_confirmed') is True
                        measurement_budget(config, options)
                    if raw_options.get('multipoint_budget') is not None:
                        from .hat_workflow import measurement_budget
                        options['multipoint_budget'] = raw_options['multipoint_budget']
                        measurement_budget(config, options)
                    if 'development' in raw_options:
                        from . import development_baseline
                        options['development']=raw_options['development']
                        development_baseline.verify(config,options,RUNS_DIR.parent)
                    if not options['crossover']:
                        options.pop('crossover'); options.pop('crossover_plan',None)
                    if not options['compare_filters']:
                        options.pop('compare_filters')
                    if (RUNS_DIR/'usb_filter_trials'/'active.json').exists():
                        raise ValueError('以前の試験構成を復元してください')
                    resume_from = body.get('resume_from')
                    if resume_from is not None:
                        hat_profile.directory(resume_from)
                    references = None
                    if body.get('line_references'):
                        from . import line_calibration
                        ports = []
                        if diagnostic_request and diagnostic_request['mode']=='loopback':
                            ports = [diagnostic_request['output']]
                        elif diagnostic_request is None and options.get('electrical_diagnostics'):
                            ports = list(line_calibration.PAIRS)
                        if not ports or body.get('line_wiring_confirmed') is not True:
                            raise ValueError('電気校正の機器・配線条件を確認してください')
                        references = line_calibration.snapshot(body['line_references'],ports)
                    if 'slot_feedback' in raw_options:
                        from . import slot_feedback
                        if resume_from or diagnostic_request:
                            raise ValueError('スロット比較は新規測定専用です')
                        approval=slot_feedback.selection(config,options,raw_options['slot_feedback'])
                        if raw_options.get('slot_feedback_revision')!=approval['policy']:
                            raise ValueError('スロット比較の条件を再確認してください')
                        options['slot_feedback']=approval
                    destination = RUNS_DIR/'hat_measurement'/uuid.uuid4().hex
                    destination.mkdir(parents=True)
                    if references:
                        atomic_json(destination/line_calibration.SNAPSHOT,references)
                    atomic_json(destination/'conditions.json', dict(settings_hash=fingerprint(config), config=config,
                                                                   combined_confirmed=body.get('combined_confirmed') is True,options=options,
                                                                   resume_from=resume_from))
                    if self.server.monitor_socket is not None:
                        self.server.monitor_socket.close()
                    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
                    sender.setblocking(False)
                    try:
                        sender.send(struct.pack('d', time.monotonic()))
                        atomic_json(RUNS_DIR/'hat_measurement'/'active.json', dict(id=destination.name))
                        self.server.job = subprocess.Popen(
                            [sys.executable, '-m', 'script.raspi_drc.hat_workflow', '--destination', str(destination),
                             '--monitor-fd', str(receiver.fileno())], pass_fds=(receiver.fileno(),), cwd=PROJECT_ROOT,
                            env={**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1'},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    except OSError:
                        (RUNS_DIR/'hat_measurement'/'active.json').unlink(missing_ok=True)
                        sender.close()
                        raise
                    finally:
                        receiver.close()
                    self.server.monitor_socket = sender
                    self.server.monitor_token = uuid.uuid4().hex
                    self.server.monitor_session = (self.server.job, self.server.monitor_token, sender)
                    self.server.destination = destination
                    self.server.job_kind = 'hat'
                    self.server.trial_recovery = True
                    threading.Thread(target=recover_hat,args=(self.server,self.server.job,destination),daemon=True).start()
                    self.json(dict(id=destination.name, token=self.server.monitor_token))
                    return
                elif self.path == '/api/measurement/start':
                    if body.get('confirmed') is not True:
                        raise ValueError('実機測定の承認が必要です')
                    config = measurement_settings()
                    if body.get('revision') != fingerprint(config):
                        raise ValueError('測定条件が変更されました。再確認してください')
                    lowest_cap = min(config['output_limit_options_dbfs'])
                    config = measurement_conditions(config, body['channels'], body['position'], body.get('output_limit_dbfs'))
                    if config['output_limit_dbfs'] > lowest_cap and body.get('cap_confirmed') is not True:
                        raise ValueError('出力上限引き上げの明示承認が必要です')
                    destination = RUNS_DIR/'usb_measurement'/uuid.uuid4().hex
                    destination.mkdir(parents=True)
                    atomic_json(destination/'conditions.json', config)
                    if self.server.monitor_socket is not None:
                        self.server.monitor_socket.close()
                    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
                    sender.setblocking(False)
                    receiver.setblocking(False)
                    try:
                        sender.send(struct.pack('d', time.monotonic()))
                        self.server.job = subprocess.Popen(
                            [sys.executable, '-m', 'script.raspi_drc.usb_measurement', '--destination', str(destination),
                             '--monitor-fd', str(receiver.fileno())], pass_fds=(receiver.fileno(),),
                            cwd=PROJECT_ROOT, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    except OSError:
                        sender.close()
                        raise
                    finally:
                        receiver.close()
                    self.server.monitor_socket = sender
                    self.server.monitor_token = uuid.uuid4().hex
                    self.server.monitor_session = (self.server.job, self.server.monitor_token, sender)
                    self.server.destination = destination
                    self.server.job_kind = 'real'
                    self.json({'id': destination.name, 'token': self.server.monitor_token})
                    return
                elif self.path == '/api/source':
                    if body.get('confirmed') is not True:
                        raise ValueError('入力切替の確認が必要です')
                    previous = load()
                    config = select_source(previous, body['source'], preserve_output_settings=True)
                    hat_profile.switch_input(previous, config)
                    self.json({'source': config['source'], 'capture_channels': capture_channels(config),
                               'live': True})
                    return
                elif self.path == '/api/settings':
                    if body.get('confirmed') is not True:
                        raise ValueError('保護設定変更の確認が必要です')
                    cfg = load()
                    row = next(r for r in cfg['outputs'] if r['id'] == body['id'])
                    if row['physical_channel'] in (7, 8) and body['enabled']:
                        raise ValueError('OUT 7・8 は専用ループバック出力です')
                    if row['protection_hz'] != body['protection_hz']:
                        row.update(measurement_hz=None, correction_hz=None)
                    row.update(protection_hz=body['protection_hz'], enabled=body['enabled'],
                               order=body.get('order', row.get('order')), muted=True, approved=False)
                    if body.get('approve_measurement') is True:
                        if not row['enabled']:
                            raise ValueError('有効出力のみ測定承認できます')
                        for key in ('measurement_hz', 'correction_hz', 'cap_dbfs', 'initial_dbfs', 'measurement_max_dbfs', 'network'):
                            row[key] = body[key]
                        row.update(approved=True, muted=False)
                        prepared_config(cfg, [row['id']])
                    elif body.get('approve_playback') is True:
                        if not row['enabled']:
                            raise ValueError('有効出力のみ再生保護を承認できます')
                        row.update(approved=True, muted=False, cap_dbfs=body['cap_dbfs'], network=body['network'],
                                   measurement_hz=None, correction_hz=None, initial_dbfs=None, measurement_max_dbfs=None)
                    validate(cfg)
                    hat_profile.invalidate_startup(cfg)
                    atomic_json(CONFIG_DIR/'settings.json', cfg)
                elif self.path == '/api/filters':
                    config = self.server.mock_config
                    if not isinstance(body.get('revision'), str):
                        raise ValueError('フィルター改訂IDが必要です')
                    profile = update_profile(config, body['output'], body['filters'], body['revision'])
                    self.json(self.server.sync_mock_filters(profile))
                    return
                elif self.path == '/api/mock':
                    if body.get('confirmed') is not True:
                        raise ValueError('模擬実行の確認が必要')
                    output = body['output']
                    if output == 'all':
                        arguments = ['--all']
                    elif output in {r['id'] for r in load(CONFIG_DIR/'mock_settings.json')['outputs'] if r['enabled'] and not r['muted']}:
                        arguments = ['--output', output, '--publish']
                    else:
                        raise ValueError('模擬出力IDが不正')
                    destination = RUNS_DIR/'raspi_mock'/uuid.uuid4().hex
                    self.server.destination = destination
                    self.server.job_kind = 'mock'
                    self.server.job = subprocess.Popen(
                        [sys.executable, '-m', 'script.raspi_drc.workflow', *arguments,
                         '--destination', str(destination)], cwd=PROJECT_ROOT,
                        env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    self.json({'error': '未対応の経路'}, 404)
                    return
            self.json({'ok': True})
        except ValueError as error:
            self.json({'error': str(error)}, 400)
        except (KeyError, TypeError, StopIteration, OSError, RecursionError, OverflowError):
            self.json({'error': '設定・入力またはジョブ状態を確認してください'}, 400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--host', choices=('0.0.0.0', '127.0.0.1'), default='0.0.0.0')
    args = parser.parse_args()
    def stop_service(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_service)
    from .power_sequence import boot_seconds, hat_boot
    boot_thread = None
    service_boot = bool(os.environ.get('INVOCATION_ID'))
    interrupted = any((RUNS_DIR/path/'active.json').is_file() for path in ('hat_measurement','usb_filter_trials'))
    if service_boot and interrupted:
        # The recovery worker must start only after the boot safety check.
        try:
            hat_boot()
        except Exception as error:
            print(f'DSP起動確認に失敗しました。Webで状態を確認してください。: {error}', file=sys.stderr, flush=True)
    server = Server(args.port, args.host)
    try:
        if service_boot and not interrupted:
            marker = RUNS_DIR/'hardware_check'/'hat_boot.json'
            try:
                current_boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
                previous = hat_profile.read(marker) if marker.is_file() else {}
                pending = previous.get('boot_id') != current_boot or previous.get('state') == 'checking'
            except (OSError, ValueError, TypeError):
                pending = True
            if pending:
                server.boot_pending.set()
                server.boot_complete.clear()
                def initialize_audio():
                    try:
                        hat_boot(cancel=server.boot_cancel)
                    except Exception as error:
                        print(f'DSP起動確認に失敗しました。Webで状態を確認してください。: {error}', file=sys.stderr, flush=True)
                    finally:
                        server.boot_pending.clear()
                        server.boot_complete.set()
                boot_thread = threading.Thread(target=initialize_audio, name='hat-boot')
                boot_thread.start()
        if args.host == '0.0.0.0':
            addresses = lan_addresses()
            if addresses:
                for address in addresses:
                    print(f'LAN内の端末: http://{address}:{server.server_port}', flush=True)
            else:
                print(f'LAN内の端末: http://{socket.gethostname()}:{server.server_port} '
                      f'または http://<このコンピューターのLAN IP>:{server.server_port}', flush=True)
        print(f'Web待受開始: 起動後 {boot_seconds():.3f} 秒 http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if boot_thread is not None and boot_thread.is_alive():
            server.boot_cancel.set()
            boot_thread.join()
        if server.job and server.job.poll() is None:
            server.job.terminate()
            server.job.wait()
        server.server_close()


if __name__ == '__main__':
    main()
