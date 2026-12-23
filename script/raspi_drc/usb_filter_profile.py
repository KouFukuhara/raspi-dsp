"""Portable cut-only PEQ profiles for the USB test rig."""
import json
from datetime import date
import re
import uuid
from pathlib import Path

from .filters import validate_peq
from .model import atomic_json, fingerprint, load
from .paths import RUNS_DIR
from .usb_measurement import settings, require

FORMAT = 'raspi-drc-peq'


def profile_limits(config, measurement):
    peq = config['peq']
    return dict(frequency_hz=measurement['measurement_hz'], gain_db=[-peq['max_filter_cut_db'], 0],
                q=[min(peq['q_values']), max(peq['q_values'])], max_filters=peq['max_filters'],
                max_total_cut_db=peq['max_total_cut_db'])


def validate_profile(profile, config=None, measurement=None):
    config = load() if config is None else config
    measurement = settings() if measurement is None else measurement
    require(isinstance(profile, dict) and profile.get('format') == FORMAT
            and profile.get('schema_version') == 1 and profile.get('sample_rate') == config['sample_rate'],
            '対応する48kHz PEQプロファイルではありません')
    outputs = profile.get('outputs')
    require(isinstance(outputs, list) and len(outputs) == 2 and all(isinstance(row, dict) for row in outputs)
            and [row.get('channel') for row in outputs] == [1, 2], '左右2chのPEQプロファイルが必要です')
    bounds = profile_limits(config, measurement)
    result = dict(format=FORMAT, schema_version=1, sample_rate=config['sample_rate'],
                  outputs=[dict(channel=row['channel'], filters=validate_peq(row.get('filters'), config['sample_rate'], bounds))
                           for row in outputs])
    if 'created_date' in profile:
        created_date = profile['created_date']
        require(isinstance(created_date, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', created_date), '作成日形式が不正')
        date.fromisoformat(created_date)
        result['created_date'] = created_date
    source = profile.get('source')
    if isinstance(source, dict):
        measurement_ids = source.get('measurement_ids')
        if isinstance(measurement_ids, list) and 1 <= len(measurement_ids) <= 3 and all(
                isinstance(run_id, str) and re.fullmatch(r'[0-9a-f]{32}', run_id) for run_id in measurement_ids):
            result['source'] = dict(measurement_ids=measurement_ids)
            target_id = source.get('target_profile_id')
            if isinstance(target_id, str) and re.fullmatch(r'[a-z0-9_-]{1,32}', target_id):
                result['source']['target_profile_id'] = target_id
    return result


def from_candidate(candidate):
    require(candidate.get('simulated') is False, '実測PEQ候補が必要です')
    profile = dict(format=FORMAT, schema_version=1, sample_rate=48000,
        outputs=[dict(channel=row['channel'], filters=row['filters']) for row in candidate['channels']],
        source=dict(measurement_ids=candidate.get('measurement_ids', [candidate['measurement_id']])))
    if 'created_date' in candidate:
        profile['created_date'] = candidate['created_date']
    if 'target_profile' in candidate:
        profile['source']['target_profile_id'] = candidate['target_profile']['id']
    return validate_profile(profile)


def imported_profile():
    root = RUNS_DIR/'usb_filter_profiles'
    latest = max((path for path in root.glob('*/profile.json') if path.is_file()),
                 key=lambda path:path.stat().st_mtime_ns, default=None)
    if latest is None:
        return None
    profile = validate_profile(json.loads(latest.read_text()))
    return dict(id=latest.parent.name, profile=profile, revision=fingerprint(profile), state='imported')


def import_profile(profile):
    validated = validate_profile(profile)
    destination = RUNS_DIR/'usb_filter_profiles'/uuid.uuid4().hex
    atomic_json(destination/'profile.json', validated)
    return dict(id=destination.name, profile=validated, revision=fingerprint(validated), state='imported')


def manual_profile():
    config, measurement = load(), settings()
    path = RUNS_DIR/'usb_filter_profiles'/'manual.json'
    profile = json.loads(path.read_text()) if path.is_file() else dict(
        format=FORMAT, schema_version=1, sample_rate=config['sample_rate'],
        outputs=[dict(channel=ch, filters=[]) for ch in (1, 2)])
    profile = validate_profile(profile, config, measurement)
    return dict(profile=profile, revision=fingerprint(profile), limits=profile_limits(config, measurement))


def save_manual_profile(outputs, revision):
    current = manual_profile()
    require(revision == current['revision'], '別の端末で設定が変更されました。再読込してください')
    profile = validate_profile(dict(current['profile'], outputs=outputs, created_date=date.today().isoformat()))
    atomic_json(RUNS_DIR/'usb_filter_profiles'/'manual.json', profile)
    return dict(current, profile=profile, revision=fingerprint(profile))
