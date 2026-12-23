"""Validated, persistent PEQ profile for the simulated DSP."""
import json
import numpy as np
from scipy.signal import butter, freqz, sosfreqz

from .model import atomic_json, fingerprint, number
from .paths import CONFIG_DIR

PROFILE = CONFIG_DIR/'mock_filters.json'
FREQUENCIES = np.geomspace(20, 20000, 480)


def peak_coefficients(filt, rate):
    a = 10**(filt['gain_db']/40)
    w = 2*np.pi*filt['frequency_hz']/rate
    alpha = np.sin(w)/(2*filt['q'])
    c = np.cos(w)
    return [1+alpha*a, -2*c, 1-alpha*a], [1+alpha/a, -2*c, 1-alpha/a]


def protection_sos(row, rate):
    low, high = row['protection_hz']
    return np.vstack((
        butter(row['order'], low, fs=rate, btype='highpass', output='sos'),
        butter(row['order'], high, fs=rate, btype='lowpass', output='sos'),
    ))


def signal_sos(row, rate):
    from .crossover import sections
    base=np.vstack((protection_sos(row,rate),sections(row,rate)))
    trim=row.get('trim_db',0)
    polarity=row.get('polarity',1)
    if trim or polarity != 1:
        base=np.vstack((base,[polarity*10**(trim/20),0.,0.,1.,0.,0.]))
    return base


def db(response):
    return 20*np.log10(np.maximum(abs(response), 1e-15))


def equalizer_response(filters, rate, frequencies):
    responses = [db(freqz(*peak_coefficients(filt, rate), worN=frequencies, fs=rate)[1])
                 for filt in filters]
    return responses, np.sum(responses, axis=0) if responses else np.zeros(len(frequencies))


def output_row(config, output):
    row = next((r for r in config['outputs'] if r['id'] == output and r['enabled'] and not r['muted']), None)
    if row is None:
        raise ValueError('模擬出力が無効です')
    return row


def limits(config, row):
    peq = config['peq']
    return dict(frequency_hz=row['correction_hz'], gain_db=[-peq['max_filter_cut_db'], 0],
                q=[min(peq['q_values']), max(peq['q_values'])],
                max_filters=peq['max_filters'], max_total_cut_db=peq['max_total_cut_db'])


def validate_peq(filters, rate, bounds):
    if not isinstance(filters, list) or len(filters) > bounds['max_filters']:
        raise ValueError('フィルター本数が上限を超えています')
    normalized = []
    for filt in filters:
        if not isinstance(filt, dict) or filt.get('type') != 'PK':
            raise ValueError('PEQ形式が不正')
        normalized.append(dict(type='PK', **{
            key: number(filt.get(key), *bounds[key], key)
            for key in ('frequency_hz', 'gain_db', 'q')
        }))
    grid = np.unique(np.r_[np.geomspace(1, rate/2-1, 16384),
                       [f['frequency_hz'] for f in normalized]])
    _, total = equalizer_response(normalized, rate, grid)
    if not np.isfinite(total).all() or total.min() < -bounds['max_total_cut_db']-1e-6:
        raise ValueError('合成PEQの最大カット量を超えています')
    return normalized


def validate_filters(config, output, filters):
    return validate_peq(filters, config['sample_rate'], limits(config, output_row(config, output)))


def load_profile(config, path=PROFILE):
    profile = json.loads(path.read_text(encoding='utf-8'))
    if profile.get('schema_version') != 1 or profile.get('simulated') is not True:
        raise ValueError('模擬フィルタープロファイル不正')
    for output, filters in profile['outputs'].items():
        validate_filters(config, output, filters)
    return profile


def update_profile(config, output, filters, revision=None, path=PROFILE):
    profile = load_profile(config, path)
    if revision is not None and revision != fingerprint(profile):
        raise ValueError('別の端末でフィルターが変更されました。再読込してください')
    profile['outputs'][output] = validate_filters(config, output, filters)
    atomic_json(path, profile)
    return profile


def describe(config, profile):
    outputs = []
    for row in config['outputs']:
        if not row['enabled'] or row['muted']:
            continue
        filters = profile['outputs'].get(row['id'], [])
        individual, total = equalizer_response(filters, config['sample_rate'], FREQUENCIES)
        _, protection = sosfreqz(protection_sos(row, config['sample_rate']), worN=FREQUENCIES,
                                 fs=config['sample_rate'])
        protection = db(protection)
        _, protected_and_crossed = sosfreqz(signal_sos(row,config['sample_rate']),worN=FREQUENCIES,fs=config['sample_rate'])
        outputs.append(dict(id=row['id'], name=row['name'], filters=filters, limits=limits(config, row),
                            protection_hz=row['protection_hz'], individual=[x.tolist() for x in individual],
                            total=total.tolist(), protection=protection.tolist(),
                            combined=(db(protected_and_crossed)+total).tolist()))
    return dict(simulated=True, revision=fingerprint(profile), frequency_hz=FREQUENCIES.tolist(), outputs=outputs)
