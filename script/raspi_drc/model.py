"""Shared configuration validation. Physical output indices are one-based."""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .paths import CONFIG_DIR


def number(value, low, high, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name}: {low}〜{high} の範囲で指定してください')
    return value


def band(value, low, high, name):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f'{name}: 上下限を設定してください')
    a, b = (number(x, low, high, name) for x in value)
    if a >= b:
        raise ValueError(f'{name}: 下限は上限未満')
    return a, b


def require(condition, message):
    if not condition:
        raise ValueError(message)


def active_outputs(config):
    return [row for row in config['outputs'] if row['enabled'] and not row['muted']]


def validate_section(row, section):
    if not isinstance(section, dict) or set(section) != {'type', 'frequency_hz', 'family', 'order'}:
        raise ValueError('クロスオーバー形式不正')
    if section['type'] not in ('highpass', 'lowpass'):
        raise ValueError('クロスオーバー方向不正')
    family, order = section['family'], section['order']
    orders = {'butterworth': (2, 4, 6, 8), 'linkwitz_riley': (4, 8)}
    if family not in orders or type(order) is not int or order not in orders[family]:
        raise ValueError('クロスオーバー方式・次数不正')
    number(section['frequency_hz'], *row['protection_hz'], 'クロスオーバー周波数')
    return section


def validate(config):
    if config['schema_version'] != 1 or config['sample_rate'] != 48000:
        raise ValueError('未対応の設定バージョンまたはサンプルレート')
    if config['physical_inputs'] != 8 or config['physical_outputs'] != 8:
        raise ValueError('物理8ch構成が必要')
    if config['source'] not in ('rca', 'airplay'):
        raise ValueError('入力源が不正')
    inputs = config['input_channels']
    if inputs is not None and (not isinstance(inputs, list) or len(inputs) != 2
                               or any(type(x) is not int or not 1 <= x <= 8 for x in inputs)
                               or len(set(inputs)) != 2):
        raise ValueError('入力L/R割当が不正')
    outputs = config['outputs']
    if not isinstance(outputs, list) or not 1 <= len(outputs) <= 8:
        raise ValueError('出力数が不正')
    ids, channels = set(), set()
    for row in outputs:
        ch = row['physical_channel']
        if type(ch) is not int or not 1 <= ch <= 8 or ch in channels or row['id'] in ids:
            raise ValueError('出力IDまたは物理chが重複・範囲外')
        channels.add(ch)
        ids.add(row['id'])
        if any(type(row[key]) is not bool for key in ('enabled', 'muted', 'approved')):
            raise ValueError('出力フラグが不正')
        if row['network'] not in ('none', 'present', 'unknown'):
            raise ValueError('ネットワーク状態が不正')
        order = row.get('order')
        if order is not None and (type(order) is not int or order not in (2, 4, 6, 8)):
            raise ValueError('保護フィルター次数が不正')
        if row['protection_hz'] is not None:
            lo, hi = band(row['protection_hz'], 1, config['sample_rate']/2-1, '保護帯域')
            for key in ('measurement_hz', 'correction_hz'):
                if row[key] is not None:
                    band(row[key], lo, hi, key)
        elif any(row[key] is not None for key in ('measurement_hz', 'correction_hz')):
            raise ValueError('保護帯域が未設定')
        number(row.get('trim_db',0), -12, 0, '出力ゲイントリム')
        if type(row.get('polarity',1)) is not int or row.get('polarity',1) not in (-1,1):
            raise ValueError('出力極性不正')
        crossover = row.get('crossover', [])
        if not isinstance(crossover, list) or len(crossover) > 2 or (crossover and row['protection_hz'] is None):
            raise ValueError('クロスオーバー設定不正')
        if crossover:
            directions = [validate_section(row, section)['type'] for section in crossover]
            if len(set(directions)) != len(directions):
                raise ValueError('クロスオーバー方向重複')
        if row['enabled'] and not row['muted']:
            if not row['approved'] or inputs is None:
                raise ValueError('未承認の出力または入力割当')
            lo, hi = band(row['protection_hz'], 1, config['sample_rate']/2-1, '保護帯域')
            if row['order'] not in (2, 4, 6, 8):
                raise ValueError('保護フィルター次数が不正')
            route = row['route']
            if not isinstance(route, list) or len(route) != 2:
                raise ValueError('ルーティング未設定')
            if not 0 < sum(abs(number(x, -1, 1, 'ルーティング')) for x in route) <= 1:
                raise ValueError('ルーティングの合計ゲインが不正')
            cap = number(row['cap_dbfs'], -90, 0, '通常再生の出力上限')
            measurement = ('measurement_hz', 'correction_hz', 'measurement_max_dbfs', 'initial_dbfs')
            if any(row[key] is not None for key in measurement):
                band(row['measurement_hz'], lo, hi, '測定帯域')
                band(row['correction_hz'], *row['measurement_hz'], '補正帯域')
                maximum = number(row['measurement_max_dbfs'], -90, cap, '測定時の出力上限')
                number(row['initial_dbfs'], -90, maximum, '初期レベル')
    if 'level_search' in config['measurement']:
        from .level_search import validate_limits
        validate_limits(config['measurement']['level_search'])
    retries = config.get('quality', {}).get('partial_band_retries')
    if retries is not None and (type(retries) is not int or not 1 <= retries <= 5):
        raise ValueError('有効帯域への移行前の再試行回数は1〜5回で指定してください')
    hw = config.get('hat_workflow', {})
    if 'measurement_target_level' in hw:
        target = hw['measurement_target_level']
        if type(target) is not int or not 1 <= target <= 6144:
            raise ValueError('測定用再生バッファ目標が対応範囲外です')
    return config


def select_source(config, source, *, preserve_output_settings=False):
    """Select the desired input and require explicit future unmute."""
    if source not in ('rca', 'airplay'):
        raise ValueError('入力源が不正')
    selected = deepcopy(config)
    selected['source'] = source
    if not preserve_output_settings:
        for row in selected['outputs']:
            row['muted'] = True
    return validate(selected)


def capture_channels(config):
    """AirPlay enters the DSP as stereo; the HAT captures all physical inputs."""
    return 2 if config['source'] == 'airplay' else config['physical_inputs']


def load(path=CONFIG_DIR/'settings.json'):
    return validate(json.loads(Path(path).read_text(encoding='utf-8')))


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
