"""Read-only level diagnostics. Never change mixer gain or protection."""
import math

from .level_search import measurement_limits


def approval(config, rows):
    result = {}
    for row in rows:
        limits = measurement_limits(config, [row])
        result[row['id']] = dict(network=row.get('network') or 'unknown',
            initial_dbfs=row['initial_dbfs'], cap_dbfs=row['measurement_max_dbfs'],
            step_db=limits['step_db'], max_attempts=limits['max_attempts'],
            max_signal_seconds=limits['max_signal_seconds'])
    return result


def position_peaks(records, position, rows):
    """Only a complete set of individually confirmed A peaks permits timing."""
    saved = records.get(position, {})
    if not rows or any(type(saved.get(r['id'])) not in (int, float)
                       or not -100 < saved[r['id']] <= r['measurement_max_dbfs'] for r in rows):
        return {}
    return {r['id']: saved[r['id']] for r in rows}


def input_limiter(native, peaks, volume, muted):
    """Estimate steady Main -> routing -> hard limiter, never infer sample counts."""
    try:
        steps = [s for s in native['pipeline'] if not s.get('bypassed')]
        if (steps[0]['type'] != 'Mixer' or steps[0]['name'] != 'routing'
                or any(s['type'] != 'Filter' for s in steps[1:])):
            return []
        if not math.isfinite(volume) or not all(map(math.isfinite, peaks)):
            return []
        result = []
        for route in native['mixers']['routing']['mapping']:
            if route.get('mute'):
                continue
            sources = [s for s in route['sources'] if not s.get('mute')]
            if not sources:
                continue
            ch = route['dest']
            step = next(s for s in steps[1:] if ch in s['channels'])
            first = native['filters'][step['names'][0]]
            params = first['parameters']
            if first['type'] != 'Limiter' or params.get('soft_clip') is not False:
                return []
            limit = params['clip_limit']
            weights = [abs(s['gain']) if s.get('scale') == 'linear' else 10**(s['gain']/20)
                       for s in sources]
            peak = sum(w*10**(peaks[s['channel']]/20) for w,s in zip(weights,sources))
            if not math.isfinite(limit) or not math.isfinite(peak) or peak <= 0:
                return []
            estimate = 20*math.log10(peak) + volume
            result.append(dict(channel=ch+1, limit_dbfs=limit, upper_bound=len(sources)>1,
                full_scale_main_db=limit-20*math.log10(sum(weights)),
                peak_dbfs=None if muted else estimate, exceeded=None if muted else estimate>limit))
        return result
    except (ValueError, KeyError, TypeError, IndexError, StopIteration, OverflowError):
        return []
