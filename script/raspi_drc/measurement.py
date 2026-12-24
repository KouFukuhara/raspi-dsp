"""Shared per-output sweep analysis and repeat-quality records."""
from pathlib import Path

import numpy as np

from .backend import active_outputs
from .model import atomic_json, validate
from .numerics import core


def output_plan(config, output_ids=None):
    """Resolve logical output IDs to approved, physically assigned outputs."""
    outputs = {row['id']: row for row in active_outputs(validate(config))}
    selected = list(outputs) if output_ids is None else output_ids
    if (not isinstance(selected, list) or not selected or any(not isinstance(item, str) for item in selected)
            or len(set(selected)) != len(selected) or any(item not in outputs for item in selected)):
        raise ValueError('測定対象に無効・未承認・重複した出力があります')
    if any(outputs[item]['measurement_hz'] is None for item in selected):
        raise ValueError('有効な出力すべての測定条件を承認してください')
    return [outputs[output] for output in selected]


def ranges(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[float(core.GRID[a]), float(core.GRID[b-1])] for a, b in zip(edges[::2], edges[1::2])]


def measure_repeats(destination, prefix, reference, marker, p1, p2, measurement_hz,
                    duration, calibration, quality_limits, repeats, capture, *, retry=None, required_band=None):
    """Capture one protected output at a time and persist each quality decision.

    The device-specific callback returns the mono microphone recording and
    final-output meter metadata. Its caller owns playback, protection and mute.
    """
    lo, hi = measurement_hz
    partial_retries = None if quality_limits.get('check_post_noise') else quality_limits.get('partial_band_retries')
    magnitudes, masks, qualities = [], [], []
    for repeat in range(1, repeats+1):
        attempt = 1
        while True:
            suffix = '' if attempt == 1 else f'-retry-{attempt-1}'
            stem = Path(destination)/f'{prefix}-{repeat}{suffix}'
            recorded, meters = capture(repeat, stem)
            partial = partial_retries is not None and attempt > partial_retries
            timing, archive = {}, {}
            try:
                magnitude, valid, quality = core.analyze(reference, recorded, marker, p1, p2,
                                                            lo, hi, duration, calibration,
                                                            dict(quality_limits, allow_partial_band=partial), timing=timing, archive=archive)
                if required_band is not None:
                    if not partial and not np.all(valid[required_band]):
                        raise core.QualityError('比較測定の有効帯域不足', **quality)
                    if magnitudes:
                        spread = np.ptp(np.asarray([*magnitudes, magnitude]), axis=0)[required_band]
                        if not partial and (np.max(spread) > quality_limits['repeat_p95_db']
                                or core.rms(spread) > quality_limits['repeat_rms_db']):
                            raise core.QualityError('比較測定の反復品質不足', **quality)
            except core.QualityError as error:
                atomic_json(stem.with_suffix('.json'), dict(error.info, **meters, reason=str(error), passed=False))
                if partial or retry is None or not retry(repeat, error):
                    raise
                attempt += 1
            else:
                break
        quality.update(meters, valid_ranges_hz=ranges(valid))
        if partial:
            quality['partial_band_after_retry'] = True
        atomic_json(stem.with_suffix('.json'), quality)
        extra = {}
        if 'transfer' in timing:
            extra = dict(transfer_real=timing['transfer'].real, transfer_imag=timing['transfer'].imag,
                         group_delay_ms=timing['group_delay_ms'], phase_reference='individual_marker')
        np.savez_compressed(stem.with_suffix('.npz'), frequency=core.GRID, magnitude=magnitude, valid=valid, **extra, **archive)
        magnitudes.append(magnitude)
        masks.append(valid)
        qualities.append(quality)
    values = np.asarray(magnitudes)
    return values.mean(axis=0), np.logical_and.reduce(masks), np.ptp(values, axis=0), qualities
