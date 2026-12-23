"""Mock-only device boundary; no native audio API is called."""
import numpy as np
from scipy.signal import sosfilt, lfilter
from .filters import peak_coefficients, signal_sos, validate_filters

from .model import validate


def active_outputs(config):
    return [row for row in config['outputs'] if row['enabled'] and not row['muted']]


def protect(signal, row, rate):
    return sosfilt(signal_sos(row, rate), signal)


def peak_filter(signal, filt, rate):
    return lfilter(*peak_coefficients(filt, rate), signal)


class MockBackend:
    simulated = True

    def __init__(self, config, seed=42):
        self.config = validate(config)
        self.random = np.random.default_rng(seed)
        self.filters = {}
        self.muted = True

    def apply_filters(self, output, filters):
        self.filters[output] = validate_filters(self.config, output, filters)

    def mute(self):
        self.muted = True

    def render(self, stereo, isolated=None):
        if stereo.ndim != 2 or stereo.shape[1] != 2 or not np.isfinite(stereo).all():
            raise ValueError('入力信号不正')
        result = np.zeros((len(stereo), 8))
        if self.muted:
            return result
        for row in active_outputs(self.config):
            if isolated is not None and row['id'] != isolated:
                continue
            signal = stereo @ row['route'] if isolated is None else stereo[:, 0]
            for filt in self.filters.get(row['id'], []):
                signal = peak_filter(signal, filt, self.config['sample_rate'])
            signal = protect(signal, row, self.config['sample_rate'])
            if np.max(abs(signal)) > 10**(row['cap_dbfs']/20):
                self.mute()
                raise ValueError('最終出力上限超過')
            result[:, row['physical_channel']-1] = signal
        return result

    def ambient(self, samples):
        if not self.muted:
            raise ValueError('暗騒音確認時にミュートされていません')
        return self.random.normal(0, 1e-6, samples)

    def capture(self, signal, output):
        self.muted = False
        try:
            dac = self.render(np.column_stack((signal, signal)), isolated=output)
            row = next(r for r in active_outputs(self.config) if r['id'] == output)
            played = dac[:, row['physical_channel']-1]
            peak = float(np.max(abs(played)))
            if peak > 10**(row['measurement_max_dbfs']/20):
                raise ValueError('測定出力上限超過')
            # Fixed synthetic room resonance, with independent recording noise.
            room = peak_filter(played, dict(frequency_hz=800, q=1.4, gain_db=7), self.config['sample_rate'])
            recorded = np.r_[np.zeros(240), room[:-240]] + self.random.normal(0, 1e-6, len(room))
            return recorded, peak
        finally:
            self.mute()
