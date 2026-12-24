"""Bounded diagnostic processing for the HAT worker and stored captures."""
import json
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .paths import CONFIG_DIR
from .model import number
from .numerics import core


def settings():
    d = json.loads((CONFIG_DIR/'acoustic_recovery.json').read_text())
    if d['schema_version'] != 1 or type(d['protect_future_baselines']) is not bool:
        raise ValueError('測定解析設定が不正')
    lo, hi = d['marker_band_hz']
    number(lo, 300, 1000, '同期マーカー下限')
    number(hi, lo*2, 4000, '同期マーカー上限')
    number(d['match_highpass_hz'], 10, 40, '照合HPF')
    number(d['diagnostic_residual_highpass_hz'], 10, 25, '雑音診断HPF')
    return d


def marker_band(measurement_hz, policy):
    """Change markers only on paths covering the entire preferred band."""
    lo, hi = measurement_hz
    a, b = policy['marker_band_hz']
    return [a, b] if lo*1.1 <= a and b <= hi/1.1 else None


def audit_markers(y, marker, times, policy):
    """Signal conditioning here never changes the raw recording used for response."""
    def locate_pair(signal, template):
        first, last = (core.locate(signal, template, t) for t in times)
        ppm = 1e6*((last[0]-first[0])/((times[1]-times[0])*core.FS)-1)
        return dict(samples=[float(first[0]),float(last[0])],
                    correlations=[first[1],last[1]], signs=[int(first[2]),int(last[2])],
                    drift_ppm=float(ppm))
    results = {'raw':locate_pair(y,marker)}
    for name, freq, kind in [('highpass',policy['match_highpass_hz'],'highpass'),
                             ('bandpass',policy['marker_band_hz'],'bandpass')]:
        sos = butter(4, freq, btype=kind, fs=core.FS, output='sos')
        results[name] = locate_pair(sosfiltfilt(sos,y),sosfiltfilt(sos,marker.astype(float)))
    return results


def confirm_original(y, marker, times, audit, drift_limit):
    """Cross-check independent searches and recheck actual unfiltered peaks."""
    fs = core.FS
    hp, bp = audit['highpass'], audit['bandpass']
    for item in (hp,bp):
        if (not np.isfinite(item['correlations']+[item['drift_ppm']]).all()
                or min(item['correlations']) < .12 or abs(item['drift_ppm']) > drift_limit
                or item['signs'][0] != item['signs'][1]):
            raise ValueError('照合用マーカーの信頼性不足')
    if np.max(np.abs(np.subtract(hp['samples'],bp['samples']))) > .001*fs:
        raise ValueError('照合帯域でマーカー位置が不一致')
    a, b = [core.locate(y, marker, pos/fs, window=.00025) for pos in hp['samples']]
    ppm = 1e6*((b[0]-a[0])/((times[1]-times[0])*fs)-1)
    if (min(a[1],b[1]) < .12 or not np.isfinite([a[1],b[1],ppm]).all()
            or a[2] != b[2] or a[2] != hp['signs'][0] or abs(ppm) > drift_limit):
        raise ValueError('元録音の相関・極性・ドリフト不足')
    return a, b


def residual_metrics(x, frequency, harmonics, policy):
    """Always retain full-band residual. Separate subsonic energy for diagnosis only."""
    fs = core.FS
    x = np.asarray(x,dtype=float)
    if (x.ndim != 1 or not fs//4 <= len(x) <= fs or not np.isfinite(x).all()
            or np.max(abs(x)) >= .98 or not 2 <= harmonics <= 5
            or not 0 < frequency*harmonics < fs/2):
        raise ValueError('残差診断の入力不正')
    t = 2*np.pi*frequency*np.arange(len(x))/fs
    basis = np.column_stack([np.ones(len(x))]+[fun(t*k) for k in range(1,harmonics+1)
                                              for fun in (np.sin,np.cos)])
    coeff = np.linalg.lstsq(basis,x,rcond=None)[0]
    signal = float(np.hypot(*coeff[1:3])/np.sqrt(2))
    if signal <= 1e-12:
        raise ValueError('残差診断の基本波不足')
    rest = x-basis@coeff
    power = abs(np.fft.rfft(np.hanning(len(x))*rest))**2
    bins = np.fft.rfftfreq(len(x),1/fs)
    hp = policy['diagnostic_residual_highpass_hz']
    cutoff = policy['match_highpass_hz']
    filtered = sosfiltfilt(butter(4,hp,btype='highpass',fs=fs,output='sos'),
                            rest,padlen=min(fs//4,len(rest)-1))
    raw = core.rms(rest)/signal
    ratio = core.rms(filtered)/signal
    return dict(diagnostic_only=True, highpass_hz=hp, low_frequency_limit_hz=cutoff,
                residual_relative_db=float(core.db(raw)), limited_relative_db=float(core.db(ratio)),
                raw_thdn_percent=float(100*np.hypot(np.linalg.norm(coeff[3:])/np.sqrt(2)/signal,raw)),
                low_frequency_power_percent=float(100*power[bins<cutoff].sum()/max(power.sum(),1e-30)),
                low_frequency_dominated=bool(raw>.1 and ratio<=.1))
