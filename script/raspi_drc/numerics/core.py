"""Local, deterministic acoustic measurement and conservative magnitude EQ."""
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve, freqz, butter, sosfiltfilt
from scipy.fft import rfft, rfftfreq, next_fast_len
from scipy.ndimage import gaussian_filter1d
from .signal_base import FS, sweep, sinc_sample
GRID = 20 * 2 ** (np.arange(0, 1201) / 120)
GRID = GRID[GRID <= 20000]
LEGACY_GRID = GRID[GRID <= 16000]


def expand_measurement_grid(frequencies, magnitude, valid):
    """Read historical 16 kHz data without inventing valid high-frequency bins."""
    frequencies, magnitude, valid = map(np.asarray, (frequencies, magnitude, valid))
    if not (np.array_equal(frequencies, GRID) or np.array_equal(frequencies, LEGACY_GRID)):
        raise ValueError("周波数軸不一致")
    if magnitude.shape != frequencies.shape or valid.shape != frequencies.shape or valid.dtype != np.bool_ or not np.isfinite(magnitude).all():
        raise ValueError("測定数値不正")
    padding = len(GRID)-len(frequencies)
    return np.pad(magnitude, (0,padding)), np.pad(valid, (0,padding))

def db(x):
    return 20*np.log10(np.maximum(np.abs(x), 1e-15))

def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))

def cal_read(path):
    rows=[]
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        try: f,g=map(float,line.split()[:2])
        except ValueError: continue
        if f>0 and np.isfinite([f,g]).all(): rows.append((f,g))
    a=np.array(sorted(rows))
    if len(a)<2 or not np.all(np.diff(a[:,0])>0): raise ValueError('校正データ不正')
    return a.T

def make_signal(lo, hi, duration, level, *, marker_hz=None):
    # Same active path for both markers and sweep; no fixed R routing required.
    if marker_hz is not None and not lo*1.1 <= marker_hz[0] < marker_hz[1] <= hi/1.1:
        raise ValueError('同期マーカーが測定帯域外')
    low, high = marker_hz if marker_hz is not None else (lo*1.1,hi/1.1)
    marker=sweep(low,high,.45,level,.025)
    p1,p2=2, 5+duration+2
    x=np.zeros(round((p2+2)*FS),np.float32)
    for p in (p1,p2): x[round(p*FS):round(p*FS)+len(marker)]=marker
    x[5*FS:5*FS+round(duration*FS)]=sweep(lo,hi,duration,level,.08)
    return x,marker,p1,p2

def locate(y,m,sec,window=.8):
    a=round((sec-window)*FS); b=round((sec+window)*FS)+len(m)
    seg=y[a:b].astype(float); m=m.astype(float)
    c=fftconvolve(seg,m[::-1],mode='valid'); k=int(np.argmax(abs(c)))
    if not 0<k<len(c)-1: raise ValueError('同期マーカーが探索端にある')
    v=abs(c[k-1:k+2]); den=v[0]-2*v[1]+v[2]; frac=np.clip(.5*(v[0]-v[2])/den,-.5,.5) if den else 0
    score=abs(c[k])/max(np.linalg.norm(seg[k:k+len(m)])*np.linalg.norm(m),1e-15)
    return a+k+frac,float(score),np.sign(c[k])

def rematch_marker(y, marker, p1, p2, first, polarity, drift_limit, *, match_signal=None):
    # Match the recorded waveform, which includes the same speaker and reflections.
    start = round(first)-FS//50
    match_signal = y if match_signal is None else match_signal
    recorded = match_signal[start:start+len(marker)+FS//10]
    separation = (p2-p1)*FS
    arrival, similarity, sign = locate(match_signal,recorded,(start+separation)/FS)
    if similarity<.6 or sign!=1 or abs(arrival-start-separation)>separation*drift_limit/1e6:
        raise ValueError('録音マーカー同士の一致を確認できません')
    expected = first+arrival-start
    pos, score, sign = locate(y,marker,expected/FS,window=.00025)
    if sign!=polarity or score<.12 or abs(pos-first-separation)>separation*drift_limit/1e6:
        raise ValueError('再照合した同期条件が許容範囲外です')
    return pos, score, similarity


class QualityError(ValueError):
    def __init__(self, message, **info):
        self.info = info
        super().__init__(message)


def noise_subtracted_snr(noise_rms, active_rms):
    ratio = active_rms/max(noise_rms,1e-15)
    return float(10*np.log10(max(ratio**2-1,1e-30)))


def sweep_rms(signal, active, band_hz, baseline, after=None):
    """Use identical band limits and noise subtraction for probes and full sweeps."""
    sos = butter(4, band_hz, btype='bandpass', fs=FS, output='sos')
    filtered = sosfiltfilt(sos, signal)
    before = rms(filtered[baseline])
    post = rms(sosfiltfilt(sos, after)) if after is not None else before
    return max(before, post), rms(filtered[active]), float(db(post)-db(before))


def short_band_snr(noise, active, lo, hi, threshold):
    """Use only original recording energy; require a continuous 1/6-octave span."""
    n=next_fast_len(max(len(noise),len(active))*2)
    f=rfftfreq(n,1/FS)
    def power(values):
        window=np.hanning(len(values))
        return abs(rfft(values*window,n))**2/max(np.sum(window**2),1)
    background,signal=power(noise),power(active)
    centers=GRID[::20]
    valid=[]
    for center in centers:
        start,end=np.searchsorted(f,[center/2**(1/12),center*2**(1/12)])
        ratio=np.sum(signal[start:end])/max(np.sum(background[start:end]),1e-30)
        valid.append(lo*1.25<=center<=hi*.8 and end>start and 10*np.log10(max(ratio-1,1e-30))>=threshold)
    edges=np.flatnonzero(np.diff(np.r_[False,valid,False]))
    return [[float(centers[a]),float(centers[b-1])] for a,b in zip(edges[::2],edges[1::2]) if centers[b-1]/centers[a]>=1.4]


def analyze_short(y, tone, start):
    if not np.isfinite(y).all():
        raise ValueError('録音に不正値')
    peak = float(np.max(abs(y)))
    noise_rms = rms(y[FS//10:3*FS//5])
    nominal = round(start*FS)
    info = dict(peak_dbfs=float(db(peak)), noise_rms_dbfs=float(db(noise_rms)),
                sweep_rms_dbfs=float(db(rms(y[nominal:nominal+len(tone)]))))
    if peak>=.98:
        raise QualityError('録音クリップ', **info)
    try:
        arrival, correlation, _ = locate(y,tone,start)
    except ValueError as e:
        raise QualityError(str(e), **info) from e
    info['marker_correlations'] = [correlation]
    if correlation<.12:
        raise QualityError(f'短いスイープの検出が不確かです（相関 {correlation:.2f}）', **info)
    offset = round(arrival)
    active_rms = rms(y[offset:offset+len(tone)])
    info.update(sweep_rms_dbfs=float(db(active_rms)),
                snr_db=noise_subtracted_snr(noise_rms,active_rms),
                response_dbfs=float(db(active_rms*correlation)), response_confirmed=True)
    return info


def analyze(x,y,marker,p1,p2,lo,hi,duration,cal,q,*, timing=None, alignment=None, archive=None):
    if not np.isfinite(y).all():
        raise ValueError('録音に不正値')
    peak = float(np.max(abs(y)))
    # Use nominal windows for diagnostics until the markers establish alignment.
    info = dict(peak_dbfs=float(db(peak)), noise_rms_dbfs=float(db(rms(y[FS//2:FS]))),
                sweep_rms_dbfs=float(db(rms(y[round(5.8*FS):round((duration+4.2)*FS)]))))
    if peak>=.98:
        raise QualityError('録音クリップ', **info)
    try:
        if alignment is None:
            a,c1,s1=locate(y,marker,p1); b,c2,s2=locate(y,marker,p2)
        else:
            a,b=alignment['reference_arrivals']
            c1,c2=alignment['reference_correlations']
            s1=s2=alignment['reference_polarity']
    except ValueError as e:
        raise QualityError(str(e), **info) from e
    scale=(b-a)/((p2-p1)*FS); ppm=(scale-1)*1e6
    info.update(marker_correlations=[c1,c2], drift_ppm=float(ppm))
    if alignment is None and min(c1,c2)<.12 and q.get('marker_recovery'):
        from ..recovery import audit_markers, confirm_original
        # No conditioned sample may enter the response or replace a raw score.
        try:
            review = audit_markers(y, marker, (p1,p2), q['marker_recovery'])
            info['marker_review'] = review
            first, last = confirm_original(y,marker,(p1,p2),review,q['drift_ppm'])
        except ValueError as err:
            info['marker_review_reason'] = str(err)
        else:
            a,c1,s1 = first
            b,c2,s2 = last
            scale=(b-a)/((p2-p1)*FS); ppm=(scale-1)*1e6
            info.update(marker_correlations=[c1,c2], drift_ppm=float(ppm),
                        raw_marker_rechecked=True)
    if min(c1,c2)<.12 or s1!=s2 or abs(ppm)>q['drift_ppm']:
        error=QualityError(f'同期不良: 相関 {c1:.2f}/{c2:.2f}, drift {ppm:.1f}ppm', **info)
        if min(c1,c2)<.12:
            raise error
        try:
            b,c2,similarity=rematch_marker(y,marker,p1,p2,a,s1,q['drift_ppm'])
        except ValueError:
            if q.get('snr_mode') != 'engine_running' or hi < 400:
                raise error from None
            # Reject low-frequency engine noise for waveform matching only.
            # Confirm the original marker peak, polarity and clock limit as before.
            filtered = sosfiltfilt(butter(4,100,btype='highpass',fs=FS,output='sos'),y)
            try:
                b,c2,similarity=rematch_marker(y,marker,p1,p2,a,s1,q['drift_ppm'],match_signal=filtered)
            except ValueError:
                raise error from None
            info['sync_match_highpass_hz']=100
        scale=(b-a)/((p2-p1)*FS); ppm=(scale-1)*1e6
        info.update(marker_correlations=[c1,c2], drift_ppm=float(ppm),
                    recorded_marker_correlation=similarity)
    # Keep 0.15s before the marker-relative origin, and 1s of decay.
    start=4*FS; end=round((5+duration+1)*FS)
    yy=sinc_sample(y,a-scale*p1*FS+scale*(np.arange(start,end)-.15*FS))
    xx=x[start:end]; noise=yy[:FS//2]; sig=yy[round(1.3*FS):round((duration+.8)*FS)]
    noise_rms, active_rms = rms(noise), rms(sig)
    # Quiet window 1.2–1.7 s after excitation, before the trailing marker.
    after=sinc_sample(y,a-scale*p1*FS+scale*(round((p2-.8)*FS)+np.arange(FS//2)))
    info.update(noise_before_dbfs=float(db(noise_rms)),noise_after_dbfs=float(db(rms(after))))
    if q.get('check_post_noise'):
        noise_rms=max(noise_rms,rms(after))
    if q.get('snr_band_hz') is not None:
        # Only the SNR diagnostic uses the requested measurement bandwidth.
        # Response calculation and per-band noise estimation still use the original recording.
        info['wideband_snr_db'] = noise_subtracted_snr(noise_rms, active_rms)
        noise_rms, active_rms, _ = sweep_rms(
            yy, slice(round(1.3*FS), round((duration+.8)*FS)), q['snr_band_hz'],
            slice(0, FS//2), after if q.get('check_post_noise') else None)
        info['snr_band_hz'] = q['snr_band_hz']
    # Remove the estimated noise power, as in the per-band quality check.
    snr = noise_subtracted_snr(noise_rms,active_rms)
    info.update(snr_db=snr, noise_rms_dbfs=float(db(noise_rms)), sweep_rms_dbfs=float(db(active_rms)))
    engine_running = q.get('snr_mode') == 'engine_running'
    if not engine_running and snr<q['snr_db'] and not q.get('allow_partial_band'):
        raise QualityError(f"SNR不足 {snr:.1f} dB (基準 {q['snr_db']} dB、暗騒音 {info['noise_rms_dbfs']:.1f} dBFS、スイープ区間 {info['sweep_rms_dbfs']:.1f} dBFS)", **info)
    if snr<q['snr_db'] and q.get('allow_partial_band'):
        info['partial_band_snr'] = True
    n=next_fast_len(2*len(xx)); f=rfftfreq(n,1/FS); X=rfft(xx,n); Y=rfft(yy,n)
    power=abs(X)**2; H=Y*X.conj()/(power+power.max()*1e-9)
    cf,cg=cal
    valid=(GRID>=lo*1.25)&(GRID<=hi*.8)
    if q.get('full_band_measurement'):
        # Use the measured sweep excitation to establish edge reliability.
        # SNR and smoothing masks below still apply to every usable bin.
        valid=(GRID>=lo)&(GRID<=hi)&(np.interp(GRID,f,power)>=power.max()*1e-5)
    swept_bins=int(np.count_nonzero(valid))
    valid &= (GRID>=cf[0])&(GRID<=cf[-1])
    calibrated_bins=int(np.count_nonzero(valid))
    # Estimate per-band sweep SNR by comparing full-record energy against scaled pre-silence.
    # One sixth octave bands, using a tapered noise FFT and energy normalization.
    w=np.hanning(len(noise)); N=rfft(noise*w,n); noise_power=abs(N)**2*len(yy)/max(np.sum(w*w),1)
    if engine_running:
        # Also check independent silent windows before and after the sweep.
        for quiet in (y[FS//2:FS], yy[-FS//2:]):
            spectrum = rfft(quiet*w,n)
            noise_power = np.maximum(noise_power, abs(spectrum)**2*len(yy)/np.sum(w*w))
    if q.get('check_post_noise'):
        noise_power=np.maximum(noise_power,abs(rfft(after*w,n))**2*len(yy)/np.sum(w*w))
    quality=np.full(len(GRID),-300.)
    for i in np.flatnonzero(valid):
        g=GRID[i]; l,r=np.searchsorted(f,[g/2**(1/12),g*2**(1/12)]); band=slice(l,r)
        if r>l: quality[i]=float(10*np.log10(max(np.sum(abs(Y[band])**2)/max(np.sum(noise_power[band]),1e-30)-1,1e-30)))
    threshold = max(q['snr_db'],q['band_snr_db']) if engine_running else q['band_snr_db']
    valid &= quality>=threshold
    snr_bins=int(np.count_nonzero(valid))
    mag=np.interp(GRID,f,db(H))-np.interp(np.log(GRID),np.log(cf),cg)
    mag=gaussian_filter1d(mag,120/6/2.355,mode='nearest')
    # Exclude bins near unreliable bands to avoid smoothing invalid response into fit.
    valid = smoothed_valid(valid)
    info['band_coverage']=dict(grid_bins=len(GRID),swept_bins=swept_bins,
                              calibrated_bins=calibrated_bins,snr_bins=snr_bins,
                              smoothed_valid_bins=int(np.count_nonzero(valid)),
                              snr_threshold_db=threshold,smoothing_octaves=1/6)
    info['analysis_window']=dict(sweep_samples=len(xx),recording_samples=len(yy),fft_samples=n)
    if archive is not None:
        # Keep the measured pre-roll. No peak alignment, smoothing or gate here.
        from scipy.fft import irfft
        archive.update(raw_ir=irfft(H,n)[:FS].astype(np.float32), origin_samples=round(.15*FS),
            sample_rate=FS, calibration_hz=cf, calibration_db=cg, fft_samples=n,
            reference_arrivals=[a,b], reference_times_s=[p1,p2], drift_ppm=ppm,
            band_snr_db=quality, band_snr_threshold_db=threshold, post_noise_checked=bool(q.get('check_post_noise')),
            window_samples=[start,end], sweep_hz=[lo,hi], reference_delay_samples=a-scale*p1*FS)
        if alignment is not None:
            archive['timing_uncertainty_samples']=alignment['timing_uncertainty_samples']
    if engine_running:
        # Require a continuous usable range; downstream extraction still checks every bin
        # and repeat across all captures.
        edges = np.flatnonzero(np.diff(np.r_[False,valid,False]))
        ranges = [[float(GRID[first]),float(GRID[last-1])]
                  for first,last in zip(edges[::2],edges[1::2])]
        info.update(snr_mode='engine_running', band_snr_target=threshold,
                    valid_ranges_hz=ranges)
        if not any(high/low>=1.4 for low,high in ranges) and not q.get('allow_partial_band'):
            raise QualityError('帯域別SNRモード: 連続した有効帯域が不足', **info)
    if timing is not None:
        # Remove the intentional 150 ms preroll and retain the reference-relative phase.
        corrected = H * np.exp(2j * np.pi * f * .15)
        timing['transfer'] = np.interp(GRID, f, corrected.real) + 1j*np.interp(GRID, f, corrected.imag)
        phase = np.unwrap(np.angle(corrected))
        delay = -np.gradient(phase, f)/(2*np.pi)*1000
        timing['group_delay_ms'] = gaussian_filter1d(
            np.interp(GRID, f, delay), 120/6/2.355, mode='nearest')
        timing['reference_waveform'] = sinc_sample(y, a + scale*np.arange(len(marker)))[::4]
        from ..acoustics import impulse_decay
        info['impulse_decay'] = impulse_decay(H, f, valid, GRID, FS)

    return mag,valid,info

def target(s):
    p=np.asarray(s['target_points']); return np.interp(np.log(GRID),np.log(p[:,0]),p[:,1])

def peak_response(f,q,g):
    a=10**(g/40); w=2*np.pi*f/FS; alpha=np.sin(w)/(2*q); c=np.cos(w)
    _,h=freqz([1+alpha*a,-2*c,1-alpha*a],[1+alpha/a,-2*c,1-alpha/a],worN=2*np.pi*GRID/FS)
    return db(h)

def extract(data,lo,hi,s):
    band=(GRID>=lo)&(GRID<=hi)
    if not band.any() or hi/lo<1.4: raise ValueError('評価帯域が狭すぎる')
    mags=[]
    for k,(a,ok,spread) in sorted(data.items()):
        if not np.all(ok[band]): raise ValueError(f'{k}: 評価帯域のSNR/測定範囲不足。範囲を狭めるか再測定')
        if rms(spread[band])>s['quality']['repeat_rms_db'] or np.percentile(spread[band],95)>s['quality']['repeat_p95_db']: raise ValueError(f'{k}: 反復の差が大きい。再測定')
        mags.append(a)
    return np.array(mags),band

def errors(mags,band,s,anchor=None):
    t=target(s); ref=np.median(mags[:,band]-t[band],axis=1) if anchor is None else anchor
    return mags-ref[:,None]-t,ref

def fit_peq(err,band,s,*,guard_band=None):
    """Cut only repeatable common excess, never fill dips. Greedy minimax objective."""
    conf=s['peq']; total=np.zeros(len(GRID)); filters=[]
    # Candidate frequency every 1/6 octave, Q and cut grid are deterministic.
    common=np.min(err,axis=0); candidates=[]
    edges=np.flatnonzero(np.diff(np.r_[False,band,False]))
    spans=[(GRID[first],GRID[last-1]) for first,last in zip(edges[::2],edges[1::2])]
    for f in GRID[::20]:
        if not any(lo*1.08<=f<=hi/1.08 for lo,hi in spans): continue
        if np.interp(f,GRID,common)<1: continue
        for q in conf['q_values']:
            for g in np.arange(-.5,-conf['max_filter_cut_db']-.01,-.5):
                candidates.append((float(round(f,1)),q,float(g)))
    def scores(z): return np.sqrt(np.mean(z[:,band]**2,axis=1))
    for _ in range(conf['max_filters']):
        before=scores(err+total); best=None
        for f,q,g in candidates:
            response=peak_response(f,q,g); new=total+response
            if new.min()<-conf['max_total_cut_db']-1e-8: continue
            # Do not deepen any already-low region by more than 0.5 dB.
            if np.any((err+total < -2)[:,band] & (response[band]<-.5)): continue
            if guard_band is not None and np.any((err[:,guard_band]<-2) & (new[guard_band]<-.5-1e-8)): continue
            improvement=before-scores(err+new)
            if min(improvement)<conf['min_improvement_db']: continue
            rank=float(min(improvement))
            if best is None or rank>best[0]: best=(rank,f,q,g,new)
        if best is None: break
        _,f,q,g,total=best; filters.append(dict(type='PK',frequency_hz=f,q=q,gain_db=g))
    return filters,total


def smoothed_valid(valid):
    return valid & (gaussian_filter1d(valid.astype(float),120/6/2.355,mode='nearest')>.98)
