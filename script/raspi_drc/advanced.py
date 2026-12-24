"""Conservative minimum-phase residual FIR and shared-recording time alignment."""
import numpy as np
from scipy.signal import fftconvolve, freqz, find_peaks, butter, sosfiltfilt

from .model import number
from .numerics import core
from .measurement import ranges


def validate_options(config):
    options = config['hat_workflow'].get('advanced')
    if options is None:
        return
    if any(type(options[key]) is not bool for key in ('fir_default','timing_default')):
        raise ValueError('高度補正の初期設定不正')
    if type(options['fir_taps']) is not int or options['fir_taps'] not in (256,512,1024,2048,4096):
        raise ValueError('FIRタップ数不正')
    number(options['fir_max_cut_db'], .1, 6, 'FIR最大カット')
    number(options['fir_max_total_cut_db'], 1, 12, 'IIR/FIR合計最大カット')
    number(options['fir_edge_octaves'], .05, .5, 'FIR帯域端遷移')
    number(options['fir_outside_tolerance_db'], .05, 1, 'FIR有効帯域外許容差')
    number(options['timing_max_ms'], 1, 30, '最大時間補正')
    number(options['timing_repeat_ms'], .05, 1, '時間再現性')
    number(options['timing_correlation'], .3, .95, '時間基準相関')
    number(options['timing_peak_margin'], .01, .3, '時間基準のピーク差')
    if type(options['timing_repeats']) is not int or not 2 <= options['timing_repeats'] <= 3:
        raise ValueError('時間基準反復数不正')


def fir_response(coefficients, grid=core.GRID):
    _, response = freqz(coefficients, worN=2*np.pi*np.asarray(grid)/core.FS)
    return core.db(response)


def validate_fir(config, row, coefficients, peq=()):
    options = config['hat_workflow']['advanced']
    h = np.asarray(coefficients, dtype=float)
    if h.ndim!=1 or len(h) not in (256,512,1024,2048,4096) or not np.isfinite(h).all() or not np.any(h):
        raise ValueError('FIR係数・タップ数不正')
    grid = np.linspace(0, core.FS/2, 32769)
    response = core.db(np.fft.rfft(h,65536))
    if response.max() > 1e-5 or response.min() < -options['fir_max_cut_db']-1e-5:
        raise ValueError('FIRゲイン制約違反')
    total = response.copy()
    for filt in peq:
        # The existing PEQ response uses the same native coefficients.
        from .filters import peak_coefficients
        b, a = peak_coefficients(filt, core.FS)
        total += core.db(freqz(b, a, worN=2*np.pi*grid/core.FS)[1])
    if total.min() < -options['fir_max_total_cut_db']-1e-5:
        raise ValueError('IIR/FIR合計カット制約違反')
    lo, hi = row['correction_hz']
    outside = (grid < lo) | (grid > hi)
    if np.max(abs(response[outside])) > options['fir_outside_tolerance_db']+1e-5:
        raise ValueError('FIR補正帯域外の応答制約違反')
    return h


def design_fir(config, row, result, *, phase="minimum"):
    """Fit bounded residual magnitude for minimum, linear, or mixed phase."""
    if phase not in ("minimum","linear","mixed"):
        raise ValueError("FIR位相方式不正")
    options = config['hat_workflow']['advanced']
    freqs = np.asarray(result['frequency_hz'])
    residual = np.asarray(result['after'])-np.asarray(result['target'])
    nfft = max(32768, options['fir_taps']*16)
    grid = np.fft.rfftfreq(nfft, 1/core.FS)
    desired = np.zeros(len(grid))
    valid = np.zeros(len(grid), dtype=bool)
    for lo, hi in result['valid_ranges_hz']:
        inside = (freqs >= lo) & (freqs <= hi)
        band = (grid >= lo) & (grid <= hi)
        if np.count_nonzero(inside)<2 or not band.any():
            continue
        f = grid[band]
        edge = np.minimum(np.log2(f/lo), np.log2(hi/f))/options['fir_edge_octaves']
        taper = .5-.5*np.cos(np.pi*np.clip(edge,0,1))
        desired[band] = -np.clip(np.interp(np.log(f),np.log(freqs[inside]),residual[inside]),0,options['fir_max_cut_db'])*taper
        valid |= band
    if not np.any(desired < -.1):
        return None
    if phase == 'minimum':
        cepstrum = np.fft.irfft(desired*np.log(10)/20, nfft)
        causal = np.zeros_like(cepstrum)
        causal[0] = cepstrum[0]
        causal[1:nfft//2] = 2*cepstrum[1:nfft//2]
        causal[nfft//2] = cepstrum[nfft//2]
        impulse = np.fft.irfft(np.exp(np.fft.rfft(causal)), nfft)[:options['fir_taps']]
        tail = max(1,len(impulse)//4)
        impulse[-tail:] *= .5+.5*np.cos(np.linspace(0,np.pi,tail))
        center=0
    else:
        # An odd effective length avoids an obligatory Nyquist zero. The final
        # zero pads the coefficient file to the existing configured tap count.
        center=(options['fir_taps']-2)//2
        spectrum = 10**(desired/20)
        if phase == 'mixed':
            # A halfway phase blend of the minimum- and linear-phase responses.
            # The common causal shift is identical to the linear-phase design.
            cepstrum = np.fft.irfft(desired*np.log(10)/20, nfft)
            causal = np.zeros_like(cepstrum)
            causal[0] = cepstrum[0]
            causal[1:nfft//2] = 2*cepstrum[1:nfft//2]
            causal[nfft//2] = cepstrum[nfft//2]
            spectrum = spectrum*np.exp(.5j*np.fft.rfft(causal).imag)
        centered = np.fft.fftshift(np.fft.irfft(spectrum,nfft))
        impulse=np.r_[centered[nfft//2-center:nfft//2+center+1]*np.hanning(2*center+1),0.]
    impulse /= max(1., float(np.max(abs(np.fft.rfft(impulse,nfft)))))
    identity = np.zeros(len(impulse));identity[center]=1
    # Truncation and the existing PEQ can consume the available cut/edge margin.
    # Reduce the residual correction until all constraints pass.
    for strength in (1.,.75,.5,.25,.125):
        h = identity+strength*(impulse-identity)
        dense = np.fft.rfft(h, 65536)
        h /= max(1.,float(np.max(abs(dense))))
        try:
            validate_fir(config,row,h,result['best_filters'])
        except ValueError:
            continue
        response = core.db(np.fft.rfft(h,nfft))
        if np.max(abs(response[~valid])) > options['fir_outside_tolerance_db']:
            continue
        prediction = residual+fir_response(h,freqs)
        improvement = core.rms(residual)-core.rms(prediction)
        if improvement >= config['quality']['improvement_db']:
            return h.tolist()
    return None


def impulse_metrics(coefficients,peq,frequency,rate):
    """Measure the causal PEQ + FIR correction itself, before speaker protection."""
    from scipy.signal import lfilter
    from .filters import peak_coefficients
    from .phase_study import pre_energy
    signal=np.pad(np.asarray(coefficients,float),(0,rate//2))
    for peak in peq:
        signal=lfilter(*peak_coefficients(peak,rate),signal)
    if not np.isfinite(signal).all() or not np.any(signal):
        raise ValueError('補正インパルス不正')
    main=int(np.argmax(abs(signal)))
    pre=pre_energy(signal,main)
    spectrum=np.fft.rfft(signal,65536)
    grid=np.fft.rfftfreq(65536,1/rate)
    delay=-np.gradient(np.unwrap(np.angle(spectrum)),grid)*1000/(2*np.pi)
    delay_ms=np.interp(frequency,grid,delay)
    return dict(peak_sample=main,peak_ms=1000*main/rate,pre_energy_db=pre['db'],
                group_delay_min_ms=float(delay_ms.min()),group_delay_max_ms=float(delay_ms.max()),
                peak_db=float(core.db(abs(signal).max())),l1_gain_db=float(core.db(abs(signal).sum())),
                coefficient_bytes_f64=len(coefficients)*8)


def select_fir_length(config,row,result,training_error,*,tolerance_db=None,phase='minimum'):
    """Use only training data. Retain longer offline comparisons even above the configured length."""
    from copy import deepcopy
    from .optimization import settings
    policy=settings()['fir']
    if tolerance_db is None:
        tolerance_db=policy['near_best_db']
    number(tolerance_db,0,.1,'FIR短縮許容幅')
    error=np.atleast_2d(np.asarray(training_error,float))
    frequency=np.asarray(result['frequency_hz'],float)
    if (frequency.ndim!=1 or not len(frequency) or error.ndim!=2 or not len(error)
            or error.shape[-1]!=len(frequency) or not np.isfinite(error).all()
            or not np.isfinite(frequency).all() or not np.all(np.diff(frequency)>0)):
        raise ValueError('FIR学習誤差不正')
    before=np.sqrt(np.mean(error**2,axis=1))
    candidates=[];eligible=[]
    limit=config['hat_workflow']['advanced']['fir_taps']
    for taps in sorted(set(policy['lengths']+[limit])):
        candidate_config=deepcopy(config)
        candidate_config['hat_workflow']['advanced']['fir_taps']=taps
        record=dict(taps=taps,eligible=False,estimated_partitions=int(np.ceil(taps/1024)),variants=[])
        candidates.append(record)
        try:
            coefficients=design_fir(candidate_config,row,result,phase=phase)
            if coefficients is None:
                record['reason']='制約内で改善する係数なし'
                continue
            validate_fir(candidate_config,row,coefficients,result['best_filters'])
        except ValueError as exc:
            record['reason']=str(exc)
            continue
        identity=np.zeros(taps)
        identity[0 if phase=='minimum' else (taps-2)//2]=1.
        # design_fir validated the original response. Interpolating its impulse
        # towards unity can introduce new cancellation inside a masked gap.
        grid=np.fft.rfftfreq(max(32768,taps*16),1/config['sample_rate'])
        outside=np.ones(len(grid),bool)
        for lo,hi in result.get('valid_ranges_hz',[]):
            outside &= (grid<lo)|(grid>hi)
        strongest=None
        for strength in policy['strengths']:
            h=identity+strength*(np.asarray(coefficients)-identity)
            try:
                validate_fir(candidate_config,row,h,result['best_filters'])
                if strength!=1 and result.get('valid_ranges_hz'):
                    response=core.db(np.fft.rfft(h,2*(len(grid)-1)))
                    if np.max(abs(response[outside]),initial=0.)>candidate_config['hat_workflow']['advanced']['fir_outside_tolerance_db']:
                        raise ValueError('FIR強度変更後の無効帯域への影響超過')
                stats=impulse_metrics(h,result['best_filters'],frequency,config['sample_rate'])
            except ValueError as exc:
                record['variants'].append(dict(strength=strength,eligible=False,reason=str(exc)))
                continue
            after=np.sqrt(np.mean((error+fir_response(h,frequency))**2,axis=1))
            improvement=float(np.mean(before-after))
            score=float(after.mean()+policy['worst_position_weight']*after.max())
            reason=None
            if stats['pre_energy_db'] is None or stats['pre_energy_db']>policy['max_pre_energy_db']:
                reason='補正フィルターの先行エネルギー超過'
            elif taps>limit:
                reason='設定タップ数超過・比較専用'
            elif np.min(before-after)<-.5 or improvement<config['quality']['improvement_db']:
                reason='学習の改善量または最悪位置制約不足'
            item=dict(strength=strength,training_before_db=float(before.mean()),training_after_db=float(after.mean()),
                      training_improvement_db=improvement,position_improvement_db=(before-after).tolist(),
                      score=score,impulse=stats,eligible=reason is None,reason=reason or '学習データ改善・独立反復は未評価')
            record['variants'].append(item)
            if reason is None and (strongest is None or score<strongest[0]['score']):
                strongest=(item,h.tolist())
        if strongest is not None:
            record.update(strongest[0])
            eligible.append((record,strongest[1]))
        else:
            record['reason']=record['variants'][0]['reason']
    selected=None
    if eligible:
        best=min(item[0]['score'] for item in eligible)
        selected=min((item for item in eligible if item[0]['score']<=best+tolerance_db),
                     key=lambda item:item[0]['taps'])
    return (selected[1] if selected else None, dict(candidates=candidates,
        selected_taps=selected[0]['taps'] if selected else None,selection_repeat='training',
        configured_taps=limit,selected_impulse=selected[0]['impulse'] if selected else None,
        tolerance_db=tolerance_db,validation_pending=True))


def hybrid_candidates(config,row,err,band,peq):
    """Refit residual FIR after changing the PEQ share, preserving all original limits."""
    from .optimization import settings
    from .input_design import filter_response
    for scale in settings()['fir']['hybrid_peq_scales'] if peq else (1.,):
        initial=[dict(p,gain_db=p['gain_db']*scale) for p in peq]
        eq=core.db(filter_response(initial,None,config['sample_rate']))
        residual=err+eq
        data=dict(frequency_hz=core.GRID[band].tolist(),valid_ranges_hz=ranges(band),
                  after=residual.min(axis=0)[band].tolist(),target=np.zeros(band.sum()).tolist(),best_filters=initial)
        h,details=select_fir_length(config,row,data,residual[:,band])
        details['peq_scale']=scale
        yield initial,h,details


class TimingQualityError(ValueError):
    """A safe recording whose relative time cannot be determined reliably."""


def timing_arrivals(recorded, marker, positions, options, quality, band_hz=None, *, phase_hz=None, complex_result=None):
    """Three reference markers interleave two target markers in one recording."""
    if not np.isfinite(recorded).all() or not np.isfinite(marker).all() or not np.any(marker):
        raise TimingQualityError('時間基準録音の数値不正')
    diagnostic = recorded if band_hz is None else sosfiltfilt(butter(4,band_hz,fs=core.FS,btype='bandpass',output='sos'),recorded)
    noise = core.rms(diagnostic[:core.FS//2])
    def locate(expected, window):
        left = round((expected-window)*core.FS)
        right = round((expected+window)*core.FS)+len(marker)
        segment = recorded[left:right]
        correlation = fftconvolve(segment, marker[::-1], mode='valid')
        if len(correlation)<3:
            raise TimingQualityError('時間基準録音不足')
        energy = fftconvolve(segment**2,np.ones(len(marker)),mode='valid')
        floor=max(float(np.max(energy))*1e-6,1e-30)
        norm=np.abs(correlation)/np.sqrt(np.maximum(energy,floor)*np.dot(marker,marker))
        norm[energy<floor]=0
        k = int(np.argmax(norm))
        if k==0 or k==len(norm)-1 or norm[k]<options['timing_correlation']:
            raise TimingQualityError('時間基準マーカー相関不足')
        # The next distinct peak must be distinguishable from the selected one.
        radius = max(1,round(.001*core.FS))
        peaks,_ = find_peaks(norm)
        alternatives = norm[peaks[abs(peaks-k)>radius]]
        if len(alternatives) and norm[k]-np.max(alternatives)<options['timing_peak_margin']:
            raise TimingQualityError('時間基準マーカーの到達ピークが曖昧')
        active = core.rms(diagnostic[left+k:left+k+len(marker)])
        if core.noise_subtracted_snr(noise,active)<quality['snr_db']:
            raise TimingQualityError('時間基準マーカーのSNR不足')
        return left+k, np.sign(correlation[k]), float(norm[k])
    references = [locate(positions[i],.8) for i in (0,2,4)]
    first, middle, last = [r[0] for r in references]
    scale = (last-first)/((positions[4]-positions[0])*core.FS)
    drift = (scale-1)*1e6
    tolerance = options['timing_repeat_ms']*core.FS/1000
    if abs(drift)>quality['drift_ppm'] or abs(middle-first-(positions[2]-positions[0])*core.FS*scale)>tolerance or len({r[1] for r in references})!=1:
        raise TimingQualityError('共通時間基準のドリフト・再現性不足')
    offsets=[]
    target_signs=[]
    for index in (1,3):
        expected = first+(positions[index]-positions[0])*core.FS*scale
        found = locate(expected/core.FS,options['timing_max_ms']/1000)
        offsets.append((found[0]-expected)/scale)
        target_signs.append(found[1])
    if np.ptp(offsets)>tolerance or target_signs[0]!=target_signs[1]:
        raise TimingQualityError('相対到達時間の再現性不足')
    result = dict(relative_samples=float(np.mean(offsets)),drift_ppm=float(drift),correlations=[r[2] for r in references],
                  polarity=float(target_signs[0]*references[0][1]))
    if phase_hz is not None and band_hz is not None and band_hz[0]<phase_hz<band_hz[1]:
        # All five windows use the same reference clock and nominal transmit
        # positions. Preserve relative timing; do not align the target peaks.
        samples=np.arange(-round(.04*core.FS),len(marker)+round(.15*core.FS))
        phasor=np.exp(-2j*np.pi*phase_hz*samples/core.FS)
        noise_window=diagnostic[:len(samples)]
        floor=abs(np.dot(noise_window,phasor)) if len(noise_window)==len(samples) else float('inf')
        values=[]
        windows=[]
        for position in positions:
            indices=first+scale*((position-positions[0])*core.FS+samples)
            if indices[0]<0 or indices[-1]>=len(recorded)-1:
                return result
            window=np.interp(indices,np.arange(len(recorded)),recorded)
            windows.append(window)
            values.append(np.dot(window,phasor))
        refs=np.asarray(values)[[0,2,4]]
        targets=np.asarray(values)[[1,3]]
        if min(abs(np.asarray(values)))>max(1e-12,floor*10**(quality['snr_db']/20)):
            reference_phase=np.angle(refs/refs[0],deg=True)
            phase_ratios=targets/((refs[:-1]+refs[1:])/2)
            if np.max(abs(reference_phase))<=15 and abs(np.angle(phase_ratios[0]/phase_ratios[1],deg=True))<=15:
                result['phase_degrees']=float(np.angle(np.mean(phase_ratios/abs(phase_ratios)),deg=True))
        if complex_result is not None and len(noise_window)==len(samples):
            nfft=1<<(2*len(samples)-1).bit_length()
            frequency=np.fft.rfftfreq(nfft,1/core.FS)
            spectra=np.fft.rfft(windows,nfft)
            noise_spectrum=np.abs(np.fft.rfft(noise_window,nfft))
            refs=spectra[[0,2,4]]
            targets=spectra[[1,3]]
            ref_average=(refs[:-1]+refs[1:])/2
            good=np.min(abs(spectra),axis=0)>np.maximum(1e-12,noise_spectrum*10**(quality['snr_db']/20))
            ratio=targets/np.where(abs(ref_average)>1e-12,ref_average,1e-12)
            disagreement=np.abs(np.angle(ratio[0]*np.conj(ratio[1]),deg=True))
            ref_disagreement=np.max(abs(np.angle(refs*np.conj(refs[0]),deg=True)),axis=0)
            mag_disagreement=abs(core.db(ratio[0])-core.db(ratio[1]))
            good &= (disagreement<=15)&(ref_disagreement<=15)&(mag_disagreement<=quality['repeat_rms_db'])
            grid=(core.GRID>=band_hz[0])&(core.GRID<=band_hz[1])
            # Both interpolation neighbors must satisfy the quality mask.
            indices=np.searchsorted(frequency,core.GRID[grid])
            valid=good[indices]&good[indices-1]
            values=ratio.mean(axis=0)
            f=core.GRID[grid]
            complex_result.update(frequency=f,valid=valid,relative_real=np.interp(f,frequency,values.real),
                relative_imag=np.interp(f,frequency,values.imag))

    return result


def delay_samples(config, arrivals):
    options=config['hat_workflow']['advanced']
    latest=max(arrivals.values())
    result={output:int(round(latest-arrival)) for output,arrival in arrivals.items()}
    if any(value<0 or value>options['timing_max_ms']*core.FS/1000 for value in result.values()):
        raise TimingQualityError('時間補正上限超過')
    return result
