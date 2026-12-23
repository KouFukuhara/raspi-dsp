"""Local acoustic diagnostics and reference-relative coherent simulation."""
import numpy as np
from scipy.fft import irfft
from scipy.signal import sosfreqz, freqz


def impulse_decay(transfer, frequencies, valid_grid, grid, rate):
    """Band-limited energy decay; never extrapolate a noisy short tail."""
    valid=np.asarray(valid_grid,dtype=bool)
    edges=np.flatnonzero(np.diff(np.r_[False,valid,False]))
    spans=[(grid[a],grid[b-1]) for a,b in zip(edges[::2],edges[1::2]) if grid[b-1]/grid[a]>=2]
    if not spans:
        return dict(valid=False,reason='連続した1オクターブ以上の有効帯域不足')
    low,high=max(spans,key=lambda pair:np.log(pair[1]/pair[0]))
    f=np.asarray(frequencies)
    window=np.zeros(len(f))
    inside=(f>=low)&(f<=high)
    edge=np.minimum(np.log2(f[inside]/low),np.log2(high/f[inside]))/.15
    window[inside]=.5-.5*np.cos(np.pi*np.clip(edge,0,1))
    impulse=irfft(np.asarray(transfer)*window)
    first=int(np.argmax(abs(impulse)))
    tail=impulse[first:first+rate//2]
    if len(tail)<rate//4 or not np.isfinite(tail).all() or not np.any(tail):
        return dict(valid=False,reason='インパルス応答の減衰区間不足')
    power=tail**2
    noise=float(np.mean(power[-rate//20:]))
    integrated=np.cumsum(power[::-1])[::-1]-noise*np.arange(len(power),0,-1)
    if integrated[0]<=0:
        return dict(valid=False,reason='減衰解析のノイズ床不足')
    decay=10*np.log10(np.maximum(integrated/integrated[0],1e-15))
    stable=integrated>noise*np.arange(len(power),0,-1)*10
    fit=(decay<=-5)&(decay>=-25)&stable
    result=dict(valid=False,band_hz=[float(low),float(high)],reason='20 dBの信頼できる減衰区間不足')
    if np.count_nonzero(fit)<rate//100 or not np.any(decay[fit]<=-24.5):
        return result
    t=np.arange(len(power))/rate
    slope,intercept=np.polyfit(t[fit],decay[fit],1)
    residual=decay[fit]-(slope*t[fit]+intercept)
    if slope>=0 or np.sqrt(np.mean(residual**2))>2:
        return dict(result,reason='減衰曲線の直線近似不足')
    # Report the measured 20 dB decay span, rather than extrapolating RT60.
    result.update(valid=True,reason='帯域限定の減衰時間',decay_20db_ms=float(-20000/slope),
                  fit_rms_db=float(np.sqrt(np.mean(residual**2))))
    return result


def coherent_sum(reference_relative, routes, frequency_hz, *, sos=None, firs=None, delays=None, rate=48000):
    """Simulate complex output sums from a verified common-reference matrix.

    Matrix axes are measurement point, output, frequency. The routing matrix
    is output x source. Callers must supply only verified shared-reference data.
    """
    transfer=np.asarray(reference_relative,dtype=complex)
    route=np.asarray(routes,dtype=float)
    f=np.asarray(frequency_hz,dtype=float)
    if (transfer.ndim!=3 or route.ndim!=2 or transfer.shape[1]!=route.shape[0] or transfer.shape[2]!=len(f)
            or not np.isfinite(transfer).all() or not np.isfinite(route).all() or not np.isfinite(f).all()
            or np.any(f<=0) or np.any(f>=rate/2) or np.any(np.diff(f)<=0)):
        raise ValueError('複素合成モデルの入力不正')
    correction=np.ones((transfer.shape[1],len(f)),dtype=complex)
    for index,sections in (sos or {}).items():
        correction[index]*=sosfreqz(sections,worN=f,fs=rate)[1]
    for index,coefficients in (firs or {}).items():
        correction[index]*=freqz(coefficients,worN=f,fs=rate)[1]
    for index,samples in (delays or {}).items():
        if not np.isfinite(samples) or samples<0: raise ValueError('遅延設定不正')
        correction[index]*=np.exp(-2j*np.pi*f*samples/rate)
    return np.einsum('pof,of,os->psf',transfer,correction,route)


def sine_thd(samples, frequency, rate, harmonics=5, *, calibration=None):
    """Analyze an already recorded steady sine; no audio is emitted."""
    x=np.asarray(samples,dtype=float)
    if (x.ndim!=1 or not np.isfinite(x).all() or len(x)<rate//4 or not 0<frequency<rate/2
            or type(harmonics) is not int or not 2<=harmonics<=10 or frequency*harmonics>=rate/2
            or np.max(abs(x))>=.98):
        raise ValueError('THD解析の録音・周波数不正')
    t=np.arange(len(x))/rate
    columns=[np.ones(len(x))]
    for order in range(1,harmonics+1):
        phase=2*np.pi*order*frequency*t
        columns.extend((np.sin(phase),np.cos(phase)))
    design=np.column_stack(columns)
    coeff=np.linalg.lstsq(design,x,rcond=None)[0]
    amplitudes=np.hypot(coeff[1::2],coeff[2::2])
    residual=x-design@coeff
    if amplitudes[0]<=1e-12 or np.sqrt(np.mean(residual**2))>amplitudes[0]/np.sqrt(2)/10:
        raise ValueError('THD解析の信号品質不足')
    if calibration is not None:
        cf,cg=calibration
        harmonics_hz=frequency*np.arange(1,harmonics+1)
        if harmonics_hz[0]<cf[0] or harmonics_hz[-1]>cf[-1]:
            raise ValueError('歪みの高調波がマイク校正帯域外')
        gains=np.interp(np.log(harmonics_hz),np.log(cf),cg)
        corrected=amplitudes*10**(-gains/20)
    else:
        corrected=amplitudes
    return dict(fundamental_rms_dbfs=float(20*np.log10(amplitudes[0]/np.sqrt(2))),
                residual_noise_rms_dbfs=float(20*np.log10(max(np.sqrt(np.mean(residual**2)),1e-15))),
                harmonic_amplitudes=corrected.tolist(),
                thd_percent=float(100*np.linalg.norm(corrected[1:])/corrected[0]),
                thdn_percent=float(100*np.hypot(np.linalg.norm(amplitudes[1:]),np.sqrt(2*np.mean(residual**2)))/amplitudes[0]))


def shared_reference_model(directory, label, reference, outputs, routes, repeats):
    """Assemble only bins with coherent repeat measurements on the same reference."""
    from pathlib import Path
    directory=Path(directory)
    records={}
    grid=None
    for output in outputs:
        if output==reference: continue
        values=[]; masks=[]
        for repeat in range(1,repeats+1):
            path=directory/f'{label}-{output}-{repeat}-relative.npz'
            if not path.is_file():
                return None
            with np.load(path,allow_pickle=False) as data:
                f=data['frequency']
                if grid is None: grid=f
                if not np.array_equal(grid,f): return None
                values.append(data['relative_real']+1j*data['relative_imag'])
                masks.append(data['valid'])
        array=np.asarray(values)
        mask=np.logical_and.reduce(masks)&np.isfinite(array).all(axis=0)
        mask &= np.max(abs(np.angle(array*np.conj(array[0]),deg=True)),axis=0)<=15
        mask &= np.ptp(20*np.log10(np.maximum(abs(array),1e-15)),axis=0)<=1.5
        records[output]=(array.mean(axis=0),mask)
    if not records or grid is None: return None
    valid=np.logical_and.reduce([values[1] for values in records.values()])
    if not np.any(valid): return None
    matrix=np.asarray([[np.ones(np.count_nonzero(valid)) if o==reference else records[o][0][valid] for o in outputs]])
    f=grid[valid]
    predicted=coherent_sum(matrix,routes,f)
    np.savez_compressed(directory/f'{label}-shared-reference-model.npz',frequency=f,transfer_real=matrix.real,
        transfer_imag=matrix.imag,output_ids=np.asarray(outputs),routing=np.asarray(routes),
        predicted_real=predicted.real,predicted_imag=predicted.imag,reference=np.asarray(reference))
    return dict(reference=reference,frequency_bins=int(len(f)),relative_only=True)


def calibrated_spl(samples, *, reference_rms_dbfs, reference_spl_db):
    """Convert RMS only with a measured reference under identical microphone gain."""
    samples=np.asarray(samples,dtype=float)
    if (samples.ndim!=1 or not np.isfinite(samples).all() or len(samples)==0 or
            not np.isfinite([reference_rms_dbfs,reference_spl_db]).all() or not -100<reference_rms_dbfs<0
            or not 0<reference_spl_db<140 or np.max(abs(samples))>=.98):
        raise ValueError('絶対音圧の校正・録音不正')
    rms=np.sqrt(np.mean(samples**2))
    if rms<=0: raise ValueError('絶対音圧を測定できません')
    return float(reference_spl_db+20*np.log10(rms)-reference_rms_dbfs)


def level_response_comparison(levels, spectra):
    """Compare already measured level-dependent responses at fixed input references."""
    levels=np.asarray(levels,dtype=float)
    spectra=np.asarray(spectra,dtype=float)
    if levels.ndim!=1 or spectra.ndim!=2 or len(levels)!=len(spectra) or len(levels)<2 or not np.isfinite(spectra).all() or not np.isfinite(levels).all() or np.any(np.diff(levels)<=0):
        raise ValueError('音量別応答測定データ不正')
    # Spectra are transfer magnitudes, already referenced to their input level.
    return spectra-spectra[0]


def loopback_transfer(reference, recorded, rate, *, floor_db=-60):
    """Analyze a matched, synchronized electrical loopback. No device is opened."""
    x,y=np.asarray(reference,dtype=float),np.asarray(recorded,dtype=float)
    if (x.ndim!=1 or y.shape!=x.shape or len(x)<rate//4 or not np.isfinite(x).all()
            or not np.isfinite(y).all() or np.max(abs(x))>=.98 or np.max(abs(y))>=.98):
        raise ValueError('同期済みループバック録音の品質不足')
    X,Y=np.fft.rfft(x),np.fft.rfft(y)
    peak=np.max(abs(X))
    if peak<=0: raise ValueError('ループバック基準信号なし')
    valid=abs(X)>peak*10**(floor_db/20)
    transfer=np.zeros_like(X)
    transfer[valid]=Y[valid]/X[valid]
    return np.fft.rfftfreq(len(x),1/rate),transfer,valid


def regularized_relative_inverse(transfer, routing, *, regularization=.25, maximum_phase_deg=45., maximum_cut_db=6.):
    """Bounded complex least-squares correction for a shared-reference model.

    A solution is a prediction. It must be mapped to realizable filters and
    verified acoustically before adoption.
    """
    transfer=np.asarray(transfer,dtype=complex)
    routing=np.asarray(routing,dtype=float)
    if transfer.ndim!=3 or routing.ndim!=2 or transfer.shape[1]!=routing.shape[0] or not (
            np.isfinite(transfer).all() and np.isfinite(routing).all() and regularization>0):
        raise ValueError('相対MIMOモデルの条件不正')
    outputs=transfer.shape[1]
    identity=np.eye(outputs)
    corrections=np.ones((outputs,transfer.shape[2]),dtype=complex)
    before,after=[],[]
    for index in range(transfer.shape[2]):
        matrix=(transfer[:,:,index][:,:,None]*routing[None,:,:]).transpose(0,2,1).reshape(-1,outputs)
        original=matrix@np.ones(outputs)
        desired=np.sum(abs(matrix),axis=1)*np.exp(1j*np.angle(original))
        scale=max(float(np.max(abs(matrix))),1e-12)
        design=np.vstack((matrix/scale,np.sqrt(regularization)*identity))
        wanted=np.r_[desired/scale,np.sqrt(regularization)*np.ones(outputs)]
        solution=np.linalg.lstsq(design,wanted,rcond=None)[0]
        solution=np.clip(abs(solution),10**(-maximum_cut_db/20),1)*np.exp(
            1j*np.clip(np.angle(solution),-np.deg2rad(maximum_phase_deg),np.deg2rad(maximum_phase_deg)))
        old_error=np.linalg.norm(original-desired)
        new_error=np.linalg.norm(matrix@solution-desired)
        if new_error<old_error:
            corrections[:,index]=solution
        before.append(float(old_error))
        after.append(float(min(old_error,new_error)))
    return corrections,dict(relative_error_before=float(np.sqrt(np.mean(np.square(before)))),
                            relative_error_after=float(np.sqrt(np.mean(np.square(after)))))
