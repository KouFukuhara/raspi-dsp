"""Independent wideband acoustic reference and protected target sweep processing."""
import numpy as np
from scipy.signal import fftconvolve, find_peaks
from .numerics import core


def reference_frames(reference_band, target_band, duration, reference_level, target_level, *, same_output=False):
    """Markers and target occupy separate input channels and nonoverlapping times."""
    lo, hi = reference_band
    marker = core.sweep(lo,hi,.45,reference_level,.025)
    target, _, p1,p2 = core.make_signal(*target_band,duration,target_level)
    start=round(5*core.FS)
    stop=start+round(duration*core.FS)
    target[:start]=0
    target[stop:]=0
    frames=np.zeros((len(target),2),dtype=np.float32)
    for position in (p1,p2):
        index=round(position*core.FS)
        frames[index:index+len(marker),0]=marker
    frames[:,0 if same_output else 1]+=target
    return frames,target,marker,p1,p2


def alignment(recorded, marker, p1,p2, options, quality):
    """Two wideband reference arrivals locate the DAC time axis, without target alignment."""
    y=np.asarray(recorded,dtype=float); m=np.asarray(marker,dtype=float)
    if y.ndim!=1 or not np.isfinite(y).all() or not np.isfinite(m).all() or not np.any(m):
        raise core.QualityError('共通基準録音不正')
    positions=[]; correlations=[]; signs=[]
    for expected in (p1,p2):
        left=round((expected-.8)*core.FS)
        right=round((expected+.8)*core.FS)+len(m)
        segment=y[left:right]
        if left<0 or right>len(y):
            raise core.QualityError('共通基準録音欠落')
        corr=fftconvolve(segment,m[::-1],mode='valid')
        energy=fftconvolve(segment**2,np.ones(len(m)),mode='valid')
        norm=abs(corr)/np.sqrt(np.maximum(energy,1e-30)*np.dot(m,m))
        index=int(np.argmax(norm))
        if index in (0,len(norm)-1) or norm[index]<options['timing_correlation']:
            raise core.QualityError('共通基準マーカー相関不足')
        peaks,_=find_peaks(norm)
        alternatives=norm[peaks[abs(peaks-index)>round(.001*core.FS)]]
        if len(alternatives) and norm[index]-max(alternatives)<options['timing_peak_margin']:
            raise core.QualityError('共通基準到達ピークが曖昧')
        a,b,c=abs(corr[index-1:index+2])
        denominator=a-2*b+c
        fraction=np.clip(.5*(a-c)/denominator,-.5,.5) if denominator else 0.
        positions.append(float(left+index+fraction))
        correlations.append(float(norm[index]))
        signs.append(np.sign(corr[index]))
    scale=(positions[1]-positions[0])/((p2-p1)*core.FS)
    drift=(scale-1)*1e6
    if abs(drift)>quality['drift_ppm'] or signs[0]!=signs[1]:
        raise core.QualityError('共通基準ドリフトまたは極性不一致')
    # Re-match the recorded reference to itself to reject unstable reference
    # paths. The source/recorded waveform match remains required above.
    try:
        rematched,_,similarity=core.rematch_marker(y,m,p1,p2,positions[0],signs[0],quality['drift_ppm'])
    except ValueError as error:
        raise core.QualityError('共通基準の再照合不足') from error
    residual=abs(rematched-positions[1])
    if residual>options['timing_repeat_ms']*core.FS/1000:
        raise core.QualityError('共通基準の再照合時刻不一致')
    return dict(reference_arrivals=positions,reference_correlations=correlations,
        reference_polarity=signs[0],clock_scale=scale,drift_ppm=drift,
        reference_rematch_correlation=similarity,timing_uncertainty_samples=max(.5,residual))


def analyze(recorded,target,marker,p1,p2,target_band,duration,calibration,quality,options):
    sync=alignment(recorded,marker,p1,p2,options,quality)
    timing={}
    magnitude,valid,info=core.analyze(target,recorded,marker,p1,p2,*target_band,duration,
        calibration,quality,timing=timing,alignment=sync)
    phase_valid=valid & (360*core.GRID*sync['timing_uncertainty_samples']/core.FS<=15)
    transfer=timing['transfer']
    # Normalize the complex magnitude to the calibrated smoothed measurement
    # used for filter evaluation, preserving the common-reference phase.
    transfer=10**(magnitude/20)*np.exp(1j*np.angle(transfer))
    return magnitude,valid,transfer,phase_valid,dict(info,**{'common_reference':sync})
