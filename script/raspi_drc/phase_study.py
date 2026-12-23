"""P3 common excess-phase research. No deployment, device or profile API."""
from time import process_time

import numpy as np
from scipy.signal import butter, find_peaks, sosfilt

from .input_design import filter_response
from .numerics import core

FS = core.FS


def unavailable(reason):
    return dict(mode='amplitude_only', reason=reason, application_allowed=False)


def read_ir(path, reference, verified):
    """Read a single raw archive. 'verified' is the independent group mask."""
    try:
        with np.load(path, allow_pickle=False) as d:
            x, origin = d['raw_ir'].astype(float), int(d['origin_samples'])
            uncertainty = float(d['timing_uncertainty_samples'])
            cf, cg = d['calibration_hz'], d['calibration_db']
            stamps = d['reference_arrivals']
            if (str(d['phase_reference']) != 'common_reference' or str(d['reference_id']) != reference
                    or not np.array_equal(d['frequency'],core.GRID) or int(d['sample_rate']) != FS
                    or x.shape != (FS,) or origin != round(.15*FS) or not np.any(x)
                    or not np.isfinite(x).all() or not 0 <= uncertainty < FS
                    or stamps.shape != (2,) or not np.isfinite(stamps).all() or stamps[0] >= stamps[1]
                    or cf.ndim != 1 or cf.size < 2 or cg.shape != cf.shape or cf[0] <= 0
                    or not np.isfinite([cf,cg]).all() or not np.all(np.diff(cf)>0)
                    or np.shape(verified) != core.GRID.shape):
                return unavailable('共通基準・校正・時間情報不一致')
            valid = d['valid'] & d['phase_valid'] & verified & (360*core.GRID*uncertainty/FS <= 15)
            if not valid.any():
                return unavailable('独立合成で検証された位相帯域なし')
            return dict(mode='common_reference', ir=x, origin=origin, calibration=(cf,cg),
                        valid=valid, uncertainty_samples=uncertainty)
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return unavailable('未平滑の共通基準IR・校正・前後マーカーが不足')


def segments(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(edges[::2],edges[1::2])


def group_delay_ms(h, f, mask):
    delay = np.full(len(f),np.nan)
    for i,j in segments(mask):
        if j-i >= 2:
            delay[i:j] = -1000*np.gradient(np.unwrap(np.angle(h[i:j])),f[i:j])/(2*np.pi)
    return delay


def windows(ir, origin):
    """Relative arrival, 1–30 ms early reflections and 50–500 ms LF tail."""
    x = np.asarray(ir,float)
    if x.ndim != 1 or not np.isfinite(x).all() or not FS//20 <= origin < len(x)-FS//2:
        raise ValueError('時間窓またはIR不正')
    noise = np.mean(x[:FS//25]**2)
    start = origin-FS//40
    near = abs(x[start:origin+FS//40])
    peaks,_ = find_peaks(near, height=max(8*np.sqrt(noise),.25*near.max()))
    if not len(peaks) or near.max() == 0:
        return unavailable('直接音を分離できません')
    arrival = int(start+peaks[0])
    early = abs(x[arrival+FS//1000:arrival+3*FS//100])
    reflection = int(np.argmax(early))
    low = sosfilt(butter(4,200,fs=FS,output='sos'),x)
    late = low[arrival+FS//20:arrival+FS//2]
    return dict(direct_samples=arrival-origin, noise_power=float(noise),
                reflection_ms=(1+1000*reflection/FS if early[reflection]>max(.02*near.max(),5*np.sqrt(noise)) else None),
                late_low_energy_db=float(core.db(np.linalg.norm(late)/np.linalg.norm(x))))


def _minimum_phase(magnitude):
    # Even real FFT, causal real cepstrum. Never use the interpolated
    # magnitude in a decision mask or as a measured response.
    cep = np.fft.irfft(np.log(np.maximum(magnitude,1e-12)))
    n = cep.shape[-1]
    cep[...,1:n//2] *= 2
    cep[...,n//2+1:] = 0
    return np.fft.rfft(cep).imag


def common_excess(h, f, valid, electrical, physical_samples):
    """Position × repeat × uniform rFFT. Remove the known electrical path once."""
    h, f, mask = np.asarray(h,complex),np.asarray(f,float),np.array(valid,bool,copy=True)
    d = np.asarray(physical_samples,float)
    if (h.ndim != 3 or min(h.shape[:2]) < 2 or mask.shape != h.shape or d.shape != (len(h),)
            or not np.isfinite(d).all() or h.shape[-1] != len(f) or len(f)<3
            or not np.allclose(f,np.linspace(0,FS/2,len(f)))):
        raise ValueError('共通位相の地点・反復・遅延・周波数軸不正')
    e = np.broadcast_to(electrical,h.shape)
    mask &= np.isfinite(h) & np.isfinite(e) & (abs(e)>1e-6) & (abs(h)>1e-10)
    acoustic = np.divide(h,e,out=np.zeros_like(h),where=mask)
    acoustic *= np.exp(2j*np.pi*f*d[:,None,None]/FS)
    magnitude = np.ones(h.shape)
    for p,r in np.ndindex(h.shape[:2]):
        m = mask[p,r]
        if m.any():
            magnitude[p,r] = np.interp(f,f[m],abs(acoustic[p,r,m]))
    phase = np.angle(acoustic)-_minimum_phase(magnitude)
    unit = np.exp(1j*phase)
    repeat = np.zeros(len(f))
    for i in range(1,h.shape[1]):
        repeat = np.maximum(repeat,abs(np.angle(unit[:,i,None]*unit[:,:i].conj(),deg=True)).max(axis=(0,1)))
    # Estimate from training repeats only, with a consistency veto by the last.
    mean = unit[:,:-1].mean(axis=1)
    center = (mean/np.maximum(abs(mean),1e-12)).mean(axis=0)
    strength = abs(center)
    common = mask.all(axis=(0,1)) & (strength >= .9) & (repeat <= 15) & (f>0) & (f<FS/2)
    angle = np.zeros(len(f))
    for i,j in segments(common):
        if f[j-1]/f[i] < 2**.5:
            common[i:j] = False
        else:
            angle[i:j] = np.unwrap(np.angle(center[i:j]))
    return dict(valid=common,phase_rad=angle,length=strength,repeat_deg=repeat)


def pre_energy(ir, main, *, noise_power=0.):
    """Energy before the same latency-aligned main sample minus one millisecond."""
    x = np.asarray(ir,float)
    total = float(np.sum(x*x))
    stop = max(0,int(main)-FS//1000)
    if (not np.isfinite(total) or total <= 0 or not 0 <= main < len(x)
            or not np.isfinite(noise_power) or noise_power<0):
        return dict(resolved=False,db=None)
    floor = noise_power*stop/total
    ratio = np.sum(x[:stop]**2)/total
    return dict(db=float(10*np.log10(max(ratio,1e-15))),resolved=bool(floor<1e-3 and (floor==0 or ratio>3*floor)))


def delays(requested, uncertainty):
    if not (0 <= requested <= .03*FS and 0 <= uncertainty < FS):
        raise ValueError('遅延または不確かさ不正')
    integer = round(requested)
    values = [0,integer] if integer else [0]
    if abs(requested-integer)>uncertainty:
        values.append(float(requested))
    return values


def delay_response(samples,f):
    """CamillaDSP 4.1.3 Delay, file-render verified first/second order allpass."""
    z = np.exp(-2j*np.pi*f/FS)
    if float(samples).is_integer():
        return z**int(samples)
    if samples<1:
        a = (1-samples)/(1+samples)
        return (a+z)/(1+a*z)
    shift = int(samples)-1
    d = samples-shift
    a, b = 2*(2-d)/(d+1),(d-2)*(d-1)/((d+1)*(d+2))
    return z**shift*(b+a*z+z*z)/(1+a*z+b*z*z)


def improved(before_db,after_db,before_deg,after_deg):
    return bool(after_db <= before_db+1e-8 and after_deg < before_deg-1e-8)


def _fir(phase, mask, f, fraction, taps):
    # Smooth both edges of every trusted segment, including holes.
    angles = np.zeros(len(f))
    for i,j in segments(mask):
        edge = np.minimum(np.log2(f[i:j]/f[i]),np.log2(f[j-1]/f[i:j]))
        angles[i:j] = -fraction*phase[i:j]*np.sin(np.pi/2*np.clip(edge/.12,0,1))**2
    impulse = np.roll(np.fft.irfft(np.exp(1j*angles)),taps//2)[:taps]
    impulse *= np.hanning(taps+1)[:taps]
    impulse /= max(1.,np.max(abs(np.fft.rfft(impulse,max(65536,2*len(f)-2)))))
    return impulse


def compare(h, f, valid, electrical, physical_samples, input_eq, *, target_db, other,
            taps=1024, requested_delay=0., uncertainty=.5, noise_power=None):
    """Compare one path with a fixed companion sum. All results are predictions.

    h already includes its protection and crossover. other includes the other
    paths' fixed EQ. Keep the input PEQ + minimum-phase FIR as reference.
    """
    h,f,other = np.asarray(h,complex),np.asarray(f,float),np.asarray(other,complex)
    n = 2*(len(f)-1)
    if taps not in (1024,2048,4096) or n<2*taps or other.shape!=h.shape:
        raise ValueError('比較FIR長または合成経路不正')
    if not np.isfinite(h).all() or not np.isfinite(other).all() or not np.isfinite(target_db).all():
        raise ValueError('比較データに不正値')
    common = common_excess(h,f,valid,electrical,physical_samples)
    mask, angle = common['valid'],common['phase_rad']
    if not mask.any():
        return unavailable('全地点・全反復で連続1/2 oct以上の共通過剰位相なし')
    base = filter_response(input_eq.get('peq',[]),None,FS,f)
    if input_eq.get('fir') is not None:
        base *= np.fft.rfft(input_eq['fir'],n)
    standard = h*base+other
    origin = n//4
    original = np.roll(np.fft.irfft(standard),origin,axis=-1)
    arrival = np.argmax(abs(original),axis=-1)
    noise = np.broadcast_to(0. if noise_power is None else noise_power,h.shape[:2])
    target = np.broadcast_to(target_db,h.shape)[...,mask]
    shift = np.exp(2j*np.pi*f*(taps//2)/FS)
    z = np.exp(-2j*np.pi*f/FS)
    records = []
    result = dict(mode='common_excess_prediction', application_allowed=False,
        baseline_input_eq=input_eq, candidates=records, common_latency_samples=taps//2,
        ranges_hz=[[float(f[i]),float(f[j-1])] for i,j in segments(mask)],
        taps=taps, selected=None, cpu_kind='offline_analysis')
    best = None
    side_target = target
    stereo = bool(np.any(other))
    reference_lr = np.angle((h*base)[...,mask]*np.conj(other[...,mask]),deg=True)
    for fraction in (0.,.25,.5,1.):
        fir = _fir(angle,mask,f,fraction,taps)
        response = np.fft.rfft(fir,n)*shift
        # First-order allpass candidates, spread across the common band.
        for stages in (0,1,2):
            centers = np.quantile(f[mask],np.arange(1,stages+1)/(stages+1)) if stages else []
            ap = []
            corrected = response.copy()
            for center in centers:
                k = np.tan(np.pi*center/FS)
                a = float((k-1)/(k+1))
                ap.append(a)
                corrected *= (a+z)/(1+a*z)
            for delay in delays(requested_delay,uncertainty):
                start = process_time()
                delta = corrected*delay_response(delay,f)
                combined = h*(base*delta)+other
                error = core.db(combined[...,mask])-target
                side = (h*(base*delta))[...,mask]
                if stereo:
                    error = np.stack((core.db(side)-side_target,error))
                path = np.sqrt(np.mean(error**2,axis=-1))
                lr = np.angle(side*np.conj(other[...,mask]),deg=True)
                phase = np.angle(np.exp(1j*angle[mask])*delta[mask],deg=True)
                group_phase = np.angle(combined[...,mask]*np.conj(standard[...,mask]),deg=True)
                # Preserve negative time and the identical reference arrival for every trial.
                filt = np.roll(np.fft.irfft(base*delta),origin)
                filtered = np.roll(np.fft.irfft(combined),origin,axis=-1)
                single = pre_energy(filt,origin)
                energies = [pre_energy(filtered[p,r],arrival[p,r],noise_power=noise[p,r])
                            for p,r in np.ndindex(arrival.shape)]
                held = not single['resolved'] or not all(v['resolved'] for v in energies)
                levels = [v['db'] for v in energies]
                # A causal minimum-phase filter alone has zero precursor energy.
                # Apply the absolute limit to the filter and added acoustic
                # precursor, and the +3 dB limit to the measured acoustic A.
                added = []
                for p,r in np.ndindex(arrival.shape):
                    end = max(0,arrival[p,r]-FS//1000)
                    diff = filtered[p,r,:end]-original[p,r,:end]
                    added.append(float(core.db(np.linalg.norm(diff)/max(1e-15,np.linalg.norm(filtered[p,r])))))
                row = dict(fraction=fraction,allpass=ap,delay_samples=delay,group_rms_db=core.rms(error),
                    path_rms_db=path.tolist(),phase_rms_deg=core.rms(phase),
                    group_phase_change_deg=core.rms(group_phase), filter_pre_db=single['db'],
                    lr_phase_deg=core.rms(lr) if stereo else None,
                    combined_peak=float(np.max(abs(combined[...,mask]))),
                    convolved_pre_db=levels, added_pre_db=added, noise_hold=held,
                    cpu_seconds=process_time()-start, predicted=True, eligible=False)
                if not records:
                    result['baseline'] = row
                a = result['baseline']
                if not (held or a['noise_hold']):
                    row['eligible'] = bool(single['db']<=-30 and max(added)<=-30
                        and all(x<=y+3 for x,y in zip(levels,a['convolved_pre_db']))
                        and (not stereo or core.rms(lr)<=core.rms(reference_lr)+1e-8)
                        and np.all(path<=np.array(a['path_rms_db'])+1e-8)
                        and improved(a['group_rms_db'],row['group_rms_db'],a['phase_rms_deg'],row['phase_rms_deg']))
                if row['eligible'] and (best is None or row['phase_rms_deg'] < best):
                    result.update(selected=len(records), residual_fir=fir.tolist())
                    best = row['phase_rms_deg']
                records.append(row)
    return result


def from_run(directory, config, positions, side, input_design, physical_samples, *, taps=1024, requested_delay=0.):
    """Explicit offline study of an input branch with verified per-output times.

    physical_samples[position][output] is independently measured relative to
    the fixed marker. No distance or arrival is inferred from phase slope.
    """
    import json
    from pathlib import Path
    from .input_design import SIDES, read_group_measurements, validate_input_eq
    from .measurement import output_plan
    from .measurement_model import validate_coherent_model, electrical_response
    from .model import fingerprint

    if side not in SIDES or len(set(positions)) != len(positions) or len(positions)<2:
        raise ValueError('比較入力・地点不正')
    directory = Path(directory)
    models = validate_coherent_model(directory,config,positions)
    groups = read_group_measurements(directory,config,positions,models)
    keys = [(p,g) for p in positions for g in (*SIDES,'all')]
    if any(key not in groups or key not in models or not models[key]['independent_phase_verified'] for key in keys):
        return unavailable('全地点の左右・同時の独立位相検証が不足')
    if (not input_design.get('eligible') or not input_design.get('selected')
            or any(groups[key]['normal_hash'] != input_design.get('normal_configuration_hash') for key in keys)):
        return unavailable('同じ固定経路の入力側補正が不足')
    eq = validate_input_eq(config,input_design['selected']['input_eq'])
    qualified = np.zeros(len(core.GRID),bool)
    for low,high in input_design.get('valid_ranges_hz',[]):
        qualified |= (core.GRID>=low)&(core.GRID<=high)
    if not qualified.any():
        return unavailable('入力EQの補正対象帯域不足')
    anchors = np.asarray(input_design['fixed_anchor_db'],float)
    if anchors.shape!=(len(positions),):
        return unavailable('地点別の固定基準値不足')
    n = 65536
    f = np.fft.rfftfreq(n,1/FS)
    rows = output_plan(config)
    companion = SIDES[1-SIDES.index(side)]
    fixed = eq.get(companion,{})
    fixed_response = filter_response(fixed.get('peq',[]),None,FS,f)
    if fixed.get('fir') is not None:
        fixed_response *= np.fft.rfft(fixed['fir'],n)
    source, other, valid, electrical, noise, diagnostics = [],[],[],[],[],[]
    uncertainty = 0.
    for pos in positions:
        root = directory/'initial-positions'/pos/'shared-reference'/'groups'
        name = models[pos,side]['reference']
        folder = root/('combined-'+side)
        route = json.loads((folder/'A-configuration.json').read_text())
        e = np.zeros(len(f),complex)
        for idx in models[pos,side]['active']:
            row = rows[idx]
            d = physical_samples.get(pos,{}).get(row['id'])
            if d is None or not np.isfinite(d) or abs(d)>FS*.03:
                return unavailable('共通原点で確認した個別到達時刻不足')
            e += electrical_response(route,row['physical_channel'],f,input_channel=1)*np.exp(-2j*np.pi*f*d/FS)
        scale = 10**(-groups[pos,side]['attenuation_db']/20)
        electrical.append(e*scale)
        paths, masks, floors = [],[],[]
        for repeat in range(config['measurement']['repeats']):
            responses = []
            floor = 0.
            m = qualified.copy()
            for g in (side,companion,'all'):
                item = groups[pos,g]
                sub = root/('combined-'+g)
                path = sub/f'phase-A-{repeat+1}.npz'
                record = read_ir(path,name,item['phase_verified'] & item['measured_band'])
                if record['mode'] != 'common_reference':
                    return record
                with np.load(path,allow_pickle=False) as data:
                    if (not bool(data['reference_verified']) or
                            str(data['group_configuration_hash']) != fingerprint(json.loads((sub/'A-configuration.json').read_text()))):
                        return unavailable('独立基準の記録構成が不一致')
                m &= record['valid']
                uncertainty = max(uncertainty,record['uncertainty_samples'])
                window = windows(record['ir'],record['origin'])
                if 'direct_samples' not in window:
                    return window
                cf,cg = record['calibration']
                gain = 10**(-(np.interp(np.log(np.maximum(f,1)),np.log(cf),cg)+item['attenuation_db'])/20)
                spectrum = np.fft.rfft(record['ir'],n)*np.exp(2j*np.pi*f*record['origin']/FS)*gain
                responses.append(spectrum)
                if g!='all':
                    floor += window['noise_power']*np.mean(gain**2)
                diagnostics.append(dict(position=pos,group=g,repeat=repeat+1,**window))
            a,b,both = responses
            dense = np.interp(f,core.GRID,m.astype(float),left=0,right=0)==1
            dense &= (abs(core.db(a+b)-core.db(both))<=config['quality']['repeat_p95_db'])
            dense &= abs(np.angle((a+b)*np.conj(both),deg=True))<=15
            gd = group_delay_ms(a,f,dense)
            diagnostics[-3]['group_delay_median_ms'] = float(np.nanmedian(gd)) if np.isfinite(gd).any() else None
            paths.append((a,b))
            masks.append(dense)
            floors.append(floor)
        source.append([v[0] for v in paths])
        other.append([v[1] for v in paths])
        valid.append(masks)
        noise.append(floors)
    target = anchors[:,None,None]+np.interp(f,core.GRID,core.target(config))
    report = compare(np.array(source),f,valid,np.asarray(electrical)[:,None,:],np.zeros(len(positions)),
        eq.get(side,{}),target_db=target,other=np.asarray(other)*fixed_response,noise_power=noise,
        taps=taps,requested_delay=requested_delay,uncertainty=uncertainty)
    report.update(positions=list(positions),side=side,baseline_stereo_eq=eq,windows=diagnostics,
                  physical_samples=physical_samples, timing_uncertainty_samples=uncertainty)
    return report
