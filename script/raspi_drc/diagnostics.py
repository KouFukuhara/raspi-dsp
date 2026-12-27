"""Monitored acoustic/electrical diagnostics shared by HAT jobs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import wave

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import acoustics, recovery
from .camilla import protected_preview, check_configuration
from .level_search import search_level, measurement_limits
from .measurement import measure_repeats
from .model import atomic_json, number
from .numerics import core
from .paths import CONFIG_DIR, RUNS_DIR, CALIBRATION_DIR
from .usb_level_check import FS, require, decode


MODES = ('thd','levels','spl','spl_reference','loopback')
LOOPBACK_PORTS = {'out7': 3, 'out8': 4}


def loopback_config(config, output):
    """Isolate a permanent line-level connection without modifying playback settings."""
    require(output in LOOPBACK_PORTS, '専用ループバック出力不正')
    cfg = deepcopy(config)
    require(not set(cfg['input_channels']) & set(LOOPBACK_PORTS.values()), '専用ADCが音楽入力に割り当てられています')
    row = next(r for r in cfg['outputs'] if r['id'] == output)
    require(row['physical_channel'] == LOOPBACK_PORTS[output]+4 and not row['enabled'],
            '専用DACがスピーカー出力に割り当てられています')
    row.update(name='ラインループバック OUT '+str(row['physical_channel']), model='RASPIAUDIO line',
               enabled=True, muted=False, approved=True, route=[1,0], network='none',
               protection_hz=[20,20000], measurement_hz=[20,20000], correction_hz=[20,20000],
               order=2, cap_dbfs=-5, initial_dbfs=-30, measurement_max_dbfs=-5)
    return cfg



def settings():
    d=json.loads((CONFIG_DIR/'acoustic_diagnostics.json').read_text())
    frequencies=d['frequencies_hz']
    require(isinstance(frequencies,list) and 1<=len(frequencies)<=24 and frequencies==sorted(set(frequencies)), '歪み測定周波数不正')
    require(type(d['harmonics']) is int and 2<=d['harmonics']<=5, '高調波次数不正')
    for f in frequencies:
        number(f,20,(FS/2-1)/2,'歪み測定周波数')
    for key,lo,hi in [('tone_seconds',.5,1),('sweep_seconds',2,8),('level_step_db',.1,5),('minimum_tone_snr_db',20,60),
                      ('maximum_thd_percent',.1,20),('maximum_level_deviation_db',.25,4),
                      ('maximum_thd_increase_percent',.1,5),('maximum_level_deviation_increase_db',.1,3),
                      ('reference_seconds',2,5),('reference_frequency_hz',500,2000),('reference_spl_db',60,120)]:
        number(d[key],lo,hi,key)
    require(type(d['reference_seconds']) is int and type(d['levels']) is int and 2<=d['levels']<=3,'測定回数不正')
    require(type(d['optimization_default']) is bool and type(d['maximum_auto_tones']) is int and 2<=d['maximum_auto_tones']<=12,'自動歪み測定設定不正')
    return d


def request(config, mode, output=None, input_channel=None, reference_spl=None):
    require(mode in MODES,'診断測定種類不正')
    if mode == 'loopback' and output in LOOPBACK_PORTS:
        loopback_config(config, output)
        require(input_channel == LOOPBACK_PORTS[output], '専用ループバック入力の組合せ不正')
    elif mode in ('thd','levels','loopback','spl'):
        require(any(r['id']==output and r['enabled'] and not r['muted'] and r['approved'] for r in config['outputs']),
                '承認済みの測定出力を選択してください')
    if mode=='loopback':
        require(type(input_channel) is int and 1<=input_channel<=config['physical_inputs'],'物理ADC番号不正')
    if mode=='spl_reference':
        number(reference_spl,60,120,'校正基準音圧')
    return dict(mode=mode,output=output,input_channel=input_channel,reference_spl=reference_spl)


def mic_signature(hw, microphone, *, require_controls=True):
    """Bind a reference reading to the actual ALSA gain and calibration file."""
    card=microphone['card']
    require(re.fullmatch(r'[A-Za-z0-9_-]+',card) is not None,'マイクカードID不正')
    controls=subprocess.run(['amixer','-D','hw:'+card,'contents'],capture_output=True,text=True,timeout=5,check=True).stdout
    require(not require_controls or bool(controls.strip()),'マイク入力ゲインを確認できません')
    return dict(microphone=microphone,controls_hash=hashlib.sha256(controls.encode()).hexdigest(),
                calibration_sha256=hashlib.sha256((CALIBRATION_DIR/hw['calibration_file']).read_bytes()).hexdigest())


def spl_reference_path():
    return RUNS_DIR/'hardware_check'/'spl_reference.json'


def read_spl_reference(hw, microphone):
    path=spl_reference_path()
    require(path.is_file(),'音圧基準の校正測定を先に実施してください')
    reference=json.loads(path.read_text())
    require(reference['signature']==mic_signature(hw,microphone),'マイク・ゲイン・校正条件が変化したため音圧再校正が必要です')
    return reference


def capture_reference(hw, microphone, d, reference_spl, destination, monitor):
    signature=mic_signature(hw,microphone)
    n=d['reference_seconds']
    require(shutil.disk_usage(destination).free>=n*FS*6+4096,'校正録音の保存容量不足')
    command=['arecord','-q','--fatal-errors','-D',hw['microphone_device'],'-f','S24_3LE','-c','2','-r',str(FS),'-d',str(n),'-t','raw']
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        import time
        deadline=time.monotonic()+n+3
        while True:
            monitor()
            require(time.monotonic()<deadline,'校正録音タイムアウト')
            try:
                raw,_=process.communicate(timeout=.2)
                break
            except subprocess.TimeoutExpired:
                continue
        require(process.returncode==0 and len(raw)==n*FS*6,'校正録音失敗・録音欠落')
    finally:
        if process.poll() is None:
            process.terminate()
            try: process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
    with wave.open(str(destination/'reference-recording.wav'),'wb') as archive:
        archive.setnchannels(2);archive.setsampwidth(3);archive.setframerate(FS);archive.writeframes(raw)
    x=decode(raw)[:,0]
    require(np.isfinite(x).all() and np.max(abs(x))<.98 and np.std(x)>1e-8,'校正録音の無入力・クリップ')
    x=x-np.mean(x)
    levels=[core.db(core.rms(part)) for part in np.array_split(x,3)]
    require(np.ptp(levels)<=.5,'校正基準音が安定していません')
    frequency=d['reference_frequency_hz']
    quality=acoustics.sine_thd(x,frequency,FS,d['harmonics'])
    require(quality['thdn_percent']<=5,'校正基準音の品質不足')
    require(signature==mic_signature(hw,microphone),'録音中のマイクゲイン変更')
    value=dict(signature=signature,reference_spl_db=reference_spl,reference_rms_dbfs=float(core.db(core.rms(x))),
               reference_frequency_hz=frequency,method='measured_reference')
    atomic_json(destination/'reference.json',value)
    atomic_json(spl_reference_path(),value)
    return value


def probe_settings(config,row,d,loopback=False):
    hw=config['hat_workflow']
    return dict(measurement_hz=row['measurement_hz'],duration_s=d['sweep_seconds'],
        output_limit_dbfs=row['measurement_max_dbfs'],capture_device=hw['playback_device'] if loopback else hw['microphone_device'],
        playback_device=hw['measurement_playback_device'],signal_seconds=hw['signal_seconds'],
        level_search=measurement_limits(config,[row]),snr_mode=config['quality']['snr_mode'],
        band_snr_target_db=config['quality']['band_snr_db'],allow_partial_band=True)


def confirm_level(probe,row,config,spend,progress):
    hw=config['hat_workflow']; limits=measurement_limits(config,[row])
    maximum=probe.max_input()
    # Preserve the old first acoustic peak, without reducing the search ceiling.
    start=min(maximum,probe.config.get('initial_input_offset_db',0.))
    initial=min(maximum,start+row['initial_dbfs']-row['measurement_max_dbfs'])
    def status(event):
        if event['state']=='testing': spend(hw['signal_seconds'])
        progress('診断レベル試験',output=row['id'],level=event)
    return search_level(probe.probe,initial,maximum,probe.cap,limits.get('target_snr_db',config['quality']['snr_db']),
                       limits,hw['signal_seconds'],status,
                       allow_band_snr=config['quality']['snr_mode']=='engine_running',
                       fallback_snr_db=config['quality']['snr_db'])


def _probe_marker(probe):
    config=getattr(probe,'config',None)
    return config.get('marker_hz') if isinstance(config,dict) else None


def tone_signal(row,frequency,level,d):
    lo,hi=row['measurement_hz']
    if d.get('marker_hz'):
        lo,hi=d['marker_hz']
        require(row['measurement_hz'][0]<=lo<hi<=row['measurement_hz'][1],'診断マーカー帯域外')
    marker=core.sweep(lo,hi,.45,level,.1)
    p1=1.1
    tone_start=p1+1.2
    p2=tone_start+d['tone_seconds']+.7
    x=np.zeros(round((p2+1.3)*FS))
    for p in (p1,p2):
        start=round(p*FS);x[start:start+len(marker)]=marker
    start=round(tone_start*FS)
    t=np.arange(round(d['tone_seconds']*FS))/FS
    tone=np.sin(2*np.pi*frequency*t)*10**(level/20)
    fade=round(.08*FS)
    tone[:fade]*=np.linspace(0,1,fade);tone[-fade:]*=np.linspace(1,0,fade)
    x[start:start+len(tone)]=tone
    return x,marker,p1,p2


def aligned_tone(recorded,marker,p1,p2,d,quality,*,audit=None):
    a,c1,s1=core.locate(recorded,marker,p1)
    b,c2,s2=core.locate(recorded,marker,p2)
    scale=(b-a)/((p2-p1)*FS)
    if audit is not None:
        audit.update(marker_correlations=[c1,c2],marker_signs=[int(s1),int(s2)],drift_ppm=float((scale-1)*1e6))
    require(min(c1,c2)>=.12 and np.isfinite([c1,c2,scale]).all(),'歪み測定の同期品質不足')
    if s1!=s2 or abs(scale-1)*1e6>quality['drift_ppm']:
        # Nearby opposite lobes of the acoustic impulse can swap order.
        # Require a positive recorded waveform match AND a same-sign peak
        # on the original microphone track under the original clock limit.
        try:
            b,c2,similarity=core.rematch_marker(recorded,marker,p1,p2,a,s1,quality['drift_ppm'])
        except ValueError as error:
            raise ValueError('歪み測定の同期品質不足') from error
        scale=(b-a)/((p2-p1)*FS)
        require(np.isfinite([scale,c2,similarity]).all() and abs(scale-1)*1e6<=quality['drift_ppm'],
                '歪み測定の同期品質不足')
        if audit is not None:
            audit.update(rematched_correlation=c2,recorded_marker_correlation=similarity,
                         rematched_drift_ppm=float((scale-1)*1e6))
    # Avoid the fade and acoustic tail. Fixed origin from the two markers.
    tone_start=p1+1.2
    samples=np.arange(round((tone_start+.15)*FS),round((tone_start+d['tone_seconds']-.15)*FS))
    indices=a+scale*(samples-p1*FS)
    require(indices[0]>=0 and indices[-1]<len(recorded)-1,'歪み測定録音不足')
    return core.sinc_sample(recorded,indices)


def classify_tone(result, d):
    """Classify numerical quality separately from acoustic qualification."""
    reason = result.get('reason','')
    if result.get('measured') is False:
        status, label = 'not_measured', '未測定'
    elif not result.get('valid'):
        if any(word in reason for word in ('同期','マーカー','ドリフト','相関','到達')):
            status, label = 'sync_failed', '同期失敗'
        else:
            status, label = 'signal_quality', '信号品質不足'
    else:
        thd = result.get('thd_percent')
        noise = result.get('noise_floor_percent')
        thdn = result.get('thdn_percent',thd)
        if not all(isinstance(v,(int,float)) and np.isfinite(v) and v>=0 for v in (thd,noise,thdn)):
            status, label = 'signal_quality', '信号品質不足'
        elif max(thd,noise,thdn) <= d['maximum_thd_percent']:
            status, label = 'qualified', '合格'
        elif thd-noise > d['maximum_thd_percent']:
            status, label = 'high_distortion', '高歪み確認'
        else:
            status, label = 'noise_limited', '雑音優勢・歪み未確定'
    return dict(status=status,status_label=label,diagnostic_qualified=status=='qualified',
                next_measurement='基準と同じ条件で同期・SNR・反復を再確認' if status in
                ('signal_quality','sync_failed','noise_limited','not_measured') else
                ('出力レベルとスピーカーの非線形を確認' if status=='high_distortion' else None))


def check_diagnostic_gain(filters, fir, allowed):
    """Check the realized composite correction on a dense grid, including tails."""
    from scipy.signal import freqz
    from .filters import peak_coefficients
    allowed=np.asarray(allowed,dtype=bool)
    require(allowed.shape==core.GRID.shape,'増幅許可帯域の形状不正')
    f=np.linspace(0,FS/2,32769)
    response=np.ones(len(f),complex)
    for peak in filters:
        response*=freqz(*peak_coefficients(peak,FS),worN=f,fs=FS)[1]
    if fir is not None:
        response*=np.fft.rfft(np.asarray(fir),65536)
    upper=np.searchsorted(core.GRID,f)
    inside=(upper>0)&(upper<len(core.GRID))
    permit=np.zeros(len(f),bool)
    permit[inside]=allowed[upper[inside]-1]&allowed[upper[inside]]
    gain=core.db(response)
    denied=float(np.max(gain[~permit],initial=0.))
    return dict(accepted=denied<=1e-5,maximum_denied_gain_db=denied,
                denied_positive_bins=int(np.count_nonzero((gain>1e-5)&~permit)))


def diagnostic_coverage(thd,levels,d):
    from collections import Counter
    from .measurement import ranges
    classified=[dict(row,**classify_tone(row,d)) for row in thd]
    mask=diagnostic_mask(classified,levels,d)
    categories=Counter(row['status'] for row in classified)
    return dict(tone_counts=dict(categories),tone_total=len(classified),
                diagnostic_bins=int(mask.sum()),grid_bins=len(core.GRID),
                diagnosed_frequency_hz=core.GRID[mask].tolist(),
                diagnostic_ranges_hz=ranges(mask),
                # Positive correction remains disabled in the current application.
                boost_allowed_frequency_hz=[],
                excluded_tones=[dict(frequency_hz=row['frequency_hz'],status=row['status'],
                    reason=row.get('reason',row['status_label']),
                    excluded_range_hz=[float(row['frequency_hz']/2**.5),float(row['frequency_hz']*2**.5)],
                    next_measurement=row['next_measurement']) for row in classified if not row['diagnostic_qualified']])

def tone_result(probe,row,frequency,level,d,config,cal,stem,spend,progress):
    marker_hz=_probe_marker(probe)
    waveform,marker,p1,p2=tone_signal(row,frequency,level,dict(d,marker_hz=marker_hz))
    peak=probe.predicted_peak(waveform)
    require(peak<=probe.cap-3,'単音の出力余裕不足')
    progress('THD測定',output=row['id'],frequency_hz=frequency,input_dbfs=level)
    spend(d['tone_seconds']+.9)
    recorded,peaks,predicted,noise,trigger=probe.capture_signal(waveform,stem,*row['measurement_hz'])
    mono=recorded[:,0]
    path_confirmed=False
    result={}
    try:
        steady=aligned_tone(mono[trigger:],marker,p1,p2,d,config['quality'],audit=result)
        path_confirmed=True
        noise_samples=mono[noise[0]:noise[1]]
        fundamental=butter(2,[frequency*.8,frequency*1.2],fs=FS,btype='bandpass',output='sos')
        noise_rms=core.rms(sosfiltfilt(fundamental,noise_samples))
        signal_rms=core.rms(sosfiltfilt(fundamental,steady))
        snr=core.noise_subtracted_snr(noise_rms,signal_rms)
        result.update(snr_db=snr, fundamental_snr_db=snr, local_noise_rms_dbfs=float(core.db(noise_rms)),
                      broadband_noise_rms_dbfs=float(core.db(core.rms(noise_samples))))
        require(snr>=d['minimum_tone_snr_db'],'歪み測定の基本波SNR不足')
        # Limit measured harmonics to the ADC Nyquist and calibration range.
        maximum_frequency=min(FS/2-1,float(cal[0][-1])) if cal is not None else FS/2-1
        harmonics=min(d['harmonics'],int(maximum_frequency//frequency))
        require(harmonics>=2,'測定可能な高調波帯域不足')
        # Retain the diagnostic even when the original full-band test rejects.
        result['residual_review'] = recovery.residual_metrics(steady,frequency,harmonics,
                                                             recovery.settings())
        result.update(acoustics.sine_thd(steady,frequency,FS,harmonics,calibration=cal))
        result['harmonics']=harmonics
        if len(steady)>=FS//2:
            repeats=[acoustics.sine_thd(part,frequency,FS,harmonics,calibration=cal)['thd_percent'] for part in np.array_split(steady,2)]
            require(np.ptp(repeats)<=max(.5,.25*max(repeats)),'歪み測定の定常性不足')
            result['thd_repeat_percent']=repeats
        # Distortion below the measured broadband noise floor cannot be resolved.
        noise_percent=100*core.rms(noise_samples)/max(signal_rms,1e-15)
        result.update(valid=True,snr_db=snr,recorded_rms_dbfs=float(core.db(core.rms(steady-np.mean(steady)))),noise_floor_percent=noise_percent,
                      thd_resolved=result['thd_percent']>noise_percent,thdn_basis='recorded')
    except (ValueError,core.QualityError) as error:
        result.update(valid=False,reason=str(error))
    result.update(measured=True,path_confirmed=path_confirmed,frequency_hz=frequency,input_dbfs=level,output_peak_dbfs=peaks[probe.channel],predicted_peak_dbfs=predicted,
                  marker_hz=marker_hz,trigger_sample=int(trigger), noise_samples=list(map(int,noise)))
    if result.get('residual_review',{}).get('low_frequency_dominated') and not result.get('valid'):
        result['diagnostic_note']='低周波雑音優勢・広帯域の歪みは判定保留'
    result.update(classify_tone(result,d))
    atomic_json(stem.with_suffix('.json'),result)
    return result


def candidate_frequencies(row,d):
    low,high=row['measurement_hz']
    values=[f for f in d['frequencies_hz'] if low*1.25<=f<=high*.8]
    if d.get('auto') and len(values)>d['maximum_auto_tones']:
        values=[values[i] for i in np.rint(np.linspace(0,len(values)-1,d['maximum_auto_tones'])).astype(int)]
    return values


def thd_measurement(probe,row,level,d,config,cal,destination,spend,progress,*,retry_tone=None):
    results=[]
    for frequency in candidate_frequencies(row,d):
        result=tone_result(probe,row,frequency,level,d,config,cal,destination/f'thd-{frequency}',spend,progress)
        if (retry_tone and result.get('path_confirmed') is True and not result.get('valid')
                and result.get('reason')=='歪み測定の基本波SNR不足'
                and retry_tone(frequency,result)):
            result=tone_result(probe,row,frequency,level,d,config,cal,destination/f'thd-{frequency}-retry-1',spend,progress)
            result['retried']=True
        results.append(result)
        if not result.get('path_confirmed'):
            break
    measured={r['frequency_hz'] for r in results}
    for frequency in candidate_frequencies(row,d):
        if frequency not in measured:
            row_result=dict(frequency_hz=frequency,valid=False,measured=False,reason='測定中断により未測定')
            row_result.update(classify_tone(row_result,d))
            results.append(row_result)
    return results


def compare_levels(probe,row,level,d,config,cal,destination,spend,progress,*,initial_measurement=None):
    """Measure response at successive small, independently corroborated levels."""
    results=[]; previous=None
    max_input=probe.max_input()
    limit=measurement_limits(config,[row])
    for index in range(d['levels']):
        current=min(max_input,level+index*min(d['level_step_db'],limit['step_db']))
        if previous and current-previous['input_dbfs']<.1:
            break
        progress('音量別レベル確認',output=row['id'],input_dbfs=current)
        spend(config['hat_workflow']['signal_seconds'])
        event=probe.probe(current)
        require(all(np.isfinite(event.get(key,float('nan'))) for key in ('peak_dbfs','response_dbfs','output_peak_dbfs','noise_rms_dbfs','snr_db'))
                and event.get('response_confirmed') is True and event['peak_dbfs']<limit['mic_peak_max_dbfs']
                and event['output_peak_dbfs']<=probe.cap,'音響反応・レベル上限異常')
        if previous:
            delta=current-previous['input_dbfs']
            if (abs(event['output_peak_dbfs']-previous['output_peak_dbfs']-delta)>.75
                    or abs(event['response_dbfs']-previous['response_dbfs']-delta)>limit['response_tolerance_db']
                    or abs(event['noise_rms_dbfs']-previous['noise_rms_dbfs'])>limit['noise_tolerance_db']):
                # Never advance again when the response disappears or compresses.
                results.append(dict(input_dbfs=current,valid=False,reason='段階増音の応答増分または暗騒音が不安定',
                    expected_increment_db=delta,response_increment_db=event['response_dbfs']-previous['response_dbfs'],
                    output_increment_db=event['output_peak_dbfs']-previous['output_peak_dbfs']))
                break
        previous=dict(event,input_dbfs=current)
        if index==0 and initial_measurement is not None:
            mag,valid,spread,measured_level=initial_measurement
            require(abs(measured_level-current)<1e-8,'音量比較の既測定基準レベル不一致')
            valid=np.asarray(valid,dtype=bool)&(np.asarray(spread)<=config['quality']['repeat_p95_db'])
            if not valid.any():
                results.append(dict(input_dbfs=current,valid=False,reason='既測定基準の品質不足'));break
            results.append(dict(input_dbfs=current,valid=True,frequency_hz=core.GRID[valid].tolist(),
                response_db=np.asarray(mag)[valid].tolist(),snr_db=float(event['snr_db']),
                output_peak_dbfs=float(event['output_peak_dbfs']),reused_reference=True))
            continue
        lo,hi=row['measurement_hz']; duration=d['sweep_seconds']
        x,marker,p1,p2=core.make_signal(lo,hi,duration,current,
            marker_hz=_probe_marker(probe))
        label=f'level-response-{index+1}'
        def capture(repeat,stem):
            spend(duration+.9);progress('音量別周波数特性',output=row['id'],input_dbfs=current,repeat=repeat)
            recorded,peaks,predicted,_,trigger=probe.capture_signal(x,stem,lo,hi)
            mono=recorded[trigger:,0]
            metadata=dict(output_peak_dbfs=peaks[probe.channel],predicted_peak_dbfs=predicted)
            try:
                a,correlation,_=core.locate(mono,marker,p1)
                metadata.update(apparent_marker_delay_ms=float((a-p1*FS)*1000/FS),marker_delay_correlation=correlation)
            except ValueError:
                pass
            return mono,metadata
        try:
            mag,valid,spread,qualities=measure_repeats(destination,label,x,marker,p1,p2,[lo,hi],duration,cal,
                dict(config['quality'],snr_band_hz=[lo,hi]),config['measurement']['repeats'],capture,
                retry=(lambda repeat,error: True) if config['quality'].get('partial_band_retries') is not None else None)
        except core.QualityError as error:
            results.append(dict(input_dbfs=current,valid=False,reason=str(error)));break
        valid &= spread<=config['quality']['repeat_p95_db']
        if not valid.any():
            results.append(dict(input_dbfs=current,valid=False,reason='周波数応答の品質不足'));break
        results.append(dict(input_dbfs=current,valid=True,frequency_hz=core.GRID[valid].tolist(),response_db=mag[valid].tolist(),
            snr_db=float(event['snr_db']),output_peak_dbfs=float(event['output_peak_dbfs']),
            apparent_marker_delay_ms=[q['apparent_marker_delay_ms'] for q in qualities if 'apparent_marker_delay_ms' in q and q.get('marker_delay_correlation',0)>=.12]))
    if results and results[0].get('valid'):
        base=results[0]
        for row in results[1:]:
            if not row.get('valid'):
                continue
            f,i,j=np.intersect1d(base['frequency_hz'],row['frequency_hz'],return_indices=True)
            row['comparison_frequency_hz']=f.tolist()
            row['difference_db']=(np.asarray(row['response_db'])[j]-np.asarray(base['response_db'])[i]).tolist()
    return results


def diagnostic_mask(thd,levels,d):
    """Only bins established at two levels and bounded by measured THD are valid."""
    mask=np.zeros(len(core.GRID),dtype=bool)
    if not levels or len(levels)<2 or not all(r.get('valid') for r in levels):
        return mask
    first,last=levels[0],levels[-1]
    grid,i,j=np.intersect1d(first['frequency_hz'],last['frequency_hz'],return_indices=True)
    diff=np.asarray(last['response_db'])[j]-np.asarray(first['response_db'])[i]
    mask=np.isin(core.GRID,grid[abs(diff)<=d['maximum_level_deviation_db']])
    qualified=np.zeros(len(core.GRID),dtype=bool)
    denied=np.zeros(len(core.GRID),dtype=bool)
    for result in thd:
        f=result['frequency_hz']
        band=(core.GRID>=f/2**.5)&(core.GRID<=f*2**.5)
        # An upper bound including noise is conservative for unresolved THD.
        if (result.get('valid') and max(result['thd_percent'],result.get('thdn_percent',result['thd_percent']),result['noise_floor_percent'])<=d['maximum_thd_percent']):
            qualified|=band
        else:
            denied|=band
    return mask&qualified&~denied


def make_probe(config,row,d,destination,client,transition,monitor,mode,input_channel=None):
    from .hat_workflow import HatProbe
    hw=config['hat_workflow']
    native,manifest=protected_preview(config,hw['measurement_capture_device'],hw['playback_device'],measurement_output=row['id'])
    offset=0.
    if mode in ('levels','thd','spl'):
        # Dedicated, muted acoustic measurement input only. Electrical loopback
        # and ordinary playback retain their own calibrated gain structure.
        channel=row['physical_channel']
        stage=native['pipeline'][-1]
        name=stage['names'][0]
        first=native['filters'][name]
        last=native['filters'][stage['names'][-1]]
        offset=manifest['outputs'][channel-1]['headroom_gain_db']
        require(stage['channels']==[channel-1] and name.startswith(f'ch{channel}_headroom_')
                and first['type']=='Gain' and first['parameters']=={'gain':offset}
                and np.isfinite(offset) and offset<=0 and last['type']=='Limiter'
                and last['parameters']['clip_limit']<=row['measurement_max_dbfs'],
                '診断測定のゲイン・保護段不一致')
        first['parameters']['gain']=0.
    check_configuration(native)
    transition.switch(native,'diagnostic_muted')
    atomic_json(destination/'diagnostic-configuration.json',native)
    values=probe_settings(config,row,d,mode=='loopback')
    if mode!='loopback':
        values['initial_input_offset_db']=offset
        return HatProbe(values,[row],destination,client,monitor)
    # The measurement input is the physical ADC. CamillaDSP still owns the
    # DAC and only the selected, previously approved speaker output is active.
    class ElectricalProbe(HatProbe):
        record_channels=config['physical_inputs']
        record_sample_width=4
        record_format='S32_LE'

        def decode_recording(self,data):
            samples=np.frombuffer(data,dtype='<i4').reshape(-1,self.record_channels).astype(float)/2**31
            return samples[:,[input_channel-1]+[index for index in range(self.record_channels) if index!=input_channel-1]]

    return ElectricalProbe(values,[row],destination,client,monitor)


def run(config,request_data,destination,client,transition,monitor,spend,progress,microphone,cal,*,diagnostic_settings=None):
    d=diagnostic_settings or settings()
    mode=request_data['mode']
    if mode=='spl_reference':
        progress('絶対音圧の基準校正録音')
        return dict(mode=mode,reference=capture_reference(config['hat_workflow'],microphone,d,request_data['reference_spl'],destination,monitor))
    if mode == 'loopback' and request_data['output'] in LOOPBACK_PORTS:
        config = loopback_config(config, request_data['output'])
    row=next(r for r in config['outputs'] if r['id']==request_data['output'])
    reference=read_spl_reference(config['hat_workflow'],microphone) if mode=='spl' else None
    if mode!='loopback':
        from .hat_workflow import check_microphone
        original_progress=progress
        signature=mic_signature(config['hat_workflow'],microphone,require_controls=False)
        def progress(stage,**extra):
            require(check_microphone(config['hat_workflow'])==microphone and
                    mic_signature(config['hat_workflow'],microphone,require_controls=False)==signature,
                    '測定中にマイクID・入力ゲイン・校正条件が変化しました')
            original_progress(stage,**extra)
    probe=make_probe(config,row,d,destination,client,transition,monitor,mode,request_data.get('input_channel'))
    level=confirm_level(probe,row,config,spend,progress)
    result=dict(mode=mode,output=row['id'],name=row['name'],input_dbfs=level,settings=d)
    if mode!='loopback':
        result['microphone_signature']=signature
    if mode=='thd':
        result['thd']=thd_measurement(probe,row,level,d,config,cal,destination,spend,progress)
    elif mode=='levels':
        result['levels']=compare_levels(probe,row,level,d,config,cal,destination,spend,progress)
    elif mode=='spl':
        frequencies=candidate_frequencies(row,d)
        require(bool(frequencies),'音圧測定周波数が設定帯域内にありません')
        frequency=min(frequencies,key=lambda f:abs(np.log(f/1000)))
        x,marker,p1,p2=tone_signal(row,frequency,level,d)
        progress('絶対音圧測定',output=row['id'],frequency_hz=frequency)
        spend(d['tone_seconds']+.9)
        recorded,peaks,_,noise,trigger=probe.capture_signal(x,destination/'spl',*row['measurement_hz'])
        steady=aligned_tone(recorded[trigger:,0],marker,p1,p2,d,config['quality'])
        require(core.noise_subtracted_snr(core.rms(recorded[noise[0]:noise[1],0]),core.rms(steady))>=d['minimum_tone_snr_db'],
                '音圧測定のSNR不足')
        require(reference['signature']==mic_signature(config['hat_workflow'],microphone),'音圧測定中の校正条件変更')
        cf,cg=cal
        correction=float(np.interp(np.log(frequency),np.log(cf),cg)-np.interp(np.log(reference['reference_frequency_hz']),np.log(cf),cg))
        steady=steady-np.mean(steady)
        spl=acoustics.calibrated_spl(steady,reference_rms_dbfs=reference['reference_rms_dbfs'],
                                     reference_spl_db=reference['reference_spl_db'])-correction
        result.update(spl_db=spl,frequency_hz=frequency,output_peak_dbfs=peaks[probe.channel],reference=reference,
                      unit='dB SPL (測定単音・無重み)')
    elif mode=='loopback':
        from scipy.signal import sosfreqz, freqz
        from scipy.ndimage import gaussian_filter1d
        result['input_channel']=request_data['input_channel']
        flat=(np.array([1.,FS/2]),np.zeros(2))
        levels=compare_levels(probe,row,level,d,config,flat,destination,spend,progress)
        sos,gain,fir,delay,_=probe.paths[probe.channel]
        for item in levels:
            if not item.get('valid'):
                continue
            f=np.asarray(item['frequency_hz'])
            response=sosfreqz(sos,worN=core.GRID,fs=FS)[1]*gain
            if fir is not None:
                response*=freqz(fir,worN=core.GRID,fs=FS)[1]
            predicted=gaussian_filter1d(core.db(response),120/6/2.355,mode='nearest')[np.searchsorted(core.GRID,f)]
            good=predicted>-90
            item['frequency_hz']=f[good].tolist()
            item['dsp_response_db']=predicted[good].tolist()
            item['response_db']=np.asarray(item['response_db'])[good].tolist()
            item['electrical_response_db']=(np.asarray(item['response_db'])-predicted[good]).tolist()
        result['levels']=levels
        result['thd']=thd_measurement(probe,row,level,d,config,None,destination,spend,progress)
        result['reference']='既知DSP振幅応答を差し引いたDAC→ADCの相対電気特性'
    if 'thd' in result:
        result['quality_coverage']=diagnostic_coverage(result['thd'],result.get('levels',[]),d)
    return result


def optimizer_diagnostics(probe,row,level,d,config,cal,destination,spend,progress,*,baseline=None,initial_measurement=None,retry_tone=None):
    """Collect level responses and harmonic distortion using the matched route."""
    destination.mkdir(exist_ok=True)
    original_folder,original_attempt=probe.destination,probe.attempt
    probe.destination=destination
    probe.attempt=0
    try:
        levels=compare_levels(probe,row,level,d,config,cal,destination,spend,progress,initial_measurement=initial_measurement)
    finally:
        probe.destination=original_folder
        probe.attempt=original_attempt
    good=[r for r in levels if r.get('valid')]
    if not good or len(good)<2 or not all(r.get('valid') for r in levels):
        result=dict(levels=levels,thd=[],accepted=False,reason='音量別応答の比較品質不足')
    else:
        high=good[-1]['input_dbfs']
        if baseline is not None and abs(high-baseline['levels'][-1]['input_dbfs'])>.05:
            result=dict(levels=levels,thd=[],accepted=False,reason='比較測定の音量条件不一致')
        else:
            tone_options=dict(d)
            if baseline is not None:
                tone_options['frequencies_hz']=[r['frequency_hz'] for r in baseline['thd'] if r.get('valid')]
            elif initial_measurement is not None:
                valid=np.asarray(initial_measurement[1],dtype=bool)
                tone_options['frequencies_hz']=[f for f in d['frequencies_hz'] if valid[np.argmin(abs(core.GRID-f))]]
            thd=thd_measurement(probe,row,high,tone_options,config,cal,destination,spend,progress,
                                **({'retry_tone':retry_tone} if retry_tone else {}))
            if baseline is not None:
                # Unusable baseline tones must stay excluded; they need not be
                # emitted again to compare a candidate against the accepted mask.
                thd.extend(dict(frequency_hz=r['frequency_hz'],valid=False,measured=False,
                    reason='基準品質により候補比較対象外') for r in baseline['thd'] if not r.get('valid'))
                thd.sort(key=lambda r:r['frequency_hz'])
            mask=diagnostic_mask(thd,levels,d)
            result=dict(levels=levels,thd=thd,accepted=bool(mask.any()),
                        valid_frequency_hz=core.GRID[mask].tolist(),reason='歪み・音量別応答の有効帯域を確認' if mask.any() else '歪み・音量別応答の共通品質不足')
    if baseline is not None and result['accepted']:
        result.update(compare_diagnostic_results(baseline,result,d))
    planned=candidate_frequencies(row,d)
    existing={r['frequency_hz'] for r in result.get('thd',[])}
    result.setdefault('thd',[]).extend(dict(frequency_hz=f,valid=False,measured=False,
                                          reason='診断条件未成立または未測定') for f in planned if f not in existing)
    result['thd']=sorted((dict(r,**classify_tone(r,d)) for r in result['thd']),key=lambda r:r['frequency_hz'])
    result['quality_coverage']=diagnostic_coverage(result['thd'],result.get('levels',[]),d)
    result['valid_frequency_hz']=result['quality_coverage']['diagnosed_frequency_hz']
    atomic_json(destination/'diagnostic.json',result)
    return result


def compare_diagnostic_results(baseline,candidate,d):
    """Reject deterioration on originally usable frequencies at matched levels."""
    a={r['frequency_hz']:r for r in baseline.get('thd',[]) if r.get('valid')}
    b={r['frequency_hz']:r for r in candidate.get('thd',[]) if r.get('valid')}
    mask=np.isin(core.GRID,baseline.get('valid_frequency_hz',[]))
    newmask=np.isin(core.GRID,candidate.get('valid_frequency_hz',[]))
    if not mask.any() or not np.all(newmask[mask]):
        return dict(accepted=False,reason='候補で歪み・音量応答の基準有効帯域が失われました')
    for f,base in a.items():
        affected=mask&(core.GRID>=f/2**.5)&(core.GRID<=f*2**.5)
        if affected.any() and (f not in b or abs(b[f].get('input_dbfs',0)-base.get('input_dbfs',0))>.05
                or max(b[f]['thd_percent'],b[f].get('thdn_percent',0),b[f].get('noise_floor_percent',0))-
                   max(base['thd_percent'],base.get('thdn_percent',0),base.get('noise_floor_percent',0))>d['maximum_thd_increase_percent']):
            return dict(accepted=False,reason='候補で高調波歪みが悪化')
    def deviation(result):
        first,last=result['levels'][0],result['levels'][-1]
        grid,i,j=np.intersect1d(first['frequency_hz'],last['frequency_hz'],return_indices=True)
        return grid,np.abs(np.asarray(last['response_db'])[j]-np.asarray(first['response_db'])[i])
    f,a_delta=deviation(baseline);g,b_delta=deviation(candidate)
    common,i,j=np.intersect1d(f,g,return_indices=True)
    use=np.isin(common,core.GRID[mask])
    if not use.any() or np.any(b_delta[j][use]-a_delta[i][use]>d['maximum_level_deviation_increase_db']):
        return dict(accepted=False,reason='候補で音量依存の周波数特性が悪化')
    return dict(accepted=True,reason='歪み・音量別応答の悪化なし')


def profile_signal_cost(row,d,config):
    # Baseline and candidate each include two verified level probes, repeated
    # sweeps and bounded continuous tone bursts.
    return (d['levels']*config['hat_workflow']['signal_seconds']+
            (d['levels']-1)*config['measurement']['repeats']*(d['sweep_seconds']+.9)+
            len(candidate_frequencies(row,d))*(d['tone_seconds']+.9))


def profile_wall_cost(row,d,config):
    # Includes the recorder lead/tail, monitored level probes and sweep markers.
    return (d['levels']*8+(d['levels']-1)*config['measurement']['repeats']*(d['sweep_seconds']+15)+
            len(candidate_frequencies(row,d))*(d['tone_seconds']+10))
