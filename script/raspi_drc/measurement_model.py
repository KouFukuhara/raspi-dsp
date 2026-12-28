"""Read-only, repeat-aware models of isolated protected acoustic measurements."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re

import numpy as np
from scipy.signal import freqz

from .measurement import output_plan
from .model import fingerprint
from .numerics import core
from .paths import CALIBRATION_DIR


@dataclass
class MeasurementModel:
    positions: list
    outputs: list
    magnitude: np.ndarray             # position, output, repeat, frequency (dB)
    valid: np.ndarray
    transfer: np.ndarray
    phase_valid: np.ndarray
    electrical: np.ndarray           # position, output, frequency
    records: list
    settings_hash: str

    @property
    def common_valid(self):
        return np.all(self.valid, axis=(0, 2))


def _filter_response(native, names, frequencies):
    response = np.ones(len(frequencies), dtype=complex)
    for name in names:
        filt = native['filters'][name]
        p = filt['parameters']
        if filt['type'] == 'Biquad' and p['type'] == 'Free':
            response *= freqz([p['b0'], p['b1'], p['b2']], [1,p['a1'],p['a2']],
                              worN=frequencies, fs=native['devices']['samplerate'])[1]
        elif filt['type'] == 'Gain':
            response *= 10**(p['gain']/20) * (-1 if p.get('inverted') else 1)
        elif filt['type'] == 'Conv' and p['type'] == 'Values':
            response *= freqz(p['values'], worN=frequencies, fs=native['devices']['samplerate'])[1]
        elif filt['type'] == 'Delay' and p['unit'] == 'samples':
            response *= np.exp(-2j*np.pi*frequencies*p['delay']/native['devices']['samplerate'])
        elif filt['type'] != 'Limiter':
            raise ValueError('モデル化できないDSPフィルター')
    return response


def electrical_response(native, physical_channel, frequencies=core.GRID, *, input_channel=None):
    """Linear transfer with all limiters inactive.

    With input_channel (1-based), evaluate the complete native pipeline, including
    every mixer and any pre-mixer filters. The historical output-stage-only API
    remains available to callers that already multiply known routing weights.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    channel = physical_channel - 1
    if input_channel is None:
        from .camilla import output_step
        step = output_step(native,channel)
        return _filter_response(native, step['names'], frequencies)
    responses = pipeline_responses(native, input_channel, frequencies)
    if not 0 <= channel < len(responses):
        raise ValueError('経路の出力チャンネル不正')
    return responses[channel]


def pipeline_responses(native, input_channel, frequencies):
    """Complex transfer from one physical input to all outputs in one pass."""
    count = native['devices']['capture']['channels']
    if not 1 <= input_channel <= count:
        raise ValueError('経路の入力チャンネル不正')
    responses = np.zeros((count,len(frequencies)),complex)
    responses[input_channel-1] = 1
    for step in native['pipeline']:
        if step.get('bypassed'):
            continue
        if step['type'] == 'Mixer':
            mixer = native['mixers'][step['name']]
            output = np.zeros((mixer['channels']['out'],len(frequencies)),complex)
            for mapping in mixer['mapping']:
                if mapping.get('mute'):
                    continue
                for source in mapping['sources']:
                    if source.get('mute'):
                        continue
                    gain = source['gain']
                    if source.get('scale','dB') == 'dB':
                        gain = 10**(gain/20)
                    output[mapping['dest']] += responses[source['channel']]*gain*(-1 if source.get('inverted') else 1)
            responses = output
        elif step['type'] == 'Filter':
            responses[step['channels']] *= _filter_response(native, step['names'], frequencies)
        else:
            raise ValueError('モデル化できないDSP経路')
    return responses


def render_linear(native, frames):
    """Sample-domain counterpart of electrical_response for measurement peak prediction."""
    from scipy.signal import lfilter, fftconvolve
    signal=np.asarray(frames,float).copy()
    if signal.ndim!=2 or signal.shape[1]!=native['devices']['capture']['channels']:
        raise ValueError('測定波形の入力数不正')
    for step in native['pipeline']:
        if step.get('bypassed'):
            continue
        if step['type']=='Mixer':
            mixer=native['mixers'][step['name']]
            output=np.zeros((len(signal),mixer['channels']['out']))
            for mapping in mixer['mapping']:
                if mapping.get('mute'):continue
                for source in mapping['sources']:
                    if source.get('mute'):continue
                    gain=source['gain'] if source.get('scale','dB')=='linear' else 10**(source['gain']/20)
                    output[:,mapping['dest']]+=signal[:,source['channel']]*gain*(-1 if source.get('inverted') else 1)
            signal=output
        elif step['type']=='Filter':
            for channel in step['channels']:
                x=signal[:,channel]
                for name in step['names']:
                    filt=native['filters'][name];p=filt['parameters']
                    if filt['type']=='Gain':
                        x=x*10**(p['gain']/20)*(-1 if p.get('inverted') else 1)
                    elif filt['type']=='Biquad' and p['type']=='Free':
                        x=lfilter([p['b0'],p['b1'],p['b2']],[1,p['a1'],p['a2']],x)
                    elif filt['type']=='Conv' and p['type']=='Values':
                        x=fftconvolve(x,p['values'])[:len(x)]
                    elif filt['type']=='Delay' and p['unit']=='samples' and not p.get('subsample'):
                        x=np.pad(x,(round(p['delay']),0))[:len(x)]
                    elif filt['type']!='Limiter':
                        raise ValueError('測定波形のDSP経路不正')
                signal[:,channel]=x
        else:
            raise ValueError('測定波形のDSP経路不正')
    return signal


def compare_electrical_paths(actual, expected, *, magnitude_tolerance_db=.01,
                             phase_tolerance_degrees=.1, leakage_tolerance=1e-10):
    """Compare two known-normalized complex responses without fitting offsets."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('比較経路の数値不正')
    active = abs(expected) > leakage_tolerance
    difference = actual[active]/expected[active]
    magnitude = float(np.max(abs(core.db(difference)), initial=0.))
    phase = float(np.max(abs(np.angle(difference, deg=True)), initial=0.))
    leakage = float(np.max(abs(actual[~active]), initial=0.))
    return dict(accepted=bool(magnitude <= magnitude_tolerance_db and phase <= phase_tolerance_degrees
                              and leakage <= leakage_tolerance),
                maximum_magnitude_error_db=magnitude, maximum_phase_error_degrees=phase,
                maximum_leakage=leakage)


def _read(path):
    return json.loads(path.read_text())


def _digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def _repeat(folder, index):
    candidates = [folder/f'A-{index}.npz', *sorted(folder.glob(f'A-{index}-retry-*.npz'))]
    for path in reversed(candidates):
        quality_path = path.with_suffix('.json')
        if path.is_file() and quality_path.is_file():
            quality = _read(quality_path)
            if quality.get('passed') is not False:
                return path, quality
    raise ValueError(f'基準Aの反復データ不足: {folder.name}/{index}')


def reconstruct_transfer(path, row, level, duration, calibration, quality, expected, valid):
    """Reconstruct historical individual-marker transfer only when A matches."""
    from scipy.io import wavfile
    from scipy.signal import fftconvolve
    signal_path=path.with_name(path.stem+'-signal.wav')
    recording_path=path.with_name(path.stem+'-recording.wav')
    if not signal_path.is_file() or not recording_path.is_file():
        return None
    try:
        rate,stimulus=wavfile.read(signal_path)
        rec_rate,recording=wavfile.read(recording_path)
        if rate!=core.FS or rec_rate!=core.FS or stimulus.ndim!=2 or recording.ndim!=2:
            return None
        if stimulus.dtype!=np.int32 or recording.dtype!=np.int32:
            return None
        lo,hi=row['measurement_hz']
        reference,marker,p1,p2=core.make_signal(lo,hi,duration,level)
        if len(reference)!=len(stimulus) or np.max(abs(stimulus[:,0]/2**31-reference))>1e-7 or np.any(stimulus[:,1]):
            return None
        y=recording[:,0].astype(float)/2**31
        start=round((p1-.5)*rate);end=min(len(y),round((p1+3)*rate)+len(marker))
        match=fftconvolve(y[start:end],marker[::-1],mode='valid')
        first=start+int(np.argmax(abs(match)))
        origin=max(0,first-round(p1*rate))
        timing={}
        magnitude,mask,_=core.analyze(reference,y[origin:],marker,p1,p2,lo,hi,duration,
            calibration,dict(quality,allow_partial_band=True,snr_band_hz=[lo,hi]),timing=timing)
        overlap=valid&mask
        if not np.all(mask[valid]) or not overlap.any() or core.rms((magnitude-expected)[overlap])>.001:
            return None
        return timing.get('transfer')
    except (ValueError, OSError, core.QualityError, IndexError):
        return None


def _load_repeat(path):
    with np.load(path, allow_pickle=False) as data:
        frequency = np.asarray(data['frequency'])
        magnitude, valid = core.expand_measurement_grid(frequency, data['magnitude'], data['valid'])
        transfer = np.zeros(len(core.GRID), complex)
        phase = np.zeros(len(core.GRID), bool)
        if {'transfer_real','transfer_imag'} <= set(data.files):
            raw = data['transfer_real'] + 1j*data['transfer_imag']
            if raw.shape != frequency.shape or not np.isfinite(raw).all():
                raise ValueError('複素応答データ不正')
            if np.array_equal(frequency, core.GRID) or np.array_equal(frequency, core.LEGACY_GRID):
                transfer[:len(raw)] = raw
            else:
                raise ValueError('複素応答格子不正')
            # The ordinary individual marker establishes only an individual time origin.
            # Only explicitly verified common-reference files may grant a phase mask.
            if ('phase_reference' in data and str(data['phase_reference']) == 'common_reference'
                    and 'phase_valid' in data and 'reference_verified' in data and bool(data['reference_verified'])):
                _, phase = core.expand_measurement_grid(frequency, data['magnitude'], data['phase_valid'])
                phase &= valid
        if not np.isfinite(magnitude[valid]).all():
            raise ValueError('基準応答の非有限値')
        return magnitude, valid, transfer, phase


def load_model(directory, config, *, positions=None, settings_hash=None):
    """Load A only; never infer missing positions or use candidate measurements."""
    directory = Path(directory)
    report = _read(directory/'report.json')
    if report.get('simulated') not in (False, True):
        raise ValueError('測定モデルの由来不明')
    expected = settings_hash or fingerprint(config)
    if report.get('settings_hash') != expected:
        raise ValueError('測定基準と現在の設定が一致しません')
    if not report.get('simulated'):
        calibration = CALIBRATION_DIR/config['hat_workflow']['calibration_file']
        if report.get('calibration_sha256') != _digest(calibration):
            raise ValueError('測定基準とマイク校正が一致しません')
    from .crossover import selected_sections
    if report.get('baseline_crossovers') is not None or selected_sections(config):
        if report.get('baseline_crossovers') != selected_sections(config):
            raise ValueError('基準Aと固定クロスオーバーが一致しません')
    calibration=core.cal_read(CALIBRATION_DIR/config['hat_workflow']['calibration_file'])
    rows = output_plan(config)
    positions = list(positions or report.get('positions', []))
    if not positions or len(set(positions)) != len(positions) or any(
            not re.fullmatch(r'[a-z][a-z0-9_-]{0,31}', p) for p in positions):
        raise ValueError('測定位置不正')
    source_positions = {p['position'] for p in report.get('initial_positions',[])}
    if not set(positions) <= source_positions:
        raise ValueError('指定位置の基準Aが未完了')
    repeat_count = config['measurement']['repeats']
    if repeat_count < 2:
        raise ValueError('独立検証には2反復以上が必要です')
    shape = (len(positions),len(rows),repeat_count,len(core.GRID))
    magnitude, valid = np.zeros(shape), np.zeros(shape, bool)
    transfer, phase = np.zeros(shape,complex), np.zeros(shape,bool)
    electrical = np.zeros(shape[:2]+shape[-1:],complex)
    records = []
    for i, position in enumerate(positions):
        for j, row in enumerate(rows):
            folder = directory/'initial-positions'/position/f'ch{row["physical_channel"]}'
            native_path = folder/'A-configuration.json'
            native = _read(native_path)
            electrical[i,j] = electrical_response(native,row['physical_channel'])
            mapping = native['mixers']['routing']['mapping']
            selected = [m for m in mapping if not m['mute'] and m['sources']]
            if len(selected) != 1 or selected[0]['dest'] != row['physical_channel']-1:
                raise ValueError('個別基準Aのルーティング不一致')
            level = _read(folder/'level.json')['input_dbfs']
            if not np.isfinite(level):
                raise ValueError('基準Aのレベル不正')
            for k in range(repeat_count):
                path, quality = _repeat(folder,k+1)
                magnitude[i,j,k], valid[i,j,k], transfer[i,j,k], phase[i,j,k] = _load_repeat(path)
                reconstructed=False
                if not np.any(transfer[i,j,k]):
                    found=reconstruct_transfer(path,row,level,
                        report.get('measurement_duration_s',config['measurement']['duration_s']),
                        calibration,dict(config['quality'],snr_mode=report.get('snr_mode',config['quality']['snr_mode']),
                            full_band_measurement=bool(report.get('options',{}).get('compare_filters'))),
                        magnitude[i,j,k],valid[i,j,k])
                    if found is not None:
                        transfer[i,j,k]=found
                        reconstructed=True
                files = {suffix:_digest(path.with_name(path.stem+suffix)) for suffix in ('-signal.wav','-recording.wav')
                         if path.with_name(path.stem+suffix).is_file()}
                records.append(dict(position=position, output=row['id'], repeat=k+1,
                    source=str(path.relative_to(directory)), sha256=_digest(path),
                    configuration_hash=fingerprint(native), input_dbfs=level,
                    output_peak_dbfs=quality.get('output_peak_dbfs'),
                    snr_db=quality.get('snr_db'), drift_ppm=quality.get('drift_ppm'), waveform_hashes=files,reconstructed=reconstructed))
            spread = np.ptp(magnitude[i,j],axis=0)
            valid[i,j] &= spread <= min(config['quality']['repeat_p95_db'],config['quality']['repeat_rms_db'])
            phase[i,j] &= valid[i,j]
            phase[i,j] &= np.max(abs(np.angle(transfer[i,j]*np.conj(transfer[i,j,0]),deg=True)),axis=0)<=15
    return MeasurementModel(positions,[r['id'] for r in rows],magnitude,valid,transfer,phase,electrical,records,expected)


def excitation_compatibility(model, position_outputs, maximum_level_deviation_db):
    """Determine per-output level compatibility without inventing normalization.

    A sweep's transfer is normalized by its known input. If measured final
    peaks differ, require an independently measured linear level span at
    every location before combining those bins.
    """
    masks, details = {}, {}
    for output in model.outputs:
        levels = {}
        for pos in model.positions:
            values = [r.get('output_peak_dbfs') for r in model.records
                      if r['position']==pos and r['output']==output]
            levels[pos] = float(np.median(values)) if values and all(
                isinstance(v,(float,int)) and np.isfinite(v) for v in values) else None
        mask = np.ones(len(core.GRID),bool)
        reason = '単一地点'
        if len(levels)>1:
            known = all(v is not None for v in levels.values())
            if known and max(levels.values())-min(levels.values())<=.75:
                reason = '実出力レベル一致'
            elif known:
                low,high=min(levels.values()),max(levels.values())
                for position in model.positions:
                    diagnostic=position_outputs.get(position,{}).get(output,{}).get('diagnostics',{}).get('A',{})
                    measured=diagnostic.get('levels',[])
                    if (len(measured)<2 or not all(r.get('valid') and isinstance(r.get('output_peak_dbfs'),(int,float)) for r in measured)):
                        mask[:]=False
                        break
                    first,last=min(measured,key=lambda r:r['output_peak_dbfs']),max(measured,key=lambda r:r['output_peak_dbfs'])
                    if first['output_peak_dbfs']>low+.75 or last['output_peak_dbfs']<high-.75:
                        mask[:]=False
                        break
                    f,i,j=np.intersect1d(first['frequency_hz'],last['frequency_hz'],return_indices=True)
                    diff=np.asarray(last['response_db'])[j]-np.asarray(first['response_db'])[i]
                    mask &= np.isin(core.GRID,f[abs(diff)<=maximum_level_deviation_db])
                reason='正規化・音量別直線性確認' if mask.any() else '出力レベル差・直線性未確認。再測定が必要'
            else:
                mask[:]=False
                reason='実出力レベル未確認。再測定が必要'
        masks[output]=mask
        details[output]=dict(output_peak_dbfs=levels,compatible_bins=int(mask.sum()),reason=reason)
    return masks,details


def save_model(model, destination):
    from .model import atomic_json
    destination = Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination/'model.npz',frequency=core.GRID, position_ids=model.positions,
        output_ids=model.outputs,magnitude=model.magnitude,mask_magnitude=model.valid,
        transfer_real=model.transfer.real,transfer_imag=model.transfer.imag,mask_phase=model.phase_valid,
        electrical_real=model.electrical.real,electrical_imag=model.electrical.imag)
    atomic_json(destination/'model.json',dict(schema_version=1,settings_hash=model.settings_hash,
        positions=model.positions,outputs=model.outputs,records=model.records,
        coherent_bins=int(np.count_nonzero(np.all(model.phase_valid,axis=(0,1,2))))))


def validate_coherent_model(directory, config, positions):
    """Validate independent measured group A before permitting complex summation.

    Returns group-specific frequency masks and DAC-normalized per-output complex
    responses. Different positions retain different independent reference origins.
    """
    from . import combined
    from .measurement import ranges
    directory=Path(directory)
    rows=output_plan(config)
    groups=combined.groups(rows,config['hat_workflow']['combined_measurement_groups'])
    result={}
    for position in positions:
        root=directory/'initial-positions'/position/'shared-reference'
        if not (root/'report.json').is_file() or not (root/'groups').is_dir():
            continue
        reference=_read(root/'report.json')['reference']
        transfer=[];phase_masks=[]
        for row in rows:
            recordings=[];masks=[]
            for repeat in range(1,config['measurement']['repeats']+1):
                path=root/row['id']/f'A-{repeat}.npz'
                if not path.is_file():
                    break
                with np.load(path,allow_pickle=False) as data:
                    if not np.array_equal(data['frequency'],core.GRID) or str(data['reference_id'])!=reference:
                        raise ValueError('共通参照モデルの基準不一致')
                    h=data['transfer_real']+1j*data['transfer_imag']
                    e=data['electrical_real']+1j*data['electrical_imag']
                    mask=data['valid']&data['phase_valid']&(abs(e)>1e-5)
                    recordings.append(np.divide(h,e,out=np.zeros_like(h),where=mask))
                    masks.append(mask)
            if len(recordings)!=config['measurement']['repeats']:
                break
            h=np.asarray(recordings)
            mask=np.logical_and.reduce(masks)&(np.max(abs(np.angle(h*np.conj(h[0]),deg=True)),axis=0)<=15)
            mask &= np.ptp(core.db(h),axis=0)<=config['quality']['repeat_rms_db']
            transfer.append(h);phase_masks.append(mask)
        if len(transfer)!=len(rows):
            continue
        transfer=np.asarray(transfer)
        for name,weights in groups:
            group=root/'groups'/('combined-'+name)
            if not (group/'A-configuration.json').is_file():
                continue
            native=_read(group/'A-configuration.json')
            gains=[]
            for step in native['pipeline']:
                if step['type']=='Filter':
                    if step in native['pipeline'][:native['pipeline'].index(next(s for s in native['pipeline'] if s.get('name')=='routing'))]:
                        continue
                    stage=native['filters'][step['names'][0]]
                    if stage['type']=='Gain':
                        gains.append(stage['parameters']['gain'])
            # Historical responses are still readable for inspection, but
            # an unmatched safety stage cannot establish normal-playback phase.
            if not gains or max(gains)-min(gains)>.01:
                continue
            active=[j for j,row in enumerate(rows) if row['id'] in weights]
            electrical=np.asarray([electrical_response(native,rows[j]['physical_channel'],input_channel=1) for j in active])
            predicted=np.sum(transfer[active]*electrical[:,None,:],axis=0)
            band=np.logical_and.reduce([phase_masks[j] for j in active])
            errors=[]; measured_repeats=[]; observed_masks=[]
            group_phase=np.ones(len(core.GRID),dtype=bool)
            for repeat in range(config['measurement']['repeats']):
                try:
                    path,_=_repeat(group,repeat+1)
                except ValueError:
                    band[:]=False;break
                measured,valid,measured_transfer,measured_phase=_load_repeat(path)
                observed_masks.append(valid)
                independent=group/f'phase-A-{repeat+1}.npz'
                phase_path=independent if independent.is_file() else path
                if independent.is_file():
                    phase_magnitude,phase_valid,measured_transfer,measured_phase=_load_repeat(independent)
                    measured_phase &= phase_valid & (abs(phase_magnitude-measured)<=min(3.,config['quality']['repeat_p95_db']))
                with np.load(phase_path,allow_pickle=False) as recorded:
                    same_reference=('reference_id' in recorded and str(recorded['reference_id'])==reference and
                                    'phase_reference' in recorded and str(recorded['phase_reference'])=='common_reference')
                    if independent.is_file():
                        same_reference &= ('group_configuration_hash' in recorded and
                                           str(recorded['group_configuration_hash'])==fingerprint(native))
                phase_difference=np.angle(predicted[repeat]*np.conj(measured_transfer),deg=True)
                group_phase &= measured_phase & same_reference & (abs(phase_difference)<=15)
                error=core.db(predicted[repeat])-measured
                band &= valid & (abs(error)<=min(3.,config['quality']['repeat_p95_db']))
                errors.append(error); measured_repeats.append(measured)
            band=combined.trim_band(band)
            if not band.any() or not errors:
                continue
            rms=float(core.rms(np.asarray(errors)[:,band]))
            if rms>min(1.5,config['quality']['repeat_rms_db']):
                continue
            result[(position,name)]=dict(transfer=transfer,active=active,electrical=electrical,
                valid=band,predicted=predicted,measured=np.asarray(measured_repeats),reference=reference,validation_rms_db=rms,
                valid_ranges_hz=ranges(band),measured_valid=np.asarray(observed_masks),
                phase_verified=group_phase&band,phase_verified_ranges_hz=ranges(group_phase&band),
                amplitude_verified=True,independent_phase_verified=bool(np.any(group_phase&band)))
    return result
