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


def electrical_response(native, physical_channel, frequencies=core.GRID):
    """Evaluate the deployed linear filter path, with the final limiter inactive."""
    channel = physical_channel - 1
    step = next(s for s in native['pipeline'] if s['type'] == 'Filter' and s['channels'] == [channel])
    response = np.ones(len(frequencies), dtype=complex)
    for name in step['names']:
        filt = native['filters'][name]
        p = filt['parameters']
        if filt['type'] == 'Biquad' and p['type'] == 'Free':
            response *= freqz([p['b0'], p['b1'], p['b2']], [1,p['a1'],p['a2']],
                              worN=frequencies, fs=core.FS)[1]
        elif filt['type'] == 'Gain':
            response *= 10**(p['gain']/20) * (-1 if p.get('inverted') else 1)
        elif filt['type'] == 'Conv' and p['type'] == 'Values':
            response *= freqz(p['values'], worN=frequencies, fs=core.FS)[1]
        elif filt['type'] == 'Delay' and p['unit'] == 'samples':
            response *= np.exp(-2j*np.pi*frequencies*p['delay']/core.FS)
        elif filt['type'] != 'Limiter':
            raise ValueError('モデル化できないDSPフィルター')
    return response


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
                    snr_db=quality.get('snr_db'), drift_ppm=quality.get('drift_ppm'), waveform_hashes=files,reconstructed=reconstructed))
            spread = np.ptp(magnitude[i,j],axis=0)
            valid[i,j] &= spread <= min(config['quality']['repeat_p95_db'],config['quality']['repeat_rms_db'])
            phase[i,j] &= valid[i,j]
            phase[i,j] &= np.max(abs(np.angle(transfer[i,j]*np.conj(transfer[i,j,0]),deg=True)),axis=0)<=15
    return MeasurementModel(positions,[r['id'] for r in rows],magnitude,valid,transfer,phase,electrical,records,expected)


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
            active=[j for j,row in enumerate(rows) if row['id'] in weights]
            electrical=np.asarray([electrical_response(native,rows[j]['physical_channel'])*weights[rows[j]['id']] for j in active])
            predicted=np.sum(transfer[active]*electrical[:,None,:],axis=0)
            band=np.logical_and.reduce([phase_masks[j] for j in active])
            errors=[]; measured_repeats=[]
            for repeat in range(config['measurement']['repeats']):
                try:
                    path,_=_repeat(group,repeat+1)
                except ValueError:
                    band[:]=False;break
                measured,valid,_,_=_load_repeat(path)
                error=core.db(predicted[repeat])-measured
                band &= valid & (abs(error)<=config['quality']['repeat_p95_db'])
                errors.append(error); measured_repeats.append(measured)
            band=combined.trim_band(band)
            if not band.any() or not errors:
                continue
            rms=float(core.rms(np.asarray(errors)[:,band]))
            if rms>config['quality']['repeat_rms_db']:
                continue
            result[(position,name)]=dict(transfer=transfer,active=active,electrical=electrical,
                valid=band,predicted=predicted,measured=np.asarray(measured_repeats),reference=reference,validation_rms_db=rms,
                valid_ranges_hz=ranges(band))
    return result
