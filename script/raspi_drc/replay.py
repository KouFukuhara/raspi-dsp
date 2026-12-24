"""Offline reanalysis of archived HAT A measurements. Never writes to source runs."""
import argparse
from collections import Counter
import json
import uuid
import wave
import numpy as np

from . import diagnostics, recovery, partial_run_design as partial, baseline_review
from .model import atomic_json, fingerprint
from .measurement import ranges, output_plan
from .measurement_model import _digest, _load_repeat, _repeat
from .multi_run_design import read, run_path
from .numerics import core
from .paths import RUNS_DIR, CALIBRATION_DIR
from .usb_level_check import require, decode


def excerpt(path, width, start=0, seconds=None):
    with wave.open(str(path),'rb') as w:
        require(w.getnchannels()==2 and w.getframerate()==core.FS and w.getsampwidth()==width
                and w.getcomptype()=='NONE' and w.getnframes()<=core.FS*30, '保存録音形式不一致')
        w.setpos(round(start*core.FS))
        n = round(seconds*core.FS) if seconds is not None else w.getnframes()-w.tell()
        raw=w.readframes(n)
        require(len(raw)==n*width*2,'保存録音途絶')
        if width==3:
            return decode(raw)[:,0]
        samples=np.frombuffer(raw,dtype='<i4').reshape(-1,2)
        require(not samples[:,1].any(),'測定入力経路不一致')
        return samples[:,0]/2**31


def replay_failed(folder, stem, row, config, saved, policy):
    """Reprocess only a failed sweep with its exact original unfiltered stimulus."""
    q=read(folder/(stem+'.json'))
    require(q.get('passed') is False and q['reason'].startswith(('同期不良:', 'SNR不足')),
            '再解析対象外')
    lo,hi=row['measurement_hz']
    duration=saved['measurement_duration_s']
    level=read(folder/'level.json')['input_dbfs']
    require(-100<q['output_peak_dbfs']<=row['measurement_max_dbfs'] and -100<level<=0,
            '出力上限・レベル不正')
    x,m,p1,p2=core.make_signal(lo,hi,duration,level,marker_hz=q.get('marker_hz'))
    signal=excerpt(folder/(stem+'-signal.wav'),4)
    require(len(signal)==len(x) and max(abs(signal-x))<1e-7,'保存基準波形不一致')
    rec=excerpt(folder/(stem+'-recording.wav'),3)
    require(len(rec)==int(np.ceil(len(x)/core.FS+4.5))*core.FS and
            np.max(abs(rec))<10**(config['measurement']['level_search']['mic_peak_max_dbfs']/20),
            '録音長または入力上限不正')
    # Historical jobs did not save the trigger. Try only the recorded 100 ms
    # pre-roll grid, and require identical raw correlations and drift.
    starts=[q['trigger_sample']] if 'trigger_sample' in q else [round(i*core.FS/10) for i in range(7,26)]
    for start in starts:
        y=rec[start:]
        try:
            (s,c,_),(e,d,_)=core.locate(y,m,p1),core.locate(y,m,p2)
        except ValueError:
            continue
        ppm=((e-s)/((p2-p1)*core.FS)-1)*1e6
        if (np.allclose([c,d],q['marker_correlations'],atol=1e-6,rtol=0)
                and abs(ppm-q['drift_ppm'])<.001):
            break
    else:
        raise ValueError('記録された元相関・ドリフトを再現できません')
    options=dict(config['quality'],snr_mode=saved['snr_mode'],snr_band_hz=[lo,hi],
                 full_band_measurement=bool(saved['options'].get('compare_filters')),allow_partial_band=True)
    if saved['options'].get('development') or saved.get('collection'):
        options['check_post_noise']=True
    if recovery.marker_band([lo,hi],policy):
        options['marker_recovery']=policy
    cal=core.cal_read(CALIBRATION_DIR/config['hat_workflow']['calibration_file'])
    result=dict(original_reason=q['reason'],original_passed=False,approval_eligible=False,
                recording_sha256=_digest(folder/(stem+'-recording.wav')),
                trigger_saved='trigger_sample' in q, window_start_sample=int(start))
    try:
        mag,ok,quality=core.analyze(x,y,m,p1,p2,lo,hi,duration,cal,options)
    except core.QualityError as err:
        result.update(status='excluded',reason=str(err),quality=err.info)
        return result,None
    if 'snr_db' in q:
        require(abs(q['snr_db']-quality['snr_db'])<.01, '元SNRを再現できません')
    require(min(quality['marker_correlations'])>=.12 and abs(quality['drift_ppm'])<=options['drift_ppm'],
            '再同期不合格')
    # A global SNR failure is never made into an accepted take. The surviving
    # bins already passed the same per-band noise and smoothing requirements.
    result.update(status='band_review_only',quality=quality,valid_ranges_hz=ranges(ok))
    return result,(mag,ok)


def tone_reviews(folder, saved, config, policy):
    res=[]
    path=folder/'diagnostic-A'
    if not (path/'diagnostic.json').exists():
        return res
    opt=saved['diagnostics_settings']
    for entry in read(path/'diagnostic.json')['thd']:
        if not entry.get('measured',True):
            # Planned, unrecorded tones cannot supply a distortion estimate.
            continue
        f=entry['frequency_hz']
        item=dict(hz=f,reason=entry.get('reason',''),original_valid=entry['valid'])
        res.append(item)
        if entry.get('reason')!='THD解析の信号品質不足':
            continue
        stem=path/('thd-'+str(f))
        # Read only the marker and aligned analysis interval, one tone at a time.
        m=excerpt(str(stem)+'-signal.wav',4,1.1,.45)
        rec=excerpt(str(stem)+'-recording.wav',3,entry.get('trigger_sample',.9*core.FS)/core.FS,
                    4.3+opt['tone_seconds'])
        try:
            steady=diagnostics.aligned_tone(rec,m,1.1,3+opt['tone_seconds'],opt,config['quality'])
            harm=min(opt['harmonics'],int((core.FS/2-1)//f))
            item['residual']=recovery.residual_metrics(steady,f,harm,policy)
        except ValueError as err:
            item['review_failed']=str(err)
    return res


def run(paths):
    require(not (RUNS_DIR/'hat_measurement/active.json').exists(),'測定中')
    policy=recovery.settings()
    prior=partial.design(paths[0],paths[1:])
    saved,cfg,digest,_=partial.load_source(paths[0])
    require(cfg['measurement']['repeats']==2 and saved['snr_mode']=='quiet','静音2反復専用')
    sources={}
    for p in paths:
        other,_,_,positions=partial.load_source(p)
        require(all(saved.get(k)==other.get(k) for k in ('diagnostics_settings','electrical_source_run',
                'recovery_policy')), '実測診断条件不一致')
        for key in positions:
            loc=p/'initial-positions'/key
            if loc.is_dir() and prior['position_sources'][key]==p.name:
                require(key not in sources,'位置重複')
                sources[key]=loc
    out=RUNS_DIR/'acoustic_replay'/uuid.uuid4().hex
    out.mkdir(parents=True)
    summary=dict(schema_version=1,provisional=True,application_allowed=False,
                 combined_evidence=prior['combined_evidence'],
                 policy=policy,source_runs=prior['source_runs'],settings_hash=digest,
                 calibration_sha256=saved['calibration_sha256'],target_points=cfg['target_points'],
                 electrical_source_run=saved.get('electrical_source_run'),
                 baseline_crossovers=saved['baseline_crossovers'],outputs={},records=[])
    gains=set()
    for row in output_plan(cfg):
        k=row['id']
        observations={}
        for pos,directory in sources.items():
            folder=directory/f"ch{row['physical_channel']}"
            if not folder.is_dir():
                continue
            gains.add(partial.check_route(folder,cfg,row))
            item=dict(position=pos,source_run=prior['position_sources'][pos],output=k,
                      repeats=[],diagnostics=tone_reviews(folder,saved,cfg,policy))
            summary['records'].append(item)
            takes=[]
            for index in (1,2):
                stem='A-'+str(index)
                if not (folder/(stem+'.json')).exists():
                    item['repeats'].append(dict(status='missing'))
                    continue
                try:
                    file,q=_repeat(folder,index)
                except ValueError:
                    rec,take=replay_failed(folder,stem,row,cfg,saved,policy)
                else:
                    require(min(q['marker_correlations'])>=.12 and
                            abs(q['drift_ppm'])<=cfg['quality']['drift_ppm'] and
                            -100<q['output_peak_dbfs']<=row['measurement_max_dbfs'],'保存反復不正')
                    mag,ok,_,_=_load_repeat(file)
                    rec=dict(status='verified_archive',sha256=_digest(file),
                             valid_ranges_hz=ranges(ok),snr_db=q['snr_db'])
                    take=mag,ok
                item['repeats'].append(rec)
                if take is not None:
                    takes.append(take)
            item.update(recorded_repeats=sum(x['status']!='missing' for x in item['repeats']),
                        verified_repeats=sum(x['status']=='verified_archive' for x in item['repeats']),
                        phase_verified=False, common_ranges_hz=[])
            if len(takes)==2:
                values,masks=map(np.asarray,zip(*takes))
                item.update(baseline_review.coverage(baseline_review.repeat_mask(values,masks,cfg)))
                observations[pos]=(values,masks)
                # Private derived files never use the original A-*.npz naming scheme.
                name=f"{pos}-ch{row['physical_channel']}.npz"
                np.savez_compressed(out/name,values=values,valid=masks,frequency=core.GRID)
                item.update(derived=name,sha256=_digest(out/name))
        result=partial.fit(cfg,row,observations) if observations else dict(status='unmeasured',filters=[])
        summary['outputs'][k]=dict(positions=list(observations),prior=prior['outputs'][k],**result)
    require(len(gains)==1,'固定基準ゲイン不一致')
    summary['baseline_gain_db']=gains.pop()
    summary['input_hash']=fingerprint(summary['records'])
    atomic_json(out/'report.json',summary)
    return out,summary


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',action='append',required=True)
    dest,report=run([run_path(k) for k in cli.parse_args().run])
    print(dest)
    for k,v in report['outputs'].items():
        print(k,v['status'],len(v['positions']),v.get('valid_ranges_hz',[]))
    reviews=[t for x in report['records'] for t in x['diagnostics']]
    print('THD',len(reviews),Counter(t.get('residual',{}).get('low_frequency_dominated') for t in reviews))
