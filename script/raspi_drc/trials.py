"""P3-3 offline processing budgets and independent listening comparisons."""
from datetime import date
from itertools import combinations, product
import math
import random
import resource
from time import perf_counter_ns

import numpy as np
from scipy.signal import butter, sosfilt

from .numerics.core import FS


def matrix():
    return [dict(rate=FS,outputs=o,chunk=c,taps=t)
            for o,c,t in product((4,6,8),(256,512,1024),(0,1024,2048,4096))]


def synthetic_fir(taps):
    """Truncated causal geometric series. All zeros inside the unit circle."""
    if taps not in (1024,2048,4096):
        raise ValueError('比較タップ数不正')
    h = np.exp(-np.arange(taps)*6/taps)
    h *= .15/h.sum()
    h[0] += .85
    return h


def partitioned(h, channels, chunk):
    """Small uniform overlap-add fixture for bounded synthetic comparisons."""
    filters = np.fft.rfft(h.reshape(-1,chunk),2*chunk)
    history = np.zeros((len(filters),channels,chunk+1),complex)
    overlap = np.zeros((channels,chunk))
    def process(x):
        history[1:] = history[:-1]
        history[0] = np.fft.rfft(x,2*chunk)
        y = np.fft.irfft(np.einsum('pcf,pf->cf',history,filters))
        y[:,:chunk] += overlap
        overlap[:] = y[:,chunk:]
        return y[:,:chunk]
    return process


COUNTERS = ('xruns','clips','undervoltage','throttling')
OBSERVATIONS = ('memory_kib','latency_ms','temperature_c',*COUNTERS)


def _number(v):
    return type(v) in (int,float) and math.isfinite(v)


def performance(kind, record, times_ms):
    """External measurements only for realtime. Missing values stay null."""
    case = record['case']
    if (kind not in ('synthetic','stdio','realtime') or record.get('kind',kind)!=kind or case not in matrix()
            or any(type(v) is not int for v in case.values())):
        raise ValueError('測定種別・基本比較条件不正')
    times = np.asarray(times_ms,float)
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.min(times)<0:
        raise ValueError('処理時間不正')
    fields = {k:record.get(k) for k in OBSERVATIONS}
    for k,v in fields.items():
        if v is not None and (not _number(v) or (v<0 and k!='temperature_c')
                              or (k in COUNTERS and type(v) is not int)
                              or (k in ('memory_kib','latency_ms') and v<=0)):
            raise ValueError('処理予算の観測値不正')
    limit = case['chunk']*1000/FS
    p50,p99 = map(float,np.percentile(times,[50,99]))
    maximum = float(np.max(times))
    duration = record.get('duration_s')
    if duration is not None and (not _number(duration) or duration<=0):
        raise ValueError('試験時間不正')
    required = {'representative':7200,'final':28800}.get(record.get('stage'))
    missing = [k for k,v in fields.items() if v is None]
    if not required or record.get('source') not in ('rca','airplay'):
        missing.append('stage/source')
    if required and (duration is None or duration<required or abs(len(times)-duration*FS/case['chunk'])>1):
        missing.append('duration/coverage')
    for k in ('configuration_id','conditions'):
        if not record.get(k):
            missing.append(k)
    passed = None
    if kind=='realtime':
        if p99>limit*.60 or maximum>=limit or any(fields[k] for k in COUNTERS):
            passed = False
        elif not missing:
            passed = True
    return dict(record,**fields,kind=kind,blocks=len(times),p50_ms=p50,p99_ms=p99,max_ms=maximum,
                p99_percent=100*p99/limit,chunk_ms=limit,passed=passed,missing=missing)


def synthetic(case, *, blocks=16):
    if case not in matrix() or type(blocks) is not int or not 2<=blocks<=256:
        raise ValueError('模擬処理条件不正')
    o,c,taps = case['outputs'],case['chunk'],case['taps']
    generator = np.random.default_rng(42)
    sos = butter(4,80.,fs=FS,btype='highpass',output='sos')
    state = np.zeros((len(sos),o,2))
    convolve = partitioned(synthetic_fir(taps),o,c) if taps else None
    times,clips = [],0
    for i in range(blocks+2):
        stereo = generator.uniform(-.1,.1,(2,c))
        start = perf_counter_ns()
        x,state = sosfilt(sos,stereo[np.arange(o)%2],zi=state)
        y = convolve(x) if convolve else x
        elapsed = (perf_counter_ns()-start)*1e-6
        if i>=2:
            times.append(elapsed)
            clips += int(np.count_nonzero(abs(y)>=1))
    record = dict(case=case,clips=clips,duration_s=c*blocks/FS,
                  memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  conditions='Python合成2入力・出力別4次IIRと分割畳み込み、RSSはプロセス最大、ウォームアップ2回')
    return performance('synthetic',record,times)


CONDITIONS = ('fixed','ddrc_dirac','input_eq','output_eq')
METRICS = ('left_rms_db','right_rms_db','lr_rms_db','crossover_worst_db',
           'time_difference_ms','pre_energy_db','thd_percent','max_level_db','latency_ms')
PAIRS = list(combinations(CONDITIONS,2))
TEST_FIELDS = ('vehicle','seat','target','approved_volume','microphone','independent_system',
               'equipment','fixed_output_settings','parked_conditions')


def protocol(*,seed=None,trials=8):
    """Each randomized ABX key is for the operator, never the listener."""
    if type(trials) is not int or not 1<=trials<=100:
        raise ValueError('比較反復数不正')
    rng = random.Random(seed)
    unknown = ['front','back','above','below']
    sessions = []
    for _ in range(2):
        measurements = [dict(condition=c,position=p,kind=None,level_offset_db=None,
                             **dict.fromkeys(METRICS)) for c,p in product(CONDITIONS,unknown)]
        listening = []
        for a,b in PAIRS:
            for _ in range(trials):
                first,second = rng.sample([a,b],2)
                listening.append(dict(A=first,B=second,x=rng.choice(['A','B']),answer=None,preference=None,kind=None))
        rng.shuffle(listening)
        sessions.append(dict(date=None,reinstalled=False,measurements=measurements,listening=listening))
    return dict(conditions=dict.fromkeys(TEST_FIELDS),
                training=['center','left','right'],unknown=unknown,sessions=sessions,trials_per_pair=trials)


def _aggregate(rows):
    result = {}
    for metric in METRICS:
        numbers = [r.get(metric) for r in rows]
        if not numbers or not all(_number(v) for v in numbers):
            result[metric] = None
        elif metric.endswith('_rms_db'):
            result[metric] = float(np.sqrt(np.mean(np.square(np.asarray(numbers,float)))))
        elif metric=='max_level_db':
            result[metric] = min(numbers)
        else:
            result[metric] = max(numbers)
    return result


def summary(form):
    """Separate objective and listening evidence. No commercial ranking inferred."""
    training,unknown = form['training'],form['unknown']
    if (len(training)!=3 or len(unknown)<4 or len(set(training+unknown))!=len(training)+len(unknown)
            or any(not isinstance(k,str) or not k.strip() for k in training+unknown)):
        raise ValueError('学習3点と独立4点以上を重複なく指定してください')
    count = form['trials_per_pair']
    if type(count) is not int or not 1<=count<=100:
        raise ValueError('比較反復数不正')
    reasons = []
    if not all(form['conditions'].get(k) for k in TEST_FIELDS):
        reasons.append('共通条件未記録')
    dates = set()
    rows = {c:[] for c in CONDITIONS}
    pairs = {'/'.join(pair):dict(trials=0,correct=0,preferences=dict.fromkeys((*pair,'tie'),0)) for pair in PAIRS}
    total = dict(trials=0,correct=0,preferences=dict.fromkeys((*CONDITIONS,'tie'),0),pairs=pairs)
    for session in form['sessions']:
        if session.get('date'):
            dates.add(date.fromisoformat(session['date']))
        if session.get('reinstalled') is not True:
            reasons.append('再設置未確認')
        required = set(product(CONDITIONS,unknown))
        offsets = []
        for row in session['measurements']:
            key = row['condition'],row['position']
            if key not in required:
                raise ValueError('独立測定の重複または未知条件')
            required.remove(key)
            if row.get('kind')!='vehicle':
                reasons.append('独立実測不足')
                continue
            rows[key[0]].append(row)
            v = row.get('level_offset_db')
            if not _number(v) or abs(v)>.1:
                reasons.append('レベル合わせ未確認')
            else:
                offsets.append(v)
            for k in METRICS:
                value = row.get(k)
                if not _number(value):
                    reasons.append('実測指標欠測')
                elif (k=='pre_energy_db' and value>0) or (k not in ('pre_energy_db','max_level_db') and value<0):
                    raise ValueError('実測指標不正')
        if required:
            reasons.append('独立地点不足')
        if offsets and max(offsets)-min(offsets)>.1+1e-9:
            reasons.append('条件間レベル差超過')
        counts = dict.fromkeys(pairs,0)
        for entry in session['listening']:
            key = '/'.join(c for c in CONDITIONS if c in (entry['A'],entry['B']))
            if key not in pairs or entry['x'] not in ('A','B'):
                raise ValueError('聴取比較条件不正')
            if entry.get('kind')!='listening':
                continue
            answer,selection = entry.get('answer'),entry.get('preference')
            if answer in ('A','B') and selection in ('A','B','tie'):
                counts[key] += 1
            for record in (total,pairs[key]):
                if answer in ('A','B'):
                    record['trials'] += 1
                    record['correct'] += int(answer==entry['x'])
                if selection in ('A','B','tie'):
                    record['preferences'][entry[selection] if selection!='tie' else 'tie'] += 1
        if any(v!=count for v in counts.values()):
            reasons.append('聞き分け・好みの所定試行不足')
    if len(dates)<2 or len(dates)!=len(form['sessions']):
        reasons.append('別日再試験不足')
    return dict(complete=not reasons,missing=sorted(set(reasons)),listening=total,
        unknown=unknown,training=training,test_conditions=form['conditions'],dates=sorted(map(str,dates)),
        conditions={key:dict(_aggregate(value),measured_points=len(value)) for key,value in rows.items()},
        dirac_comparison='未判定' if reasons else '比較資料あり・優劣は要評価')
