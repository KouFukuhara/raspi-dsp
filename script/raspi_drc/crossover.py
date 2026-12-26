"""Protected crossover candidate generation and measured joint selection."""
from copy import deepcopy
import json
from .paths import CONFIG_DIR

import numpy as np
from scipy.signal import butter

from .model import number
from .numerics import core


def validate_section(row, section):
    if not isinstance(section, dict) or set(section) != {'type', 'frequency_hz', 'family', 'order'}:
        raise ValueError('クロスオーバー形式不正')
    if section['type'] not in ('highpass', 'lowpass'):
        raise ValueError('クロスオーバー方向不正')
    family, order = section['family'], section['order']
    orders = {'butterworth': (2, 4, 6, 8), 'linkwitz_riley': (4, 8)}
    if family not in orders or type(order) is not int or order not in orders[family]:
        raise ValueError('クロスオーバー方式・次数不正')
    number(section['frequency_hz'], *row['protection_hz'], 'クロスオーバー周波数')
    return section


def sections(row, rate):
    """Additional filters. The original protection SOS is always retained."""
    result = []
    for section in row.get('crossover', []):
        validate_section(row, section)
        order = section['order']
        lr = section['family'] == 'linkwitz_riley'
        sos = butter(order//2 if lr else order, section['frequency_hz'], fs=rate,
                     btype=section['type'], output='sos')
        result.extend(np.vstack((sos, sos)) if lr else sos)
    return np.asarray(result, dtype=float).reshape(-1, 6)


def search_options(config, rows, options=None):
    """Validate explicit output roles, allowed frequencies and finite trial budget."""
    if options is None:
        path = CONFIG_DIR/'crossover_search.json'
        options = config['hat_workflow'].get('crossover_search')
        if options is None and path.is_file():
            options = json.loads(path.read_text())
    if not isinstance(options, dict):
        raise ValueError('クロスオーバー探索設定がありません')
    active = {row['id']: row for row in rows}
    high, low = options['high_outputs'], options['low_outputs']
    if not isinstance(high,list) or not isinstance(low,list) or not high or not low or not all(isinstance(x,str) for x in high+low):
        raise ValueError('クロスオーバー対象出力の割当不正')
    ids = high+low
    if len(set(ids)) != len(ids) or not set(ids)<=active.keys():
        raise ValueError('クロスオーバー対象出力の割当不正')
    for side in range(2):
        if not any(active[o]['route'][side] for o in high) or not any(active[o]['route'][side] for o in low):
            raise ValueError('左右それぞれの高域・低域出力の指定が必要です')
    trials = options['trials']
    if not isinstance(trials,list) or not 1 <= len(trials) <= 8:
        raise ValueError('クロスオーバー試行数不正')
    for trial in trials:
        if not isinstance(trial,dict) or set(trial) != {'frequency_hz','family','order'}:
            raise ValueError('クロスオーバー試行形式不正')
        for output in ids:
            section = dict(trial, type='highpass' if output in high else 'lowpass')
            validate_section(active[output],section)
            lo, hi = active[output]['measurement_hz']
            if not lo < trial['frequency_hz'] < hi:
                raise ValueError('クロスオーバー周波数は測定帯域内が必要です')
    if len({(t['frequency_hz'],t['family'],t['order']) for t in trials}) != len(trials):
        raise ValueError('クロスオーバー試行重複')
    number(options['evaluation_octaves'], .2, 1., 'クロスオーバー評価幅')
    number(options['phase_step_ms'], .1, 2., '位相差試行遅延')
    number(options.get('trial_duration_s',3),2,12,'クロスオーバー試験スイープ長')
    if type(options['enabled_default']) is not bool:
        raise ValueError('クロスオーバー既定値不正')
    return options


def search_plans(config, rows):
    """Explicit crossover domains; additional approved drivers may add domains."""
    configured=config['hat_workflow'].get('crossover_searches')
    if configured is None:
        return [search_options(config,rows)]
    if not isinstance(configured,list) or not 1<=len(configured)<=3:
        raise ValueError('クロスオーバー探索グループ数不正')
    plans=[search_options(config,rows,entry) for entry in configured]
    pairs=set()
    for plan in plans:
        for output,direction in [(o,'highpass') for o in plan['high_outputs']]+[(o,'lowpass') for o in plan['low_outputs']]:
            if (output,direction) in pairs:
                raise ValueError('クロスオーバー探索グループの方向重複')
            pairs.add((output,direction))
    return plans


def candidate_config(config, trial, options):
    result = deepcopy(config)
    for row in result['outputs']:
        output = row['id']
        if output in options['high_outputs'] or output in options['low_outputs']:
            direction = 'highpass' if output in options['high_outputs'] else 'lowpass'
            retained = [s for s in row.get('crossover',[]) if s['type'] != direction]
            row['crossover'] = retained+[dict(trial,type=direction)]
    return result


def fixed_config(config, plan=None):
    """Apply an explicitly selected crossover to the measurement baseline."""
    if plan is None:
        return deepcopy(config)
    from .backend import active_outputs
    from .model import validate
    plan = search_options(config, active_outputs(config), plan)
    if len(plan['trials']) != 1:
        raise ValueError('固定クロスオーバーには指定値が1件必要です')
    return validate(candidate_config(config, plan['trials'][0], plan))


def selected_sections(config):
    return {row['id']:row['crossover'] for row in config['outputs'] if row.get('crossover')}


def upper_band_check(group, high, quality):
    """Check measured third-octaves immediately above the crossover span."""
    f=np.asarray(group['frequency_hz'],float)
    a,b,r,t=[np.asarray(group[k],float) for k in ('before','after','restored','target')]
    checks=[]
    for i in range(3):
        lo,hi=high*2**(i/3),high*2**((i+1)/3)
        band=(f>lo)&(f<=hi)
        wanted=core.GRID[(core.GRID>lo)&(core.GRID<=hi)]
        # Do not extrapolate beyond the measured range.
        if len(wanted)<2 or f[-1]<wanted[-1]:
            break
        if not np.array_equal(f[band],wanted):
            return dict(accepted=False,reason='隣接帯域の欠測',bands=checks)
        drift=core.rms(a[band]-r[band])
        change=core.rms(b[band]-t[band])-core.rms(a[band]-t[band])
        checks.append(dict(low_hz=lo,high_hz=hi,regression_db=change,drift_db=drift))
        if not (np.isfinite([change,drift]).all() and drift<=quality['baseline_rms_db']
                and change<=max(drift,quality['improvement_db'])):
            return dict(accepted=False,reason='隣接帯域の悪化または基準変動',bands=checks)
    return dict(accepted=True,bands=checks)


def measured_score(groups, config, low, high):
    """Use A/B/A2 with one evaluation span and a fixed per-path A reference.

    Joint objective includes target error of all three paths and stereo
    mismatch. Any missing bin, unstable baseline or path degradation rejects.
    """
    mapping = {g['id']:g for g in groups}
    if set(mapping) != {'all','left','right'}:
        return dict(accepted=False,reason='全体・左右の測定が必要です')
    band = core.GRID[(core.GRID>=low)&(core.GRID<=high)]
    if len(band)<2:
        return dict(accepted=False,reason='評価帯域不足')
    curves = {}
    scores = {}
    for name, group in mapping.items():
        f=np.asarray(group.get('frequency_hz',[]))
        indices=np.searchsorted(f,band)
        if (len(f)==0 or np.any(indices>=len(f)) or not np.array_equal(f[indices],band)
                or group.get('baseline_drift_db') is None
                or group['baseline_drift_db']>config['quality']['baseline_rms_db']):
            return dict(accepted=False,reason=f'{name}: クロスオーバー共通有効帯域・再現性不足')
        a,b,a2,target=[np.asarray(group[key],dtype=float)[indices] for key in ('before','after','restored','target')]
        if not all(np.isfinite(x).all() for x in (a,b,a2,target)):
            return dict(accepted=False,reason='測定数値不正')
        drift=core.rms(a-a2)
        before,after=core.rms(a-target),core.rms(b-target)
        scores[name]=dict(before_db=before,after_db=after,improvement_db=before-after,baseline_drift_db=drift)
        if drift>config['quality']['baseline_rms_db'] or after-before>max(drift,1e-8):
            return dict(accepted=False,reason=f'{name}: クロス周辺悪化または基準変動',paths=scores)
        if group['improvement_db'] < -group['baseline_drift_db']-1e-8:
            return dict(accepted=False,reason=f'{name}: 全評価範囲の悪化',paths=scores)
        guard=upper_band_check(group,high,config['quality'])
        scores[name]['upper_band_check']=guard
        if not guard['accepted']:
            return dict(accepted=False,reason=f"{name}: {guard['reason']}",paths=scores)
        offset=group['anchor_db']-group['attenuation_db']
        curves[name]=(a+offset,b+offset,a2+offset)
    stereo=[core.rms(l-r) for l,r in zip(curves['left'],curves['right'])]
    stereo_drift=core.rms((curves['left'][0]-curves['right'][0])-(curves['left'][2]-curves['right'][2]))
    before=scores['all']['before_db']+.5*(scores['left']['before_db']+scores['right']['before_db'])+stereo[0]
    after=scores['all']['after_db']+.5*(scores['left']['after_db']+scores['right']['after_db'])+stereo[1]
    threshold=max(config['quality']['improvement_db'],max(s['baseline_drift_db'] for s in scores.values()),stereo_drift)
    accepted=(before-after>=threshold and stereo_drift<=config['quality']['baseline_rms_db']
              and stereo[1]-stereo[0]<=max(stereo_drift,1e-8))
    return dict(accepted=accepted,reason='共同実測評価合格' if accepted else '共同実測改善不足',
                before_db=before,after_db=after,improvement_db=before-after,threshold_db=threshold,
                paths=scores,stereo_before_db=stereo[0],stereo_after_db=stereo[1],
                band_hz=[float(band[0]),float(band[-1])])


def evaluation_band(options):
    width=2**options['evaluation_octaves']
    frequencies=[t['frequency_hz'] for t in options['trials']]
    return min(frequencies)/width,max(frequencies)*width


def phase_error(rows, options, phases):
    """RMS wrapped phase difference for the high/low pairs in both stereo paths."""
    pairs=[]
    for side in (0,1):
        high=[row['id'] for row in rows if row['id'] in options['high_outputs'] and row['route'][side]]
        low=[row['id'] for row in rows if row['id'] in options['low_outputs'] and row['route'][side]]
        route_by_id={r['id']:r['route'][side] for r in rows}
        pairs.extend((h,l,180 if route_by_id[h]*route_by_id[l]<0 else 0) for h in high for l in low)
    if not pairs or not all(h in phases and l in phases for h,l,_ in pairs):
        raise ValueError('クロスオーバー位相の共通基準不足')
    return core.rms([np.angle(np.exp(1j*np.deg2rad(phases[h]-phases[l]+offset)),deg=True) for h,l,offset in pairs])
