"""P3 low frequency rank diagnostics and cut-only, fixed-route prediction."""
from itertools import combinations

import numpy as np

from .numerics import core


def _inputs(h, f, valid):
    h, f, m = np.asarray(h,complex), np.asarray(f,float), np.asarray(valid,bool)
    if (h.ndim != 4 or h.shape != m.shape or h.shape[1] not in range(2,9)
            or h.shape[0]<2 or h.shape[2]<2 or f.ndim!=1 or h.shape[3]!=len(f)
            or not len(f) or np.any(np.diff(f)<=0) or not np.isfinite(f).all()
            or f[0]<=0 or f[-1]>=core.FS/2):
        raise ValueError('低域行列の位置・出力・反復・周波数不正')
    return h, f, m & np.isfinite(h)


def rank(h, f, valid):
    """Require independent columns in every repeat and leave-one-position fold."""
    h, f, m = _inputs(h,f,valid)
    good = np.all(m,axis=(0,1,2)) & np.all(np.any(abs(h)>1e-12,axis=1),axis=(0,1))
    bins = [dict(hz=float(freq),ratio_db=None,repeat_error_db=None,usable=False) for freq in f]
    result = dict(valid_bins=int(good.sum()),usable_bins=0,bins=bins,median_ratio_db=None,
                  median_repeat_error_db=None)
    if not good.any():
        return result
    # Batched SVD on repeat × frequency × position × output. Keep the
    # unweighted acoustic transfer here, before routing or input EQ.
    matrix = h[...,good].transpose(2,3,0,1)
    s = np.linalg.svd(matrix,compute_uv=False)
    ratio = s[...,1]/s[...,0]
    differences = [np.linalg.norm(matrix[i]-matrix[j],axis=(1,2))/
                   np.minimum(s[i,:,0],s[j,:,0]) for i,j in combinations(range(len(matrix)),2)]
    error = np.max(differences,axis=0)
    weakest = (s[...,-1]/s[...,0]).min(axis=0)
    if h.shape[0] <= h.shape[1]:
        weakest[:] = 0
    else:
        for p in range(h.shape[0]):
            partial = np.linalg.svd(np.delete(matrix,p,axis=2),compute_uv=False)
            weakest = np.minimum(weakest,(partial[...,-1]/partial[...,0]).min(axis=0))
    # Require twice the worst repeat discrepancy and a 2% singular-value floor.
    usable = weakest > np.maximum(.02,2*error)
    for k,i in enumerate(np.flatnonzero(good)):
        bins[i].update(ratio_db=core.db(ratio[:,k]).tolist(),
                       repeat_error_db=float(core.db(error[k])),usable=bool(usable[k]))
    result.update(usable_bins=int(usable.sum()),median_ratio_db=np.median(core.db(ratio),axis=1).tolist(),
                  median_repeat_error_db=float(np.median(core.db(error))))
    return result


def inspect_model(path, positions, outputs, band):
    """Diagnostic evidence only. Saved transfer is already DAC-normalized."""
    base = dict(application_allowed=False,selected='common',positions=positions,outputs=outputs,
                verified=False,source='saved_acoustic_transfer')
    if len(set(positions))!=len(positions) or len(set(outputs))!=len(outputs) or not 0<band[0]<band[1]:
        raise ValueError('測定位置・出力の重複または帯域不正')
    with np.load(path,allow_pickle=False) as d:
        ids, loc = d['output_ids'].tolist(),d['positions'].tolist()
        if any(p not in loc for p in positions) or any(o not in ids for o in outputs):
            return dict(base,reason='指定した全地点・全出力が必要')
        freqs = d['frequency']
        mask = (freqs>=band[0])&(freqs<=band[1])
        if not mask.any():
            return dict(base,reason='指定帯域の記録不足')
        columns = [ids.index(o) for o in outputs]
        data = (d['transfer_real'][:,columns]+1j*d['transfer_imag'][:,columns])[...,mask]
        rows = []
        for p in positions:
            take = np.flatnonzero(np.asarray(loc)==p)
            if not np.allclose(data[take],data[take[0]],equal_nan=True):
                return dict(base,reason='同一地点の個別応答が不一致')
            rows.append(data[take[0]])
        h = np.asarray(rows)
        # Historical DAC-normalized arrays are padded with zeros where the
        # individual phase mask failed. Only an explicit mask can verify zero.
        diagnostics = rank(h,freqs[mask],np.isfinite(h) & (abs(h)>1e-12))
        base.update(rank=diagnostics,reason='個別応答のランク診断のみ。独立合成と未知点の検証が必要')
        if 'mask_independent_phase' in d:
            base['verified'] = bool(np.all(d['mask_independent_phase'][:,mask]) and
                                    all({g for x,g in zip(loc,d['groups']) if x==p} >= {'left','right','all'}
                                        for p in positions))
        return base


def _bound(weights):
    """Project along the identity-to-candidate segment; no unstable inversion."""
    w = weights/np.maximum(1,abs(weights))
    delta = w-1
    curvature = np.max(abs(np.diff(delta,n=2,axis=1)),initial=0.)
    scale = max(1.,np.max(abs(delta))/.6,curvature/.08)
    return 1+delta/scale


def _fit(matrix,target,mode):
    # f × (position * training repeats) × output. Solve for changes
    # about unity, regularized in units of the trace of the local Gram matrix.
    if mode=='common':
        matrix = np.sum(matrix,axis=-1,keepdims=True)
    adjoint = matrix.conj().transpose(0,2,1)
    gram = adjoint@matrix
    n = gram.shape[1]
    reg = np.maximum(.01*np.trace(gram,axis1=1,axis2=2).real,1e-14)
    residual = target-matrix.sum(axis=-1)
    rhs = adjoint@residual[...,None]
    eye = np.eye(n)
    if mode=='per_output':
        gram = gram*eye
    delta = np.linalg.solve(gram+reg[:,None,None]*eye,rhs)[...,0]
    return (1+delta).T


def compare(transfer,f,valid,route,target,*,holdout=(),peak_limit=1.):
    """Use 2-input fixed routing and diagonal output controls only.

    transfer includes the fixed electrical branch exactly once, excluding
    routing. Target is a complex mono sum. The last repeat validates, and
    withheld locations are evaluated only after fitting.
    """
    h,f,m = _inputs(transfer,f,valid)
    p,o,r,k = h.shape
    route, target = np.asarray(route,float),np.asarray(target,complex)
    if (route.shape!=(o,2) or not np.isfinite(route).all() or not np.isfinite(peak_limit)
            or not 0<peak_limit<=1 or np.any(np.count_nonzero(route,axis=1)!=1)
            or np.max(abs(route))>peak_limit or target.shape!=(p,r,k)
            or not np.isfinite(target).all() or len(set(holdout))!=len(holdout)
            or any(type(i) is not int or i not in range(p) for i in holdout)):
        raise ValueError('実現不能な経路・ピーク制約・目標・未知点指定')
    training = [i for i in range(p) if i not in holdout]
    diagnostics = rank(h[training],f,m[training])
    result = dict(rank=diagnostics,selected='common',application_allowed=False,
                  training_positions=training,holdout=list(holdout),modes={},predicted=True)
    good = np.array([b['ratio_db'] is not None for b in diagnostics['bins']])
    if not good.any():
        return dict(result,reason='全学習地点の反復共通データ不足')
    trusted = np.array([b['usable'] for b in diagnostics['bins']])
    matrix = h*route.sum(axis=1)[None,:,None,None]
    fit = matrix[training,:,:-1,:].transpose(3,0,2,1).reshape(k,-1,o)
    desired = target[training,:-1,:].transpose(2,0,1).reshape(k,-1)
    common = np.ones((o,k),complex)
    common[:,good] = _fit(fit[good],desired[good],'common')
    best = None
    for mode in ('common','per_output','regularized'):
        if mode!='common' and not trusted.any():
            break
        w = common.copy()
        if mode!='common':
            w[:,trusted] = _fit(fit[trusted],desired[trusted],mode)
        w = _bound(w)
        peaks = [float(np.max(abs(w*(route@signal)[:,None]))) for signal in ([1,1],[1,-1])]
        if max(peaks)>peak_limit+1e-10:
            continue
        predicted = np.einsum('porf,of->prf',matrix,w)
        residual = abs(predicted-target)
        validation = residual[training,-1][:,good]
        error = core.rms(validation)
        unknown = None
        if holdout and np.all(m[list(holdout)][...,good]):
            unknown = core.rms(residual[list(holdout),-1][:,good])
        result['modes'][mode] = dict(validation_error=error,unknown_error=unknown,
            mono_peak=peaks[0],opposite_peak=peaks[1],max_change=float(abs(w-1).max()),
            max_curvature=float(np.max(abs(np.diff(w,n=2,axis=1)),initial=0.)))
        # Tie breaks favor the simpler approach. Unknown points never select a mode.
        if best is None or error<best-1e-9:
            best = error
            result.update(selected=mode,weights_real=w.real.tolist(),weights_imag=w.imag.tolist())
    result['reason'] = ('反復・地点の独立成分不足。共通補正を優先' if not trusted.any()
                        else '固定経路の予測比較。実機適用不可')
    return result
