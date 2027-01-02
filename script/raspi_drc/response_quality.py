"""Level-independent ranking and paired validation on a frozen reference."""
import numpy as np

from . import model, spatial
from .model import require
from .spatial import F, core


def validate(p):
    for key,lo,hi in [('window_ms',.5,3),('late_ms',3,20),('max_increase_db',0,1)]:
        model.number(p['impulse'][key],lo,hi,key)
    edges=p['edges_hz']
    weights=p['weights']
    require(isinstance(edges,list) and isinstance(weights,list) and
            2<=len(weights)<=12 and len(edges)==len(weights)+1,'評価帯域数不正')
    for x in edges:
        model.number(x,20,20000,'評価帯域')
    require(all(np.diff(edges)>0),'評価帯域の順序不正')
    for x in weights:
        model.number(x,.1,5,'帯域重み')
    require(type(p['min_bins']) is int and 5<=p['min_bins']<=100,'最小有効点数不正')
    for key,lo,hi in [('cancellation_db',1,12),('min_repeat_fraction',.1,1),
                      ('spread_weight',.1,5),('worst_session_weight',0,5)]:
        model.number(p[key],lo,hi,key)


def classify(data,h,repeat,threshold):
    """Only attribute destructive interference when both phase references agree."""
    valid=data['mask'] & np.all(data['masks'],axis=0)
    z=data['transfer'][:2,repeat]*h[:2]
    rel=data['relative'][:,repeat]*h[0]*h[1].conj()
    valid &= (abs(z)>0).all(axis=0) & (abs(rel)>0).all(axis=0)
    loss=core.db(abs(z).sum(axis=0))-core.db(abs(z.sum(axis=0)))
    opposed=valid & (rel.real<0).all(axis=0) & (loss>=threshold)
    aligned=valid & (rel.real>0).all(axis=0)
    return opposed,aligned


def weights(mask,opposed,p):
    # Give each supported band its configured total weight, regardless of density.
    out=np.zeros_like(F)
    for a,b,w in zip(p['edges_hz'],p['edges_hz'][1:],p['weights']):
        selected=mask & (F>=a) & (F<b)
        if selected.sum()>=p['min_bins']:
            out[selected]=w/selected.sum()
    out[opposed]=0.
    require(out.sum()>0,'帯域別に評価できる合成有効点が不足しています')
    return out/out.sum()


def components(error,w):
    use=w>0
    x=error[use]
    require(np.isfinite(x).all(),'合成応答が不正です')
    offset=float(w[use]@x)
    return offset,float(np.sqrt(w[use]@((x-offset)**2)))


class Reference:
    def __init__(self,data,h,target,repeat,p):
        self.data,self.target,self.repeat=data,target,repeat
        opposed,aligned=classify(data,h,repeat,p['cancellation_db'])
        self.w=weights(data['masks'][2],opposed,p)
        self.offset,self.spread=self.evaluate(h)
        x=spatial.predict(data,h,repeat)[2]-target
        dips=data['masks'][2] & (x<self.offset)
        self.counts=dict(opposed=int((dips&opposed).sum()),aligned=int((dips&aligned).sum()),
                         unknown=int((dips&~(opposed|aligned)).sum()))

    def evaluate(self,trial):
        x=spatial.predict(self.data,trial,self.repeat)[2]-self.target
        return components(x,self.w)

    def compare(self,trial):
        offset,spread=self.evaluate(trial)
        return dict(offset_before_db=self.offset,offset_after_db=offset,
                    weighted_before_db=self.spread,weighted_after_db=spread,
                    dips=self.counts,bins=int((self.w>0).sum()))


def gains(score,p,policy):
    """Keep the fixed-reference error as a veto, without rewarding overall gain."""
    delta=(np.asarray(score['before'])-score['after'])/policy['scales']
    phase=np.asarray(score['detail_before'])-score['detail_after']
    worst=min(phase[:2].min()/policy['scales'][2],phase[2:4].min()/policy['scales'][3])
    change=score['weighted_before_db']-score['weighted_after_db']
    return float(delta[1:]@policy['weights'][1:]+p['spread_weight']*change+
                 p['worst_session_weight']*worst)


def agreement(train,check,p):
    # The second repeat can only veto the frozen winner, never rank alternatives.
    for key in ('quality_gain','shape_gain_db'):
        a,b=train[key],check[key]
        if min(a,b)<p['min_repeat_fraction']*max(a,b)-1e-7:
            return '反復間で改善量が不一致'
    return None


def energy(ir,p):
    """Energy fractions around each full path's own peak. Exclude pure latency."""
    ir=np.asarray(ir,float)
    require(ir.ndim==2 and ir.size and np.isfinite(ir).all(),'インパルス応答不正')
    power=ir**2
    total=power.sum(axis=0)
    require((total>0).all() and np.isfinite(total).all(),'インパルス応答なし')
    rel=np.arange(len(ir))[:,None]-power.argmax(axis=0)
    early=rel < -round(core.FS*p['window_ms']/1000)
    late=rel >= round(core.FS*p['late_ms']/1000)
    require(late.any(axis=0).all(),'インパルス応答の末尾不足')
    return np.array([10*np.log10(np.maximum(1e-15,(power*m).sum(axis=0)/total))
                     for m in (early,late)])


def impulse_check(native,candidate,cfg,p):
    def measure(n):
        x=np.zeros((core.FS//2,n['devices']['capture']['channels']))
        inputs=cfg['input_channels'] if cfg['source']=='rca' else [1,2]
        x[0,np.array(inputs)-1]=1.
        outputs=[row['physical_channel']-1 for row in spatial.branches(cfg)]
        return energy(spatial.mm.render_linear(n,x)[:,outputs],p)
    a,b=measure(native),measure(candidate)
    return dict(before_db=a.tolist(),after_db=b.tolist(),window_ms=p['window_ms'],
                late_ms=p['late_ms'],max_change_db=float((b-a).max()),
                passed=bool((b-a<=p['max_increase_db']).all()))
