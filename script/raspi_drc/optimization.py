"""Local search limits. Search scores never replace the measured acceptance policy."""
import json

from .model import number
from .paths import CONFIG_DIR


def settings():
    data=json.loads((CONFIG_DIR/'optimization.json').read_text())
    if data['schema_version']!=1:
        raise ValueError('探索条件バージョン不正')
    fir,joint=data['fir'],data['joint']
    lengths=fir['lengths']
    if (not isinstance(lengths,list) or not lengths or any(type(n) is not int or
            n not in (256,512,1024,2048,4096) for n in lengths) or sorted(set(lengths))!=lengths):
        raise ValueError('FIR比較長不正')
    for seq,lo,hi,start in ((fir['strengths'],.1,1,1),(fir['hybrid_peq_scales'],.1,1,1),
                             (joint['trim_db'],-12,0,0)):
        if not isinstance(seq,list) or not 1<=len(seq)<=12 or seq[0]!=start:
            raise ValueError('探索範囲不正')
        for item in seq:
            number(item,lo,hi,'探索値')
        if sorted(set(seq),reverse=True)!=seq:
            raise ValueError('探索順不正')
    for options in (fir,joint):
        number(options['worst_position_weight'],0,1,'最悪地点の重み')
    number(joint['relative_time_stress_ms'],.01,1.,'相対時間の感度試験幅')
    for term in ('phase_weight','cancellation_weight','stereo_weight'):
        number(joint[term],0,1,term)
    number(fir['max_pre_energy_db'],-150,-30,'先行エネルギー上限')
    number(fir['near_best_db'],0,.1,'FIR短縮許容幅')
    return data
