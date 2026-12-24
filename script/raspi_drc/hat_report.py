"""Standalone local report for measured HAT filter candidates."""
from html import escape
from math import isfinite, log10


def _number(value):
    return isinstance(value, (int, float)) and isfinite(value)


def _individual(row, baseline=False):
    # optimize() retains A for both arrays until a measured candidate wins.
    if baseline or ('iterations' in row and not row.get('accepted')
                    and row.get('after') == row.get('before')):
        return dict(row, after=[], restored=[], after_db=None)
    return row


def render(report, run_id, created_date=''):
    rows = []
    for point in report.get('initial_positions', []):
        rows.extend((point['position']+' / '+row['name']+' A', _individual(row, True)) for row in point['outputs'])
    rows.extend((row['name'], _individual(row, report.get('measurement_only'))) for row in report.get('outputs', []))
    modes = report.get('multipoint_modes', {})
    if modes:
        for mode, result in modes.items():
            for point in result.get('points', []):
                rows.extend((point['position']+' / '+mode.upper()+' / '+group['name'],group)
                            for group in point['groups'])
    else:
        for point in report.get('multipoint', {}).get('points', []):
            rows.extend((point['position']+' / '+group['name'],group) for group in point['groups'])
        if not report.get('multipoint', {}).get('points'):
            rows.extend((group['name'],group) for group in report.get('combined', {}).get('groups', []))
    notes = []
    if report.get('manual_design') and report.get('simulated'):
        notes.append('手動設計・補正後の実測なし')
    elif report.get('measurement_only'):
        notes.append('基準 A の測定のみ')
    elif report.get('simulated'):
        notes.append('模擬データ')
    for key, label in [('multipoint_feedback', '多点'), ('input_eq_feedback', '入力EQ')]:
        for event in report.get(key, []):
            result = event.get('result') or {}
            trial = f"{label} {event['iteration']}"
            status = '合格' if event.get('accepted') else '見送り'
            notes.append(f"{trial} · {status} · {event.get('reason') or result.get('reason', '')}")
            for point in result.get('points', []):
                rows.extend((point['position']+' / '+trial+' / '+group['name'], group)
                            for group in point['groups'])
    if report.get('best_input_eq_iteration'):
        notes.append(f"最良の入力EQ試行 {report['best_input_eq_iteration']}")
    if report.get('input_eq_termination'):
        notes.append(report['input_eq_termination'])
    tx = report.get('feedback_transaction', {})
    if tx.get('measured_path_id'):
        notes.append('最良試行の測定用構成 '+tx['measured_path_id'])
    if tx.get('best_measured_candidate_id'):
        notes.append('通常再生用の候補 '+tx['best_measured_candidate_id'])
    if tx.get('termination'):
        notes.append('反復終了理由 '+tx['termination'])
    selected = report.get('filter_comparison', {}).get('selected','—')
    selected_filters = report.get('selected_filters', {})
    target_suggestion = report.get('target_search', [])
    target_note = ''
    if target_suggestion:
        best = target_suggestion[0]
        target_note = f"ターゲット探索提案：低域 {best['low_db']} dB / 高域 {best['high_db']} dB、実測残差 {best['error_db']:.2f} dB"
    phase = report.get('phase', {}).get('mimo_prediction')
    phase_note = '' if not phase else f"相対MIMO予測誤差：{phase['relative_error_before']:.3f} → {phase['relative_error_after']:.3f}"

    prediction = report.get('virtual_design')
    prediction_html = ''
    if prediction:
        prediction_html=('<h2>仮想比較（独立反復・予測）</h2><p>'+escape(str(prediction.get('selected') or '候補なし'))+'</p>')
        prediction_html+='<table><tr><th>方式</th><th>平均予測改善量</th><th>判定</th></tr>'
        for name,mode in prediction.get('modes', {}).items():
            prediction_html+='<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in
                (name,f"{mode['score_db']:.2f} dB",mode['reason']))+'</tr>'
        prediction_html+='</table><p>'+escape(prediction.get('coherent_search',{}).get('reason',''))+'</p>'
        input_eq=prediction.get('input_eq_design',{})
        if input_eq:
            prediction_html+='<h3>左右入力EQ</h3><p>'+escape(input_eq['reason'])+'</p>'
            plan=input_eq.get('measurement_plan',{})
            if plan:
                prediction_html+=f"<p>初回 {plan['initial_state_sweeps']} 本、入力EQ更新 {plan['input_eq_state_sweeps']} 本/状態、A/B/A2 {plan['input_eq_aba2_sweeps']} 本（追加診断等を除く）</p>"
            selected_input=input_eq.get('selected') or {}
            if selected_input.get('validation'):
                before=selected_input['validation_before']['target_rms_db']
                after=selected_input['validation']['target_rms_db']
                prediction_html+=f'<p>独立反復の予測誤差 {before:.2f} → {after:.2f} dB</p>'
        for output,quality in prediction.get('excitation_compatibility',{}).items():
            prediction_html+='<p>'+escape(f"{output} · {quality['reason']} · 比較可能 {quality['compatible_bins']} 点")+'</p>'
    table = ['<tr><th>出力</th><th>PEQ</th><th>FIR</th><th>遅延</th><th>クロスオーバー</th></tr>']
    for output, filters in selected_filters.items():
        peq = ' / '.join(f"{f['frequency_hz']} Hz {f['gain_db']} dB Q {f['q']}" for f in filters) or '—'
        fir = len(report.get('selected_firs', {}).get(output, []))
        delay = report.get('selected_delays', {}).get(output,0)*1000/48000
        crossover = report.get('selected_crossovers', {}).get(output,[])
        table.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in (output,peq,fir,f'{delay:.2f} ms',crossover))+'</tr>')
    for side,eq in report.get('selected_input_eq',{}).items():
        peq=' / '.join(f"{f['frequency_hz']} Hz {f['gain_db']} dB Q {f['q']}" for f in eq.get('peq',[])) or '—'
        table.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in
            ('入力 '+side.upper(),peq,len(eq.get('fir') or []),'—','—'))+'</tr>')
    curves = []
    predicted_mode=(prediction or {}).get('modes',{}).get((prediction or {}).get('selected'),{})
    for output,row in predicted_mode.get('outputs',{}).items():
        if row.get('frequency_hz') and (row.get('training_eligible',True) or
                predicted_mode.get('filters',{}).get(output) or predicted_mode.get('firs',{}).get(output)):
            curves.append((output+' 独立反復予測',row))
    for name,row in rows:
        if not row.get('frequency_hz'):
            continue
        curves.append((name,row))
    values = [v for _, row in curves for key in ('before','after','predicted_after','restored','target') for v in row.get(key,[]) if _number(v)]
    minimum, maximum = min(values+[0])-5, max(values+[0])+5
    def x(f):
        return 65+895*log10(f/20)/log10(1000)
    def y(v):
        return 25+325*(maximum-v)/(maximum-minimum)
    svg = []
    for f in (20,50,100,200,500,1000,2000,5000,10000,20000):
        px=x(f)
        svg.append(f'<path d="M{px:.1f} 25 V350" stroke="#ccc"/><text x="{px:.1f}" y="368" font-size="11" text-anchor="middle">{f}</text>')
    for v in range(int(minimum//5)*5+5,int(maximum//5)*5+1,5):
        py=y(v)
        svg.append(f'<path d="M65 {py:.1f} H960" stroke="#ddd"/><text x="60" y="{py:.1f}" text-anchor="end" font-size="11">{v}</text>')
    legend=[]
    for index,(name,row) in enumerate(curves):
        for key,label,color in (('before','実測 A','#2376ba'),('after','実測 B','#c73e3e'),('predicted_after','予測 B','#c8792d'),('restored','復元 A2','#389798'),('target','ターゲット','#555')):
            points=[]
            previous=None
            for f,v in zip(row['frequency_hz'],row.get(key,[])):
                if not (_number(f) and 20<=f<=20000 and _number(v)):
                    previous=None
                    continue
                points.append(('M' if previous is None or f/previous>1.01 else 'L')+f'{x(f):.1f} {y(v):.1f}')
                previous=f
            if points:
                dash=' stroke-dasharray="6 3"' if key=='after' else ' stroke-dasharray="2 4"' if key=='target' else ''
                svg.append(f'<path id="curve-{index}-{key}" d="{" ".join(points)}" fill="none" stroke="{color}"{dash}><title>{escape(name+" "+label)}</title></path>')
                legend.append(f'<li>{escape(name+" "+label)}</li>')
    summaries = []
    diagnostics = []
    for item in report.get('electrical_diagnostics',[]):
        diagnostics.append('OUT '+str(item.get('output',''))+' / IN '+str(item.get('input_channel',''))+
            ' · THD有効 '+str(sum(bool(t.get('valid')) for t in item.get('thd',[])))+'周波数')
    for row in report.get('outputs',[]):
        for stage, measured in row.get('diagnostics',{}).items():
            values = [f"{tone['frequency_hz']} Hz {tone['spl_db']:.1f} dB SPL" for tone in measured.get('thd',[]) if 'spl_db' in tone]
            if values:
                diagnostics.append(row['name']+' '+stage+' · '+', '.join(values))
            for tone in measured.get('quality_coverage',{}).get('excluded_tones',[]):
                band = '–'.join(f'{v:.1f}' for v in tone.get('excluded_range_hz', []))
                excluded = f' · 除外 {band} Hz' if band else ''
                diagnostics.append(f"{row['name']} {stage} {tone['frequency_hz']} Hz{excluded} · {tone['reason']} · {tone.get('next_measurement') or ''}")
    for name,row in rows:
        before,after=row.get('before_db'),row.get('after_db')
        errors=f'{before:.2f} → {after:.2f} dB' if isinstance(before,(int,float)) and isinstance(after,(int,float)) else '—'
        reason=row.get('reason','—')
        for low, high in row.get('valid_ranges_hz', []):
            reason += f' · {low:g}–{high:g} Hz'
        for key, label in [('input_dbfs', '入力'), ('cap_dbfs', '測定時の出力上限')]:
            if _number(row.get(key)):
                reason += f' · {label} {row[key]:.1f} dBFS'
        if row.get('missing_bins'):
            reason+=f" · 基準A欠測 {row['missing_bins']}点（探索表示）"
        level_peak = (row.get('level_state') or {}).get('output_peak_dbfs')
        if _number(level_peak):
            reason += f' · レベル試験の出力ピーク {level_peak:.1f} dBFS'
        if isinstance(row.get('baseline_drift_db'),(int,float)):
            reason+=f" · A/A2変動 {row['baseline_drift_db']:.2f} dB"
        summaries.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in (name,errors,reason))+'</tr>')
    return ('<!doctype html><html lang="ja"><meta charset="utf-8"><title>車載フィルターレポート</title>'
            '<style>body{font:16px system-ui;max-width:1100px;margin:24px auto;padding:12px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:7px;text-align:left}svg{width:100%;height:auto}ul{columns:2}</style>'
            '<h1>車載フィルターレポート</h1><p>'+escape(created_date+' / '+run_id)+'</p><p>選択方式 '+escape(selected)+'</p>'
            +''.join('<p>'+escape(note)+'</p>' for note in notes)+prediction_html+'<h2>フィルター設定</h2><p>'+escape(target_note)+'</p><p>'+escape(phase_note)+'</p><table>'+''.join(table)+'</table>'
            + ('<h2>周波数特性（Hz / dB）</h2><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 380">'+''.join(svg)+'</svg>'
               '<p>青は基準A、橙は予測B、赤は実測B、青緑は復元A2、灰はターゲット。欠測部は線を切っています。</p>'
               '<details><summary>系列一覧</summary><ul>'+''.join(legend)+'</ul></details>' if legend else '')
            + '<h2>音響・電気測定</h2><p>'+escape(report.get('spl_reference_status',''))+'</p><ul>'+''.join('<li>'+escape(line)+'</li>' for line in diagnostics)+'</ul>'
            '<h2>測定・採否結果</h2><table><tr><th>位置・出力・候補</th><th>誤差</th><th>理由</th></tr>'+''.join(summaries)+'</table></html>')


def render_offline(prediction):
    """Local HTML for a saved prediction, without any candidate/application controls."""
    mode=prediction.get('selected')
    selected=prediction.get('modes',{}).get(mode,{})
    base=dict(virtual_design=prediction,filter_comparison={'selected':mode or '候補なし'},
              selected_filters=selected.get('filters',{}),selected_firs=selected.get('firs',{}))
    html=render(base,prediction['id'],prediction['created_date'])
    body=['<h2>保存済み基準Aのオフライン検討</h2><p>基準 '+escape(prediction['source_run'])+
          '。予測の比較専用。補正後の実測はありません。出力別予測と左右入力EQは別々の候補です。</p>']
    def table(labels,rows):
        if not rows:
            return
        body.append('<table><tr>'+''.join('<th>'+escape(x)+'</th>' for x in labels)+'</tr>')
        for row in rows:
            body.append('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>')
        body.append('</table>')
    def number(x):
        return f'{x:.2f}' if _number(x) else '—'
    eq=prediction.get('input_eq_design',{})
    body.append('<h3>左右差の重みと反復間の感度</h3>')
    table(['左右差の倍率','左右の方式','目標誤差 dB','最大左右差 dB'],[
        [x['balance_multiplier'],' / '.join(x['methods']),number(x['target_rms_db']),number(x['worst_lr_db'])]
        for x in eq.get('weight_sensitivity',[])])
    table(['地点','反復別の左右差改善 dB','目標改善下限 dB²','左右差改善下限 dB²'],[
        [x['position'],' / '.join(map(number,x['lr_improvement_db'])),number(x['min_target_reduction_db2']),
         number(x['min_lr_reduction_db2'])] for x in eq.get('repeat_sensitivity',{}).get('points',[])])
    for study in prediction.get('joint_studies',[]):
        for domain in study.get('domains',[]):
            body.append('<h3>クロスと時間差の共同予測 · '+escape(domain['mode'])+'</h3><p>'+escape(domain['reason'])+'</p>')
            choice=domain.get('selected')
            if not choice:
                continue
            body.append('<p>'+escape(str(choice['trial']['frequency_hz']))+' Hz · 低域の相対遅延 '+
                        escape(str(choice['relative_delay_samples']))+' 標本 · 低域ゲイン '+
                        number(choice['low_trim_db'])+' dB · '+('反転' if choice['low_polarity_multiplier']==-1 else '極性維持')+'</p>')
            def change(key,i):
                return number(choice['validation_before'][key][i])+' → '+number(choice['validation'][key][i])
            table(['低域の相対時間変動 ms','最悪経路の目標誤差改善 dB','左右差の最大変化 dB（正値は悪化）'],[
                [number(s['relative_time_ms']),number(s['worst_improvement_db']),number(s['worst_lr_change_db'])]
                for s in choice.get('time_sensitivity',[])])
            paths=[p+' / '+g for p in domain['positions'] for g in domain['groups']]
            table(['地点と経路','目標誤差 dB','位相差 RMS °','打ち消し dB'],[
                [name,change('target_rms_db',i),change('phase_rms_deg',i),change('cancellation_db',i)]
                for i,name in enumerate(paths)])
    for row in prediction.get('time_review',{}).get('rows',[]):
        body.append('<h3>共通時間基準 · '+escape(row['position']+' / '+row['side'])+'</h3>')
        if row.get('reason'):
            body.append('<p>'+escape(row['reason'])+'</p>')
            continue
        series=[('before','基準A','#126588','')]
        if row['corrected']:
            series.append(('predicted','入力EQ予測','#a43814',' stroke-dasharray="5 3"'))
        table(['応答','ピーク ms','初期反射 ms','先行 dB','低域後期 dB','群遅延 P10〜P90 ms'],[
            [label,number(m['peak_ms']),number(m['reflection_ms']),number(m['pre_energy_db']),
             number(m['late_low_energy_db']),number(m['delay_p10_ms'])+' 〜 '+number(m['delay_p90_ms'])]
            for key,label,_,_ in series for m in [row[key]]])
        body.append('<p>校正前のピーク包絡、共通最大値を1とする。実線は基準A、破線は入力EQ予測。</p>'
                    '<svg viewBox="0 0 830 165">')
        for ms in (-25,0,25,50):
            px=40+(ms+25)*10
            body.append(f'<path d="M{px} 15V138" stroke="#ccc"/><text x="{px}" y="160" text-anchor="middle">{ms} ms</text>')
        for key,_,color,dash in series:
            env=row['envelope']
            coords=' '.join(f'{40+i*env["step_ms"]*10:.2f},{138-122*v:.2f}' for i,v in enumerate(env[key]))
            body.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        body.append('</svg>')
        table(['応答','窓 ms','位相変化 RMS °','振幅変化 RMS dB'],[
            [label,w['window_ms'],number(w['phase_change_rms_deg']),number(w['magnitude_change_rms_db'])]
            for key,label,_,_ in series for w in row[key]['window_sensitivity']])
    return html.removesuffix('</html>')+''.join(body)+'</html>'
