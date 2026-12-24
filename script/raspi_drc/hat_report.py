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
        if row.get('frequency_hz'):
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
