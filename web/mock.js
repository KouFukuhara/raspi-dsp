'use strict';
const $ = id => document.getElementById(id);
async function api(path, body) {
    const response = await fetch(path, body === undefined ? {} : {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    return result;
}
function node(tag, text) {
    const item = document.createElement(tag);
    if (text !== undefined) item.textContent = text;
    return item;
}
async function refreshDevices() {
    $('devices-refresh').disabled = true;
    try {
        const result = await api('/api/devices');
        $('devices').replaceChildren();
        for (const device of result.devices) {
            const tr = node('tr');
            const identity = node('td');
            identity.append(node('strong', device.name), node('br'), node('code', device.address));
            const formats = device.formats.map(f => `${f.channels}ch / ${f.format} / ${f.rates} Hz`);
            const states = device.substreams.filter(s => s.state !== 'closed').map(s =>
                s.state + (s.rate ? ` · ${s.channels}ch / ${s.rate} Hz / ${s.format}` : ''));
            const closed = device.substreams.filter(s => s.state === 'closed').length;
            if (closed) states.push(`closed (${closed})`);
            tr.append(node('td', device.direction === 'playback' ? '出力' : '入力'), identity,
                node('td', formats.join('\n') || '未取得'),
                node('td', (states.join('\n') || '不明') + (device.device_node_visible ? '' : '\nPCMデバイス参照不可')));
            $('devices').append(tr);
        }
        $('devices-status').textContent = !result.available ? 'ALSA機器情報を取得できません' :
            `${result.devices.filter(d => d.direction === 'playback').length} 出力PCM / ${result.devices.filter(d => d.direction === 'capture').length} 入力PCM · ${new Date().toLocaleTimeString()} 更新`;
    } catch (error) {
        $('devices').replaceChildren();
        $('devices-status').textContent = '機器情報の取得失敗 · ' + error.message;
    } finally {
        $('devices-refresh').disabled = false;
    }
}
$('devices-refresh').onclick = refreshDevices;
refreshDevices();
function renderSource(state) {
    sourceLoaded = true;
    $('source').value = state.source;
    $('source-status').textContent = (state.source === 'airplay' ? 'AirPlay → ALSA Loopback' : 'RCA → HAT ADC') +
        ' · ' + state.capture_channels + 'ch入力 · 設定保存済み / 実機未適用';
    $('source-save').disabled = measurementRunning || sourceBusy || !sourceLoaded;
}
$('source-save').onclick = async () => {
    if (!confirm('入力音源を変更しますか？ 全出力をミュートした設定として保存します。')) return;
    sourceBusy = true;
    $('source-save').disabled = true;
    try {
        renderSource(await api('/api/source', {source: $('source').value, confirmed: true}));
    } catch (error) {
        $('source-status').textContent = error.message;
    } finally {
        sourceBusy = false;
        $('source-save').disabled = measurementRunning || !sourceLoaded;
    }
};
async function settings() {
    const cfg = await api('/api/settings');
    $('physical').textContent = cfg.physical_outputs;
    $('enabled').textContent = cfg.outputs.filter(row => row.enabled).length;
    $('outputs').replaceChildren();
    for (const row of cfg.outputs) {
        const tr = node('tr');
        const cell = value => { const td = node('td'); td.append(value); tr.append(td); };
        cell(String(row.physical_channel)); cell(row.model || '未設定');
        const enabled = node('input'); enabled.type = 'checkbox'; enabled.checked = row.enabled; cell(enabled);
        const fields = [0, 1].map(i => {
            const input = node('input'); input.type = 'number'; input.min = 1;
            input.max = cfg.sample_rate / 2 - 1;
            input.value = row.protection_hz?.[i] ?? ''; cell(input); return input;
        });
        cell('ミュート');
        const save = node('button', '保存');
        save.onclick = async () => {
            try {
                const values = fields.map(field => field.value === '' ? null : Number(field.value));
                await api('/api/settings', {id: row.id, enabled: enabled.checked,
                    protection_hz: values.every(v => v === null) ? null : values});
                await settings(); $('message').textContent = '保存しました';
            } catch (error) { $('message').textContent = error.message; }
        };
        cell(save); $('outputs').append(tr);
    }
}
function graph(report) {
    const canvas = $('chart'), ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const f = report.frequency_hz, min = Math.log(f[0]), max = Math.log(f.at(-1));
    const x = hz => 55 + (Math.log(hz)-min)/(max-min)*825;
    const y = db => 20+(15-db)/30*260;
    ctx.font = '13px system-ui'; ctx.fillStyle = '#abb9c8'; ctx.strokeStyle = '#394653';
    for (let db=-15; db<=15; db+=5) {
        ctx.beginPath(); ctx.moveTo(55,y(db)); ctx.lineTo(880,y(db)); ctx.stroke();
        ctx.fillText(db+' dB', 4,y(db)+4);
    }
    for (const hz of [200,500,1000,2000,5000]) {
        if (hz < f[0] || hz > f.at(-1)) continue;
        ctx.fillText(hz+' Hz',x(hz)-20,306);
    }
    for (const [key,color,dash] of [['before','#aab5c0',[]],['target','#86c9a0',[6,4]],
        ['after','#75bfff',[]],['predicted','#e4ae73',[2,4]]]) {
        ctx.strokeStyle=color; ctx.lineWidth=2; ctx.setLineDash(dash); ctx.beginPath();
        report[key].forEach((value,i) => i ? ctx.lineTo(x(f[i]),y(value)) : ctx.moveTo(x(f[i]),y(value)));
        ctx.stroke();
    }
    ctx.setLineDash([]); $('legend').hidden=false;
}
async function poll() {
    try {
        const state = await api('/api/status');
        const hardware = state.hardware_level;
        if (hardware) {
            const details = ['USB実機レベル試験', hardware.id];
            if (hardware.attempt) details.push(hardware.attempt + '回目');
            if (Number.isFinite(hardware.output_peak_dbfs)) details.push('出力 ' + hardware.output_peak_dbfs.toFixed(1) + ' dBFS');
            if (Number.isFinite(hardware.snr_db)) details.push('SNR ' + hardware.snr_db.toFixed(1) + ' / ' + hardware.target_snr_db + ' dB');
            details.push(hardware.passed === true ? '測定可能レベルに到達' : hardware.reason || (hardware.state === 'stopped' ? '停止' : '最終記録'));
            $('hardware-level-status').textContent = details.join(' · ');
        }
        if (measurementRunning !== state.running) {
            const wasRunning=measurementRunning;
            measurementRunning=state.running;renderFilters();
            if (wasRunning && !state.running) await reloadFilters();
        }
        $('start').disabled = state.running; $('stop').disabled = !state.running;
        $('source-save').disabled = state.running || sourceBusy || !sourceLoaded;
        $('status').textContent = state.running ? '模擬測定・解析中 · '+(state.stage || '準備') :
            state.failure?.reason || (state.exit_code === null ? '待機中' : state.exit_code === 0 ? '完了' : '中止または失敗');
        if (state.running && state.level) {
            const l = state.level;
            $('status').textContent += ` · ${l.attempt}回目 · 信号 ${l.input_dbfs.toFixed(1)} dBFS / 上限 ${l.max_input_dbfs.toFixed(1)} dBFS` +
                (Number.isFinite(l.snr_db) ? ` · SNR ${l.snr_db.toFixed(1)} / ${l.target_snr_db} dB` : '');
        }
        if (!state.report) {
            $('metrics').textContent = '';
            const canvas = $('chart');
            canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
            $('legend').hidden = true;
        }
        if (state.report) {
            const r=state.report;
            if(r.batch){
                const canvas=$('chart');canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);$('legend').hidden=true;
                const summary=node('p',`${r.outputs.length} / ${r.total_outputs} 出力完了 · 模擬結果`);
                const table=node('table'),head=node('tr');for(const h of ['出力','補正帯域','誤差 A → B','A/B/A2 判定'])head.append(node('th',h));
                const thead=node('thead');thead.append(head);table.append(thead);const tbody=node('tbody');
                for(const row of r.outputs){const tr=node('tr');for(const value of [`${row.name} (DAC ${row.physical_channel})`,row.correction_hz.join('–')+' Hz',row.before_db.toFixed(2)+' → '+row.after_db.toFixed(2)+' dB',row.accepted?'候補採用可能':'基準復元'])tr.append(node('td',value));tbody.append(tr);}table.append(tbody);
                const wrap=node('div');wrap.className='tablewrap';wrap.append(table);$('metrics').replaceChildren(summary,wrap);
            }else{
                $('metrics').textContent = (r.accepted ? '候補採用' : '基準復元') +
                    ' · 誤差 '+r.before_db.toFixed(2)+' → '+r.after_db.toFixed(2)+' dB'+(r.feedback?' · '+r.feedback.reason:'');
                graph(r);
            }
        }
    } catch (error) { $('message').textContent = error.message; }
    setTimeout(poll, 1000);
}
$('start').onclick = async () => {
    const all=$('output').value==='all';
    if (!confirm(all?'全有効出力を順番に模擬測定し、候補・比較結果を保存します。':'模擬測定を開始しますか？ 採用された候補は選択出力のPEQを更新します。実際の音は出ません。')) return;
    try { await api('/api/mock', {confirmed:true, output:$('output').value}); }
    catch(error) { $('message').textContent=error.message; }
};
$('stop').onclick = async () => {
    try { await api('/api/stop', {}); } catch(error) { $('message').textContent=error.message; }
};
api('/api/mock-outputs').then(outputs => {
    for (const row of outputs) {
        const item = node('option', row.name);
        item.value = row.id;
        $('output').append(item);
    }
    if(outputs.length){const all=node('option',`全有効出力（${outputs.length}ch）`);all.value='all';$('output').append(all);}
}).catch(error => $('message').textContent = error.message);
settings().catch(error => $('message').textContent=error.message);
poll();

const filterColors = ['#8abaff','#efb579','#c3a2ef','#84c8bb','#f3979f'];
let filterState = null, filterBusy = false, measurementRunning = false;
let sourceLoaded = false, sourceBusy = false;
api('/api/source').then(renderSource).catch(error => $('source-status').textContent = error.message);
function selectedFilterOutput() {
    return filterState?.outputs.find(row => row.id === $('filter-output').value);
}
function filterChart(canvas, frequencies, row, protection = false) {
    const ctx = canvas.getContext('2d'), W = canvas.width, H = canvas.height;
    ctx.clearRect(0,0,W,H);
    const left=55, right=W-20, top=20, bottom=H-35;
    const maxDb=2, minDb=protection ? -60 : -row.limits.max_total_cut_db-2;
    const x=f => left+(Math.log(f/frequencies[0])/Math.log(frequencies.at(-1)/frequencies[0]))*(right-left);
    const y=db => top+(maxDb-db)/(maxDb-minDb)*(bottom-top);
    ctx.fillStyle='#131d26'; ctx.fillRect(left,top,right-left,bottom-top);
    const [lo,hi] = row.limits.frequency_hz;
    ctx.fillStyle='#8cc9b113'; ctx.fillRect(x(lo),top,x(hi)-x(lo),bottom-top);
    ctx.font='13px system-ui'; ctx.strokeStyle='#344452'; ctx.fillStyle='#abb9c8'; ctx.lineWidth=1;
    for (const f of [20,50,100,200,500,1000,2000,5000,10000,20000]) {
        if (f < frequencies[0] || f > frequencies.at(-1)) continue;
        ctx.beginPath(); ctx.moveTo(x(f),top); ctx.lineTo(x(f),bottom); ctx.stroke();
        ctx.textAlign='center'; ctx.fillText(f>=1000 ? (f/1000)+'k' : f,x(f),bottom+19);
    }
    ctx.textAlign='right';
    const step = protection ? 10 : 2;
    for (let db=0;db>=minDb;db-=step) {
        ctx.beginPath(); ctx.moveTo(left,y(db)); ctx.lineTo(right,y(db)); ctx.stroke();
        ctx.fillText(db+' dB',left-8,y(db)+4);
    }
    ctx.save(); ctx.beginPath(); ctx.rect(left,top,right-left,bottom-top); ctx.clip();
    function curve(values,color,dash,width) {
        ctx.strokeStyle=color; ctx.setLineDash(dash); ctx.lineWidth=width; ctx.beginPath();
        values.forEach((v,i) => i ? ctx.lineTo(x(frequencies[i]),y(v)) : ctx.moveTo(x(frequencies[i]),y(v)));
        ctx.stroke(); ctx.setLineDash([]);
    }
    if (protection) {
        curve(row.protection,'#e5ad73',[7,5],2);
        curve(row.combined,'#8cc9b1',[],3);
    } else {
        row.individual.forEach((values,i) => curve(values,filterColors[i%filterColors.length],[5,4],2));
        curve(row.total,'#8cc9b1',[],3);
        row.filters.forEach((f,i) => {
            ctx.beginPath(); ctx.fillStyle=filterColors[i%filterColors.length];
            ctx.arc(x(f.frequency_hz),y(f.gain_db),6,0,2*Math.PI); ctx.fill();
        });
    }
    ctx.restore();
    ctx.fillStyle='#abb9c8'; ctx.textAlign='right'; ctx.fillText('Hz',right,bottom+32);
}
function renderFilters() {
    const row=selectedFilterOutput();
    if (!row) return;
    $('filter-summary').textContent = row.filters.length+' / '+row.limits.max_filters+
        ' PEQ · 補正帯域 '+row.limits.frequency_hz.join('–')+' Hz · 保護 '+row.protection_hz.join('–')+' Hz';
    filterChart($('eq-chart'), filterState.frequency_hz, row);
    filterChart($('protection-chart'), filterState.frequency_hz, row, true);
    const disabled=filterBusy || measurementRunning;
    $('filter-add').disabled=disabled || row.filters.length>=row.limits.max_filters;
    $('filter-output').disabled=filterBusy;
    $('filter-rows').replaceChildren();
    row.filters.forEach((filter,index) => {
        const tr=node('tr');
        const cell=value=>{const td=node('td');td.append(value);tr.append(td);};
        const title=node('span'), dot=node('span'); dot.className='filter-dot';
        dot.style.background=filterColors[index%filterColors.length];
        title.append(dot,'PK '+(index+1)); cell(title);
        function edit(key,value) {
            const next=row.filters.map(f=>({...f}));
            next[index][key]=value;
            saveFilters(row.id,next);
        }
        function field(key,step) {
            const input=node('input');input.type='number';input.step=step;
            input.min=row.limits[key][0];input.max=row.limits[key][1];
            input.value=filter[key];input.disabled=disabled;input.required=true;
            input.setAttribute('aria-label','PEQ '+(index+1)+' '+key);
            input.onchange=()=>{if(input.reportValidity())edit(key,Number(input.value));};
            return input;
        }
        cell(field('frequency_hz','0.1'));
        const gain=node('div');gain.className='gain-edit';
        const gainNumber=field('gain_db','0.1');
        const slider=node('input');slider.type='range';slider.min=row.limits.gain_db[0];
        slider.max=row.limits.gain_db[1];slider.step='0.1';slider.value=filter.gain_db;slider.disabled=disabled;
        slider.setAttribute('aria-label','PEQ '+(index+1)+' ゲイン');
        slider.oninput=()=>{gainNumber.value=slider.value;};
        slider.onchange=()=>edit('gain_db',Number(slider.value));
        gain.append(slider,gainNumber);cell(gain);
        cell(field('q','0.01'));
        const remove=node('button','削除');remove.className='secondary';remove.disabled=disabled;
        remove.onclick=()=>saveFilters(row.id,row.filters.filter((_,i)=>i!==index));
        cell(remove);$('filter-rows').append(tr);
    });
    if (!row.filters.length) {
        const tr=node('tr'), td=node('td','補正PEQなし · 保護フィルター適用中');
        td.colSpan=5;tr.append(td);$('filter-rows').append(tr);
    }
}
function setFilterState(state) {
    const previous=$('filter-output').value;
    filterState=state;
    $('filter-output').replaceChildren();
    for (const row of state.outputs) {
        const option=node('option',row.name);option.value=row.id;$('filter-output').append(option);
    }
    if (state.outputs.some(row=>row.id===previous)) $('filter-output').value=previous;
    renderFilters();
}
async function reloadFilters() {
    try {setFilterState(await api('/api/filters'));$('filter-status').textContent='同期済み';}
    catch(error){$('filter-status').textContent=error.message;}
}
async function saveFilters(output,filters) {
    if(filterBusy || measurementRunning) return;
    filterBusy=true;renderFilters();$('filter-status').textContent='反映中…';
    try {
        const state=await api('/api/filters',{output,filters,revision:filterState.revision});
        setFilterState(state);$('filter-status').textContent='模擬DSPに反映・保存済み';
    } catch(error) {
        const message=error.message;
        await reloadFilters();$('filter-status').textContent=message;
    } finally {filterBusy=false;renderFilters();}
}
$('filter-output').onchange=renderFilters;
$('filter-reload').onclick=reloadFilters;
$('filter-add').onclick=()=>{
    const row=selectedFilterOutput();if(!row)return;
    const [lo,hi]=row.limits.frequency_hz;
    const frequency=Math.round(Math.sqrt(lo*hi)*10)/10;
    saveFilters(row.id,[...row.filters,{type:'PK',frequency_hz:frequency,gain_db:0,q:row.limits.q[0]}]);
};
reloadFilters();

let draggedFilter = null;
const eqCanvas = $('eq-chart');
function chartCoordinates(event) {
    const rect=eqCanvas.getBoundingClientRect();
    return {x:(event.clientX-rect.left)*eqCanvas.width/rect.width,
            y:(event.clientY-rect.top)*eqCanvas.height/rect.height};
}
function dragGeometry(row) {
    const frequencies=filterState.frequency_hz;
    const minDb=-row.limits.max_total_cut_db-2;
    const span=Math.log(frequencies.at(-1)/frequencies[0]);
    return {
        x:hz=>55+Math.log(hz/frequencies[0])/span*(eqCanvas.width-75),
        y:db=>20+(2-db)/(2-minDb)*(eqCanvas.height-55),
        frequency:x=>frequencies[0]*Math.exp((x-55)/(eqCanvas.width-75)*span),
        gain:y=>2-(y-20)/(eqCanvas.height-55)*(2-minDb)
    };
}
eqCanvas.addEventListener('pointerdown',event=>{
    const row=selectedFilterOutput();
    if(!row || filterBusy || measurementRunning)return;
    const point=chartCoordinates(event), geometry=dragGeometry(row);
    const index=row.filters.findIndex(f=>Math.hypot(geometry.x(f.frequency_hz)-point.x,
                                                      geometry.y(f.gain_db)-point.y)<16);
    if(index<0)return;
    event.preventDefault();eqCanvas.setPointerCapture(event.pointerId);
    draggedFilter={index,output:row.id,filters:row.filters.map(f=>({...f}))};
});
eqCanvas.addEventListener('pointermove',event=>{
    if(!draggedFilter)return;
    const row=selectedFilterOutput(),point=chartCoordinates(event),geometry=dragGeometry(row);
    const fit=(value,bounds)=>Math.round(Math.max(bounds[0],Math.min(bounds[1],value))*10)/10;
    const f=draggedFilter.filters[draggedFilter.index];
    f.frequency_hz=fit(geometry.frequency(point.x),row.limits.frequency_hz);
    f.gain_db=fit(geometry.gain(point.y),row.limits.gain_db);
    filterChart(eqCanvas,filterState.frequency_hz,row);
    const ctx=eqCanvas.getContext('2d');
    ctx.beginPath();ctx.fillStyle=filterColors[draggedFilter.index%filterColors.length];
    ctx.arc(geometry.x(f.frequency_hz),geometry.y(f.gain_db),9,0,Math.PI*2);ctx.fill();
    $('filter-status').textContent=f.frequency_hz+' Hz / '+f.gain_db+' dB';
});
eqCanvas.addEventListener('pointerup',()=>{
    if(!draggedFilter)return;
    const draft=draggedFilter;draggedFilter=null;
    saveFilters(draft.output,draft.filters);
});
eqCanvas.addEventListener('pointercancel',()=>{draggedFilter=null;renderFilters();});
