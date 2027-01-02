'use strict';
const $ = id => document.getElementById(id) || document.getElementById('legacy-controls')?.content.getElementById(id);
function node(tag, text) { const element = document.createElement(tag); if (text !== undefined) element.textContent=text; return element; }
function showView(){
    const target=document.getElementById(location.hash.slice(1));
    const view=target?.closest('.view')||$('playback');
    for(const page of document.querySelectorAll('.view'))page.hidden=page!==view;
    for(const link of document.querySelectorAll('.mast nav a')){
        if(link.hash==='#'+view.id)link.setAttribute('aria-current','page');
        else link.removeAttribute('aria-current');
    }
    if(target?.tagName==='DETAILS')target.open=true;
    if(target&&target!==view&&view.contains(target))target.scrollIntoView();
    else window.scrollTo(0,0);
}
window.addEventListener('hashchange',showView);
showView();
function hatAlert(message){
    $('hat-alert').textContent=message;
    $('hat-alert').hidden=!message;
}
async function api(path, body, timeout=5000) {
    const options = body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};
    const response = await fetch(path, {...options, signal:AbortSignal.timeout(timeout)});
    const data = await response.json(); if(!response.ok){const error=new Error(data.error || '通信エラー');error.status=response.status;throw error;} return data;
}
let settings=null, busy=false, starting=false, heartbeatBusy=false, token=sessionStorage.getItem('raspi-measurement-token'), reportId=null;
let latestCandidate=null, importedFilterProfile=null, profileBusy=false, lastLiveConfiguration=null, preparedTrial=null, currentTrial=null;
let candidateOptions=[], targetOptionsKey=null, targetSelecting=false;
let targetEditor=null, targetDraft=[], targetDirty=false, targetEditorBusy=false, targetDrag=null, targetInputs=[], preferredTarget=null;
let manualProfile=null, manualDraft=null, manualDirty=false;
let measurementHistory=null, latestMeasurementStatus=null, overviewKey=null;
let sourceState=null, sourceBusy=false;
let hatStarting=false, hatRunning=false, hatOfflineBusy=false;
let hatConfig=null, hatSettingsBusy=false, usbReady=false, liveState=null, hatPending=null;
function isHatDevice(device){
    return /raspiaudio|sndrpihifiberry/i.test(device.address+' '+device.name+' '+device.pcm_name);
}
function renderHatDevices(result){
    const candidates=result.devices.filter(isHatDevice);
    const adc=candidates.filter(d=>d.direction==='capture'&&d.device_node_visible);
    const dac=candidates.filter(d=>d.direction==='playback'&&d.device_node_visible);
    const mic=result.devices.some(d=>d.direction==='capture'&&d.device_node_visible&&/umik/i.test(d.name));
    const detected=adc.length&&dac.length;
    const running=devices=>devices.some(d=>d.substreams.some(s=>s.state==='RUNNING'&&s.channels==='8'&&s.format==='S32_LE'&&parseInt(s.rate,10)===48000));
    const adcRunning=running(adc),dacRunning=running(dac);
    const duplex=adcRunning&&dacRunning;
    $('hat-adc').textContent=adcRunning?'8ch 稼働中':adc.length?'検出':'未検出';
    $('hat-dac').textContent=dacRunning?'8ch 稼働中':dac.length?'検出':'未検出';
    $('hat-mic').textContent=mic?'検出':'未検出';
    $('hat-badge').textContent=!result.available?'取得不可':duplex?'8×8 同時稼働中':detected?'入出力を検出':'8×8 入出力未確認';
    $('hat-badge').className='filter-state-badge '+(duplex?'active':detected?'candidate':'pending');
    $('hat-guide').textContent=!result.available?'ALSA情報を取得できません。再検出してください。':duplex?
        'ADC・DACとも8ch / 48 kHz / S32_LEで稼働中です。配線・スピーカー保護設定を確認してください。':detected?
        'ALSAに候補機器があります。8ch・48 kHz・S32_LEの対応、物理ch順、同時入出力は実機検証が必要です。':
        'RASPIAUDIOの入出力が揃っていません。HATの接続とドライバーを確認し、接続機器を再検出してください。';
}
function updateHatControls(){
    const disabled=hatSettingsBusy||busy||starting||profileBusy||sourceBusy||hatRunning||hatStarting||hatPending||needsRestore();
    $('hat-settings-refresh').disabled=disabled;
    $('hat-outputs').querySelectorAll('input,select,button').forEach(control=>{control.disabled=disabled||control.dataset.reserved==='true';});
}
function renderHatSummary(){
    const enabled=hatConfig.outputs.filter(row=>row.enabled);
    $('hat-physical').textContent=hatConfig.physical_inputs+' IN / '+hatConfig.physical_outputs+' OUT';
    $('hat-enabled').textContent=enabled.length+' / '+hatConfig.physical_outputs+' ch';
    $('hat-protected').textContent=enabled.filter(row=>row.protection_hz&&row.order).length+' / '+enabled.length+' ch';
    $('hat-input-map').textContent='RCA入力L/R割当（設定） · '+(hatConfig.input_channels?.join(' / ')||'未設定');
    renderHatTopology();
}
let slotEntries=null, slotLoading=false, slotCheckedAt=0;
function showActiveSlot(s){
    const status=$('active-slot');
    if(!status)return;
    const app=s?.filter_application;
    const active=s?.available&&s.state==='Running'&&app?.id&&s.configuration_hash;
    const current=active&&Object.entries(slotEntries||{}).find(([,entry])=>
        entry?.id===app.id&&entry.configuration_hash===s.configuration_hash);
    let label=!s?.available?'DSP未接続':s.state!=='Running'?'DSP確認中':
        !slotEntries?'スロット確認中':'スロット外の構成';
    if(current)label='適用中　スロット '+current[0]+' · '+current[1].name;
    if(s?.available&&s.muted)label+='　｜　ミュート中';
    if(status.textContent!==label)status.textContent=label;
    status.classList.toggle('matched',Boolean(current));
    for(const button of $('hat-slots').querySelectorAll('button')){
        const selected=Boolean(current&&current[0]===button.dataset.slot);
        button.setAttribute('aria-pressed',String(selected));
        const text=(selected?'✓ 適用中　':'')+button.dataset.caption;
        if(button.textContent!==text)button.textContent=text;
    }
    $('slot-guide').textContent=!s?.available?'接続を確認しています。':
        !s.muted?'切り替えるには先に「即時ミュート」を押してください。':
        hatPending?'比較・履歴で試聴中の候補を採用または復元してください。':
        busy||hatRunning?'実行中の処理が終わるまで切り替えできません。':'';
    if(!slotLoading&&Date.now()-slotCheckedAt>15000)refreshSlots();
}
// The cabin trace is bound to the saved DSP hash. Never sum electrical dB curves to infer it.
function playbackSvg(chart, electrical=false){
    const escape=value=>String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
    const title=electrical?'出力別 ｜ DSPの周波数特性':'運転席中央 ｜ 補正前後の合成特性';
    const colors=electrical?['#008388','#234eaa','#c75415','#853cb2','#4d7920','#9e344f','#17566a','#675339']:['#d05b16','#007f86','#4d667d','#875ac3'];
    const rows=chart.series, f=chart.frequency_hz;
    const top=114+38*Math.ceil(rows.length/4),bottom=top+480;
    const values=(chart.axisRows||rows).flatMap(row=>row.db.filter(Number.isFinite));
    const min=electrical?-60:Math.min(-15,5*Math.floor(Math.min(...values)/5));
    const max=Math.max(10,5*Math.ceil(Math.max(...values)/5));
    const low=electrical?20:30, high=20000;
    const x=hz=>95+1240*Math.log(hz/low)/Math.log(high/low);
    const y=v=>top+480*(max-v)/(max-min);
    let svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1400 '+(bottom+85)+'" role="img" aria-label="'+title+'" font-family="sans-serif" fill="#18334b">';
    const text=(a,b,label,size=19,anchor='start',weight=400)=>{svg+='<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'" font-size="'+size+'" font-weight="'+weight+'">'+escape(label)+'</text>';};
    const line=(d,color,width=1,dash='none')=>{svg+='<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'" stroke-linejoin="round"/>';};
    svg+='<rect width="100%" height="100%" fill="#f5f8fb"/>';
    text(46,56,title,35,'start',700);
    text(1335,55,electrical?'ゲイン（dB）':'相対レベル（dB）',20,'end');
    svg+='<rect x="95" y="'+top+'" width="1240" height="480" fill="white"/>';
    for(let v=min;v<=max;v+=electrical?10:5){
        line('M95 '+y(v)+'h1240',v===0?'#a5b4c3':'#dce5ed');text(80,y(v)+6,v,18,'end');
    }
    for(const hz of [20,30,50,80,100,150,200,300,500,800,1000,2000,3000,5000,8000,10000,20000]){
        if(hz<low)continue;
        line('M'+x(hz)+' '+top+'v480','#dce5ed');
        text(x(hz),bottom+31,hz<1000?hz:hz/1000+'k',18,'middle');
    }
    text(715,bottom+66,'周波数（Hz）',18,'middle');
    const paths=[];
    rows.forEach((row,i)=>{
        const style=!electrical&&row.label==='目標カーブ'?2:i;
        const col=colors[style%colors.length],dash=electrical?(i%2?'10 5':'none'):['none','none','10 6','6 5'][style];
        const a=50+330*(i%4),b=104+38*Math.floor(i/4);
        line('M'+a+' '+b+'h46',col,4,dash);text(a+58,b+7,row.label,20);
        let d='',prev=0;
        row.db.forEach((v,k)=>{
            const hz=f[k];
            if(!Number.isFinite(v)||!(hz>=low&&hz<=high)||v<min){prev=0;return;}
            d+=(prev&&hz/prev<1.011?'L':'M')+x(hz).toFixed(2)+' '+y(v).toFixed(2);
            prev=hz;
        });
        paths.push(()=>line(d,col,!electrical&&i===1?3.6:3,dash));
    });
    if(!electrical&&paths.length>1)paths.push(paths.splice(1,1)[0]);
    paths.forEach(draw=>draw());
    return svg+'</svg>';
}
// Response plots are read-only. Each point is from a valid bin, never a filled gap.
function correctionView(panel, acoustic, eq, frequencies, compare=false){
    const root=node('div'); root.className='correction-view';
    const controls=node('div'); controls.className='cv-tools';
    const chart=node('div');chart.className='cv-chart';
    const buttons=node('div');buttons.className='cv-options';
    const select=node('select');select.setAttribute('aria-label','表示する経路');
    const readout=node('output'),legend=node('div'),note=node('small');
    const slider=node('input');slider.type='range';slider.min='0';slider.step='1';
    slider.setAttribute('aria-label','有効な周波数を選択');
    const bands=node('div');bands.className='cv-bands';
    controls.append(buttons,select);
    root.append(node('h3',compare?'現行と見送り案の比較':'補正効果を見る'),controls,legend,chart,slider,readout,bands,note);
    panel.append(root);
    const groups=acoustic?.groups||[],tabs=[];
    let mode='',wanted=1000;
    const db=v=>(v>0?'+':'')+v.toFixed(compare?3:2)+' dB';
    function tab(id,text){
        const b=node('button',text);b.type='button';
        b.onclick=()=>{
            if((mode==='eq')!==(id==='eq')||!mode){
                select.replaceChildren();
                (id==='eq'?eq:groups).forEach((g,i)=>{
                    const option=node('option',id==='eq'?'IN '+g.input+' → OUT '+g.output:g.label);
                    option.value=String(i);select.append(option);
                });
                select.value=id==='eq'?'0':'2';
            }
            mode=id;
            tabs.forEach(t=>t.setAttribute('aria-pressed',String(t===b)));
            draw();
        };
        tabs.push(b);buttons.append(b);
    }
    function draw(){
        const electrical=mode==='eq',overlay=mode==='overlay';
        const f=electrical?frequencies:acoustic.frequency_hz;
        const g=(electrical?eq:groups)[Number(select.value)];
        const diff=electrical?g.db:g.after.map((v,i)=>Number.isFinite(v)&&Number.isFinite(g.before[i])?v-g.before[i]:null);
        const valid=diff.map((v,i)=>Number.isFinite(v)?i:-1).filter(i=>i>=0);
        chart.replaceChildren();bands.replaceChildren();slider.hidden=!valid.length;
        if(!valid.length){legend.textContent='有効点なし';note.textContent=readout.textContent='';return;}
        const a=compare?'現行予測':'補正前実測',b=compare?'見送り案予測':'補正後予測';
        legend.textContent=overlay?'┄ '+a+'　　 ━ '+b:electrical?'入力と出力のEQ・FIR合算（dB）':b+' − '+a+'（dB）';
        note.textContent=electrical?'保護・クロス・主音量を除くフィルター単体の計算値です。車内の音圧とは異なります。':
            '運転席中央の保存測定2反復のdB平均。保護と基準クロスを含みます。空白は評価対象外です。帯域ごとの数字は有効点の平均変化です。';
        const lo=electrical?20:75,hi=electrical?20000:4200;
        const levels=overlay?[...g.before,...g.after].filter(Number.isFinite):valid.map(i=>diff[i]);
        const step=overlay?5:compare ? .05 : electrical ? 3 : 4;
        const max=Math.max(0,Math.ceil(Math.max(...levels)/step)*step);
        const min=Math.min(-step,Math.floor(Math.min(...levels)/step)*step);
        const x=v=>58+800*Math.log(v/lo)/Math.log(hi/lo),y=v=>20+260*(max-v)/(max-min);
        const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
        svg.setAttribute('viewBox','0 0 890 324');svg.setAttribute('role','img');
        svg.setAttribute('aria-label',legend.textContent+' · '+select.selectedOptions[0].textContent);
        const add=(tag,attrs,txt)=>{
            const el=document.createElementNS(svg.namespaceURI,tag);
            for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
            if(txt!==undefined)el.textContent=txt;
            svg.append(el);return el;
        };
        const line=(x1,y1,x2,y2,c)=>add('line',{x1,y1,x2,y2,stroke:c});
        for(let j=0;j<=8;j++){
            const v=min+(max-min)*j/8;
            line(58,y(v),858,y(v),'#dfe8eb');
            add('text',{x:48,y:y(v)+5,'text-anchor':'end'},Number(v.toFixed(2)));
        }
        for(const hz of [20,40,80,100,150,200,300,500,750,1000,1500,2000,3000,4000,8000,16000,20000]){
            if(hz<lo||hz>hi||electrical&&[100,150,750,1500,3000,16000].includes(hz))continue;
            line(x(hz),20,x(hz),280,'#e1e9ed');
            add('text',{x:x(hz),y:304,'text-anchor':'middle'},hz<1000?hz:hz/1000+'k');
        }
        add('text',{x:8,y:15},'dB');add('text',{x:856,y:321},'Hz');
        line(58,y(0),858,y(0),'#678294');
        function trace(row,color,dash){
            let path='',prev=-2;
            for(const i of valid){
                const xx=x(f[i]),yy=y(row[i]);
                if(f[i]<lo||f[i]>hi)continue;
                path+=(prev===i-1?'L':'M')+xx.toFixed(2)+' '+yy.toFixed(2);
                if(prev!==i-1&&!Number.isFinite(diff[i+1]))add('circle',{cx:xx,cy:yy,r:2,fill:color});
                prev=i;
            }
            add('path',{d:path,fill:'none',stroke:color,'stroke-width':2.7,'stroke-dasharray':dash});
        }
        if(overlay)trace(g.before,'#ac4a16','7 4');
        trace(overlay?g.after:diff,'#00746f','none');
        const cursor=line(0,20,0,280,'#173954');
        const dot=add('circle',{r:5,fill:'#173954',stroke:'white','stroke-width':2});
        chart.append(svg);
        function point(n){
            const i=valid[n];wanted=f[i];slider.value=String(n);
            cursor.setAttribute('x1',x(wanted));cursor.setAttribute('x2',x(wanted));
            dot.setAttribute('cx',x(wanted));dot.setAttribute('cy',y(overlay?g.after[i]:diff[i]));
            readout.textContent=wanted.toFixed(1)+' Hz　'+(electrical?'':db(g.before[i])+' → '+db(g.after[i])+'　差 ')+db(diff[i]);
            slider.setAttribute('aria-valuetext',readout.textContent);
        }
        const nearest=hz=>valid.reduce((a,i,n)=>Math.abs(f[i]-hz)<Math.abs(f[valid[a]]-hz)?n:a,0);
        slider.max=String(valid.length-1);slider.oninput=()=>point(Number(slider.value));point(nearest(wanted));
        svg.onpointerdown=e=>{
            const box=svg.getBoundingClientRect();
            point(nearest(lo*(hi/lo)**(((e.clientX-box.left)*890/box.width-58)/800)));
        };
        const edges=electrical?[20,80,250,500,2000,8000,20001]:[75,135,350,750,1300,2000,4200];
        edges.slice(1).forEach((end,n)=>{
            const start=edges[n],idx=valid.filter(i=>f[i]>=start&&f[i]<end);
            const card=node('button');card.type='button';card.disabled=!idx.length;
            card.append(node('small',start+'–'+Math.min(end,20000)+' Hz'),
                node('b',idx.length?db(idx.reduce((sum,i)=>sum+diff[i],0)/idx.length):'—'),node('small',idx.length+' 点'));
            card.onclick=()=>point(valid.indexOf(idx[Math.floor(idx.length/2)]));
            bands.append(card);
        });
    }
    if(groups.length===3){tab(compare?'delta':'overlay',compare?'変化量':'補正前後');tab(compare?'overlay':'delta',compare?'重ねて表示':'変化量');}
    if(eq?.length)tab('eq','出力別の補正量');
    select.onchange=draw;
    tabs[0]?.click();
}
let responseHash='',responseRequest=0;
async function renderActiveResponse(live){
    const panel=$('hat-active-response');
    const hash=live?.available&&live.state==='Running'&&live.output_routes?.some(row=>!row.muted)
        &&['adopted','registered_individual','candidate','provisional','protected'].includes(live.filter_application?.mode)
        ?live.configuration_hash:'';
    if(!panel||responseHash===hash)return;
    responseHash=hash;
    const request=++responseRequest;
    panel.replaceChildren();panel.hidden=!hash;
    if(!hash)return;
    panel.append(node('small','適用中の周波数特性を確認しています…'));
    try{
        const data=await api('/api/hat/response?hash='+encodeURIComponent(hash),undefined,12000);
        if(request!==responseRequest)return;
        if(data.configuration_hash!==hash)throw new Error('DSP構成が変わりました');
        const add=(parent,chart,electrical)=>{
            const box=node('div');box.className='playback-plot';
            box.append(new DOMParser().parseFromString(playbackSvg(chart,electrical),'image/svg+xml').documentElement);
            parent.append(box,node('small',chart.note));
        };
        panel.replaceChildren();
        const cabin=data.cabin?.configuration_hash===hash;
        const chart=cabin?data.cabin:null;
        const eq=data.correction?.length?data.correction:chart?.correction;
        if(chart?.groups||eq?.length)correctionView(panel,chart,eq,data.correction?.length?data.frequency_hz:chart.frequency_hz);
        if(cabin&&!chart.groups)add(panel,data.cabin,false);
        const holder=cabin||eq?.length?node('details'):panel;
        if(holder!==panel){holder.append(node('summary','出力別の電気応答を見る'));panel.append(holder);}
        add(holder,{frequency_hz:data.frequency_hz,series:data.paths.map(p=>({label:'IN '+p.input+' → OUT '+p.output,db:p.db})),
            note:'稼働中のDSP設定から計算した電気応答。保護・帯域分割を含み、主音量とリミッターの動作は含みません。'},true);
    }catch(e){
        if(request!==responseRequest)return;
        const retry=node('button','再読込');
        retry.onclick=()=>{responseHash='';renderActiveResponse(liveState);};
        panel.replaceChildren(node('small','周波数特性を取得できませんでした。'),retry);
    }
}
let playbackReportKey='', playbackRequest=0;
async function renderPlaybackReport(live){
    const panel=$('hat-playback-report');
    if(!panel)return;
    const {mode,id}=live?.filter_application||{};
    const hash=live?.configuration_hash;
    const key=live?.available&&live.state==='Running'&&id&&hash&&
        ['adopted','registered_individual','candidate','provisional'].includes(mode)?id+':'+hash:'';
    if(playbackReportKey===key)return;
    playbackReportKey=key;
    const request=++playbackRequest;
    panel.replaceChildren();
    panel.hidden=!key;
    if(!key)return;
    panel.append(node('small','適用中の設定を照合しています…'));
    try{
        const {report,manifest}=await api('/api/hat/report?id='+encodeURIComponent(id),undefined,12000);
        if(request!==playbackRequest)return;
        if(report?.configuration_hash!==hash||!manifest){
            panel.replaceChildren(node('small','適用中の構成に一致するレポートがありません。'));return;
        }
        const p=report.playback_prediction;
        const bands=filters=>(filters||[]).map(b=>b.frequency_hz+' Hz / '+b.gain_db+' dB / Q '+b.q).join('、');
        const summary=node('div');summary.className='hat-filter-channels';
        const card=(title,lines)=>{
            const box=node('div');box.className='hat-filter-channel';
            box.append(node('strong',title));
            for(const line of lines.filter(Boolean))box.append(node('small',line));
            summary.append(box);
        };
        for(const [side,label] of [['left','左'],['right','右']]){
            const eq=manifest.input_eq?.[side];
            if(eq)card(label+'入力 · 分岐前',[eq.fir?.length?'FIR '+eq.fir.length+' tap':'',
                eq.peq?.length?'PEQ '+bands(eq.peq):'',report.bass_change_db?
                '低音調整  95 Hz / '+report.bass_change_db['95'].toFixed(1)+' dB':'']);
        }
        for(const r of manifest.outputs.filter(r=>!r.muted)){
            const ap=r.allpass_hz??report.door_allpass_hz?.[r.id], delay=r.delay_samples||0;
            const speaker=hatConfig?.outputs?.find(o=>o.id===r.id);
            card('OUT '+r.physical_channel+' · '+(speaker?.name||r.id),[
                (r.crossover||[]).map(c=>c.frequency_hz+' Hz '+(c.type==='highpass'?'HPF':'LPF')+' · '+
                    (c.family==='linkwitz_riley'?'LR':c.family+' ')+c.order).join(' / '),
                r.peq?.length?'PEQ '+bands(r.peq):'',
                r.fir_taps?'FIR '+r.fir_taps+' tap':'',
                ap?'オールパス '+ap+' Hz / Q '+(r.allpass_q??report.door_allpass_q):'',
                '遅延 '+delay+' sample · '+(delay*1000/live.sample_rate).toFixed(4)+' ms',
                '保護 '+r.protection_hz.join('–')+' Hz · 上限 '+r.cap_dbfs+' dBFS']);
        }
        panel.replaceChildren();
        if(p){
            const values=[p.before,p.predicted_after,p.after,p.target].flat().filter(Number.isFinite);
            const bounds=[Math.floor(Math.min(...values)/5)*5,Math.ceil(Math.max(...values)/5)*5];
            panel.append(hatResponseChart([p],bounds,true));
        }
        panel.append(node('h3','適用中の設定 · '+live.sample_rate/1000+' kHz'),summary);
        if(p)panel.append(node('small','遅延欄は出力別の設定値です。FIRの処理遅延は含みません。位相・群遅延の補正効果は未実測です。'));
    }catch(e){
        if(request!==playbackRequest)return;
        const retry=node('button','再読込');
        retry.onclick=()=>{playbackReportKey='';renderPlaybackReport(liveState);};
        panel.replaceChildren(node('small','設定の読み込みに失敗しました。'),retry);
    }
}
function renderHatFilterApplication(s){
    showActiveSlot(s);
    renderActiveResponse(s);
    renderPlaybackReport(s);
    const root=$('hat-filter-application-channels');root.replaceChildren();
    const mode=s?.filter_application?.mode;
    const registered=mode==='registered_individual'&&hatResultState?.saved?.id===s?.filter_application?.id;
    const manual=registered&&hatResultState?.saved?.manual_design===true;
    const parallel=$('hat-comparison-status');
    parallel.hidden=!s?.comparison_inputs?.length;
    parallel.textContent=parallel.hidden?'':'IN '+s.comparison_inputs.join('・')+' は常時、帯域分割と保護のみで再生します。両入力の音が重なるため、比較時は片方の音源を停止してください。';
    const labels={provisional:'暫定フィルター適用済み',registered_individual:manual?'常用登録済み（手動・仮想設計）':registered?'常用登録済み（個別検証）':'常用登録済み',candidate:'検証候補適用済み',adopted:'正式採用済み',protected:'保護フィルター適用済み'};
    const badge=$('hat-filter-application-badge');
    badge.textContent=!s?.available?'DSP未接続':(labels[mode]||(s.applied_filters?.length?'構成照合未確認':'補正未適用'));
    badge.className='filter-state-badge '+(['provisional','registered_individual','candidate'].includes(mode)?'candidate':mode==='adopted'||mode==='protected'?'active':'pending');
    $('hat-filter-application-guide').textContent=!s?.available?'DSPの稼働状態を取得できません。':
        (s.muted?'出力はミュート中。':'音声出力中。')+(mode==='provisional'?' 個別実測合格・合成応答未確認。試聴後は復元できます。':manual?' 手動登録した設定です。':registered?' 個別実測合格・合成応答未確認。常用起動設定に保存済み。':mode==='adopted'?' 起動設定に保存済み。':'');
    for(const row of s?.output_details||[]){
        if(row.muted)continue;
        const speaker=hatConfig?.outputs?.find(item=>item.physical_channel===row.physical_channel);
        const card=node('div');card.className='hat-filter-channel';
        card.append(node('strong','OUT '+row.physical_channel),node('small',speaker?.name||row.id));
        const peq=row.peq?.length||0;
        const types=node('div');types.className='hat-filter-types';
        for(const [text,enabled] of [['PEQ '+peq+'本',peq>0],...(row.fir_taps?[['出力FIR '+row.fir_taps+'tap',true]]:[]),['保護',true]]){
            const tag=node('span',text);tag.className='filter-state-badge '+(enabled?'active':'pending');types.append(tag);
        }
        card.append(types);
        const details=[];
        if(Number.isFinite(row.delay_samples)&&s.sample_rate)details.push((row.delay_samples*1000/s.sample_rate).toFixed(2)+' ms');
        if(row.protection_hz)details.push(row.protection_hz.join('–')+' Hz');
        if(details.length)card.append(node('small',details.join(' · ')));
        root.append(card);
    }
}
function renderHatTopology(){
    renderHatFilterApplication(liveState);
    if(!hatConfig)return;
    const root=$('hat-routing-diagram');root.replaceChildren();
    const outputs=hatConfig.outputs.filter(r=>r.enabled);
    const live=liveState;
    const routes=live?.available?live.output_routes:null;
    const active=routes?.filter(r=>!r.muted).length;
    $('hat-routing-status').textContent=(live?.active_input_channels?.length||2)+'入力 → '+outputs.length+'出力 / '+(active==null?'実稼働未確認':'実稼働 '+active+'出力');
    const actualSource=live?.available?(live.capture===hatConfig.airplay_capture_device?'AirPlay':live.capture===hatConfig.hat_workflow?.playback_device?'RCA':live.capture):'取得不可';
    const summary=node('p','実際の入力 '+actualSource+' · '+(live?.available?(live.muted?'メインミュート中':live.state):'DSP未接続'));
    summary.className='hat-routing-live';root.append(summary);
    const lanes=node('div');lanes.className='hat-route-lanes';
    for(const side of [0,1,2]){
        const rows=outputs.filter(r=>{const route=r.route||[0,0];return side===2?Boolean(route[0]&&route[1])||!route.some(Boolean):Boolean(route[side]&&!route[1-side]);});
        if(side===2&&!rows.length)continue;
        const lane=node('div');lane.className='hat-route-lane';
        const source=node('div');source.className='hat-route-source';
        const label=side===2?'L / R ミックス':(side===0?'左入力 L':'右入力 R');
        source.append(node('strong',label),node('small',side===2?'設定ルーティング':'設定 · '+(hatConfig.source==='airplay'?'AirPlay '+(side===0?'L':'R'):'RCA IN'+(hatConfig.input_channels?.[side]??'未設定'))));
        lane.append(source);
        const cards=node('div');cards.className='hat-route-outputs';
        for(const row of rows){
            const card=node('div');card.className='hat-route-output';
            const path=routes?.find(item=>item.channel===row.physical_channel);
            const details=live?.output_details?.find(item=>item.physical_channel===row.physical_channel);
            const filters=live?.applied_filters?.filter(item=>item.channels.includes(row.physical_channel))||[];
            const header=node('div');header.className='hat-route-output-heading';
            const status=node('span',path?(path.muted?'ゼロ出力':live.muted?'ミュート中':live.state==='Running'?'稼働':'停止'):'未確認');
            status.className='filter-state-badge '+(path&&!path.muted&&!live.muted&&live.state==='Running'?'active':'pending');
            header.append(node('strong','OUT '+row.physical_channel+' · '+row.name),status);
            card.append(header,node('small',row.model||'機種未設定'));
            const lines=node('dl');lines.className='hat-route-parameters';
            function field(name,value){lines.append(node('dt',name),node('dd',value));}
            field('設定入力',(row.route||[]).map((gain,i)=>gain?(i===0?'L':'R')+' × '+gain:null).filter(Boolean).join(' / ')||'割当なし');
            field('実際の入力',path?(path.muted?'ゼロ出力':path.sources.filter(source=>!source.mute&&(source.scale!=='linear'||source.gain!==0)).map(source=>'IN '+(source.channel+1)+(source.comparison?'（補正なし）':'')+' · '+(source.inverted?'反転 · ':'')+source.gain+(source.scale==='linear'?' 倍':' dB')).join(' / ')):'未確認');
            field('再生レンジ（設定）',row.protection_hz?row.protection_hz.join('〜')+' Hz':'未設定');
            field('保護設定',row.order?row.order+'次 / '+row.order*6+' dB/oct':'未設定');
            field('測定レンジ',row.measurement_hz?row.measurement_hz.join('〜')+' Hz':'未設定');
            field('補正レンジ',row.correction_hz?row.correction_hz.join('〜')+' Hz':'未設定');
            field('測定時の出力上限（設定）',row.measurement_max_dbfs!=null?row.measurement_max_dbfs+' dBFS':'未設定');
            if(details&&!details.muted){
                field('稼働保護帯域',details.protection_hz.join('〜')+' Hz / '+details.order+'次');
                field('ゲイン',details.headroom_gain_db.toFixed(1)+' dB');
                if(Number.isFinite(details.input_limit_dbfs))field('フィルター前ピーク上限',details.input_limit_dbfs.toFixed(1)+' dBFS');
                else if(Number.isFinite(details.pre_final_peak_bound_dbfs))field('前段リミッター','なし');
                if(Number.isFinite(details.cap_dbfs))field('最終出力上限',details.cap_dbfs.toFixed(1)+' dBFS');
                field('PEQ',details.peq?.length?details.peq.map(f=>f.frequency_hz+' Hz / '+f.gain_db+' dB / Q '+f.q).join('、'):'なし');
                field('FIR',details.fir_taps?details.fir_taps+'タップ':'なし');
                field('時間差補正',((details.delay_samples||0)*1000/(live.sample_rate||48000)).toFixed(2)+' ms');
            }else{
                for(const f of filters){
                    const p=f.parameters||{};
                    const value=[p.type,p.freq!=null?p.freq+' Hz':null,p.gain!=null?p.gain+' dB':null,p.q!=null?'Q '+p.q:null,p.clip_limit!=null?p.clip_limit+' dBFS':null,p.taps!=null?p.taps+'タップ':null,p.delay!=null?p.delay+' '+p.unit:null].filter(x=>x!=null).join(' / ');
                    field(f.type,f.name+(value?' · '+value:''));
                }
                if(!filters.length)field('稼働フィルター',live?.available?'なし':'未確認');
            }
            card.append(lines);
            const level=live?.output_peak_dbfs?.[row.physical_channel-1];
            if(Number.isFinite(level)){
                const meter=node('meter');meter.min=-90;meter.max=0;meter.value=Math.max(-90,Math.min(0,level));meter.setAttribute('aria-label','OUT '+row.physical_channel+' ピーク');
                const peak=node('div');peak.className='hat-route-peak';peak.append(node('small','ピーク'),meter,node('small',db(level)));card.append(peak);
            }
            cards.append(card);
        }
        if(!rows.length)cards.append(node('p','割当なし'));
        lane.append(cards);lanes.append(lane);
    }
    root.append(lanes);
    $('hat-routing-spare').textContent='未使用出力 '+hatConfig.outputs.filter(row=>!row.enabled).map(row=>'OUT'+row.physical_channel).join(' / ');
}
async function refreshHatSettings(){
    hatSettingsBusy=true;updateHatControls();
    try {
        hatConfig=await api('/api/settings');
        renderHatSummary();
        $('hat-outputs').replaceChildren();
        for(const row of hatConfig.outputs){
            const tr=node('tr');
            const cell=value=>{const td=node('td');td.append(value);tr.append(td);return td;};
            cell('OUT '+row.physical_channel);
            const speaker=node('div');speaker.append(node('strong',row.name),node('br'),node('small',row.model||'機種未設定'));cell(speaker);
            const reserved=[7,8].includes(row.physical_channel);
            const enabled=node('input');enabled.type='checkbox';enabled.checked=row.enabled;
            enabled.setAttribute('aria-label','OUT '+row.physical_channel+' 有効');cell(enabled);
            const fields=[0,1].map(i=>{
                const input=node('input');input.type='number';input.min=1;input.max=hatConfig.sample_rate/2-1;
                input.value=row.protection_hz?.[i]??'';input.placeholder=i?'上限':'下限';
                input.setAttribute('aria-label',row.name+(i?' 上限 Hz':' 下限 Hz'));return input;
            });
            const range=node('div');range.className='hat-frequency-range';
            range.append(fields[0],node('span','〜'),fields[1]);cell(range);
            for(const control of [enabled,...fields])if(reserved)control.dataset.reserved='true';
            if(reserved){speaker.replaceChildren(node('strong','電気測定専用'),node('small',' IN '+(row.physical_channel-4)));}
            const save=async()=>{
                const protection=fields.map(f=>f.value===''?null:Number(f.value));
                if(protection.some(v=>!Number.isFinite(v)||v<1||v>=hatConfig.sample_rate/2)||protection[0]>=protection[1]){
                    $('hat-settings-status').textContent='有効な再生周波数レンジを入力してください。';return;
                }
                if(enabled.checked&&(!row.order||row.measurement_max_dbfs==null||row.initial_dbfs==null||row.cap_dbfs==null)){
                    enabled.checked=false;$('hat-settings-status').textContent='この出力には保護条件の初期設定が必要です。';return;
                }
                if(!confirm('OUT '+row.physical_channel+' の再生帯域と有効状態を保存しますか？ DSPはミュートされます。')){await refreshHatSettings();return;}
                hatSettingsBusy=true;updateHatControls();
                try{
                    await api('/api/settings',{id:row.id,enabled:enabled.checked,protection_hz:protection,order:row.order,
                        confirmed:true,approve_measurement:enabled.checked,measurement_hz:protection,correction_hz:protection,
                        cap_dbfs:row.cap_dbfs,initial_dbfs:row.initial_dbfs,measurement_max_dbfs:row.measurement_max_dbfs,network:row.network});
                    await refreshHatSettings();
                }catch(e){$('hat-settings-status').textContent=e.message;}
                finally{hatSettingsBusy=false;updateHatControls();}
            };
            for(const control of [enabled,...fields])control.onchange=save;
            $('hat-outputs').append(tr);
        }
        $('hat-settings-status').textContent='保存済み設定を表示しています。';
    }catch(e){$('hat-settings-status').textContent=e.message;}
    finally{hatSettingsBusy=false;updateHatControls();}
}
$('hat-settings-refresh').onclick=refreshHatSettings;
function updateUsbReadiness(){
    const wasReady=usbReady;
    usbReady=!!(settings&&liveState?.available&&liveState.state==='Running'&&liveState.output_channels===2&&
        liveState.playback===settings.config.dsp_output_device);
    $('usb-availability').textContent=usbReady?'従来のUSBステレオDSPが稼働しています。':
        'USBステレオ用の稼働経路が確認できません。測定・試聴の開始には対応する機器構成が必要です。RASPIAUDIO用の測定は専用欄を使用してください。';
    if(!usbReady&&wasReady)$('measure-confirm').checked=false;
    setControls();
}

const db = value => Number.isFinite(value) ? (value < -200 ? '無信号' : value.toFixed(1)+' dBFS') : '—';
function sourceMatchesLive(){
    const capture=liveState?.capture||'';
    return Boolean(sourceState&&liveState?.available&&liveState.state==='Running'&&
        liveState.input_peak_dbfs?.length===sourceState.capture_channels&&
        (sourceState.source==='airplay'?/Loopback/i.test(capture):/raspiaudio|sndrpihifiberry/i.test(capture)));
}
function updateSourceControls(){
    const disabled=!sourceState||busy||starting||profileBusy||sourceBusy||hatRunning||hatStarting||hatPending||needsRestore();
    $('source').disabled=disabled;
    $('source-save').disabled=disabled||($('source').value===sourceState.source&&sourceMatchesLive());
}
function renderSource(state){
    sourceState=state;
    $('source').value=state.source;
    renderSourceStatus();
    updateSourceControls();
}
function renderSourceStatus(){
    if(!sourceState||sourceBusy)return;
    const source=sourceState.source;
    const matched=sourceMatchesLive();
    $('source-status').textContent=(source==='airplay'?'AirPlay → ALSA Loopback':'RCA → HAT ADC')+
        ` · ${sourceState.capture_channels}ch入力 · ${matched?'稼働入力と一致':'稼働入力が未確認。「入力音源を切替」で反映してください。'}`;
}
$('source').onchange=updateSourceControls;
$('source-save').onclick=async()=>{
    if($('source-save').disabled)return;
    if(!confirm('音楽を一時停止し、入力音源を切り替えますか？ 常用登録済みの補正は引き継ぎ、確認後に0 dBへ復帰します。'))return;
    sourceBusy=true;updateSourceControls();
    $('source-status').textContent='入力音源を切替中…';
    try{renderSource(await api('/api/source',{source:$('source').value,confirmed:true},90000));await refreshHatSettings();}
    catch(e){$('source-status').textContent=e.message;}
    finally{sourceBusy=false;updateSourceControls();}
};
api('/api/source').then(renderSource).catch(e=>{$('source-status').textContent=e.message;});
async function refreshDevices() {
    $('devices-refresh').disabled=true;$('hat-refresh').disabled=true;
    try {
        const r=await api('/api/devices'); renderHatDevices(r); $('devices').replaceChildren();
        for(const d of r.devices) {
            const tr=node('tr'), name=node('td'); name.append(node('strong',d.name),node('br'),node('code',d.address));
            const formats=d.formats.map(f=>`${f.channels}ch / ${f.format} / ${f.rates} Hz`);
            const active=d.substreams.filter(s=>s.state!=='closed').map(s=>s.state+(s.rate?` · ${s.channels}ch / ${s.rate} Hz / ${s.format}`:''));
            tr.append(node('td',d.direction==='playback'?'出力':'入力'),name,node('td',formats.join('\n')||'未取得'),node('td',(active.join('\n')||'closed')+(d.device_node_visible?'':'\n参照不可'))); $('devices').append(tr);
        }
        $('devices-status').textContent=r.available?`${r.devices.length} PCM · ${new Date().toLocaleTimeString()} 更新`:'機器情報を取得できません';
    } catch(e){renderHatDevices({available:false,devices:[]});$('devices').replaceChildren();$('devices-status').textContent=e.message;} finally{$('devices-refresh').disabled=false;$('hat-refresh').disabled=false;}
}
$('devices-refresh').onclick=refreshDevices;$('hat-refresh').onclick=refreshDevices;refreshDevices();
$('devices-link').onclick=()=>{$('devices-section').open=true;};
if(window.location.hash==='#devices-section')$('devices-section').open=true;
let limiterSession;
function showInputLimiter(s){
    const box=$('limiter-review'), rows=s.input_limiter||[];
    const key=JSON.stringify([s.configuration_hash,s.volume_db,s.muted,s.state]);
    if(limiterSession?.key!==key)limiterSession={key,total:0,hits:0};
    box.replaceChildren();
    if(!rows.length||s.state!=='Running'){
        const active=(s.output_details||[]).filter(r=>!r.muted);
        box.textContent=s.state==='Running'&&active.length&&active.every(r=>Number.isFinite(r.pre_final_peak_bound_dbfs))
            ?'前段リミッターなし · 各出力の最終リミッターは有効です。再生前に音源側の音量を下げてください。'
            :'前段リミッターの作動推定なし';
        return;
    }
    const max=Math.min(...rows.map(r=>r.full_scale_main_db));
    box.append(node('p','前段リミッター · 入力ピーク 0 dBFS 時の線形範囲は主音量 '+max.toFixed(2)+' dB 以下（定常時）'));
    if(s.muted)return;
    const exact=rows.every(r=>!r.upper_bound);
    limiterSession.total++;
    if(rows.some(r=>r.exceeded))limiterSession.hits++;
    box.append(node('p',rows.map(r=>'CH '+r.channel+' '+(r.upper_bound?'上界 ':'')+r.peak_dbfs.toFixed(1)+' / '+r.limit_dbfs.toFixed(2)+(r.exceeded?' 超過':'')).join(' · ')+' dBFS（直前推定 / しきい値）'));
    box.append(node('small',(exact?'超過推定':'上界超過')+' '+limiterSession.hits+'/'+limiterSession.total+' 回（'+(100*limiterSession.hits/limiterSession.total).toFixed(1)+'%） · この画面のメーター観測割合。音量変更でリセット。サンプル単位の作動率は不明。'));
}
async function live() {
    try {
        const s=await api('/api/live'); liveState=s;showInputLimiter(s);updateUsbReadiness();renderSourceStatus();
        $('dsp-state').textContent=s.booting?'起動確認中':s.available?s.state:'未接続';$('dsp-channels').textContent=s.available?s.output_channels+'ch':'—';$('dsp-clips').textContent=s.available?s.clipped_samples:'—';
        $('dsp-title').textContent=s.booting?'保護付き起動処理中':s.available?s.title:'CamillaDSP情報を取得できません';
        $('dsp-mute').textContent=s.available?(s.muted?'ミュート':'音量 '+db(s.volume_db)):'—';
        $('dsp-input').textContent=s.capture||'—';$('dsp-output').textContent=s.playback||'—';$('dsp-rate').textContent=s.sample_rate?s.sample_rate+' Hz':'—';
        $('dsp-filters').textContent='';renderLiveFilters(s);
        renderHatTopology();
        $('meters').replaceChildren();
        for(const [label,values] of [['入力',s.input_peak_dbfs],['出力',s.output_peak_dbfs]]) {
            (values||[]).forEach((v,i)=>{
                const disabled=label==='入力'&&Array.isArray(s.active_input_channels)&&!s.active_input_channels.includes(i+1);
                const row=node('div');row.className='meter-row'+(disabled?' inactive-meter':'');
                const bar=node('meter');bar.min=-90;bar.max=0;bar.value=disabled?-90:Math.max(-90,Math.min(0,v));
                row.append(node('span',label+' '+(values.length===2?(i===0?'L':'R'):'CH '+(i+1))),bar,node('span',disabled?'無効':db(v)));$('meters').append(row);
            });
        }
    } catch(e){liveState=null;showInputLimiter({});updateUsbReadiness();renderSourceStatus();$('dsp-state').textContent='通信エラー';$('dsp-channels').textContent='—';$('dsp-clips').textContent='—';$('dsp-input').textContent='—';$('dsp-output').textContent='—';$('dsp-rate').textContent='—';$('dsp-mute').textContent='—';$('meters').replaceChildren();renderLiveFilters({available:false});renderHatTopology();}
    setTimeout(live,2500);
}
live();
function filterBadge(id,label,state){const badge=$(id);badge.textContent=label;badge.className='filter-state-badge '+state;}
function tableFor(headers,rows){
    const table=node('table'),head=node('tr'),thead=node('thead'),tbody=node('tbody');
    for(const h of headers)head.append(node('th',h));thead.append(head);table.append(thead);
    for(const values of rows){const tr=node('tr');for(const value of values)tr.append(node('td',value));tbody.append(tr);}table.append(tbody);return table;
}
function renderLiveFilters(s){
    const trialApplied=s.applied_filters?.some(f=>f.name.startsWith('raspi_trial_'));
    const playbackApplied=currentTrial?.status.state==='playback_active'&&s.configuration_hash===currentTrial.manifest.b_hash;
    const badgeState=!s.available?'pending':s.state!=='Running'||s.muted?'pending':trialApplied?'candidate':'active';
    filterBadge('live-filter-badge',!s.available?'DSP未接続':s.state!=='Running'?s.state:s.muted?'ミュート中':playbackApplied?'試聴用PEQ適用中':trialApplied?'試験適用中':'基準構成',badgeState);
    lastLiveConfiguration=s.available?s.configuration_hash:null;
    if(!s.available){$('live-filter-list').textContent='稼働中の構成を取得できません';return;}
    const filters=s.applied_filters||[];
    $('live-filter-list').replaceChildren(tableFor(['対象出力','フィルター','形式','設定'],filters.map(f=>{
        const p=f.parameters||{},detail=[p.type,p.freq===undefined?null:p.freq+' Hz',p.gain===undefined?null:p.gain+' dB',p.q===undefined?null:'Q '+p.q,p.clip_limit===undefined?null:'上限 '+p.clip_limit+' dBFS'].filter(v=>v!==undefined&&v!==null).join(' / ');
        return [f.channels.map(ch=>ch===1?'L / 1':ch===2?'R / 2':String(ch)).join('、'),f.name,f.type,detail||'—'];
    })));
    if(preparedTrial&&lastLiveConfiguration!==preparedTrial.baseline_hash){$('trial-preview-summary').textContent='DSP構成が検証時から変更されました。再検証してください。';}
}
function profileFilterSummary(outputs){return outputs.map(row=>`${row.channel===1?'左':'右'} ${row.filters.length}本${row.filters.length?'（'+row.filters.map(f=>`${f.frequency_hz} Hz ${f.gain_db} dB Q ${f.q}`).join('、')+'）':''}`).join(' / ');}
function needsRestore(){return ['playback_active','restore_failed'].includes(currentTrial?.status.state);}
function updateProfileControls(){
    updateSourceControls();
    updateHatControls();
    const disabled=busy||starting||profileBusy||targetSelecting;
    const applicationBlocked=disabled||needsRestore()||!usbReady;
    const candidate=latestCandidate, imported=importedFilterProfile;
    const count=candidate?candidate.channels.reduce((n,r)=>n+r.filters.length,0):0;
    const signature=rows=>JSON.stringify(rows?.map(row=>[row.channel,row.filters.map(f=>[f.frequency_hz,f.gain_db,f.q])]));
    const applied=!!currentTrial&&lastLiveConfiguration===currentTrial.manifest.b_hash;
    const sameTarget=(trial,id)=>!trial?.target_profile_id||trial.target_profile_id===id;
    const candidateApplied=applied&&candidate&&sameTarget(currentTrial.manifest,candidate.target_profile?.id)&&signature(candidate.channels)===signature(currentTrial.manifest.channels);
    const importedApplied=applied&&imported&&sameTarget(currentTrial.manifest,imported.profile.source?.target_profile_id)&&signature(imported.profile.outputs)===signature(currentTrial.manifest.channels);
    const appliedLabel=currentTrial?.status.state==='playback_active'?'試聴用PEQ適用中':'試験適用中';
    filterBadge('candidate-filter-badge',candidateApplied?appliedLabel:!candidate?'候補なし':count?'未適用':'補正候補なし',candidateApplied?'active':count?'candidate':'pending');
    $('candidate-filter-summary').textContent=candidate?[candidate.target_profile?.name,candidate.created_date,
        (candidate.measurement_positions?.length||1)+'点の設計',profileFilterSummary(candidate.channels),
        '予測改善 '+candidate.predicted_improvement_db.toFixed(2)+' dB / 基準 '+candidate.prediction_threshold_db.toFixed(2)+' dB',
        candidate.meets_prediction_threshold?'予測基準達成':'予測基準未達'].filter(Boolean).join(' · '):'測定データを選んでフィルター設計を実行してください。';
    filterBadge('imported-filter-badge',importedApplied?appliedLabel:imported?'インポート済・未適用':'未登録',importedApplied?'active':imported?'candidate':'pending');
    $('imported-filter-summary').textContent=imported?[imported.profile.created_date,profileFilterSummary(imported.profile.outputs)].filter(Boolean).join(' · '):'PEQプロファイル（JSON）を選択';
    $('candidate-export').disabled=disabled||!candidate;$('candidate-preview').disabled=applicationBlocked||!count;
    $('design-apply-next').disabled=applicationBlocked||!count;
    $('profile-import').disabled=disabled;$('imported-export').disabled=disabled||!imported;
    $('imported-preview').disabled=applicationBlocked||!imported?.profile.outputs.some(row=>row.filters.length);
    const matches=preparedTrial&&[
        [candidate?.channels,candidate?.target_profile?.id],
        [imported?.profile.outputs,imported?.profile.source?.target_profile_id],
        [manualDirty?null:manualProfile?.profile.outputs,manualProfile?.profile.source?.target_profile_id]
    ].some(([rows,id])=>rows&&sameTarget(preparedTrial,id)&&signature(rows)===signature(preparedTrial.channels));
    const validPreview=!!matches&&preparedTrial.baseline_hash===lastLiveConfiguration&&preparedTrial.channels.some(row=>row.filters.length);
    $('trial-start').disabled=applicationBlocked||!validPreview||!$('trial-confirm').checked;
    $('playback-apply').disabled=$('trial-start').disabled;
    $('trial-stop').disabled=!currentTrial?.running;
    $('trial-resume').disabled=disabled||currentTrial?.status.state!=='restored_muted';
    $('trial-recover').disabled=disabled||!needsRestore();
    $('trial-recover').textContent=currentTrial?.status.state==='restore_failed'?'復元再試行':'基準構成へ戻す';
    const trialState=currentTrial?.status.state;
    $('trial-preview').hidden=!(validPreview||currentTrial?.running||needsRestore()||trialState==='restored_muted'||trialState==='failed');
    $('trial-confirm-label').hidden=!validPreview;
    $('trial-start').hidden=!validPreview;
    $('playback-apply').hidden=!validPreview;
    $('trial-stop').hidden=!currentTrial?.running;
    $('trial-recover').hidden=!needsRestore();
    $('trial-resume').hidden=trialState!=='restored_muted';
    let title,guide,state='pending';
    if(currentTrial?.running){
        title='フィルター適用中';guide='構成確認が完了するまでお待ちください。';
    }else if(needsRestore()){
        if(applied&&trialState==='playback_active'){
            const appliedName=candidateOptions.find(row=>row.target_profile.id===currentTrial.manifest.target_profile_id)?.target_profile.name;
            title=(appliedName?appliedName+' · ':'')+'適用済み・試聴できます';guide='音楽を再生してください。元の音に戻すときは、音楽を停止して「基準構成へ戻す」を押します。';state='active';
        }else{
            title='基準構成の復元が必要です';guide='音楽を停止し、基準構成へ戻してください。';state='attention';
        }
    }else if(trialState==='restored_muted'){
        title='基準構成に復元済み';guide='音楽を停止した状態で「通常再生に復帰」を押してください。';state='attention';
    }else if(!usbReady){
        title='USBステレオ経路未確認';guide='現在の機器ではこの測定・試聴用フィルターを適用できません。';
    }else if(validPreview){
        title='適用準備完了';guide='音楽を一時停止し、アンプ音量の確認欄をチェックして「適用して試聴する」を押してください。';state='ready';
    }else if(profileBusy){
        title='フィルターを確認中';guide='構成検証が完了するまでお待ちください。';
    }else if(candidate&&count===0){
        const alternatives=candidateOptions.filter(row=>row.filter_count>0).map(row=>row.target_profile.name);
        title='設計完了・適用候補は0本';
        guide=alternatives.length?`この音質の追加PEQは0本です。「適用する音質候補」から ${alternatives.join('、')} を選ぶと、生成されたフィルターを確認できます。`:'現在の測定と補正条件から追加PEQが選ばれませんでした。基準構成で再生できます。';
    }else if(count){
        title='適用準備が必要です';guide='設計したフィルターを確認し、「適用準備（構成検証）」を押してください。';
    }else{
        title='フィルター設計待ち';guide='測定データを選び、上の設計画面でフィルターを設計してください。';
    }
    $('application-summary').dataset.state=state;
    $('apply-guide-title').textContent=title;$('apply-guide').textContent=guide;
    $('apply-target-select').disabled=disabled||needsRestore();
    $('target-options').querySelectorAll('button').forEach(button=>{button.disabled=disabled||needsRestore();});
    $('manual-reload').disabled=disabled;
    $('manual-from-candidate').disabled=disabled||!manualProfile||!candidate;
    $('design-edit-peq').disabled=disabled||!manualProfile||!candidate;
    $('design-edit-target').disabled=disabled||!candidate?.design_settings?.target_points||targetEditorBusy;
    $('manual-from-import').disabled=disabled||!manualProfile||!imported;
    $('manual-save').disabled=disabled||!manualProfile||!manualDirty;
    $('manual-export').disabled=disabled||!manualProfile?.profile.created_date||manualDirty;
    $('manual-preview').disabled=applicationBlocked||!manualProfile?.profile.outputs.some(row=>row.filters.length)||manualDirty;
    $('manual-filter-rows').querySelectorAll('input,button').forEach(control=>{
        control.disabled=disabled||control.dataset.full==='true';
    });
    updateTargetEditorControls();
    updateWorkflow();
}
function changeManual(){
    manualDirty=true;
    preparedTrial=null;
    $('trial-confirm').checked=false;
    $('manual-filter-status').textContent='未保存の変更があります';
    updateProfileControls();
}
function renderManual(){
    const limits=manualProfile.limits, container=$('manual-filter-rows');
    container.replaceChildren();
    $('manual-filter-limits').textContent=`${limits.frequency_hz.join('–')} Hz / ${limits.gain_db.join('〜')} dB / Q ${limits.q.join('〜')} / 各ch最大${limits.max_filters}本 / 合成カット最大${limits.max_total_cut_db} dB`;
    for(const output of manualDraft){
        const heading=node('h4',output.channel===1?'左ch':'右ch');
        const table=node('table');table.className='filter-table';
        const head=node('tr');for(const title of ['周波数 (Hz)','ゲイン (dB)','Q','操作'])head.append(node('th',title));
        const thead=node('thead'), tbody=node('tbody');thead.append(head);table.append(thead,tbody);
        for(const [index,filter] of output.filters.entries()){
            const row=node('tr');
            for(const key of ['frequency_hz','gain_db','q']){
                const cell=node('td'),input=node('input');input.type='number';input.step='any';input.required=true;
                input.min=limits[key][0];input.max=limits[key][1];input.value=filter[key]??'';
                input.setAttribute('aria-label',`${heading.textContent} PEQ ${index+1} ${key}`);
                input.oninput=()=>{filter[key]=Number.isFinite(input.valueAsNumber)?input.valueAsNumber:null;changeManual();};
                cell.append(input);row.append(cell);
            }
            const cell=node('td'),remove=node('button','削除');remove.className='secondary';
            remove.onclick=()=>{output.filters.splice(index,1);changeManual();renderManual();};
            cell.append(remove);row.append(cell);tbody.append(row);
        }
        const wrap=node('div');wrap.className='tablewrap';wrap.append(table);
        const add=node('button','PEQを追加');add.className='secondary';add.dataset.full=String(output.filters.length>=limits.max_filters);
        add.onclick=()=>{output.filters.push({type:'PK',frequency_hz:null,gain_db:null,q:null});changeManual();renderManual();};
        container.append(heading,wrap,add);
    }
    updateProfileControls();
}
function setManual(state){
    manualProfile=state;manualDraft=JSON.parse(JSON.stringify(state.profile.outputs));manualDirty=false;
    $('manual-filter-status').textContent=state.profile.created_date?'保存済み · '+state.profile.created_date:'手動設定なし';
    renderManual();
}
async function reloadManual(){
    if(manualDirty&&!confirm('未保存の編集を破棄しますか？'))return;
    profileBusy=true;updateProfileControls();
    try{setManual(await api('/api/measurement/filter-profile/manual'));}
    catch(e){$('manual-filter-status').textContent=e.message;}finally{profileBusy=false;updateProfileControls();}
}
function copyManual(rows){
    if(manualDirty&&!confirm('未保存の編集を置き換えますか？'))return;
    manualDraft=JSON.parse(JSON.stringify(rows.map(row=>({channel:row.channel,filters:row.filters}))));
    changeManual();renderManual();
}
$('manual-from-candidate').onclick=()=>copyManual(latestCandidate.channels);
$('design-edit-peq').onclick=()=>{
    if($('design-edit-peq').disabled)return;
    copyManual(latestCandidate.channels);
    $('advanced-filters').open=true;$('manual-filter-rows').scrollIntoView({block:'start'});
};
$('manual-from-import').onclick=()=>copyManual(importedFilterProfile.profile.outputs);
$('manual-reload').onclick=reloadManual;
$('manual-save').onclick=async()=>{
    if([...$('manual-filter-rows').querySelectorAll('input')].some(input=>!input.reportValidity()))return;
    profileBusy=true;updateProfileControls();
    try{setManual(await api('/api/measurement/filter-profile/manual',{outputs:manualDraft,revision:manualProfile.revision}));}
    catch(e){$('manual-filter-status').textContent=e.message;}finally{profileBusy=false;updateProfileControls();}
};
$('manual-export').onclick=()=>downloadProfile(manualProfile.profile,`raspi-drc-peq-${manualProfile.profile.created_date}-manual.json`);
async function refreshImportedProfile(){try{const state=await api('/api/measurement/filter-profile');importedFilterProfile=state.imported;if(state.trial)renderTrialState(state.trial,false);updateProfileControls();}catch(e){$('profile-message').textContent=e.message;}}
function downloadProfile(profile,name){const url=URL.createObjectURL(new Blob([JSON.stringify(profile,null,2)+'\n'],{type:'application/json'}));const link=node('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('candidate-export').onclick=async()=>{
    if(!latestCandidate)return;profileBusy=true;updateProfileControls();
    try{const profile=await api('/api/measurement/filter-profile/export',{id:latestCandidate.measurement_id,target_profile:latestCandidate.target_profile?.id,candidate_revision:latestCandidate.revision});downloadProfile(profile,`raspi-drc-peq-${profile.created_date||'undated'}-${latestCandidate.target_profile?.id||'standard'}-${latestCandidate.measurement_id.slice(0,8)}.json`);$('profile-message').textContent='PEQプロファイルをエクスポートしました';}
    catch(e){$('profile-message').textContent=e.message;}finally{profileBusy=false;updateProfileControls();}
};
$('imported-export').onclick=()=>{if(importedFilterProfile)downloadProfile(importedFilterProfile.profile,`raspi-drc-peq-${importedFilterProfile.profile.created_date||'undated'}-imported.json`);};
$('profile-import').onclick=()=>$('filter-import-file').click();
$('filter-import-file').onchange=async()=>{
    const file=$('filter-import-file').files[0];if(!file)return;
    profileBusy=true;updateProfileControls();
    try{if(file.size>30000)throw Error('PEQプロファイルのサイズ上限は30 KBです');const profile=JSON.parse(await file.text());importedFilterProfile=await api('/api/measurement/filter-profile/import',{profile});$('profile-message').textContent='検証済みプロファイルを読み込みました';preparedTrial=null;$('trial-preview').hidden=true;}
    catch(e){$('profile-message').textContent=e.message;}finally{$('filter-import-file').value='';profileBusy=false;updateProfileControls();}
};
async function previewTrial(source){
    if(!usbReady||busy||profileBusy||needsRestore())return;
    $('trial-confirm').checked=false;
    profileBusy=true;updateProfileControls();$('profile-message').textContent='適用構成を検証中';
    try{
        const request=source==='candidate'?{source,id:latestCandidate.measurement_id,target_profile:latestCandidate.target_profile?.id,candidate_revision:latestCandidate.revision}:{source,revision:source==='manual'?manualProfile.revision:importedFilterProfile.revision};
        const result=await api('/api/measurement/filter-profile/preview',request,30000);preparedTrial=result;
        renderTrialState({id:result.id,manifest:result,revision:result.revision,status:{state:'validated'}},false);
        $('profile-message').textContent='構成検証に合格しました。下の確認欄から試聴用フィルターを適用できます。';
    }catch(e){$('profile-message').textContent=e.message;}finally{profileBusy=false;updateProfileControls();}
}
function renderTrialState(trial,running){
    if(!trial)return;
    currentTrial={...trial,running};const result=trial.manifest;
    $('trial-preview').hidden=false;
    $('trial-preview-summary').textContent=`試聴時の最終出力上限 ${result.cap_dbfs} dBFS · 時間制限付き試験 ${result.trial_seconds}秒`;
    $('trial-preview-details').replaceChildren(tableFor(['出力','試験PEQ','A/B共通ゲイン','予測ピーク上限','最終上限'],result.channels.map(r=>[r.channel===1?'左':'右',r.filters.map(f=>`${f.frequency_hz} Hz ${f.gain_db} dB Q ${f.q}`).join('、')||'なし',r.headroom_gain_db.toFixed(2)+' dB',r.peak_bound_dbfs.toFixed(2)+' dBFS',r.cap_dbfs+' dBFS'])));
    const names={validated:'構成検証済・未適用',ready:'適用準備中',B_muted:'構成反映済・ミュート中',trial_active:'適用確認中',playback_active:'試聴用PEQ適用済み・音楽を再生できます',restored:'基準構成へ復元済',restored_muted:'基準構成へ復元済・ミュート中',restore_failed:'復元確認失敗',failed:'適用失敗'};
    const state=trial.status.state;
    const liveMismatch=state==='playback_active'&&lastLiveConfiguration!==result.b_hash;
    $('trial-state-view').textContent=(liveMismatch?'DSPの適用状態を確認できません。基準構成へ戻してください':names[state]||state)+(trial.status.reason?' · '+trial.status.reason:'');
    if(state==='validated'&&!running)preparedTrial={...result,id:trial.id,revision:trial.revision};else preparedTrial=null;
    updateProfileControls();
}
$('trial-confirm').onchange=updateProfileControls;
async function startApplication(mode){
    if(!preparedTrial||busy||needsRestore()||!$('trial-confirm').checked||$('trial-start').disabled)return;
    profileBusy=true;updateProfileControls();
    try{const r=await api('/api/measurement/filter-profile/trial',{id:preparedTrial.id,revision:preparedTrial.revision,confirmed:true,mode});token=r.token;sessionStorage.setItem('raspi-measurement-token',token);busy=true;$('trial-confirm').checked=false;await heartbeat();}
    catch(e){$('profile-message').textContent=e.message;}finally{profileBusy=false;updateProfileControls();}
}
$('trial-start').onclick=()=>startApplication('trial');
$('playback-apply').onclick=()=>startApplication('playback');
$('trial-stop').onclick=async()=>{try{await api('/api/stop',{});$('trial-state-view').textContent='復元要求を送信しました';}catch(e){$('profile-message').textContent=e.message;}};
$('trial-recover').onclick=async()=>{
    if(!currentTrial||busy||!needsRestore()||!confirm('再生を停止し、基準DSP構成へ復元します。'))return;
    profileBusy=true;updateProfileControls();
    try{await api('/api/measurement/filter-profile/recover',{id:currentTrial.id,confirmed:true});$('profile-message').textContent='基準構成へ復元しました。ミュート状態の場合は通常再生に復帰してください。';}
    catch(e){$('profile-message').textContent=e.message;}finally{profileBusy=false;updateProfileControls();}
};
$('trial-resume').onclick=async()=>{
    if(!currentTrial||busy||!confirm('他の音源を停止し、基準構成への復元後に通常再生へ復帰します。'))return;
    try{await api('/api/measurement/filter-profile/resume',{id:currentTrial.id,confirmed:true});$('profile-message').textContent='通常再生に復帰しました';}catch(e){$('profile-message').textContent=e.message;}
};
$('candidate-preview').onclick=()=>previewTrial('candidate');$('imported-preview').onclick=()=>previewTrial('imported');$('manual-preview').onclick=()=>previewTrial('manual');refreshImportedProfile();reloadManual();
$('design-apply-next').onclick=async()=>{
    $('filter-state-section').scrollIntoView({block:'start'});
    await previewTrial('candidate');
};
function setControls(){ $('measure-start').disabled=!settings||!usbReady||busy||starting||needsRestore()||!$('measure-confirm').checked; $('measure-stop').disabled=!busy; $('measure-channels').disabled=busy||starting; $('measure-position').disabled=busy||starting;$('measure-cap').disabled=busy||starting;updateProfileControls(); }
$('measure-confirm').onchange=setControls;
$('measure-channels').onchange=()=>{$('measure-confirm').checked=false;setControls();};
async function loadSettings(){
    try{settings=await api('/api/measurement/settings');const c=settings.config;
        const entries=[['測定帯域',c.measurement_hz.join('–')+' Hz'],['測定回数',c.duration_s+'秒 × '+c.repeats+'反復 / ch'],['初期信号',c.initial_input_dbfs+' dBFS'],['増音幅',c.level_search.step_db+' dB'],['レベル試験上限',c.level_search.max_attempts+'回 / '+c.level_search.max_signal_seconds+'秒'],['SNR基準',c.target_snr_db+' dB'],['累積音出し上限',c.max_total_signal_seconds+'秒'],['測定時間上限',c.max_job_seconds+'秒'],['保護帯域',c.signal_protection_hz.join('–')+' Hz'],['校正',c.calibration_file]];
        $('measure-conditions').replaceChildren(); for(const [k,v] of entries)$('measure-conditions').append(node('dt',k),node('dd',v));
        $('measure-position').value=c.default_position;
        $('measure-cap').replaceChildren(); for(const cap of c.output_limit_options_dbfs){const option=node('option',cap+' dBFS');option.value=cap;$('measure-cap').append(option);} $('measure-cap').value=c.output_limit_dbfs;
        $('measure-cap').onchange=()=>{$('measure-confirm').checked=false;setControls();};
    }catch(e){$('message').textContent=e.message;}updateUsbReadiness();
}
loadSettings();
$('measure-position').onchange=()=>{$('measure-confirm').checked=false;setControls();if($('measure-position').value.startsWith('listening'))$('measure-channels').value='1,2';if($('measure-position').value==='near_left')$('measure-channels').value='1';if($('measure-position').value==='near_right')$('measure-channels').value='2';renderMeasurementOverview();};
$('measure-start').onclick=async()=>{
    if(!settings||!usbReady||!$('measure-confirm').checked||busy)return;
    const cap=Number($('measure-cap').value);
    const raised=cap>Math.min(...settings.config.output_limit_options_dbfs);
    if(raised&&!confirm(`最終出力上限を ${cap} dBFS に引き上げます。アンプ音量を固定し、現場で監視できることを確認してください。`))return;
    starting=true;setControls();
    try{const r=await api('/api/measurement/start',{confirmed:true,output_limit_dbfs:cap,cap_confirmed:raised,revision:settings.revision,channels:$('measure-channels').value.split(',').map(Number),position:$('measure-position').value});token=r.token;sessionStorage.setItem('raspi-measurement-token',token);busy=true;$('measure-confirm').checked=false;await heartbeat();}
    catch(e){$('message').textContent=e.message;}finally{starting=false;setControls();}
};
$('measure-stop').onclick=async()=>{try{await api('/api/stop',{});$('measure-status').textContent='停止要求を送信しました';}catch(e){$('message').textContent=e.message;}};
async function heartbeat(){
    if(!token||heartbeatBusy)return;
    heartbeatBusy=true;
    try{await api('/api/measurement/heartbeat',{token},1500);$('measure-monitor').textContent='監視接続中';}
    catch(e){$('measure-monitor').textContent=e.status===400?'監視終了':'監視接続再確認中';if(e.status===400){token=null;sessionStorage.removeItem('raspi-measurement-token');}}
    finally{heartbeatBusy=false;}
}
setInterval(heartbeat,1000);
const colors=['#86c9a0','#75bfff'];
function graph(report){
    const canvas=$('response-chart'),ctx=canvas.getContext('2d'), W=canvas.width,H=canvas.height;ctx.clearRect(0,0,W,H);
    const f=report.frequency_hz, [lo,hi]=report.measurement_hz, values=report.channels.flatMap(c=>c.magnitude_db.filter(Number.isFinite));
    if(!values.length)return;
    const minDb=Math.floor(Math.min(...values)/10)*10-5,maxDb=Math.ceil(Math.max(...values)/10)*10+5;
    const left=72,right=W-22,top=20,bottom=H-42,x=hz=>left+Math.log(hz/lo)/Math.log(hi/lo)*(right-left),y=v=>bottom-(v-minDb)/(maxDb-minDb)*(bottom-top);
    ctx.fillStyle='#131d26';ctx.fillRect(left,top,right-left,bottom-top);ctx.font='13px system-ui';ctx.fillStyle='#abb9c8';ctx.strokeStyle='#344452';ctx.lineWidth=1;
    for(const hz of [200,500,1000,2000,5000,10000]){if(hz<lo||hz>hi)continue;ctx.beginPath();ctx.moveTo(x(hz),top);ctx.lineTo(x(hz),bottom);ctx.stroke();ctx.textAlign='center';ctx.fillText(hz>=1000?(hz/1000)+'k':hz,x(hz),bottom+20);}
    for(let v=Math.ceil(minDb/10)*10;v<=maxDb;v+=10){ctx.beginPath();ctx.moveTo(left,y(v));ctx.lineTo(right,y(v));ctx.stroke();ctx.textAlign='right';ctx.fillText(v+' dB',left-8,y(v)+4);}
    $('response-legend').replaceChildren();
    for(const row of report.channels){ctx.strokeStyle=colors[row.channel-1];ctx.lineWidth=2.5;ctx.setLineDash(row.channel===2?[6,3]:[]);ctx.beginPath();let contiguous=false;for(let i=0;i<f.length;i++){const v=row.magnitude_db[i];if(f[i]<lo||f[i]>hi||!Number.isFinite(v)){contiguous=false;continue;}if(contiguous)ctx.lineTo(x(f[i]),y(v));else ctx.moveTo(x(f[i]),y(v));contiguous=true;}ctx.stroke();const label=node('span',row.channel===1?'左ch 実測':'右ch 実測');label.className='line '+(row.channel===1?'primary-line':'secondary-line');$('response-legend').append(label);}
    ctx.setLineDash([]);ctx.textAlign='right';ctx.fillText('Hz',right,bottom+35);
    const table=node('table'),head=node('tr');for(const label of ['出力','信号レベル','SNR (各反復)','有効帯域','反復差 RMS'])head.append(node('th',label));const thead=node('thead');thead.append(head);table.append(thead);
    const tbody=node('tbody');for(const r of report.channels){const tr=node('tr');for(const v of [r.channel===1?'左':'右',db(r.selected_input_dbfs),r.quality.map(q=>q.snr_db.toFixed(1)+' dB').join(' / '),r.valid_ranges_hz.map(b=>b.map(Math.round).join('–')+' Hz').join(', '),r.repeat_rms_db.toFixed(2)+' dB'])tr.append(node('td',v));tbody.append(tr);}table.append(tbody);$('report-metrics').replaceChildren(table);
}
const positionLabels={listening_center:'中央',listening_left:'左位置',listening_right:'右位置',near_left:'左近接',near_right:'右近接'};
const listeningPositions=['listening_center','listening_left','listening_right'];
const nearPositions=['near_left','near_right'];
const positionDescriptions={
    listening_center:'通常のリスニング位置で左右chを測定',
    listening_left:'リスニング中央からマイクを左へ移動し、左右chを測定',
    listening_right:'リスニング中央からマイクを右へ移動し、左右chを測定',
    near_left:'左スピーカーの近くで左chのみを測定',
    near_right:'右スピーカーの近くで右chのみを測定'
};
function renderMeasurementOverview(){
    const current=latestMeasurementStatus;
    const selected=$('measure-position').value;
    const active=current?.running?{position:current.position,channels:current.channels,progress:current.progress,report:current.report?.channels.map(row=>row.channel)}:null;
    const key=JSON.stringify([measurementHistory,active,selected,busy,starting]);
    if(key===overviewKey)return;
    overviewKey=key;
    function card(position){
        const attempts=(measurementHistory||[]).filter(row=>row.position===position&&row.current_baseline!==false);
        const channels=position==='near_left'?[1]:position==='near_right'?[2]:[1,2];
        const completed=new Set(attempts.flatMap(row=>row.completed_channels||[]));
        const running=active?.position===position;
        if(running)for(const channel of active.report||[])completed.add(channel);
        const ready=attempts.some(row=>row.comparable);
        const allDone=channels.every(channel=>completed.has(channel));
        const state=running?'running':ready||allDone?'done':completed.size?'partial':attempts.length?'stopped':'pending';
        const title=running?'測定中':measurementHistory===null?'確認中':allDone||ready?'測定済':completed.size?'一部実施済':attempts.length?'未完了':'未実施';
        const button=node('button');button.type='button';button.className='measurement-position '+state;
        button.setAttribute('aria-pressed',String(selected===position));button.disabled=busy||starting;
        const heading=node('span');heading.className='position-heading';const name=node('strong',positionLabels[position]);
        const label=node('span',title);label.className='position-status';heading.append(name,label);button.append(heading);
        const purpose=node('span',positionDescriptions[position]);purpose.className='position-purpose';button.append(purpose);
        const details=node('span');details.className='position-channels';
        for(const channel of channels){
            const progress=running&&active.progress?.channel===channel;
            const done=completed.has(channel);
            const attempted=attempts.some(row=>row.channels.includes(channel));
            const channelLabel=node('span',(channel===1?'L 左':'R 右')+' '+(progress?'測定中':done?'✓ 済':measurementHistory===null?'—':running&&active.channels?.includes(channel)?'待機':attempted?'未完了':'未実施'));
            channelLabel.className='position-channel '+(progress?'running':done?'done':'pending');details.append(channelLabel);
        }
        button.append(details);
        let note=ready?'3点設計用のデータあり':allDone&&position.startsWith('listening_')?'3点用の左右一括測定が必要':allDone?'測定完了':attempts.length?'前回の測定は未完了':'測定データなし';
        if(running)note=active.progress?.stage||'測定準備中';
        if(measurementHistory===null&&!running)note='履歴確認中';
        if(!running&&attempts.length&&attempts[0].reason)note+=' · 前回停止 '+attempts[0].reason;
        const description=node('span',note);description.className='position-note';button.append(description);
        if(attempts.length){const timestamp=node('span',new Date(attempts[0].finished_at).toLocaleString());timestamp.className='position-time';button.append(timestamp);}
        button.onclick=()=>{$('measure-position').value=position;$('measure-position').onchange();renderMeasurementOverview();};
        return button;
    }
    $('measurement-positions').replaceChildren(...listeningPositions.map(card));
    $('measurement-near-positions').replaceChildren(...nearPositions.map(card));
    const readyCount=listeningPositions.filter(position=>(measurementHistory||[]).some(row=>row.position===position&&row.comparable&&row.current_baseline!==false)).length;
    $('measurement-count').textContent=measurementHistory===null?'履歴確認中':`3点設計用 ${readyCount} / 3 点`;
    if(measurementHistory!==null)$('measurement-history-note').textContent='現在のDSP基準での測定状況です。位置カードを選ぶと測定位置が設定されます。3点設計では左右一括測定と条件の一致が必要です。';
}

function setMultiControls(){
    const multi=$('design-mode').value==='multi';
    const selected=multi?['design-center','design-left','design-right']:['design-center'];
    const ready=selected.every(id=>$(id).value);
    $('design-multi-settings').hidden=!multi;
    $('design-start').disabled=busy||starting||profileBusy||targetEditorBusy||!ready||(multi&&!$('design-confirm').checked);
    $('design-start').textContent=multi?'3点でフィルターを設計':'中央1点でフィルターを設計';
    if(measurementHistory!==null){
        $('design-history-status').textContent=!ready?(multi?'中央・左・右の完了測定を選んでください。':'中央の左右一括測定を選んでください。'):
            multi&&!$('design-confirm').checked?'3点の測定条件を確認してチェックしてください。':'選択した測定データで設計できます。';
    }
    updateTargetEditorControls();
}
function validTargetDraft(){
    if(!targetEditor)return false;
    const {frequency_hz,gain_db,max_points}=targetEditor.limits;
    return targetDraft.length>=2&&targetDraft.length<=max_points&&targetDraft.every(([hz,gain],i)=>
        Number.isFinite(hz)&&Number.isFinite(gain)&&hz>=frequency_hz[0]&&hz<=frequency_hz[1]&&gain>=gain_db[0]&&gain<=gain_db[1]&&
        (!i||hz>targetDraft[i-1][0]));
}
function updateTargetEditorControls(){
    const disabled=busy||starting||profileBusy||targetEditorBusy;
    $('target-editor-reload').disabled=disabled;
    $('target-editor-load').disabled=disabled||!targetEditor;
    $('target-editor-preset').disabled=disabled||!targetEditor;
    const valid=validTargetDraft();
    $('target-add-point').disabled=disabled||!valid||targetDraft.length>=targetEditor?.limits.max_points;
    $('target-save').disabled=disabled||!valid||!targetDirty;
    $('target-save-design').disabled=disabled||!valid||(!targetDirty&&!targetEditor?.custom)||$('design-start').disabled;
    $('target-save-design').textContent=targetDirty?'保存して設計する':'手動ターゲットで設計する';
    $('target-point-rows').querySelectorAll('input,button').forEach(control=>{
        control.disabled=disabled||control.dataset.minimum==='true';
    });
}
function targetGeometry(){
    const canvas=$('target-editor-chart'), {frequency_hz:[lo,hi],gain_db:[min,max]}=targetEditor.limits;
    const left=60,right=canvas.width-24,top=20,bottom=canvas.height-38;
    return {left,right,top,bottom,lo,hi,min,max,
        x:hz=>left+Math.log(hz/lo)/Math.log(hi/lo)*(right-left),
        y:gain=>bottom-(gain-min)/(max-min)*(bottom-top),
        gain:y=>min+(bottom-y)/(bottom-top)*(max-min)};
}
function drawTargetEditor(){
    if(!targetEditor)return;
    const canvas=$('target-editor-chart'),ctx=canvas.getContext('2d');
    const {left,right,top,bottom,lo,hi,min,max,x,y}=targetGeometry();
    ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#131d26';ctx.fillRect(left,top,right-left,bottom-top);
    ctx.font='13px system-ui';ctx.fillStyle='#abb9c8';ctx.strokeStyle='#344452';ctx.lineWidth=1;
    for(const hz of [20,50,100,200,500,1000,2000,5000,10000,20000]){
        if(hz<lo||hz>hi)continue;
        ctx.beginPath();ctx.moveTo(x(hz),top);ctx.lineTo(x(hz),bottom);ctx.stroke();ctx.textAlign='center';ctx.fillText(hz>=1000?hz/1000+'k':hz,x(hz),bottom+20);
    }
    for(let gain=Math.ceil(min/3)*3;gain<=max;gain+=3){
        ctx.beginPath();ctx.moveTo(left,y(gain));ctx.lineTo(right,y(gain));ctx.stroke();ctx.textAlign='right';ctx.fillText(gain+' dB',left-8,y(gain)+4);
    }
    if(!validTargetDraft())return;
    ctx.strokeStyle='#8cc9b1';ctx.lineWidth=2.5;ctx.beginPath();
    ctx.moveTo(left,y(targetDraft[0][1]));
    for(const [hz,gain] of targetDraft)ctx.lineTo(x(hz),y(gain));
    ctx.lineTo(right,y(targetDraft.at(-1)[1]));ctx.stroke();
    for(const [hz,gain] of targetDraft){
        ctx.beginPath();ctx.arc(x(hz),y(gain),5,0,2*Math.PI);ctx.fillStyle='#8cc9b1';ctx.fill();
        ctx.strokeStyle='#131d26';ctx.lineWidth=1;ctx.stroke();
    }
}
function changeTargetDraft(){
    targetDirty=true;
    $('target-editor-status').textContent=validTargetDraft()?'未保存の変更があります。':'周波数とレベルを範囲内の値にし、周波数を昇順にしてください。';
    drawTargetEditor();updateTargetEditorControls();
}
function renderTargetDraft(){
    const rows=$('target-point-rows');rows.replaceChildren();targetInputs=[];
    for(const [index,point] of targetDraft.entries()){
        const row=node('tr'),inputs=[];
        for(const [i,key] of ['frequency_hz','gain_db'].entries()){
            const cell=node('td'),input=node('input');
            input.type='number';input.step='any';input.required=true;input.min=targetEditor.limits[key][0];input.max=targetEditor.limits[key][1];
            input.value=point[i]??'';input.setAttribute('aria-label',`制御点 ${index+1} ${i===0?'周波数':'レベル'}`);
            input.oninput=()=>{point[i]=Number.isFinite(input.valueAsNumber)?input.valueAsNumber:null;changeTargetDraft();};
            cell.append(input);row.append(cell);inputs.push(input);
        }
        targetInputs.push(inputs);
        const cell=node('td'),remove=node('button','削除');remove.className='secondary';remove.dataset.minimum=String(targetDraft.length<=2);
        remove.onclick=()=>{targetDraft.splice(index,1);changeTargetDraft();renderTargetDraft();};
        cell.append(remove);row.append(cell);rows.append(row);
    }
    drawTargetEditor();updateTargetEditorControls();
}
function setTargetEditor(state){
    targetEditor=state;targetDirty=false;
    const select=$('target-editor-preset');select.replaceChildren();
    const profiles=state.custom?[...state.presets,state.custom]:state.presets;
    for(const profile of profiles){const option=node('option',profile.name);option.value=profile.id;select.append(option);}
    const current=state.custom||state.presets[0];select.value=current.id;
    targetDraft=JSON.parse(JSON.stringify(current.target_points));
    $('target-editor-status').textContent=state.custom?'手動ターゲット保存済み · '+state.custom.created_date:'標準ターゲットを表示中';
    renderTargetDraft();
}
async function reloadTargetEditor(){
    if(targetDirty&&!confirm('未保存のターゲット編集を破棄しますか？'))return;
    targetEditorBusy=true;updateTargetEditorControls();
    try{setTargetEditor(await api('/api/measurement/target-editor'));}
    catch(e){$('target-editor-status').textContent=e.message;}
    finally{targetEditorBusy=false;setMultiControls();}
}
$('target-editor-reload').onclick=reloadTargetEditor;
$('target-editor-load').onclick=()=>{
    if(!targetEditor||$('target-editor-load').disabled)return;
    if(targetDirty&&!confirm('未保存のターゲット編集を置き換えますか？'))return;
    const id=$('target-editor-preset').value;
    const profile=id==='custom'?targetEditor.custom:targetEditor.presets.find(p=>p.id===id);
    if(!profile)return;
    targetDraft=JSON.parse(JSON.stringify(profile.target_points));
    if(id==='custom'){targetDirty=false;$('target-editor-status').textContent='保存済みの手動ターゲットを読み込みました。';}
    else changeTargetDraft();
    renderTargetDraft();
};
$('target-add-point').onclick=()=>{
    if($('target-add-point').disabled)return;
    let widest=0;
    for(let i=1;i<targetDraft.length-1;i++){
        if(targetDraft[i+1][0]/targetDraft[i][0]>targetDraft[widest+1][0]/targetDraft[widest][0])widest=i;
    }
    const a=targetDraft[widest],b=targetDraft[widest+1];
    const midpoint=Math.sqrt(a[0]*b[0]),rounded=Math.round(midpoint*10)/10;
    targetDraft.splice(widest+1,0,[rounded>a[0]&&rounded<b[0]?rounded:midpoint,Math.round((a[1]+b[1])*5)/10]);
    changeTargetDraft();renderTargetDraft();
};
function targetPointer(event){
    const canvas=$('target-editor-chart'),rect=canvas.getBoundingClientRect();
    return [(event.clientX-rect.left)*canvas.width/rect.width,(event.clientY-rect.top)*canvas.height/rect.height];
}
$('target-editor-chart').onpointerdown=event=>{
    if(!validTargetDraft()||busy||starting||targetEditorBusy)return;
    const [px,py]=targetPointer(event),g=targetGeometry();
    const rect=$('target-editor-chart').getBoundingClientRect(),radius=Math.max(14,12*$('target-editor-chart').width/rect.width);
    const index=targetDraft.findIndex(([hz,gain])=>Math.hypot(g.x(hz)-px,g.y(gain)-py)<=radius);
    if(index<0)return;
    targetDrag=index;$('target-editor-chart').setPointerCapture(event.pointerId);event.preventDefault();
};
$('target-editor-chart').onpointermove=event=>{
    if(targetDrag===null)return;
    const [,py]=targetPointer(event),g=targetGeometry();
    const gain=Math.round(Math.max(g.min,Math.min(g.max,g.gain(py)))*10)/10;
    targetDraft[targetDrag][1]=gain;targetInputs[targetDrag][1].value=gain;
    changeTargetDraft();
};
$('target-editor-chart').onpointerup=$('target-editor-chart').onpointercancel=()=>{targetDrag=null;};
async function saveTargetEditor(designAfter){
    if(!validTargetDraft()||targetEditorBusy||busy)return;
    if(targetDirty){
        targetEditorBusy=true;setMultiControls();
        try{setTargetEditor(await api('/api/measurement/target-editor',{points:targetDraft,revision:targetEditor.revision}));await refreshHatOptions();$('hat-target').value='custom';await refreshHatTargetPreview();}
        catch(e){$('target-editor-status').textContent=e.message;return;}
        finally{targetEditorBusy=false;setMultiControls();}
    }
    if(designAfter)await startDesign('custom');
}
$('target-save').onclick=()=>saveTargetEditor(false);
$('target-save-design').onclick=()=>saveTargetEditor(true);
$('target-editor').ontoggle=()=>{if($('target-editor').open&&!targetEditor&&!targetEditorBusy)reloadTargetEditor();};
$('design-edit-target').onclick=async()=>{
    if($('design-edit-target').disabled)return;
    if(targetDirty&&!confirm('未保存のターゲット編集を置き換えますか？'))return;
    const candidate=latestCandidate;
    if(!targetEditor)await reloadTargetEditor();
    if(!targetEditor)return;
    targetDraft=JSON.parse(JSON.stringify(candidate.design_settings.target_points));
    $('target-editor-preset').value=candidate.target_profile?.id||'standard';
    changeTargetDraft();renderTargetDraft();
    $('target-editor').open=true;$('target-editor').scrollIntoView({block:'start'});
};
function renderTargetOptions(){
    const selected=latestCandidate?.target_profile?.id||'';
    const key=JSON.stringify([selected,candidateOptions]);
    if(key===targetOptionsKey)return;
    targetOptionsKey=key;
    $('target-options').replaceChildren();
    $('apply-target-select').replaceChildren();
    for(const option of candidateOptions){
        const profile=option.target_profile;
        const button=node('button');
        button.type='button';button.className='target-option';button.setAttribute('aria-pressed',String(profile.id===selected));
        button.append(node('strong',profile.name),node('span',profile.description),
            node('small',`PEQ ${option.filter_count}本 · 予測改善 ${option.predicted_improvement_db.toFixed(2)} dB · ${option.meets_prediction_threshold?'基準達成':'基準未達'}`));
        button.onclick=()=>chooseTarget(profile.id);$('target-options').append(button);
        const entry=node('option',`${profile.name}（PEQ ${option.filter_count}本）`);entry.value=profile.id;$('apply-target-select').append(entry);
    }
    $('apply-target-label').hidden=candidateOptions.length<2;
    $('apply-target-select').value=selected;
}
async function chooseTarget(id){
    const option=candidateOptions.find(row=>row.target_profile.id===id), measurement=latestCandidate?.measurement_id;
    if(!option||!measurement||id===latestCandidate.target_profile?.id||busy||profileBusy||targetSelecting||needsRestore())return;
    targetSelecting=true;updateProfileControls();$('target-choice-message').textContent='候補を読込中';
    try{
        const selected=await api('/api/measurement/design-candidate?id='+encodeURIComponent(measurement)+'&target='+encodeURIComponent(id)+'&revision='+encodeURIComponent(option.revision));
        if(latestCandidate?.measurement_id!==measurement||!candidateOptions.some(row=>row.revision===selected.revision))return;
        latestCandidate=selected;preparedTrial=null;$('trial-confirm').checked=false;
        $('target-choice-message').textContent='';$('profile-message').textContent='';
        designGraph(selected);renderTargetOptions();
    }catch(e){$('target-choice-message').textContent=e.message;}
    finally{targetSelecting=false;renderTargetOptions();$('apply-target-select').value=latestCandidate?.target_profile?.id||'';updateProfileControls();}
}
$('apply-target-select').onchange=() => chooseTarget($('apply-target-select').value);
for(const id of ['design-mode','design-center','design-left','design-right'])$(id).onchange=()=>{$('design-confirm').checked=false;setMultiControls();};
$('design-confirm').onchange=setMultiControls;
async function refreshHistory(preferredCenter){
    try{
        const history=await api('/api/measurement/history');
        measurementHistory=history;renderMeasurementOverview();
        for(const [id,position] of [['design-center','listening_center'],['design-left','listening_left'],['design-right','listening_right']]){
            const select=$(id),previous=select.value;select.replaceChildren();const empty=node('option','測定を選択');empty.value='';select.append(empty);
            for(const r of history.filter(row=>row.position===position&&row.current_baseline!==false&&(row.comparable||
                (position==='listening_center'&&row.complete&&row.channels.join(',')==='1,2')))){
                const option=node('option',new Date(r.finished_at).toLocaleString()+' · '+r.id.slice(0,8));option.value=r.id;select.append(option);
            }
            const preferred=id==='design-center'&&preferredCenter?preferredCenter:previous;
            if(preferred&&[...select.options].some(option=>option.value===preferred))select.value=preferred;
            else if(select.options.length>1)select.selectedIndex=1;
        }
        $('design-history-status').textContent='構成・校正を記録した完了測定を選択できます。旧測定は中央1点設計に利用できます。';
    }catch(e){$('design-history-status').textContent=e.message;$('measurement-history-note').textContent='測定履歴の取得に失敗しました。'+e.message;}setMultiControls();renderMeasurementOverview();updateWorkflow();
}
$('design-history-refresh').onclick=refreshHistory;refreshHistory();
function designGraph(candidate){
    $('design-content').hidden=!candidate;
    if(!candidate)return;
    const c=candidate,canvas=$('design-chart'),ctx=canvas.getContext('2d');
    const f=c.frequency_hz,[validLo,validHi]=c.evaluation_hz;
    const measuredRange=latestMeasurementStatus?.id===c.measurement_id?latestMeasurementStatus.report?.measurement_hz:null;
    const [lo,hi]=measuredRange||c.evaluation_hz;
    const validRanges=c.evaluation_ranges_hz||[[validLo,validHi]];
    const left=72,right=canvas.width-22,top=20,bottom=canvas.height-42;
    const curves=[{label:'ターゲット',values:c.target_db,color:'#e3e3e3',dash:[2,4]}];
    for(const r of c.channels){
        const label=r.channel===1?'左':'右',color=colors[r.channel-1];
        curves.push(
            {label:label+' 実測',values:r.before_db,color,dash:r.channel===1?[]:[12,3]},
            {label:label+' 予測',values:r.predicted_db,color,dash:r.channel===1?[7,4]:[7,3,2,3]}
        );
    }
    const all=curves.flatMap(r=>r.values),min=Math.floor(Math.min(...all)/5)*5-5,max=Math.ceil(Math.max(...all)/5)*5+5;
    const x=hz=>left+Math.log(hz/lo)/Math.log(hi/lo)*(right-left),y=v=>bottom-(v-min)/(max-min)*(bottom-top);
    ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#131d26';ctx.fillRect(left,top,right-left,bottom-top);
    ctx.fillStyle='#29303a';
    let edge=lo;
    for(const [start,end] of validRanges){
        if(start>edge)ctx.fillRect(x(edge),top,x(start)-x(edge),bottom-top);
        edge=end;
    }
    if(edge<hi)ctx.fillRect(x(edge),top,x(hi)-x(edge),bottom-top);
    ctx.font='13px system-ui';ctx.fillStyle='#abb9c8';ctx.strokeStyle='#344452';ctx.lineWidth=1;
    for(const hz of [200,300,500,1000,2000,4000,8000,12000]){if(hz<lo||hz>hi)continue;ctx.beginPath();ctx.moveTo(x(hz),top);ctx.lineTo(x(hz),bottom);ctx.stroke();ctx.textAlign='center';ctx.fillText(hz>=1000?hz/1000+'k':hz,x(hz),bottom+20);}
    for(let v=Math.ceil(min/5)*5;v<=max;v+=5){ctx.beginPath();ctx.moveTo(left,y(v));ctx.lineTo(right,y(v));ctx.stroke();ctx.textAlign='right';ctx.fillText(v+' dB',left-8,y(v)+4);}
    $('design-legend').replaceChildren();
    for(const r of curves){
        ctx.strokeStyle=r.color;ctx.lineWidth=2;ctx.setLineDash(r.dash);ctx.beginPath();
        r.values.forEach((v,i)=>{if(i&&f[i]/f[i-1]<=2**(1/120)*(1+1e-8))ctx.lineTo(x(f[i]),y(v));else ctx.moveTo(x(f[i]),y(v));});
        ctx.stroke();
        const item=node('span'),sample=node('canvas');
        item.className='design-legend-item';
        sample.width=48;sample.height=12;sample.setAttribute('aria-hidden','true');
        const line=sample.getContext('2d');
        line.strokeStyle=r.color;line.lineWidth=2;line.setLineDash(r.dash);
        line.beginPath();line.moveTo(0,6);line.lineTo(48,6);line.stroke();
        item.append(sample,node('span',r.label));$('design-legend').append(item);
    }
    if(validRanges.length>1||validLo>lo||validHi<hi){
        const label=node('span','共通有効帯域外');label.className='invalid-band-legend';$('design-legend').append(label);
    }
    ctx.setLineDash([]);ctx.textAlign='right';ctx.fillText('Hz',right,bottom+35);
    const filterCount=c.channels.reduce((sum,row)=>sum+row.filters.length,0);
    $('design-status').textContent=filterCount?'設計完了':'設計完了・候補0本';
    $('design-result-summary').textContent=`${c.target_profile?.name||'標準'} · ${c.measurement_positions?.length||1}点 · ${c.measurement_id.slice(0,8)} · PEQ ${filterCount}本 · 予測改善 ${c.predicted_improvement_db.toFixed(2)} dB / 基準 ${c.prediction_threshold_db.toFixed(2)} dB · ${c.meets_prediction_threshold?'予測基準達成':'予測基準未達'} · 測定範囲 ${lo}–${hi} Hz · 共通有効帯域 ${validRanges.map(b=>b.map(Math.round).join('–')+' Hz').join('、')}`+(filterCount?'':' · 追加PEQは選ばれませんでした。');
    const table=node('table'),head=node('tr');for(const h of ['出力','補正前誤差','予測誤差','PEQ候補'])head.append(node('th',h));const thead=node('thead');thead.append(head);table.append(thead);
    const tbody=node('tbody');for(const r of c.channels){const tr=node('tr');const filters=r.filters.map(f=>`${f.frequency_hz} Hz / ${f.gain_db} dB / Q ${f.q}`).join('、')||'なし';for(const v of [r.channel===1?'左':'右',r.before_error_db.toFixed(2)+' dB',r.predicted_error_db.toFixed(2)+' dB',filters])tr.append(node('td',v));tbody.append(tr);}table.append(tbody);$('design-metrics').replaceChildren(table);
    if(c.position_metrics){const summary=node('p',c.position_metrics.map(r=>`${positionLabels[r.position]} ${r.before_db.toFixed(2)} → ${r.predicted_db.toFixed(2)} dB`).join(' / '));$('design-metrics').append(summary);}
}
async function startDesign(preferred=null){
    const id=$('design-center').value;
    if(!id||$('design-start').disabled)return;
    const multi=$('design-mode').value==='multi';
    const request=multi?{id,additional:[$('design-left').value,$('design-right').value],confirmed:true}:{id};
    $('design-action-message').textContent='';
    starting=true;setControls();setMultiControls();
    try{await api('/api/measurement/design',request);preferredTarget=preferred;busy=true;$('design-confirm').checked=false;$('design-status').textContent='設計中';}
    catch(e){$('design-action-message').textContent=e.message;}
    finally{starting=false;setControls();setMultiControls();}
}
$('design-start').onclick=()=>startDesign();
function updateWorkflow(){
    const status=latestMeasurementStatus;
    const centerReady=!!$('design-center').value;
    $('workflow-measure').textContent=status?.running?'測定中':centerReady?'設計用データあり':'中央・左右を測定';
    $('workflow-design').textContent=status?.design_running?'設計中':latestCandidate?
        (latestCandidate.channels.some(row=>row.filters.length)?'設計候補あり':'補正候補なし'):centerReady?'設計可能':'測定待ち';
    const active=currentTrial&&lastLiveConfiguration===currentTrial.manifest.b_hash;
    $('workflow-apply').textContent=active?(currentTrial.status.state==='playback_active'?'試聴用PEQ適用中':'試験適用中'):needsRestore()?'基準構成の復元待ち':preparedTrial&&preparedTrial.baseline_hash===lastLiveConfiguration?'構成検証済':latestCandidate?.channels.some(row=>row.filters.length)?'適用構成を検証':'候補待ち';
}
async function poll(){
    try{const s=await api('/api/measurement/status');const wasBusy=busy;busy=s.busy;latestMeasurementStatus=s;if(s.running||s.trial_running||['playback_active','restore_failed','restored_muted'].includes(s.trial?.status.state))$('usb-workflow').open=true;setControls();renderMeasurementOverview();const p=s.progress;
        if(!s.running&&!s.trial_running&&token){token=null;sessionStorage.removeItem('raspi-measurement-token');$('measure-monitor').textContent='監視終了';}
        $('measure-status').textContent=s.running?(p?.stage||'準備')+(p?.channel?' · '+(p.channel===1?'左ch':'右ch'):'')+(p?.repeat?` · ${p.repeat}/${p.repeats}反復`:''):s.failure?.reason||(s.report?.complete?'測定完了':s.id?'停止・結果待ち':'待機中');
        const l=p?.level||s.last_level;const last=s.last_level; $('measure-level').textContent=l?`${l.attempt}回目 · 信号 ${db(l.input_dbfs)} · 最終上限 ${db(l.output_limit_dbfs)}`+(Number.isFinite(l.snr_db)?` · SNR ${l.snr_db.toFixed(1)} / ${l.target_snr_db} dB`:Number.isFinite(last?.snr_db)?` · 前回SNR ${last.snr_db.toFixed(1)} / ${last.target_snr_db} dB`:''):'';
        if(s.report && s.report.channels.length){$('report-status').textContent=(s.report_current_baseline===false?'以前のDSP基準での測定（再測定が必要）':s.report.complete?'実測完了':'途中結果')+' · '+positionLabels[s.report.position]+' · '+s.report.unit+' · '+s.report.smoothing+' · '+s.id;graph(s.report);}else if(reportId!==s.id){$('response-chart').getContext('2d').clearRect(0,0,$('response-chart').width,$('response-chart').height);$('response-legend').replaceChildren();$('report-metrics').replaceChildren();$('report-status').textContent=s.failure?'品質不足・実測応答未確定':'測定後に表示します';}
        candidateOptions=s.candidate_options||[];
        if(!s.candidate||latestCandidate?.measurement_id!==s.candidate.measurement_id||
            !candidateOptions.some(row=>row.revision===latestCandidate?.revision))latestCandidate=s.candidate;
        renderTargetOptions();renderTrialState(s.trial,s.trial_running);updateProfileControls();designGraph(latestCandidate);
        if(!s.busy&&preferredTarget){
            const target=preferredTarget;preferredTarget=null;
            if(!s.design_failure&&candidateOptions.some(row=>row.target_profile.id===target))await chooseTarget(target);
        }
        if(s.design_running)$('design-status').textContent='PEQ候補を設計中';
        else if(s.design_failure)$('design-status').textContent=s.design_failure.reason;
        else if(!s.candidate)$('design-status').textContent=s.report_current_baseline===false?'現在の基準で再測定してください':'左右の実測完了後に設計できます';
        if((reportId!==s.id&&!s.running)||(!s.busy&&wasBusy)){
            refreshHistory(s.report?.complete&&s.report.position==='listening_center'?s.id:undefined);
        }
        setMultiControls();
        reportId=s.id;
    }catch(e){$('message').textContent=e.message;}setTimeout(poll,1000);
}
poll();

refreshHatSettings();

let hatPlaybackId=null, hatProtectedPlayback=false, hatResultKey=null, hatResultState=null, hatSelectedReport=null, hatHistoryRun=null;
let hatToken=sessionStorage.getItem('raspi-hat-token'), hatRevision=null;
let hatProvisionalBusy=false;
let hatHeartbeatBusy=false;
let hatAuditionToken=sessionStorage.getItem('raspi-hat-audition');
let hatAuditionHeartbeatBusy=false;
let hatOptions=null, hatTargetPreview=null, hatTargetRequest=0;
let hatResumeRequest=null, hatResumeSent=null;
function hatPositionName(position){
    return ({driver_center:'運転席中央',driver_left:'運転席左',driver_right:'運転席右'})[position]||position;
}
function hatSelectedTargets(){
    return [$('hat-target').value,...Array.from($('hat-target-modifiers').querySelectorAll('input:checked'),input=>input.value)];
}
async function refreshHatTargetPreview(){
    const request=++hatTargetRequest;
    hatTargetPreview=null;
    $('hat-offline-results').replaceChildren();
    updateOfflineButton();
    const canvas=$('hat-target-preview'),ctx=canvas.getContext('2d');
    ctx.clearRect(0,0,canvas.width,canvas.height);
    $('hat-target-preview-status').textContent='合成曲線を確認中';
    try{
        const query=new URLSearchParams({revision:hatOptions.revision});
        for(const target of hatSelectedTargets())query.append('target',target);
        const result=await api('/api/hat/target-preview?'+query);
        if(request!==hatTargetRequest)return;
        hatTargetPreview=result;
        updateOfflineButton();
        $('hat-target-preview-status').textContent=result.name+' · 合成目標曲線（相対 dB）';
        const left=48,right=canvas.width-20,top=14,bottom=canvas.height-32;
        const limits=hatOptions.target_limits;
        const [low,high]=limits.frequency_hz,[min,max]=limits.gain_db;
        const x=f=>left+Math.log(f/low)/Math.log(high/low)*(right-left);
        const y=v=>bottom-(v-min)/(max-min)*(bottom-top);
        ctx.fillStyle='#131d26';ctx.fillRect(left,top,right-left,bottom-top);
        ctx.font='12px system-ui';ctx.fillStyle='#abb9c8';ctx.strokeStyle='#344452';
        for(const hz of [20,50,100,200,500,1000,2000,5000,10000,20000].filter(f=>f>=low&&f<=high)){
            ctx.beginPath();ctx.moveTo(x(hz),top);ctx.lineTo(x(hz),bottom);ctx.stroke();ctx.textAlign='center';ctx.fillText(hz>=1000?hz/1000+'k':hz,x(hz),bottom+18);
        }
        for(const value of [min,0,max]){ctx.beginPath();ctx.moveTo(left,y(value));ctx.lineTo(right,y(value));ctx.stroke();ctx.textAlign='right';ctx.fillText(value+' dB',left-5,y(value)+4);}
        ctx.beginPath();ctx.strokeStyle='#86c9a0';ctx.lineWidth=2;
        const points=result.target_points;
        ctx.moveTo(x(low),y(points[0][1]));
        for(const [frequency,gain] of points)ctx.lineTo(x(frequency),y(gain));
        ctx.lineTo(x(high),y(points[points.length-1][1]));ctx.stroke();
    }catch(e){if(request===hatTargetRequest)$('hat-target-preview-status').textContent=e.message;}
}
$('hat-target').onchange=refreshHatTargetPreview;
async function refreshHatOptions(){
    try{
        const state=await api('/api/hat/options');
        $('hat-purpose').querySelector('option[value="slots"]').disabled=!state.slot_feedback_revision||state.positions?.length!==3;
        const layout=$('hat-layout'), previousLayout=layout.value;
        const positions=state.positions||[];
        layout.replaceChildren();
        for(const position of positions){const option=node('option','固定1点 · '+hatPositionName(position));option.value=position;layout.append(option);}
        if(!positions.length){const option=node('option','固定1点');option.value='single';layout.append(option);}
        if(positions.length>1){
            const multi=node('option',positions.length+'点 · '+positions.map(hatPositionName).join(' → '));
            multi.value='multi';layout.append(multi);
        }
        if([...layout.options].some(option=>option.value===previousLayout))layout.value=previousLayout;
        const select=$('hat-target'),previous=select.value,selected=new Set(hatSelectedTargets());
        select.replaceChildren();
        const modifiers=$('hat-target-modifiers');modifiers.replaceChildren();
        for(const target of state.targets){
            if(['standard','custom'].includes(target.id)){const option=node('option',target.name);option.value=target.id;select.append(option);}
            else{const label=node('label'),input=node('input');input.type='checkbox';input.value=target.id;input.checked=selected.has(target.id);input.onchange=refreshHatTargetPreview;label.append(input,node('span',target.name));modifiers.append(label);}
        }
        if([...select.options].some(option=>option.value===previous))select.value=previous;
        $('hat-base-target').hidden=select.options.length<=1;
        if(!hatOptions){
            const limits=state.dirac_limits_hz||[];
            $('exchange-low').value=limits[0]??'';
            $('exchange-high').value=limits[1]??'';
            $('hat-snr-mode').value=state.snr_mode;
            $('hat-filter-mode').value=state.advanced&&(state.advanced.fir_default||state.crossover?.enabled_default)?'compare':'iir';
            $('hat-timing').checked=Boolean(state.advanced?.timing_default||state.crossover?.enabled_default);
            $('hat-cross-mode').value='off';
            $('hat-diagnostic-optimization').checked=Boolean(state.diagnostics?.optimization_default);
            if(state.diagnostics)$('hat-diagnostic-reference').value=state.diagnostics.reference_spl_db;
            if(state.crossover?.trials?.length) setCrossFields(state.crossover.trials[0]);
        }
        const trials=state.crossover?.trials||[];
        $('hat-cross-description').textContent=trials.length?'探索候補 '+trials.map(t=>t.frequency_hz+' Hz / '+t.family+' '+t.order+'次').join(' · '):'クロスオーバーの出力割当を確認してください。';
        renderDesignFields();
        if(JSON.stringify(hatOptions?.line_references)!==JSON.stringify(state.line_references)){
            diagnosticRenderKey=hatResultKey=null;
        }
        hatOptions=state;
        showLineReferences();
        updatePurpose();
        captureGuide(state.development);
        $('hat-options-status').textContent=state.advanced?'FIR '+state.advanced.fir_taps+'タップ · 時間補正上限 '+state.advanced.timing_max_ms+' ms':'高度補正設定なし';
        await refreshHatTargetPreview();
    }catch(e){$('hat-options-status').textContent=e.message;}
}
$('hat-options-refresh').onclick=refreshHatOptions;
function crossDescription(trial){
    return trial.frequency_hz+' Hz / '+(trial.family==='linkwitz_riley'?'Linkwitz-Riley':'Butterworth')+' '+trial.order+'次（'+(6*trial.order)+' dB/oct）';
}
let beforeDevelopment=null;
let optBusy=false,optTimer,optData=null;
let workMode='capture', lastPurpose='auto', sourceRequest=0, loadingSources=false;
const workButtons=document.querySelectorAll('#measure [data-work]');
function selectWork(mode){
    if(workMode==='other')lastPurpose=$('hat-purpose').value;
    workMode=mode;
    if(mode==='saved')$('design-actions').before($('design-preferences'));
    else $('measurement-preferences').append($('design-preferences'));
    $('tone-heading').hidden=mode!=='saved';
    for(const button of workButtons)button.setAttribute('aria-pressed',String(button.dataset.work===mode));
    $('capture-overview').hidden=mode!=='capture';
    $('other-options').hidden=$('hat-acoustic-diagnostic').hidden=mode!=='other';
    $('design-preferences').hidden=mode==='capture';
    $('hat-offline-design').hidden=$('design-actions').hidden=mode!=='saved';
    $('measurement-actions').hidden=mode==='saved';
    $('hat-purpose').value=mode==='other'?lastPurpose:'development';
    $('hat-confirm').checked=false;
    updatePurpose();
    updateStartState();
    if(mode==='saved'&&!hatOfflineBusy)refreshOfflineSources();
    if(mode==='other'&&$('hat-input-reuse').checked)refreshOfflineSources();
}
for(const button of workButtons)button.onclick=()=>{
    if(button.dataset.work==='saved'){location.hash='design';return;}
    selectWork(button.dataset.work);
};
function followMeasureLink(){
    const id=location.hash.slice(1);
    if(id==='design'||id==='optimization-panel'){selectWork('saved');return;}
    if(!$('measure').hidden&&workMode==='saved')selectWork('capture');
    if(!['target-editor','hat-offline-design','hat-acoustic-diagnostic','hat-crossover-editor'].includes(id))return;
    selectWork(['target-editor','hat-offline-design'].includes(id)?'saved':'other');
    showView();
    if($(id).tagName==='DETAILS')$(id).open=true;
    $(id).scrollIntoView({block:'start'});
}
window.addEventListener('hashchange',followMeasureLink);
function captureGuide(plan){
    $('capture-positions').replaceChildren(...(plan?.positions||[]).map(p=>node('li',hatPositionName(p))));
    $('capture-guide').textContent=plan?
        [Math.ceil((plan.estimated_with_moves_seconds||plan.estimated_seconds)/60)+'分程度',
         $('hat-snr-mode').selectedOptions[0].textContent,crossDescription(plan.fixed_crossover_trial)].join(' · '):
        developmentSummary(null);
    $('capture-detail').textContent=developmentSummary(plan);
}
function updateOfflineButton(){
    const locked=hatStarting||hatRunning||hatOfflineBusy||busy;
    $('hat-offline-start').disabled=locked||loadingSources||workMode!=='saved'||
        !$('hat-offline-source').value||!hatTargetPreview||!hatRevision;
    $('hat-offline-refresh').disabled=locked||loadingSources;
    $('hat-offline-source').disabled=locked||loadingSources;
    for(const button of workButtons)button.disabled=hatStarting||hatOfflineBusy||hatRunning;
    syncOptimization();
}

function developmentSummary(plan){
    if(!plan)return hatOptions?.development_unavailable||'3点測定の条件を確認できません。設定を確認してください。';
    const paths=plan.outputs.length+plan.groups.length;
    const band=(plan.joint_ranges_hz||[]).map(([lo,hi])=>lo.toFixed(1)+'〜'+hi.toFixed(1)+' Hz').join('、');
    const short=Object.keys(plan.unsupported_ranges_hz||{});
    return plan.positions.map(hatPositionName).join(' → ')+'。各地点で個別 '+plan.outputs.length+' 出力と左・右・同相全体の '+paths+' 経路を通常と共通時間基準で各 '+plan.repeats+' 回、計 '+plan.sweeps+' スイープ（各 '+plan.duration_s+' 秒）。歪み診断 '+plan.diagnostic_paths+' 経路。SNR不足・一部の同期不良は同じ音量で各反復 '+plan.retries_per_repeat+' 回まで再試行。移動・再試行を除く目安 '+Math.ceil(plan.estimated_seconds/60)+' 分。マイク移動時はミュートして確認を待ちます。'+
        (band?' クロスの比較には振幅・独立位相 '+band+' が必要です。':'')+
        (short.length?' 測定帯域の端で比較できない出力 '+short.join('、')+'。保護帯域は維持します。':'')+
        (plan.estimated_with_moves_seconds?' 移動見込みを含め約'+Math.ceil(plan.estimated_with_moves_seconds/60)+'分。位相の帯域内SNR不足と経路確認済みの歪み診断の基本波SNR不足も同じレベルで各1回まで補足。':'');
}
function updatePurpose(){
    const purpose=$('hat-purpose').value, input=purpose==='input';
    const cross=$('hat-cross-mode');
    const development=purpose==='development',plan=hatOptions?.development;
    const pair=purpose==='slots';
    $('hat-slot-pair').hidden=!pair;
    const independent=purpose==='branches';
    if(!development&&beforeDevelopment){
        for(const [id,value] of Object.entries(beforeDevelopment))$(id).value=value;
        beforeDevelopment=null;
    }
    if(pair){
        $('hat-layout').value='multi';
        cross.value='off';
        $('hat-diagnostic-optimization').checked=true;
    }
    if(development&&plan){
        if(!beforeDevelopment)beforeDevelopment=Object.fromEntries(
            ['hat-layout','hat-snr-mode','hat-cross-mode','hat-cross-family','hat-cross-order','hat-cross-frequency'].map(id=>[id,$(id).value]));
        $('hat-layout').value='multi';
        $('hat-snr-mode').value=plan.snr_mode;
        cross.value='fixed';
        setCrossFields(plan.fixed_crossover_trial);
    }
    $('hat-snr-mode').disabled=development||busy||hatRunning;
    if(independent)cross.value='fixed';
    cross.disabled=pair||independent||development||busy||hatRunning||!hatOptions?.crossover;
    if(purpose!=='auto'&&['auto','manual'].includes(cross.value))cross.value='off';
    for(const option of cross.options)if(['auto','manual'].includes(option.value))option.disabled=purpose!=='auto';
    if(input&&hatOptions?.positions?.length===3)$('hat-layout').value='multi';
    $('hat-layout').disabled=development||input||pair||hatRunning||busy;
    $('reuse-options').hidden=!input;
    $('hat-retry-box').hidden=purpose!=='baseline';
    if(purpose!=='baseline')$('hat-retry').value='';
    $('reuse-source').hidden=!input||!$('hat-input-reuse').checked;
    $('hat-crossover-editor').hidden=purpose!=='auto';
    if(purpose!=='auto')$('hat-peq-manual').checked=$('hat-delay-manual').checked=false;
    $('hat-purpose-guide').textContent={
        auto:'基準 A → 設計・候補の実測 B → 復元基準 A2 → 採否判定。合格後に試聴と保存ができます。',
        branches:'固定クロスで4出力を個別測定。各chでPEQ・FIR・併用・補正なしを選び、左右と全体を実測検証します。現在の入力EQを重ねず、新しい候補を設計します。',
        development:developmentSummary(plan),
        baseline:'基準 A と共通時間基準・合成応答を収録し、開始前の構成へ復元します。',
        slots:'設計候補を基準とは別のスロットに保存して選択。3地点で左・右・全体の A→B→A2 を比較。合格時は共通入力PEQの既存1本を最大±1 dBのカット範囲で調整し、最大2回まで実測。元の再生構成に戻し、合格候補は履歴から書き出せます。',
        input:'出力条件を固定し、左右の入力 EQ を共同設計します。各地点で L・R・同時の応答を検証します。'
    }[purpose];
    $('hat-start').textContent={auto:'自動補正を開始',branches:'4ch独立測定・設計を開始',baseline:'基準 A を測定',development:'条件を確認して3点測定へ',input:'入力 EQ の測定・検証を開始',slots:'スロット比較の条件を確認'}[purpose];
    const specified=['manual','fixed'].includes(cross.value);
    for(const key of ['frequency','order','family'])$('hat-cross-'+key).parentElement.hidden=!specified;
    $('hat-cross-description').hidden=cross.value!=='auto';
    const current=(hatConfig?.outputs||[]).filter(r=>r.enabled&&!r.muted).flatMap(r=>
        (r.crossover||[]).map(c=>r.name+' '+(c.type==='highpass'?'HPF':'LPF')+' '+crossDescription(c)));
    $('cross-summary').textContent=cross.value==='off'?(current.join(' · ')||'追加クロスなし。各出力の保護フィルターを維持します。'):
        cross.value==='fixed'?'指定値を基準 A から固定。条件が変わると過去の A は再利用できません。':
        '基準 A の後で候補を実測比較します。';
}
for(const id of ['hat-purpose','hat-slot-a','hat-slot-b','hat-layout','hat-cross-mode','hat-input-reuse','hat-reuse-source']){
    $(id).addEventListener('change',()=>{
        $('hat-confirm').checked=false;
        updatePurpose();
        if(id==='hat-purpose'&&$('hat-purpose').value==='branches'){
            setCrossFields({frequency_hz:95,family:'linkwitz_riley',order:4});
            updatePurpose();
        }
        if(id==='hat-input-reuse'&&$('hat-input-reuse').checked)refreshOfflineSources();
        updateStartState();
    });
}
function updateStartState(){
    const rows=hatConfig?.outputs.filter(r=>r.enabled&&!r.muted&&r.approved)||[];
    const multi=$('hat-layout').value==='multi', input=$('hat-purpose').value==='input';
    const reason=workMode==='saved'?'保存データで設計中です。':hatRunning?'測定または起動処理が進行中です。':hatStarting?'開始処理中です。':
        hatPending?'比較・履歴画面で現在の候補を採用または復元してください。':
        busy||hatSettingsBusy||sourceBusy||hatOfflineBusy?'他の処理が完了するまでお待ちください。':
        !hatOptions||!hatTargetPreview||!hatRevision?'設計条件とターゲットの読み込みを確認してください。':
        !rows.length||rows.some(r=>!r.measurement_hz||!r.correction_hz||!hatOptions.approved_levels?.[r.id])?'機器設定で出力の測定帯域を確認してください。':
        $('hat-purpose').value==='development'&&(!hatOptions.development||!multi)?developmentSummary(null):
        input&&(!multi||hatOptions.positions.length!==3)?'入力 EQ の検証には3地点が必要です。':
        input&&$('hat-input-reuse').checked&&!$('hat-reuse-source').value?'再利用する3地点の基準 A を選択してください。':
        multi&&rows.length>1&&!hatConfig.hat_workflow?.combined_measurement_groups?.length?'合成測定の設定を確認してください。':
        !liveState?.available?'DSPとの接続を確認してください。':liveState.muted!==true?'再生画面で測定モードに切り替えてください。':'';
    $('hat-ready').textContent=reason||'開始前に条件を確認します。測定中は画面を開いたまま監視してください。';
    $('hat-line-skip-row').hidden=['baseline','development'].includes($('hat-purpose').value)||
        (input&&$('hat-input-reuse').checked)||!Object.values(hatOptions?.line_references||{}).some(r=>r.source_run&&!r.error);
    $('hat-start').disabled=Boolean(reason);
    updateOfflineButton();
    $('prepare-link').hidden=liveState?.muted===true;
}
$('hat-start').onclick=async()=>{
    updateStartState();
    if(hatStarting||$('hat-start').disabled)return;
    hatStarting=true;
    $('hat-start').disabled=true;
    hatAlert('');
    try{
        const filterMode='compare';
        const budget=$('hat-layout').value==='multi'?hatOptions?.multipoint_budget:null;
        const angleMatch=hatConfig?.hat_workflow?.calibration_file?.match(/(\d+)deg/i);
        const microphoneAngle=angleMatch?Number(angleMatch[1]):null;
        const microphoneCondition=microphoneAngle===null?'':' マイクの向きを校正ファイルの'+microphoneAngle+'°に合わせてください。';
        const cross=$('hat-cross-mode').value;
        const limits=budget||hatConfig.hat_workflow;
        const retry=$('hat-retry').value;
        const development=$('hat-purpose').value==='development';
        const baseline=development||$('hat-purpose').value==='baseline';
        const line=selectedLineReferences(null,baseline||$('hat-line-skip').checked||
            ($('hat-purpose').value==='input'&&$('hat-input-reuse').checked));
        let slotPair=null,slotDescription='';
        if($('hat-purpose').value==='slots'){
            if(!hatOptions?.slot_feedback_revision||hatOptions.positions?.length!==3)throw Error('スロット比較に対応したWebサービスと3地点の設定が必要です');
            const a=$('hat-slot-a'),b=$('hat-slot-b');
            if(!a.value||!b.value||a.value===b.value)throw Error('基準と候補に異なるスロットを指定してください');
            slotPair={baseline:Number(a.value),candidate:Number(b.value),
                ids:[a.selectedOptions[0].dataset.id,b.selectedOptions[0].dataset.id]};
            slotDescription='基準 '+a.selectedOptions[0].textContent+' → 候補 '+b.selectedOptions[0].textContent+
                ' → 基準。3地点で各スロットのクロス・遅延・EQ・FIRを比較。歪み診断あり。共通入力PEQの既存1本のみ±1 dB以内・ブーストなし。終了時は元に戻してミュート。スロットと起動設定は変更しません。';
        }
        const info=[
            development?developmentSummary(hatOptions.development):'',slotDescription,
            retry?'補足元 '+$('hat-retry').selectedOptions[0].textContent+'。配線、環境、音量、マイク位置・向きが同じことを確認。合格経路を再利用し、欠測経路を反復単位で再収録します。':'',
            $('hat-purpose').selectedOptions[0].textContent,
            $('hat-layout').selectedOptions[0].textContent+' / '+$('hat-snr-mode').selectedOptions[0].textContent,
            'ターゲット　'+hatTargetPreview.name,
            slotPair?'初期測定は保護経路、比較は各保存スロットのクロスを使用':$('hat-cross-mode').selectedOptions[0].textContent+'　'+(['fixed','manual'].includes(cross)?
                crossDescription({frequency_hz:$('hat-cross-frequency').value,family:$('hat-cross-family').value,order:$('hat-cross-order').value}):
                cross==='auto'?$('hat-cross-description').textContent:$('cross-summary').textContent),
            $('hat-delay-manual').checked?'手動の遅延・ゲイン・極性を試験':'',
            $('hat-peq-manual').checked?'手動の PEQ を試験':'',
            $('hat-purpose').value==='input'&&$('hat-input-reuse').checked?'再利用する基準 A　'+$('hat-reuse-source').value.slice(0,8):'',
            '測定帯域と測定時の出力上限　'+Array.from($('hat-measure-conditions').children,row=>row.textContent).join(' ｜ '),
            '最大 '+limits.max_job_seconds/60+' 分、累積音出し '+limits.max_total_signal_seconds/60+' 分',
            baseline?'候補の試験適用なし・電気ループバック測定なし':'候補の試験適用と復元を含みます。フィードバックは初回を含め最大2回です。',
            '停車中に音源を停止し、配線・アンプ音量・マイク位置'+(baseline?'':'・OUT7/IN7 と OUT8/IN8 のライン接続')+'を確認してください。'+microphoneCondition,
            $('hat-snr-mode').value==='engine_running'?'換気を確保し回転数・送風を一定にしてください。':'',
            line.message,'現場で監視し、上記の条件で測定を開始しますか？'
        ];
        if(!confirm(info.filter(Boolean).join('\n')))return;
        if(!hatTargetPreview)throw Error('合成目標曲線を確認してください');
        const options={targets:hatSelectedTargets(),target_revision:hatOptions?.revision,snr_mode:$('hat-snr-mode').value,layout:$('hat-layout').value==='multi'?'multi':'single',
            engine_confirmed:true,fir:filterMode!=='iir',fir_only:filterMode==='fir',timing:$('hat-timing').checked,
            electrical_diagnostics:true,compare_filters:filterMode==='compare',crossover:['auto','manual'].includes($('hat-cross-mode').value),diagnostic_optimization:$('hat-diagnostic-optimization').checked};
        if(microphoneAngle!==null)options.microphone_orientation_deg=microphoneAngle;
        if($('hat-layout').value!=='multi'&&$('hat-layout').value!=='single')options.position=$('hat-layout').value;
        options.virtual_design=!$('hat-delay-manual').checked&&!$('hat-peq-manual').checked&&$('hat-cross-mode').value!=='manual';
        if(slotPair)Object.assign(options,{slot_feedback:slotPair,slot_feedback_revision:hatOptions.slot_feedback_revision,input_eq_only:true,timing:true,
            diagnostic_optimization:true,virtual_design:true});
        if($('hat-purpose').value==='branches'){
            options.independent_outputs=true;
            options.timing=true;
            options.diagnostic_optimization=true;
        }
        if(development){options.development=hatOptions.development;options.diagnostic_optimization=true;}
        if(baseline){options.measurement_only=true;options.virtual_design=true;options.timing=true;options.crossover=false;options.electrical_diagnostics=false;}
        if($('hat-purpose').value==='input'){
            if(options.layout!=='multi'||options.measurement_only||options.crossover||!options.virtual_design)throw Error('入力EQ比較は多点・固定クロス・仮想測定を選択してください');
            options.input_eq_only=true;options.timing=true;
            if($('hat-input-reuse').checked){
                const source=$('hat-reuse-source').value;
                if(!source)throw Error('再利用する3地点の基準Aを選択してください');
                options.input_eq_source=source;options.electrical_diagnostics=false;
            }
        }
        if(retry){
            const [id,position]=$('hat-retry').value.split('/');
            if(!options.measurement_only||options.layout!=='single'||(options.position||hatOptions.positions[0])!==position)
                throw Error('補足対象と同じ単一の測定地点を選択してください');
            options.retry_from=id;
            options.same_conditions_confirmed=true;
        }
        if(budget)options.multipoint_budget=budget;
        if($('hat-cross-mode').value==='fixed') options.fixed_crossover_trial={frequency_hz:Number($('hat-cross-frequency').value),family:$('hat-cross-family').value,order:Number($('hat-cross-order').value)};
        if($('hat-cross-mode').value==='manual'&&!options.measurement_only) options.crossover_trial={frequency_hz:Number($('hat-cross-frequency').value),family:$('hat-cross-family').value,order:Number($('hat-cross-order').value)};
        if(options.crossover&&$('hat-delay-manual').checked){options.manual_delays=readManualDelays();options.manual_output_adjustments=readManualAdjustments();}
        if($('hat-peq-manual').checked){if(options.fir_only)throw Error('手動PEQにはIIR方式を選択してください');options.manual_filters=readManualPEQ();}
        const result=await api('/api/hat/start',{confirmed:true,combined_confirmed:true,loopback_confirmed:options.electrical_diagnostics,
            ...(options.electrical_diagnostics?line.payload:{}),revision:hatRevision,options},120000);
        hatToken=result.token;sessionStorage.setItem('raspi-hat-token',hatToken);
        sendHatHeartbeat();
        hatRunning=true;$('hat-confirm').checked=false;$('hat-combined-confirm').checked=false;$('hat-engine-confirm').checked=false;
        $('hat-history').value='';hatSelectedReport=null;
        $('hat-progress').hidden=false;
        $('hat-progress').scrollIntoView();
    }catch(e){hatAlert(e.message);}
    finally{hatStarting=false;updateStartState();}
};
async function refreshOfflineSources(){
    const select=$('hat-offline-source'), old=select.value;
    const request=++sourceRequest;
    loadingSources=true;
    $('hat-offline-status').textContent='現在の設定で使える測定を確認しています。';
    updateOfflineButton();
    try{
        const sources=await api('/api/hat/offline-sources',undefined,20000);
        if(request!==sourceRequest)return;
        const reuse=$('hat-reuse-source'), prior=reuse.value;
        const triples=sources.filter(row=>row.positions.length===3);
        reuse.replaceChildren(new Option(triples.length?'基準 A を選択':'対応する3地点の基準 A なし',''),
            ...triples.map(row=>new Option(new Date(row.created_at*1000).toLocaleString()+' · '+row.id.slice(0,8),row.id)));
        if(triples.some(row=>row.id===prior))reuse.value=prior;
        updateStartState();
        const ordered=[...triples,...sources.filter(row=>row.positions.length!==3)];
        select.replaceChildren(...ordered.map(row=>new Option(row.positions.length+'点 · '+
            new Date(row.created_at*1000).toLocaleString('ja-JP')+' · '+row.positions.map(hatPositionName).join(' / ')+' · '+row.id.slice(0,8),row.id)));
        if(sources.some(row=>row.id===old))select.value=old;
        if(requestedSource){
            const found=sources.some(r=>r.id===requestedSource);
            select.value=found?requestedSource:'';
            if(!found)hatAlert('元の測定は現在の設定では利用できません。別の基準測定を選んでください。');
            requestedSource=null;
        }
        if(old!==select.value)$('hat-offline-results').replaceChildren();
        updateCoverage();
        if(select.selectedOptions.length)select.title=select.selectedOptions[0].textContent;
        $('hat-offline-status').textContent=ordered.length?
            '利用できる測定 '+sources.length+'件（3点測定 '+triples.length+'件）。測定品質は設計時に確認します。':
            '現在の設定に合う測定がありません。初回は「3点を測定」を選んでください。';
    }catch(error){
        if(request!==sourceRequest)return;
        select.replaceChildren();
        $('hat-reuse-source').replaceChildren();
        $('hat-offline-results').replaceChildren();
        $('hat-offline-status').textContent=error.message;
    }finally{
        if(request===sourceRequest){loadingSources=false;updateStartState();}
    }
}
function renderOptimizationDetails(report,container){
    const fixed=value=>Number.isFinite(value)?value.toFixed(2):'—';
    function tableFor(labels,parent=container){
        const table=node('table'),header=node('tr');
        for(const label of labels)header.append(node('th',label));
        table.append(header);
        parent.append(table);
        return cells=>{
            const row=node('tr');
            for(const cell of cells)row.append(node('td',String(cell??'—')));
            table.append(row);
        };
    }
    for(const study of report.joint_studies||[]){
        if(study.reason)container.append(node('p','クロス・時間差の比較を保留 · '+study.reason));
        for(const domain of study.domains||[]){
            const mode=domain.mode==='baseline'?'基準A':String(domain.mode).toUpperCase();
            container.append(node('h4','クロス・時間差の共同比較 · '+mode+'（予測のみ）'),node('p',domain.reason));
            if(!domain.candidates?.length)continue;
            const describe=t=>t.frequency_hz+' Hz '+({linkwitz_riley:'LR',butterworth:'BW'}[t.family]||t.family)+t.order;
            container.append(node('p','低域 '+domain.low_outputs.join('・')+' ／ 高域 '+domain.high_outputs.join('・')+
                ' · 正の標本差は低域、負の標本差は高域を遅らせます。学習スコアは小さいほど良好です。'));
            const append=tableFor(['クロス','比較数','標本差','低域極性','低域ゲイン (dB)','学習スコア']);
            for(const row of domain.candidates)append([describe(row.trial),row.evaluated,row.relative_delay_samples,
                row.training?(row.low_polarity_multiplier===-1?'反転':'維持'):'—',fixed(row.low_trim_db),fixed(row.training?.score)]);
            const best=domain.selected;
            if(!best)continue;
            container.append(node('p','独立反復で検証した候補 '+describe(best.trial)+' · 目標誤差の平均改善量 '+fixed(best.improvement_db)+
                ' dB · '+(best.validation_passed?'実測待ち':'保留')+(best.requires_new_baseline?' · 新しい基準測定が必要':'')));
            for(const s of best.time_sensitivity||[])container.append(node('p','相対時間のずれ '+fixed(s.relative_time_ms)+
                ' ms を仮定 · 最悪経路の目標誤差改善 '+fixed(s.worst_improvement_db)+' dB · 左右差の最大変化 '+
                fixed(s.worst_lr_change_db)+' dB（正値は左右差の悪化）'));
            const detail=tableFor(['測定点','経路','目標誤差 (dB)','位相差 RMS (°)','打ち消し (dB)']);
            const change=(metric,i)=>fixed(best.validation_before[metric][i])+' → '+fixed(best.validation[metric][i]);
            domain.positions.forEach((pos,p)=>domain.groups.forEach((group,g)=>{
                const i=p*domain.groups.length+g;
                detail([hatPositionName(pos),{left:'左',right:'右',all:'同相全体'}[group]||group,
                    change('target_rms_db',i),change('phase_rms_deg',i),change('cancellation_db',i)]);
            }));
        }
    }
    const input=report.input_eq_design;
    if(input?.weight_sensitivity?.length){
        container.append(node('h4','左右差と目標誤差の重み比較（学習用反復）'),
            node('p','左右のレベル差と形状差の重みだけを変えた参考値です。候補の採否は変えません。'));
        const append=tableFor(['左右差の重み','左 / 右','目標誤差 (dB)','最大地点の左右差 (dB)']);
        for(const r of input.weight_sensitivity)append([r.balance_multiplier+' 倍',r.methods.join(' / '),
            fixed(r.target_rms_db),fixed(r.worst_lr_db)]);
    }
    if(input?.repeat_sensitivity){
        const check=input.repeat_sensitivity;
        container.append(node('h4','反復間の変動に対する予測の安定性'),
            node('p',check.all_non_degraded?'観測した変動幅の範囲で全地点の非悪化を確認。':'反復間の変動で評価が逆転し得ます。実測比較で確認してください。'),
            node('p','最終反復の各帯域を観測した最大差だけ上下させた場合の二乗誤差の改善下限です。負値は悪化の可能性を示します。'));
        const append=tableFor(['地点','反復別の左右差改善 (dB)','変動 RMS (dB)','目標改善下限 (dB²)','左右差改善下限 (dB²)']);
        for(const p of check.points)append([hatPositionName(p.position),p.lr_improvement_db.map(fixed).join(' / '),
            fixed(p.repeat_spread_rms_db),fixed(p.min_target_reduction_db2),fixed(p.min_lr_reduction_db2)]);
    }
    if(report.time_review?.rows?.length){
        const review=report.time_review;
        container.append(node('h4','共通時間基準のインパルス応答 · 左右入力EQ'),
            node('p','最終反復の校正前波形から計算。地点ごとに同じ時間原点を使用します。'+
                (review.validation_passed?'入力EQの予測は実測確認待ちです。':'入力EQの採用は保留です。')));
        for(const r of review.rows){
            const details=node('details');
            details.append(node('summary',hatPositionName(r.position)+' · '+(r.side==='left'?'左':'右')+
                (r.reason?' · '+r.reason:r.corrected?' · 予測と比較':' · 基準Aのみ')));
            container.append(details);
            if(r.reason)continue;
            const append=tableFor(['応答','ピーク (ms)','初期反射 (ms)','先行 (dB)','低域後期 (dB)','群遅延 P10〜P90 (ms)'],details);
            const metrics=[['基準A',r.before]];
            if(r.corrected)metrics.push(['入力EQ予測',r.predicted]);
            for(const [name,m] of metrics)append([name,fixed(m.peak_ms),fixed(m.reflection_ms),fixed(m.pre_energy_db),
                fixed(m.late_low_energy_db),fixed(m.delay_p10_ms)+' 〜 '+fixed(m.delay_p90_ms)]);
            const env=r.envelope,canvas=node('canvas');
            canvas.width=830;canvas.height=166;canvas.style.width='100%';canvas.style.height='auto';
            canvas.setAttribute('aria-label','共通時間原点からのピーク包絡。実線は基準A、破線は入力EQ予測');
            const ctx=canvas.getContext('2d');
            ctx.fillStyle='#fcfcfa';ctx.fillRect(0,0,830,166);ctx.font='13px sans-serif';
            ctx.fillStyle='#344855';
            for(const ms of [-25,0,25,50]){
                const x=40+(ms-env.start_ms)*10;
                ctx.fillText(ms+' ms',x-14,158);ctx.fillRect(x,15,1,124);
            }
            for(const [i,line] of (r.corrected?[env.before,env.predicted]:[env.before]).entries()){
                ctx.strokeStyle=i?'#a43814':'#126588';ctx.lineWidth=2;ctx.setLineDash(i?[5,3]:[]);
                ctx.beginPath();
                line.forEach((v,j)=>ctx.lineTo(40+j*env.step_ms*10,139-122*v));
                ctx.stroke();
            }
            details.append(canvas,node('p','共通最大値を1とした絶対ピーク包絡（0.125 ms刻み）。実線は基準A。'+(r.corrected?'破線は入力EQ予測。':'')),
                node('p','群遅延の比較帯域 '+r.phase_ranges_hz.map(([a,b])=>fixed(a)+'–'+fixed(b)+' Hz').join('、')));
            const windowRow=tableFor(['応答','時間窓 (ms)','有効点数','全長との差 RMS (°)','全長との差 RMS (dB)'],details);
            for(const [name,m] of metrics)for(const w of m.window_sensitivity)windowRow([name,w.window_ms,w.bins,
                fixed(w.phase_change_rms_deg),fixed(w.magnitude_change_rms_db)]);
        }
    }
    const rows=[];
    function addImpulse(label,comparison){
        const impulse=comparison?.selected_impulse;
        if(!impulse)return;
        const chosen=comparison.candidates?.find(item=>item.taps===comparison.selected_taps);
        rows.push([label,comparison.selected_taps+' / '+comparison.configured_taps,fixed(chosen?.strength),fixed(comparison.peq_scale),
            fixed(impulse.peak_ms),fixed(impulse.pre_energy_db),fixed(impulse.group_delay_min_ms)+' 〜 '+fixed(impulse.group_delay_max_ms)]);
    }
    for(const [kind,mode] of Object.entries(report.modes||{})){
        for(const [output,row] of Object.entries(mode.outputs||{}))addImpulse(kind.toUpperCase()+' · '+output,row.fir_length_comparison);
    }
    report.input_eq_design?.selected?.length_comparison?.forEach((c,i)=>addImpulse('入力 '+(i?'R':'L'),c));
    if(rows.length){
        container.append(node('h4','FIR・ハイブリッド候補の予測'),node('p','補正フィルター単体の計算値です。先行エネルギーは主ピークの1 ms前までの割合です。'));
        const append=tableFor(['方式・経路','タップ数 / 上限','FIR強度','PEQ倍率','ピーク (ms)','先行 (dB)','群遅延 (ms)']);
        rows.forEach(append);
    }
    if(report.fir_comparisons?.length){
        const details=node('details');
        details.append(node('summary','FIR長の比較と見送り理由（学習用の反復）'));
        const append=tableFor(['出力','方式','PEQ倍率','タップ数','改善量 (dB)','判定'],details);
        for(const trial of report.fir_comparisons)append([trial.output,trial.mode.toUpperCase(),fixed(trial.peq_scale),
            trial.taps,fixed(trial.training_improvement_db),trial.selected_length?'同じ方式・倍率の中で選択':trial.reason]);
        container.append(details);
    }
}

function renderOfflinePrediction(report,container=$('hat-offline-results')){
    container.replaceChildren();
    container.append(node('p','予測候補 · '+(report.selected||'有効候補なし')+' · 実機検証待ち'));
    container.classList.add('tablewrap');
    const table=node('table');const header=node('tr');for(const text of ['方式','独立反復の改善量','判定'])header.append(node('th',text));table.append(header);
    for(const [kind,mode] of Object.entries(report.modes||{})){
        const row=node('tr');for(const text of [kind.toUpperCase(),Number(mode.score_db).toFixed(2)+' dB',mode.reason])row.append(node('td',text));table.append(row);
    }
    container.append(table);
    const independent=report.modes?.independent;
    if(independent){
        const names={iir:'IIR',fir:'FIR',hybrid:'IIR + FIR',fir_linear:'線形位相FIR',fir_mixed:'混合位相FIR',off:'補正なし'};
        const summary=node('div');
        summary.append(node('h3','4ch別の設計候補'));
        for(const [id,kind] of Object.entries(independent.branch_modes)){
            const taps=independent.firs[id]?.length||0;
            const timing=independent.timing_verification_required?
                ' · 遅延 '+independent.delays[id]+' samples · '+(independent.polarities[id]===-1?'反転':'正相'):'';
            summary.append(node('p',id+' · '+names[kind]+' · PEQ '+independent.filters[id].length+'本'+(taps?' · '+taps+' tap':'')+timing));
        }
        if(independent.timing_search_ready!==undefined){
            summary.append(node('p',independent.timing_search_ready?
                '遅延・極性の比較 '+independent.timing_trials+'件。時間調整を採用するには再測定が必要です。':
                '位相の検証範囲が不足しているため、遅延・極性の変更と線形／混合位相FIRは保留です。'));
        }
        summary.append(node('small','独立位相を確認できた合成経路 '+independent.verified_groups+' / '+independent.required_groups+'。予測は参考値です。採用には個別・合成の実測合格が必要です。'));
        container.append(summary);
    }
    renderOptimizationDetails(report,container);
    if(report.coherent_search){
        const alignment=report.coherent_search;
        container.append(node('p','クロスオーバー・位相・遅延：'+alignment.reason));
        const candidate=alignment.selected;
        if(candidate){
            const table=node('table');const header=node('tr');
            for(const label of ['出力','遅延（標本）','トリム（dB）','極性'])header.append(node('th',label));
            table.append(header);
            for(const [output,delay] of Object.entries(candidate.delays)){
                const row=node('tr');
                for(const value of [output,delay,candidate.trims_db[output],candidate.polarities[output]])row.append(node('td',String(value)));
                table.append(row);
            }
            container.append(table);
        }
    }
    const input=report.input_eq_design;
    if(input){
        container.append(node('h4','左右入力EQ'),node('p',input.reason));
        const plan=input.measurement_plan;
        if(plan)container.append(node('p','基準 '+plan.initial_state_sweeps+' 本（独立位相と共通基準を含めると '+plan.initial_with_all_separate_references_sweeps+' 本）・入力EQ更新 '+plan.input_eq_state_sweeps+' 本/状態・A/B/A2 '+plan.input_eq_aba2_sweeps+' 本（診断等を除く）'));
        if(input.selected?.validation){
            const c=input.selected;
            container.append(node('p','独立反復のL/R目標誤差 '+c.validation_before.target_rms_db.toFixed(2)+' → '+c.validation.target_rms_db.toFixed(2)+' dB（予測）'));
            if(c.validation.lr_rms_db&&c.validation_before.lr_rms_db){
                const before=c.validation_before,after=c.validation;
                const change=(a,b)=>a.toFixed(2)+' → '+b.toFixed(2)+' dB';
                for(const [i,pos] of input.policy.positions.entries()){
                    container.append(node('p',hatPositionName(pos)+' · 左右差 RMS '+change(before.lr_rms_db[i],after.lr_rms_db[i])+
                        ' · 目標誤差 '+change(before.position_rms_db[i],after.position_rms_db[i])));
                }
                container.append(node('p','目標誤差の最大地点 '+change(before.worst_position_rms_db,after.worst_position_rms_db)+
                    ' · 中央重視の参考値 '+change(before.center_weighted_rms_db,after.center_weighted_rms_db)));
            }
            for(const [side,eq] of Object.entries(c.input_eq||{})){
                container.append(node('p',side.toUpperCase()+' · PEQ '+eq.peq.length+' 本 · FIR '+(eq.fir?.length||0)+' taps'));
            }
        }
    }
    for(const [output,quality] of Object.entries(report.excitation_compatibility||{})){
        container.append(node('p',output+' · '+quality.reason+' · 比較可能 '+quality.compatible_bins+' 点'));
    }
    const selected=report.modes?.[report.selected];
    if(selected){
        const table=node('table');const header=node('tr');
        for(const text of ['出力','基準A','予測後（独立反復）'])header.append(node('th',text));table.append(header);
        for(const [output,row] of Object.entries(selected.outputs||{})){
            const name=hatConfig?.outputs?.find(r=>r.id===output)?.name||output;
            const tr=node('tr');for(const value of [name,...[row.validation_before_db,row.validation_after_db].map(values=>values?.length?values.map(v=>Number.isFinite(v)?v.toFixed(2):'—').join(' / ')+' dB':'未測定')])tr.append(node('td',value));table.append(tr);
        }
        container.append(table);
    }
    const curves=Object.entries(selected?.outputs||{}).filter(([id,row])=>
        row.frequency_hz?.length&&(selected.filters?.[id]?.length||selected.firs?.[id]?.length))
        .map(([id,row])=>({...row,name:id+' · '+hatPositionName(report.positions[0])+' · 独立反復'}));
    if(curves.length){
        const values=curves.flatMap(r=>[...r.before,...r.predicted_after,...r.target]).filter(Number.isFinite);
        container.append(hatResponseChart(curves,[Math.min(-5,...values)-1,Math.max(5,...values)+1]));
    }
    if(!report.id)return;
    if(report.joint_studies&&/^[a-f0-9]{32}$/.test(report.id)){
        const html=node('a','比較レポートを保存（HTML）');
        html.href='/api/hat/offline-report?id='+report.id;
        html.download='offline-'+report.created_date+'-'+report.id.slice(0,8)+'.html';
        container.append(html);
    }
    const download=node('button','予測結果を保存');download.className='secondary';
    download.onclick=()=>downloadHatJson(report,'virtual-design-'+report.created_date+'-'+report.id.slice(0,8)+'.json');
    container.append(download);
}
$('hat-offline-refresh').onclick=refreshOfflineSources;
$('hat-offline-source').onchange=()=>{
    $('hat-offline-source').title=$('hat-offline-source').selectedOptions[0]?.textContent||'';
    $('hat-offline-results').replaceChildren();
    $('hat-offline-status').textContent='測定を選択しました。音質を確認して設計してください。';
    updateCoverage();
    updateOfflineButton();
};
$('hat-offline-start').onclick=async()=>{
    updateOfflineButton();
    if($('hat-offline-start').disabled)return;
    hatOfflineBusy=true;
    updateOfflineButton();
    $('hat-offline-results').replaceChildren();
    $('hat-offline-status').textContent='基準Aから候補を探索しています';
    try{
        const targets=JSON.stringify(hatSelectedTargets());
        const report=await api('/api/hat/offline-design',{revision:hatRevision,target_revision:hatOptions.revision,targets:hatSelectedTargets(),id:$('hat-offline-source').value},120000);
        if(JSON.stringify(hatSelectedTargets())!==targets)throw Error('音質条件が変更されました。再度設計してください。');
        renderOfflinePrediction(report);
        $('hat-offline-status').textContent='仮想比較完了（実機未適用）';
    }catch(error){$('hat-offline-status').textContent=error.message;}
    finally{hatOfflineBusy=false;updateStartState();}
};
$('hat-stop').onclick=async()=>{
    try{await api('/api/stop',{});hatAlert('');}
    catch(error){hatAlert('停止の確認に失敗しました。'+error.message);}
};
$('hat-position-resume').onclick=async()=>{
    if(!hatResumeRequest||!hatToken)return;
    const request=hatResumeRequest;
    hatResumeSent=request.confirmation;
    $('hat-position-resume').disabled=true;
    try{
        await api('/api/hat/resume-position',{...request,token:hatToken,confirmed:true});
    }catch(error){
        hatResumeSent=null;
        $('hat-position-guide').textContent=error.message;
    }
};
async function hatAction(path, body){
    hatAlert('');
    try{
        const result=await api('/api/hat/'+path,body,['provisional','register-provisional'].includes(path)?25000:5000);
        if(path==='playback'&&result.token){hatAuditionToken=result.token;sessionStorage.setItem('raspi-hat-audition',result.token);sendHatAuditionHeartbeat();}
        if(['mute','measure-mode','restore','adopt','register-provisional'].includes(path)){hatAuditionToken=null;sessionStorage.removeItem('raspi-hat-audition');}
        return true;
    }
    catch(e){hatAlert(e.message);return false;}
}
$('hat-play').onclick=()=>{
    const message=hatProtectedPlayback?'アンプ音量を下げ、固定減衰なし・最終出力制限付きのメインゲイン 0 dB で音楽再生を開始しますか？':
        hatPending?'音源停止・アンプ低音量を確認し、候補を0 dBまで段階的に復帰して試聴しますか？':
        '音源停止・アンプ低音量を確認し、採用済み構成でメインゲイン 0 dB から音楽再生を開始しますか？';
    if(confirm(message))hatAction('playback',hatPlaybackPayload());
};
function hatPlaybackPayload(){
    return hatProtectedPlayback?{confirmed:true,mode:'protected',revision:hatRevision}:{confirmed:true,id:hatPlaybackId};
}
$('hat-mute').onclick=()=>hatAction('mute',{});
$('hat-mode-mute').onclick=$('hat-mute').onclick;
$('hat-mode-play').onclick=()=>{if(!hatPending&&!$('hat-mode-play').disabled)$('hat-play').onclick();};
$('hat-mode-measure').onclick=async()=>{
    $('hat-mode-measure').disabled=true;
    if(await hatAction('measure-mode',{}))location.hash='measure';
};
for(const [id,delta] of [['hat-down',-1],['hat-up',1]])
    $(id).onclick=()=>hatAction('volume',{...hatPlaybackPayload(),delta,token:hatAuditionToken});
$('hat-adopt').onclick=()=>{
    if(hatPending&&!$('hat-history').value&&confirm('候補 '+hatPending.slice(0,8)+' の実測結果と配線・保護設定を確認しましたか？ この構成を次回起動設定に保存します。'))
        hatAction('adopt',{confirmed:true,id:hatPending});
};
$('hat-restore').onclick=()=>{
    if(hatPending&&confirm('現在の試験候補 '+hatPending.slice(0,8)+' を破棄し、測定前のDSP構成へミュート状態で復元しますか？'))
        hatAction('restore',{confirmed:true,id:hatPending});
};
$('hat-provisional-apply').onclick=async()=>{
    const id=hatResultState?.provisional_source;
    if(!id||hatProvisionalBusy||!confirm('個別実測に合格したフィルターをミュート状態で暫定適用しますか？ 合成応答の確認は未完了です。'))return;
    hatProvisionalBusy=true;$('hat-provisional-apply').disabled=true;
    try{await hatAction('provisional',{id,revision:hatRevision,confirmed:true});}finally{hatProvisionalBusy=false;}
};
$('hat-provisional-play').onclick=()=>{if(!$('hat-provisional-play').disabled)$('hat-play').click();};
$('hat-provisional-register').onclick=()=>{
    if(hatPending&&confirm('合成応答の検証は未完了です。個別実測済みのフィルターを常用起動設定に登録しますか？'))
        hatAction('register-provisional',{id:hatPending,confirmed:true});
};
$('hat-provisional-restore').onclick=()=>{if(!$('hat-provisional-restore').disabled)$('hat-restore').click();};
function downloadHatJson(data,name){
    const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'});
    const url=URL.createObjectURL(blob),link=node('a');
    link.href=url;link.download=name;
    link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function displayedHatReport(){
    const id=$('hat-history').value;
    if(!id)return hatResultState;
    return hatSelectedReport?.id===id?hatSelectedReport:null;
}
function canExport(report){
    return Boolean(report?.complete||report?.multipoint?.complete||report?.provisional||report?.virtual_design);
}
let exchangeBusy=false;
function updateExchange(data){
    const report=data?.report, manifest=data?.manifest;
    const id=data?.id||'';
    if($('exchange').dataset.run!==id){
        $('exchange').dataset.run=id;
        $('exchange-status').textContent='';
    }
    const outputs=manifest?.outputs?.filter(row=>!row.muted)||[];
    if(!hatOptions?.dirac_limits_hz){
        $('exchange-source').textContent=hatOptions?'書き出しには更新したWebサービスの起動が必要です。':'書き出し条件を確認中です。';
        for(const kind of ['xml','zip','dirac'])$('exchange-'+kind).disabled=true;
        return;
    }
    const ready=Boolean(id&&report&&!report.diagnostic_only&&canExport(report));
    const hasTarget=ready&&report.target_points?.length>=2;
    const device=ready&&manifest?.sample_rate===48000&&outputs.length&&outputs.every(row=>row.physical_channel<=4)&&
        (report.complete||report.provisional)&&!report.measurement_only;
    const warnings=[];
    if(outputs.some(row=>row.delay_samples))warnings.push('遅延は設定表から手入力');
    if(outputs.some(row=>row.crossover?.length))warnings.push('追加クロスはAdvanced係数で移行');
    if(outputs.some(row=>row.fir_taps||report?.selected_firs?.[row.id]?.length)||Object.values(manifest?.input_eq||{}).some(eq=>eq.fir?.length))warnings.push('FIRは除外');
    $('exchange-source').textContent=ready?'対象　'+id.slice(0,8)+(report.manual_design?' · 手動設計、補正後の実測なし':report.provisional?' · 暫定設計':'')+
        (hasTarget?'':' · 目標曲線の記録なし'):'書き出す測定結果を選択してください。';
    $('exchange-limits').textContent=!device?'保存済みの4出力以内の再生用設計が必要です。':
        warnings.length?warnings.join('。')+'。係数 ZIP を使用してください。':'ヘッドルームとトリムを出力ゲインに含めます。';
    $('exchange-xml').disabled=exchangeBusy||!device||warnings.length>0;
    $('exchange-zip').disabled=exchangeBusy||!device;
    $('exchange-dirac').disabled=exchangeBusy||!hasTarget;
}
async function downloadExchange(format){
    const data=displayedHatReport();
    if(!data?.id||exchangeBusy)return;
    const params=new URLSearchParams({id:data.id,format});
    if(format==='dirac'){
        for(const key of ['low','high']){
            const value=$('exchange-'+key).value;
            if(!value){$('exchange-status').textContent='補正範囲の上下限を入力してください。';return;}
            params.set(key,value);
        }
    }
    exchangeBusy=true;
    updateExchange(data);
    $('exchange-status').textContent='保存した設計を確認中です。';
    try{
        const response=await fetch('/api/hat/exchange?'+params,{signal:AbortSignal.timeout(30000)});
        if(!response.ok)throw Error((await response.json()).error||'書き出しに失敗しました。');
        const name=response.headers.get('Content-Disposition')?.match(/filename="([^"]+)"/)?.[1];
        if(!name)throw Error('ファイル名を取得できません。');
        const blob=await response.blob();
        if(displayedHatReport()?.id!==data.id)return;
        const link=node('a'), url=URL.createObjectURL(blob);
        link.href=url;link.download=name;link.click();
        setTimeout(()=>URL.revokeObjectURL(url),1000);
        $('exchange-status').textContent=name+' を書き出しました。';
    }catch(error){
        if(displayedHatReport()?.id===data.id)$('exchange-status').textContent=error.message;
    }finally{exchangeBusy=false;updateExchange(displayedHatReport());}
}
for(const kind of ['xml','zip','dirac'])$('exchange-'+kind).onclick=()=>downloadExchange(kind);
function canSaveSlot(data){
    return Boolean(data?.id && data?.manifest?.configuration_hash && data?.report);
}
function updateReportControls(){
    const data=displayedHatReport(), report=data?.report;
    updateExchange(data);
    const history=Boolean($('hat-history').value);
    $('report-context').textContent=(history?'履歴を表示中':'現在の測定')+
        (data?.id?' · '+data.id.slice(0,8):'')+(history?'　試聴・採用するには「現在の測定」に戻ってください。':'');
    $('hat-report-html').disabled=!canExport(report)||report.diagnostic_only;
    $('hat-export').disabled=!canExport(report);
    $('hat-export-filters').disabled=(!report?.complete&&!report?.provisional)||!data?.manifest||report.measurement_only||report.diagnostic_only;
    $('hat-slot-save').disabled=hatRunning||hatStarting||busy||!canSaveSlot(data);
    $('hat-design-load').disabled=hatRunning||busy||!report?.selected_filters;
    $('hat-design-load').textContent='表示中の設計'+(data?.id?'（'+data.id.slice(0,8)+'）':'')+'を入力欄へ反映';
    $('hat-adopt').hidden=history||!hatPending||Boolean(hatResultState?.report?.provisional);
    $('hat-restore').hidden=!hatPending;
    $('provisional-actions').hidden=history||!(hatResultState?.provisional_source||hatPending&&hatResultState?.report?.provisional);
    for(const id of ['hat-play','hat-up','hat-down'])$(id).hidden=history;
    $('candidate-guide').textContent=hatPending?'操作対象　'+hatPending.slice(0,8)+' · '+(history?'復元は現在の候補に対して実行します。':
        '試聴後、ミュートしてから起動設定を保存します。破棄すると開始前の構成に戻ります。'):'試験中の候補はありません。';
    if(history){
        for(const id of ['hat-adopt','hat-play','hat-provisional-apply','hat-provisional-register'])$(id).disabled=true;
    }
    renderHatResults(report);
}
$('hat-export').onclick=()=>{
    const data=displayedHatReport();
    if(!canExport(data?.report))return;
    const {id,report,manifest}=data;
    downloadHatJson({id,report,manifest},'raspi-drc-'+(manifest?.created_date||'report')+'-'+id.slice(0,8)+'.json');
};
$('hat-export-filters').onclick=()=>{
    const data=displayedHatReport();
    if((!data?.report?.complete&&!data?.report?.provisional)||!data.manifest)return;
    const {id,report,manifest}=data;
    const outputs=report.selected_filters??Object.fromEntries(report.outputs.map(row=>[row.id,row.best_filters]));
    downloadHatJson({schema_version:1,created_date:manifest.created_date,measurement_id:id,settings_hash:report.settings_hash,outputs,provisional:Boolean(report.provisional),
        input_eq:report.selected_input_eq||{},firs:report.selected_firs||{},delay_samples:report.selected_delays||{},crossovers:report.selected_crossovers||{},trim_db:report.selected_trims_db||{},polarity:report.selected_polarities||{}},
        'raspi-drc-filters-'+manifest.created_date+'-'+id.slice(0,8)+'.json');
};
async function refreshHatHistory(){
    try{
        const entries=await api('/api/hat/history');
        const retry=$('hat-retry'), savedRetry=retry.value;
        retry.replaceChildren(new Option('新規測定',''));
        for(const row of entries)for(const p of row.retry_positions||[]){
            retry.append(new Option(row.id.slice(0,8)+' · '+hatPositionName(p),row.id+'/'+p));
        }
        if([...retry.options].some(o=>o.value===savedRetry))retry.value=savedRetry;
        historyRows=entries;
        filterHistory();
    }catch(e){$('hat-history-status').textContent=e.message;}
}
function filterHistory(){
        const select=$('hat-history'),previous=select.value,latest=node('option','現在の測定');latest.value='';select.replaceChildren(latest);
        const kind=$('history-kind').value,q=$('history-find').value.trim().toLowerCase();
        const entries=historyRows.filter(r=>{
            const type=r.partial||r.rejected?'partial':r.diagnostic?'test':r.measurement_only?'base':'filter';
            return (!kind||type===kind)&&(r.id+' '+new Date(r.created_at*1000).toLocaleString('ja-JP')).includes(q);
        });
        for(const row of entries){
            const option=node('option',new Date(row.created_at*1000).toLocaleString()+' · '+row.outputs+'出力'+(row.slot_feedback?(row.rejected?' · スロット比較・見送り':' · スロット比較・合格'):row.partial?' · 部分完了':row.measurement_only?' · 基準 A のみ':row.diagnostic?' · 診断 '+diagnosticModeLabel(row.diagnostic):row.rejected?(row.virtual?' · 仮想候補・未採用':' · 実測比較で見送り'):hatResultState?.saved?.manual_design&&hatResultState.saved.id===row.id?' · 手動本番登録':row.provisional?' · 暫定候補':'')+' · '+row.id.slice(0,8));
            option.value=row.id;select.append(option);
        }
        if(previous&&!entries.some(row=>row.id===previous))select.append(new Option('選択した履歴 · '+previous.slice(0,8),previous));
        select.value=previous;
        $('hat-history-status').textContent=entries.length+' / '+historyRows.length+'件'+(previous&&!entries.some(r=>r.id===previous)?'（選択中の履歴は絞り込み対象外）':'');
}
let historyRows=[];
$('history-kind').onchange=filterHistory;
$('history-find').oninput=filterHistory;
$('hat-history-refresh').onclick=refreshHatHistory;
$('hat-history').onchange=async()=>{
    const id=$('hat-history').value;
    hatSelectedReport=null;
    updateReportControls();
    if(!id)return;
    try{
        const data=await api('/api/hat/report?id='+encodeURIComponent(id));
        if($('hat-history').value!==id||data.id!==id)return;
        hatSelectedReport=data;
        updateReportControls();
    }catch(e){if($('hat-history').value===id)$('hat-history-status').textContent=e.message;}
};
function measuredRow(row,baseline=false){
    // feedback.optimize leaves copies of A in both arrays if no candidate wins.
    if(baseline||(row.iterations&&!row.accepted&&row.after?.every((v,i)=>v===row.before?.[i]))){
        return {...row,after:[],restored:[],after_db:null};
    }
    return row;
}
function stageSummary(rows){
    const root=node('div');root.className='stage-summary';
    for(const [label,key] of [['実測 A','before'],['予測 B','predicted_after'],['実測 B','after'],['復元 A2','restored']]){
        const count=rows.filter(r=>r[key]?.some(Number.isFinite)).length;
        const item=node('div');item.append(node('small',label),node('strong',count?count+' 系列':'記録なし'));
        if(count)item.className='present';
        root.append(item);
    }
    return root;
}
function hatResponseChart(rows, bounds, playback=false){
    const panel=node('div');panel.className='response-panel';
    const legend=node('div');legend.className='controls curve-legend';
    const select=node('select');select.setAttribute('aria-label','比較する測定経路');
    const compare=node('select');compare.setAttribute('aria-label','重ねる測定経路');
    compare.append(new Option('重ね表示なし',''));
    rows.forEach((row,index)=>{
        const name=(index+1)+' · '+(row.name||row.id);
        select.append(new Option(name,index));compare.append(new Option(name,index));
    });
    const routes=node('div');routes.className='controls';routes.append(select,compare);
    const canvas=node('canvas');canvas.width=850;canvas.height=280;
    canvas.setAttribute('aria-label',playback?'補正前の実測と適用中の予測周波数応答':'補正前後の実測・ターゲット周波数応答');
    const ctx=canvas.getContext('2d'),left=64,right=830,top=18,bottom=237;
    const [min,max]=bounds;
    let low=20,high=20000;
    const x=f=>left+Math.log(f/low)/Math.log(high/low)*(right-left);
    const y=v=>bottom-(v-min)/(max-min)*(bottom-top);
    function draw(){
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.setLineDash([]);
    ctx.fillStyle='#131d26';
    ctx.fillRect(left,top,right-left,bottom-top);
    ctx.font='12px system-ui';ctx.strokeStyle='#344452';ctx.fillStyle='#abb9c8';
    for(const f of (high===200?[30,40,50,60,80,100,120,150,200]:high===2000?[300,400,500,700,1000,1300,1600,2000]:[20,50,100,200,500,1000,2000,5000,10000,20000])){
        ctx.beginPath();ctx.moveTo(x(f),top);ctx.lineTo(x(f),bottom);ctx.stroke();
        ctx.textAlign='center';ctx.fillText(f>=1000?f/1000+'k':f,x(f),bottom+18);
    }
    const step=Math.max(5,Math.ceil((max-min)/40)*5);
    for(let v=Math.ceil(min/step)*step;v<=max;v+=step){
        ctx.beginPath();ctx.moveTo(left,y(v));ctx.lineTo(right,y(v));ctx.stroke();
        ctx.textAlign='right';ctx.fillText(v+' dB',left-6,y(v)+4);
    }
    for(const {row,values,color,dash,check} of series){
        if(!check.checked)continue;
        ctx.strokeStyle=color;ctx.lineWidth=2;ctx.setLineDash(dash);ctx.beginPath();
        values.forEach((v,i)=>{
            const f=row.frequency_hz[i];
            if(!Number.isFinite(v)||!(f>=low&&f<=high))return;
            if(i&&Number.isFinite(values[i-1])&&row.frequency_hz[i-1]>=low&&f/row.frequency_hz[i-1]<=1.01)ctx.lineTo(x(f),y(v));
            else ctx.moveTo(x(f),y(v));
        });ctx.stroke();
    }
    ctx.setLineDash([]);ctx.fillStyle='#abb9c8';ctx.textAlign='right';ctx.fillText('Hz',right,bottom+34);
    }
    const series=[];
    function choose(){
        series.length=0;legend.replaceChildren();
        const indices=new Set([select.value,compare.value]);
        for(const index of indices){
            if(index==='')continue;
            const row=rows[index], second=index!==select.value;
            for(const [values,name,color,dash] of [[row.before,'実測 A','#77bdff',[]],[row.predicted_after,'予測 B','#f6b25c',[5,5]],[row.after,'実測 B','#ff807b',[9,4]],[row.restored,'復元 A2','#6dd0d0',[3,5]],[row.target,'ターゲット','#ddd',[2,4]]]){
                if(!values?.some(Number.isFinite))continue;
                const display=playback?({'実測 A':'補正前・実測','予測 B':'適用中・予測','実測 B':'旧常用・実測'}[name]||name):name;
                const label=node('label'),check=node('input');check.type='checkbox';check.checked=true;
                if(playback&&name==='実測 B')check.checked=false;
                check.onchange=draw;label.style.color=color;
                label.append(check,node('span',(compare.value!==''?Number(index)+1+' · ':'')+display));legend.append(label);
                series.push({row,values,color,dash:second?[2,3,8,3]:dash,check});
            }
        }
        draw();
    }
    select.onchange=compare.onchange=choose;
    if(playback){
        const zoom=node('select');zoom.setAttribute('aria-label','表示帯域');
        for(const [name,range] of [['全域 · 20 Hz–20 kHz','20,20000'],['低域 · 30–200 Hz','30,200'],['中域 · 300 Hz–2 kHz','300,2000']])zoom.append(new Option(name,range));
        zoom.onchange=()=>{[low,high]=zoom.value.split(',').map(Number);draw();};
        routes.replaceChildren(zoom);
        panel.append(node('h3','補正前後の周波数特性 · 運転席中央'),routes,canvas,legend,
            node('small','補正前は保護と80 Hzクロスを残した実測。適用中は旧常用の実測に新旧フィルターの差を加えた予測です。各測定の基準を500 Hz〜2 kHzの中央値に合わせた相対dBで表示。欠測区間は非表示。'));
        choose();return panel;
    }
    panel.append(node('h3','周波数特性'),routes,canvas,legend,node('small','横軸は対数周波数、縦軸は相対レベル。重ねた経路は一点鎖線で表示します。欠測区間は線を切っています。'));
    choose();return panel;
}
function renderHatResults(report){
    renderDiagnosticResults(report);
    const points=report?.multipoint?.points||[];
    const individual=(report?.outputs||[]).map(row=>measuredRow(row,report.measurement_only));
    const groups=points.length?points.flatMap(point=>(point.groups||[]).map(group=>({...group,name:hatPositionName(point.position)+' · '+group.name}))):report?.combined?.groups||[];
    const initial=(report?.initial_positions||[]).flatMap(point=>(point.outputs||[]).map(row=>({...measuredRow(row,true),name:hatPositionName(point.position)+' · '+row.name+' 初期A'})));
    const rows=[...individual,...groups,...initial];
    const key=JSON.stringify([displayedHatReport()?.id,report]);
    if(key===hatResultKey)return;
    const results=$('hat-results');results.replaceChildren();
    if(!report){
        results.append(node('p',$('hat-history').value?'履歴を取得中、または読み込めません。':'測定結果はまだありません。'));
        hatResultKey=key;return;
    }
    if(report.diagnostic_only){
        results.append(node('p','診断結果は測定画面に表示します。'));
        const link=node('a','診断結果を開く');link.href='#hat-acoustic-diagnostic';results.append(link);
        hatResultKey=key;return;
    }
    if(report.collection){
        const c=report.collection;
        results.append(node('h3','開発用の基準 A · '+(c.complete?'全地点の収録確認済み':'収録中または要確認')),
            node('p','同レベル再試行 '+c.retries.length+' 回 · 補正後の実測と採否判定は別途必要です。'));
        for(const [p,a] of Object.entries(c.positions)){
            const card=node('article');
            card.append(node('strong',hatPositionName(p)+' · '+a.saved+' / '+a.expected+' 回'));
            for(const message of [...a.missing.map(x=>'不足 '+x),...a.warnings])card.append(node('p',message));
            for(const [path,gaps] of Object.entries(a.missing_ranges_hz||{})){
                for(const [kind,ranges] of Object.entries(gaps)){
                    if(ranges.length)card.append(node('p',({left:'左',right:'右',all:'同相全体'}[path]||path)+
                        (kind==='phase'?' 位相':' 振幅')+'不足 '+ranges.map(([x,y])=>x.toFixed(1)+'–'+y.toFixed(1)+' Hz').join('、')));
                }
            }
            if(a.forecast?.remaining_positions)card.append(node('p','地点終了時の残り '+Math.floor(a.forecast.remaining_seconds/60)+
                ' 分 ／ 必要な目安 '+Math.ceil(a.forecast.estimated_required_seconds/60)+' 分'+(a.forecast.at_risk?' · 時間不足の見込み。後続の基準を優先します。':'')));
            for(const [path,bands] of Object.entries(a.phase_verified_ranges_hz)){
                const hz=bands.map(([x,y])=>x.toFixed(1)+'–'+y.toFixed(1)+' Hz').join('、');
                card.append(node('p',({left:'左',right:'右',all:'同相全体'}[path])+' 独立検証済み位相　'+(hz||'なし')));
            }
            results.append(card);
        }
    }
    const evidence=report.combined_evidence||report.partial_design?.combined_evidence;
    if(report.skipped_baselines?.length){
        results.append(node('h3','部分完了 · 欠測 '+report.skipped_baselines.length+'件'));
        for(const e of report.skipped_baselines)results.append(node('p',hatPositionName(e.position)+' · '+e.output+'　'+e.reason));
    }
    if(evidence){
        const hz=ranges=>ranges.map(([a,b])=>a.toFixed(1)+'–'+b.toFixed(1)).join('、')||'なし';
        results.append(node('h3','合成 A · 60–120 Hz と左右差'));
        const measured=[];
        for(const [p,item] of Object.entries(evidence)){
            const card=node('article'),lr=item.left_minus_right;
            card.append(node('strong',hatPositionName(p)));
            for(const [name,label] of [['left','左'],['right','右'],['all','左右同相']]){
                const path=item.paths[name];
                if(path.response_db?.length)measured.push({name:hatPositionName(p)+' · '+label,frequency_hz:path.frequency_hz,before:path.response_db});
                card.append(node('p',label+'　'+(path.recorded?'収録済み · 低域 '+hz(path.bass_ranges_hz)+' / 反復共通 '+hz(path.common_ranges_hz)+' Hz':'有効な収録なし')));
            }
            card.append(node('p',lr?'左 − 右 '+lr.level_db.toFixed(2)+' dB · 形状差 RMS '+lr.shape_rms_db.toFixed(2)+' dB · '+hz(lr.common_ranges_hz)+' Hz':'共通帯域の左右差は未判定'),node('small',item.timing_decision));
            const draft=item.balance_review;
            if(draft)card.append(node('small','地点別の参考予測 · '+(draft.attenuate==='left'?'左':'右')+' '+draft.trim_db.toFixed(2)+' dB で最終反復の左右差 '+draft.before_db.toFixed(2)+' → '+draft.predicted_db.toFixed(2)+' dB（未適用）'));
            results.append(card);
        }
        if(measured.length){
            const values=measured.flatMap(r=>r.before);
            results.append(hatResponseChart(measured,[Math.floor(Math.min(...values))-1,Math.ceil(Math.max(...values))+1]));
        }
    }
    if(report.selected_filters&&!$('hat-history').value&&!$('hat-design-rows').dataset.edited&&hatConfig){
        renderDesignFields(report);
    }
    const detail=node('details');detail.className='route-details';
    detail.append(node('summary','出力・位置ごとの測定値と除外理由（'+rows.length+'件）'));
    if(report.slot_feedback){
        const state=report.slot_feedback,card=node('article');
        card.append(node('h3','スロット実測比較'),node('p',state.reason));
        for(const step of state.iterations){
            card.append(node('p',step.iteration+' 回目 · '+step.reason));
            const rows=step.result.points.flatMap(pt=>pt.groups);
            if(step.change)card.append(node('p','共通PEQの変更 '+step.change.change_db+' dB · 前回からの改善予測 '+step.change.predicted_db.toFixed(2)+' dB'));
            if(rows.length===9&&rows.every(g=>Number.isFinite(g.improvement_db))){
                const values=rows.map(g=>g.improvement_db);
                const average=values.reduce((sum,v)=>sum+v,0)/values.length;
                card.append(node('p',(report.simulated?'模擬':'実測')+' · 基準Aからの目標誤差の改善（9経路平均） '+average.toFixed(2)+' dB · 最小 '+Math.min(...values).toFixed(2)+' dB'));
            }
        }
        if(state.best_iteration&&report.complete&&report.simulated===false&&report.feedback_transaction?.state==='restored'){
            const link=node('a','最良候補（'+state.best_iteration+'回目）を書き出す');
            link.href='/api/hat/slot-result?id='+encodeURIComponent(displayedHatReport().id);
            card.append(link);
        }
        results.append(card);
    }
    if(report?.virtual_design){const preview=node('div');preview.className='design-setup';renderOfflinePrediction(report.virtual_design,preview);results.append(preview);}
    if(report?.feedback_transaction){
        const tx=report.feedback_transaction,summary=node('article');
        const labels={preflight:'開始前確認',measuring:'測定・候補検証',candidate_muted:'実測合格候補・ミュート中',restored:'開始前の構成へ復元済み',restore_failed:'復元確認失敗・停止'};
        summary.append(node('h3','自動補正の採否'),node('p',(labels[tx.state]||tx.state)+' · 最大 '+tx.max_trials+' 試行（初回を含む）'));
        if(tx.best_iteration)summary.append(node('p','最良の実測試行 '+tx.best_iteration));
        if(tx.termination)summary.append(node('p','反復終了理由 · '+tx.termination));
        if(tx.repeat_budget)summary.append(node('p','再試行に必要な時間の見積もり · 信号 '+Math.ceil(tx.repeat_budget.signal_seconds)+' 秒 ／ 全工程 '+Math.ceil(tx.repeat_budget.wall_seconds)+' 秒'));
        if(tx.measured_path_id)summary.append(node('p','最良試行の測定用構成 '+tx.measured_path_id.slice(0,12)));
        if(tx.best_measured_candidate_id)summary.append(node('p','通常再生用の候補 '+tx.best_measured_candidate_id.slice(0,12)));

        results.append(summary);
    }
    if(report.best_input_eq_iteration)results.append(node('p','最良の入力EQ試行 '+report.best_input_eq_iteration));
    if(report.input_eq_termination)results.append(node('p',report.input_eq_termination));
    const bounds=[-5,5];
    for(const row of rows){
        const card=node('article');card.className='hat-response';
        if(row.deferred||!row.frequency_hz?.length){card.append(node('h3',row.name),node('p',row.reason));appendDiagnosticSummary(card,row);detail.append(card);continue;}
        const isGroup=groups.includes(row);
        const label=isGroup?'合成応答':!row.after?.length?'基準 A':row.accepted?'個別補正候補':'個別基準維持';
        card.append(node('h3',row.name+' · '+label),
            node('p',(Number.isFinite(row.before_db)&&Number.isFinite(row.after_db)?'誤差 '+row.before_db.toFixed(2)+' → '+row.after_db.toFixed(2)+' dB · ':'')+(row.reason||'')));
        if(row.missing_bins)card.append(node('p','基準Aからの欠測 '+row.missing_bins+'点 · '+(row.missing_ranges_hz||[]).map(b=>b.map(Math.round).join('〜')+' Hz').join('、')+' · 部分帯域は探索表示'));
        card.append(node('p','固定基準の相対レベル / 約1/6 oct平滑化 · 有効帯域 '+((row.valid_ranges_hz||[]).map(b=>b.map(Math.round).join('〜')+' Hz').join('、')||'記録なし')));
        if(isGroup){
            const metrics=[];
            if(row.outputs?.length)metrics.push('対象 '+row.outputs.join(' / '));
            for(const [name,value,unit] of [['入力',row.input_dbfs,'dBFS'],['レベル試験の出力ピーク',row.level_state?.output_peak_dbfs,'dBFS'],['測定時の各出力上限',row.cap_dbfs,'dBFS'],['基準変動',row.baseline_drift_db,'dB'],['判定基準',row.acceptance_threshold_db,'dB']]){
                if(Number.isFinite(value))metrics.push(name+' '+value.toFixed(2)+' '+unit);
            }
            if(metrics.length)card.append(node('p',metrics.join(' · ')));
            if(row.guarded_outputs?.length)card.append(node('p','測定専用帯域制限 '+row.guarded_outputs.join(' / ')));
        }else{
            const filters=node('p','個別候補PEQ '+((row.best_filters||[]).map(f=>f.frequency_hz+' Hz / '+f.gain_db+' dB / Q '+f.q).join('、')||'なし'));
            card.append(filters);
            for(const iteration of row.iterations||[])card.append(node('p','反復 '+iteration.iteration+' · '+iteration.reason+(Number.isFinite(iteration.improvement_db)?' · 改善 '+iteration.improvement_db.toFixed(2)+' dB / 判定基準 '+(iteration.acceptance_threshold_db?.toFixed(2)??'—')+' dB · 基準変動 '+(iteration.baseline_drift_db?.toFixed(2)??'—')+' dB':'')));
            appendDiagnosticSummary(card,row);
            if(row.impulse_decay){
                for(const [stage,records] of Object.entries(row.impulse_decay)){
                    const valid=records.filter(r=>r.valid);
                    if(valid.length)card.append(node('p','IR '+stage+' · 20 dB減衰 '+(valid.reduce((sum,r)=>sum+r.decay_20db_ms,0)/valid.length).toFixed(1)+' ms · '+valid[0].band_hz.map(Math.round).join('〜')+' Hz'));
                }
            }
            if(row.mixed_fir_prediction)card.append(node('p','混合位相FIR設計予測 '+row.mixed_fir_prediction.before_db.toFixed(2)+' → '+row.mixed_fir_prediction.after_db.toFixed(2)+' dB · 基準遅延 '+row.mixed_fir_prediction.group_delay_samples+' samples'));
            if(row.linear_fir_prediction)card.append(node('p','線形位相FIR設計予測 '+row.linear_fir_prediction.before_db.toFixed(2)+' → '+row.linear_fir_prediction.after_db.toFixed(2)+' dB · 遅延 '+row.linear_fir_prediction.group_delay_samples+' samples'));
            if(row.pure_fir_prediction)card.append(node('p','FIR単独設計予測 '+row.pure_fir_prediction.before_db.toFixed(2)+' → '+row.pure_fir_prediction.after_db.toFixed(2)+' dB'));
            if(row.fir_trial){
                card.append(node('p','FIR · '+row.fir_trial.reason));

            }
        }
        detail.append(card);
    }
    if(rows.length)results.append(detail);
    const original=initial.length?initial:report?.crossover?.initial_outputs||report?.initial_outputs||[];
    const feedbackModes=[...(report?.multipoint_feedback||[]),...(report?.input_eq_feedback||[])].flatMap(event=>(event.result?.points||[]).flatMap(point=>(point.groups||[]).map(g=>({...g,name:hatPositionName(point.position)+' '+g.name+' フィードバック '+event.iteration}))));
    const multiModes=Object.entries(report?.multipoint_modes||{}).flatMap(([mode,result])=>(result.points||[]).flatMap(point=>(point.groups||[]).map(g=>({...g,name:hatPositionName(point.position)+' '+g.name+' '+mode.toUpperCase()}))));
    const comparisons=[...feedbackModes,...multiModes,...(report?.advanced_combined?.groups||[]).map(r=>({...r,name:r.name+' ハイブリッド候補'})),...(report?.iir_combined?.groups||[]).map(r=>({...r,name:r.name+' IIR候補'})),...(report?.pure_fir_combined?.groups||[]).map(r=>({...r,name:r.name+' FIR候補'}))];
    const predictedMode=report?.virtual_design?.modes?.[report?.virtual_design?.selected];
    const predictedRows=Object.entries(predictedMode?.outputs||{}).map(([id,data])=>({...data,name:id+' 独立反復予測'}));
    const graphRows=[...groups,...individual,...comparisons,...predictedRows,...(initial.length?initial:original.map(r=>({...measuredRow(r,true),name:r.name+' 初期A'}))),...individual.filter(r=>r.fir_trial?.frequency_hz?.length).map(r=>({...r.fir_trial,name:r.name+' FIR'}))].filter(r=>r.frequency_hz?.length);
    if(graphRows.length){
        for(const row of graphRows)for(const curve of [row.before,row.after,row.predicted_after,row.restored,row.target])for(const value of curve||[]){
            if(!Number.isFinite(value))continue;
            bounds[0]=Math.min(bounds[0],Math.floor(value/5)*5-5);
            bounds[1]=Math.max(bounds[1],Math.ceil(value/5)*5+5);
        }
        results.prepend(hatResponseChart(graphRows,bounds));
    }
    if(points.length){
        for(const point of [...points].reverse()){
            const balance=point.stereo_balance;
            results.prepend(node('p',hatPositionName(point.position)+' · '+(point.accepted?'合格':'見送り')+
                (balance?' · 左右差 '+balance.before_db.toFixed(2)+' → '+balance.after_db.toFixed(2)+' dB':'')));
        }
        results.prepend(node('p',report.multipoint.reason));
    }else if(report?.combined?.complete){
        const balance=report.combined.stereo_balance;
        results.prepend(node('p',report.combined.reason+(balance?' · 左右差 '+balance.before_db.toFixed(2)+' → '+balance.after_db.toFixed(2)+' dB (共通有効帯域)':'')));
    }
    if(report?.pure_fir_comparison)results.prepend(node('p','FIR単独比較 · '+report.pure_fir_comparison.reason+' · 選択 '+report.pure_fir_comparison.selected));
    if(report?.electrical_diagnostics){
        const panels=[];
        for(const item of report.electrical_diagnostics){
            const panel=node('details');
            panel.append(node('summary','電気測定 '+item.name+' · IN '+item.input_channel+' · THD '+(item.thd||[]).filter(t=>t.valid).length+'周波数合格'));
            results.prepend(panel);panels.push([panel,item]);
        }
        if(report.complete)loadLineResults(panels,false);
    }
    if(report?.spl_reference_status)results.prepend(node('p','絶対音圧 · '+report.spl_reference_status));
    for(const event of report.input_eq_feedback||[]){
        results.prepend(node('p','入力EQ 試行 '+event.iteration+' · '+(event.accepted?'合格':'見送り')+' · '+(event.result?.reason||event.reason||'')));
    }
    if(report?.multipoint_feedback)for(const event of report.multipoint_feedback)results.prepend(node('p','多点フィードバック '+event.iteration+' · '+(event.accepted?'採用 · ':'')+event.reason));
    if(report?.multipoint_modes)for(const [kind,result] of Object.entries(report.multipoint_modes)){results.prepend(node('p',kind.toUpperCase()+' · '+(result.accepted?'全位置合格':result.reason||'未測定')));}
    if(report?.filter_comparison)results.prepend(node('p','方式比較 · '+report.filter_comparison.reason+' · 選択 '+report.filter_comparison.selected));
    if(report?.phase)results.prepend(node('p','位相差調整 · '+report.phase.reason+(report.phase.accepted?' · 採用':' · 見送り')));
    if(report?.crossover){
        const cross=report.crossover;
        const card=node('article');
        card.append(node('h3','クロスオーバー探索'),node('p',(cross.reason||'測定中')+(cross.budget_limited?' · 時間上限のため一部候補は未測定':'')));
        for(const t of cross.trials||[])card.append(node('p',t.trial.frequency_hz+' Hz / '+t.trial.family+' '+t.trial.order+'次 · '+t.evaluation.reason+(Number.isFinite(t.evaluation.improvement_db)?' · 共同誤差改善 '+t.evaluation.improvement_db.toFixed(2)+' dB':'')));
        results.prepend(card);
    }
    if(report?.timing){
        const timing=report.timing;
        const summary=node('p','時間差補正候補 · '+timing.reason+(timing.accepted?' · 基準 '+timing.reference+' · '+Object.entries(timing.delay_samples).map(([id,v])=>id+' '+(1000*v/48000).toFixed(2)+' ms').join(' / '):''));
        results.prepend(summary);
    }
    if(report?.selected_filters)results.prepend(node('p','最終候補 · PEQ '+Object.values(report.selected_filters).reduce((n,f)=>n+f.length,0)+'本 · FIR '+Object.keys(report.selected_firs||{}).length+'出力 · 時間差補正 '+Object.values(report.selected_delays||{}).filter(v=>v>0).length+'出力'));
    if(report?.selected_input_eq){
        for(const [side,eq] of Object.entries(report.selected_input_eq)){
            const bands=(eq.peq||[]).map(p=>p.frequency_hz+' Hz / '+p.gain_db+' dB / Q '+p.q).join(' · ');
            results.prepend(node('p','入力 '+side.toUpperCase()+' · PEQ '+(bands||'なし')+' · FIR '+(eq.fir?.length||0)+' taps'));
        }
    }
    if(report?.target_search?.length){
        const recommendation=report.target_search[0],block=node('article');
        block.append(node('h3','ターゲット曲線の探索'),node('p','候補 低域 '+recommendation.low_db+' dB / 高域 '+recommendation.high_db+' dB · 実測残差 '+recommendation.error_db.toFixed(2)+' dB'));
        const edit=node('button','提案を手動ターゲットへ反映');edit.onclick=async()=>{
            if(!targetEditor)await reloadTargetEditor();
            if(!targetEditor)return;
            targetDraft=JSON.parse(JSON.stringify(recommendation.target_points));
            changeTargetDraft();renderTargetDraft();$('target-editor').open=true;location.hash='target-editor';
        };block.append(edit);results.prepend(block);
    }
    if(report?.phase?.mimo_prediction)results.prepend(node('p','複素MIMO予測 · 相対誤差 '+report.phase.mimo_prediction.relative_error_before.toFixed(3)+' → '+report.phase.mimo_prediction.relative_error_after.toFixed(3)));
    if(report?.options?.target_name)results.prepend(node('p','音質ターゲット · '+report.options.target_name));
    if(!graphRows.length&&report.selected_filters){
        for(const [id,filters] of Object.entries(report.selected_filters)){
            const bands=filters.map(f=>f.frequency_hz+' Hz / '+f.gain_db+' dB / Q '+f.q);
            results.append(node('p',id+'　'+(bands.join(' · ')||'PEQ なし')));
        }
    }
    if(!graphRows.length)results.append(node('p','表示できる周波数特性がありません。'));
    results.prepend(stageSummary(graphRows));
    const description=report.measurement_only?'基準 A のみ':report.manual_design&&!report.remeasured?'手動設計・補正後の実測なし':
        report.simulated?'模擬データ':report.provisional?'暫定候補・合成応答未確認':'';
    if(description)results.prepend(node('h3',description));
    if(report.baseline_crossovers){
        const paths=Object.entries(report.baseline_crossovers).flatMap(([id,sections])=>sections.map(c=>id+' '+crossDescription(c)));
        results.prepend(node('p','基準 A のクロス　'+(paths.join(' · ')||'追加なし')));
    }
    hatResultKey=key;
}
async function sendHatHeartbeat(){
    if(!hatToken||hatHeartbeatBusy)return;
    const currentToken=hatToken;
    hatHeartbeatBusy=true;
    try{await api('/api/measurement/heartbeat',{token:currentToken},1500);}
    catch(e){
        if(e.status===400&&hatToken===currentToken){
            hatToken=null;
            sessionStorage.removeItem('raspi-hat-token');
        }
    }finally{hatHeartbeatBusy=false;}
}
async function sendHatAuditionHeartbeat(){
    if(!hatAuditionToken||hatAuditionHeartbeatBusy)return;
    hatAuditionHeartbeatBusy=true;
    const token=hatAuditionToken;
    try{await api('/api/hat/audition-heartbeat',{token},1500);}
    catch(e){if(e.status===400&&hatAuditionToken===token){hatAuditionToken=null;sessionStorage.removeItem('raspi-hat-audition');}}
    finally{hatAuditionHeartbeatBusy=false;}
}
async function hatPoll(){
    try{
        const state=await api('/api/hat/status');
        hatRevision=state.revision;hatRunning=state.running||state.booting;hatPending=state.pending;
        hatResultState=state;updateHatControls();updateSourceControls();
        $('hat-stop').disabled=!(state.running||hatStarting);
        $('job-notice').hidden=!state.running||!$('measure').hidden;
        $('pending-notice').hidden=!hatPending||!$('results').hidden;
        $('candidate-jump').hidden=!hatPending;
        $('pending-notice').firstElementChild.textContent='現在の候補 '+(hatPending||'').slice(0,8)+' の試聴・採用・復元へ →';
        if(!state.running&&canExport(state.report)&&state.id!==hatHistoryRun){
            hatHistoryRun=state.id;
            refreshHatHistory();
            if(state.report?.diagnostics?.mode==='spl_reference')refreshHatOptions();
        }
        const provisional=Boolean(hatPending&&hatPending===state.id&&state.report?.provisional);
        const pendingReady=Boolean(hatPending&&hatPending===state.id&&!state.report?.diagnostic_only&&(state.report?.complete||provisional)&&state.report.settings_hash===state.revision&&
            state.report.configuration_hash===liveState?.configuration_hash);
        const savedReady=Boolean(state.saved?.settings_hash===state.revision&&state.saved?.configuration_hash===liveState?.configuration_hash);
        const registeredIndividual=savedReady&&state.saved.provisional===true;
        hatPlaybackId=pendingReady?state.id:savedReady?state.saved.id:null;
        hatProtectedPlayback=Boolean(!hatPending&&!savedReady&&state.protected_available&&sourceMatchesLive());
        const protectedActive=hatProtectedPlayback&&state.protected?.settings_hash===state.revision&&
            state.protected?.configuration_hash===liveState?.configuration_hash;
        const ready=(hatPlaybackId||hatProtectedPlayback)&&(!hatPending||pendingReady)&&!hatStarting&&!busy&&!hatSettingsBusy&&!sourceBusy&&!hatRunning&&!needsRestore();
        $('hat-play').textContent=pendingReady?(provisional?'暫定試聴（0 dBへ段階復帰）':'候補を試聴（0 dBへ段階復帰）'):savedReady?'保存済み構成で通常再生（0 dB）':'再生保護で音楽再生（0 dB）';
        $('hat-play').disabled=!ready||liveState?.muted!==true;
        $('hat-mode-play').disabled=Boolean(hatPending)||$('hat-play').disabled;
        $('hat-mode-measure').disabled=busy||hatRunning||hatStarting||Boolean(hatPending)||!liveState?.available;
        const musicPlaying=(savedReady||protectedActive)&&liveState?.muted===false;
        const mode=state.booting?'DSP起動確認中':hatRunning?'測定中':hatPending?(provisional?(liveState?.muted?'暫定適用・ミュート':'暫定試聴中'):(liveState?.muted?'候補確認中・ミュート':'候補試聴中')):!liveState?.available?'DSP未接続':liveState.muted?'ミュート':musicPlaying?'音楽再生モード':'再生準備';
        $('hat-mode-status').textContent=mode;
        $('hat-mode-status').className='filter-state-badge '+(musicPlaying&&!hatRunning&&!hatPending?'active':'pending');
        $('hat-mode-guide').textContent=state.booting?'保護フィルターと音量の復帰を確認しています。完了後に操作できます。':hatRunning?'専用測定経路でフィードバック補正を実行中です。':provisional?'個別合格フィルターを暫定適用済み。試聴、常用登録、復元が可能です。':hatPending?'測定結果を確認し、候補を試聴・採用するか、測定前の構成に復元してください。':savedReady&&state.saved.manual_design?'手動登録した設定を使用中です。補正後の予測と実測は区別して表示します。':registeredIndividual?'個別実測済みフィルターを常用登録済み。合成応答の検証は未完了です。':savedReady?'採用済みフィルターで音楽再生できます。':hatProtectedPlayback?'測定前でも、承認済み出力の保護フィルターと出力上限を適用して再生できます。':state.protected_available?'設定と稼働中の入力源、DSPの状態を確認してください。':'出力の設定表から「再生保護」を承認してください。';
        $('hat-down').disabled=$('hat-up').disabled=!ready||(!hatPlaybackId&&!protectedActive)||liveState?.muted!==false;
        $('hat-adopt').disabled=!pendingReady||provisional||busy||hatRunning||liveState?.muted!==true;
        $('hat-restore').disabled=!hatPending||busy||hatRunning;
        $('hat-provisional-apply').disabled=!state.provisional_source||hatProvisionalBusy||busy||hatRunning||Boolean(hatPending)||liveState?.muted!==true;
        $('hat-provisional-play').disabled=!provisional||$('hat-play').disabled;
        $('hat-provisional-register').disabled=!provisional||!pendingReady||busy||hatRunning||liveState?.muted!==true;
        $('hat-provisional-restore').disabled=!provisional||$('hat-restore').disabled;
        $('hat-profile-state').textContent=provisional?'暫定候補適用中・合成検証未完了。試聴または復元できます。':hatPending?(state.report?.combined?.complete?state.report.combined.reason+'。':'')+'試験候補を保存または復元してください。':
            state.saved?(state.saved.manual_design?'手動本番登録済み（再測定未実施）':state.saved.provisional?'常用登録済み（合成応答未確認）':'起動設定に保存済み')+' · '+state.saved.id.slice(0,8):state.resolution?.state==='restored'?'元の構成に復元済み':'保存された車載補正構成はありません。';
        const rows=hatConfig?.outputs.filter(r=>r.enabled&&!r.muted&&r.approved)||[];
        renderDesignFields();
        const measurementReady=rows.length>0&&rows.every(row=>row.measurement_hz&&row.correction_hz);
        const combinedEnabled=rows.length>1&&Boolean(hatConfig?.hat_workflow?.combined_measurement_groups?.length);

        $('hat-engine-confirm-row').hidden=true;
        const multipoint=$('hat-layout').value==='multi';
        $('hat-timing').checked=combinedEnabled; $('hat-diagnostic-optimization').checked=true;
        for(const id of ['hat-retry','hat-purpose','hat-slot-a','hat-slot-b','hat-layout','hat-input-reuse','hat-reuse-source','hat-snr-mode','hat-target','hat-options-refresh','hat-engine-confirm'])$(id).disabled=hatRunning||busy;
        $('hat-target-modifiers').querySelectorAll('input').forEach(input=>{input.disabled=hatRunning||busy;});
        $('hat-filter-mode').disabled=hatRunning||busy||!hatOptions?.advanced;
        $('hat-cross-mode').disabled=hatRunning||busy||!hatOptions?.crossover;
        if(!hatOptions?.crossover)$('hat-cross-mode').value='off';
        updatePurpose();
        const manualCross=['manual','fixed'].includes($('hat-cross-mode').value);
        for(const id of ['hat-cross-frequency','hat-cross-family','hat-cross-order'])$(id).disabled=hatRunning||busy||!manualCross||$('hat-purpose').value==='development';
        $('hat-delay-manual').disabled=hatRunning||busy||!['auto','manual'].includes($('hat-cross-mode').value);
        if($('hat-delay-manual').disabled&&!hatRunning)$('hat-delay-manual').checked=false;
        $('hat-peq-manual').disabled=hatRunning||busy;
        $('hat-design-rows').querySelectorAll('input,select').forEach(input=>{input.disabled=hatRunning||busy;});
        $('hat-slots').querySelectorAll('button').forEach(button=>{button.disabled=hatRunning||busy||Boolean(hatPending)||liveState?.muted!==true||button.dataset.empty==='true';});

        $('hat-timing').disabled=hatRunning||busy||!combinedEnabled||!hatOptions?.advanced;
        if(!combinedEnabled)$('hat-timing').checked=false;
        $('hat-combined-confirm-row').hidden=true;
        $('hat-combined-confirm').disabled=hatRunning||busy;
        const conditions=measurementReady?rows.map(r=>{
            const l=hatOptions?.approved_levels?.[r.id];
            if(!l)return r.name+' 条件未取得';
            return r.name+'（'+({none:'直結',unknown:'不明'}[l.network]||'ネットワークあり')+'） '+r.measurement_hz.join('–')+' Hz · 初期 '+l.initial_dbfs+' / 上限 '+l.cap_dbfs+' dBFS · 増音 '+l.step_db+' dB/段 · 最大 '+l.max_attempts+'回 / '+l.max_signal_seconds+'秒';
        }):['有効な出力の測定条件を設定してください。'];
        if($('hat-measure-conditions').dataset.last!==conditions.join('|')){
            $('hat-measure-conditions').replaceChildren(...conditions.map(text=>node('li',text)));
            $('hat-measure-conditions').dataset.last=conditions.join('|');
        }
        updateDiagnosticControls(rows,multipoint);
        updateStartState();
        $('hat-progress').hidden=!hatRunning&&!state.failure&&!state.progress;
        const progress=state.progress;
        hatResumeRequest=hatRunning&&!state.failure&&progress?.confirmation?{id:state.id,position:progress.position,confirmation:progress.confirmation}:null;
        $('hat-position-wait').hidden=!hatResumeRequest;
        $('hat-position-resume').disabled=!hatResumeRequest||!hatToken||hatResumeSent===hatResumeRequest.confirmation;
        if(hatResumeRequest){
            const retry=progress.stage==='測定の再試行待ち';
            $('hat-position-resume').textContent=retry?'失敗した反復から再開':'マイクを移動したので再開';
            $('hat-position-guide').textContent=retry?
                'ミュート中。'+progress.measurement_stage+'・反復 '+progress.repeat+'：'+progress.reason+'。マイク位置・配線・アンプ音量が同じであることと暗騒音を確認してください。':
                'ミュート中。マイクを'+hatPositionName(progress.position)+'に移し、向きとアンプ音量を確認してください。';
        }
        if(hatResumeRequest&&state.report?.collection){
            const latest=Object.entries(state.report.collection.positions).at(-1);
            if(latest){
                const [p,a]=latest;
                if(a.forecast?.at_risk)$('hat-position-guide').textContent+=' 残り時間が見積もりを下回っています。';
                $('hat-position-guide').textContent+=' '+hatPositionName(p)+' 保存 '+a.saved+'/'+a.expected+' 回。'+[...a.missing,...a.warnings].join('、');
            }
        }
        const level=state.progress?.level;
        const levelText=level?'試行 '+level.attempt+' / 入力 '+db(level.input_dbfs)+' / 出力ピーク '+db(level.output_peak_dbfs)+' / 測定時の出力上限 '+level.output_limit_dbfs+' dBFS'+(Number.isFinite(level.snr_db)?' / SNR '+level.snr_db.toFixed(1)+' dB':''):'';
        let failure=state.failure?.reason;
        if(failure==='監視接続が途絶しました'){
            failure+='。Piへの接続を確認し、このタブを前面に表示したまま測定をやり直してください。';
        }else if(failure==='レベル試験の時間上限に到達'&&level?.response_confirmed&&Number.isFinite(level.snr_db)&&level.snr_db<level.target_snr_db){
            const output=progress.output?.toUpperCase();
            failure=(output?output+'：':'')+'試験音を検出しました。試行 '+level.attempt+' で SNR '+level.snr_db.toFixed(1)+' / 基準 '+level.target_snr_db+' dB。上限時間内に基準に達せず、本測定に進めませんでした。';
        }
        $('hat-measure-status').textContent=failure||
            [progress?.stage,progress?.position?hatPositionName(progress.position):'',progress?.output,progress?.repeat?'反復 '+progress.repeat:'',levelText,Number.isFinite(progress?.remaining_job_seconds)?'残り '+Math.ceil(progress.remaining_job_seconds/60)+' 分':'',Number.isFinite(progress?.remaining_signal_seconds)?'残り音出し '+Math.floor(progress.remaining_signal_seconds)+' 秒':''].filter(Boolean).join(' · ')||'待機中';
        const grid=$('hat-progress-grid');
        grid.hidden=!state.running&&!state.report?.initial_positions?.length&&!state.report?.outputs?.length&&!state.report?.combined;
        grid.replaceChildren();
        const baseline=state.report?.initial_positions?.find(point=>point.position===progress?.position)?.outputs||state.report?.crossover?.initial_outputs||state.report?.initial_outputs||state.report?.outputs||[];
        for(const row of rows){
            const done=baseline.find(r=>r.id===row.id), candidate=state.report?.outputs?.find(r=>r.id===row.id);
            const card=node('article');
            card.append(node('strong',row.name),node('p',done?.deferred?'A 品質不足':done?.before?.some(Number.isFinite)?'A 基準測定済み':state.running&&progress?.output===row.id?'測定中':'A 記録なし'),
                node('p',candidate&&measuredRow(candidate,state.report.measurement_only).after?.some(Number.isFinite)?'B 実測あり':'B 記録なし'));
            grid.append(card);
        }
        const positions=state.report?.positions||hatConfig?.measurement?.positions?.slice(0,multipoint?undefined:1)||[];
        for(const position of positions){
            const point=state.report?.multipoint?.points?.find(p=>p.position===position)||
                (positions.length===1?state.report?.combined:null);
            const groups=point?.groups||[];
            const initialDone=state.report?.initial_positions?.find(p=>p.position===position)?.outputs?.some(o=>o.before?.length);
            const hasB=groups.some(g=>g.after?.some(Number.isFinite));
            const restored=groups.length>0&&groups.every(g=>g.restored?.some(Number.isFinite));
            const card=node('article');card.append(node('strong',hatPositionName(position)),
                node('p',initialDone?'A 個別測定済み':groups.some(g=>g.before?.length)?'A 合成測定済み':'A 記録なし'),
                node('p',hasB?(point.accepted?'B 合成検証合格':'B 合成実測あり'):progress?.position===position&&state.running?'測定中':'B 記録なし'),
                node('p',restored?'A2 復元基準測定済み':'A2 記録なし'));
            grid.append(card);
        }
        updateReportControls();
    }catch(e){
        $('hat-progress').hidden=false;
        $('hat-measure-status').textContent='測定状態の確認に失敗しました。'+e.message;
        $('hat-mode-status').textContent='状態未確認';
        hatRevision=null;
        for(const id of ['hat-start','hat-mode-play','hat-play','hat-adopt','hat-slot-save','hat-provisional-register','hat-diagnostic-start'])$(id).disabled=true;
    }
    setTimeout(hatPoll,1000);
}
refreshHatHistory();
refreshHatOptions();
sendHatHeartbeat();
setInterval(sendHatHeartbeat,1000);
sendHatAuditionHeartbeat();
setInterval(sendHatAuditionHeartbeat,1000);
hatPoll();

function setCrossFields(trial){
    $('hat-cross-frequency').value=trial.frequency_hz;
    $('hat-cross-family').value=trial.family;
    $('hat-cross-order').value=trial.order;
}
function renderDesignFields(report=null){
    const rows=hatConfig?.outputs?.filter(r=>r.enabled&&!r.muted&&r.approved)||[];
    if(!rows.length)return;
    const body=$('hat-design-rows');
    const signature=rows.map(r=>r.id).join(',');
    if(!report&&body.dataset.signature===signature)return;
    body.dataset.signature=signature;
    body.replaceChildren();
    for(const row of rows){
        const tr=node('tr');tr.dataset.output=row.id;
        const delay=node('input');delay.type='number';delay.min='0';delay.step='0.01';delay.max=hatConfig.hat_workflow?.advanced?.timing_max_ms??0;
        delay.className='design-delay';
        delay.value=String((report?.selected_delays?.[row.id]||0)*1000/hatConfig.sample_rate);
        const cell=node('td');cell.append(delay);
        const trim=node('input');trim.type='number';trim.min='-12';trim.max='0';trim.step='0.1';trim.className='design-trim';trim.value=report?.selected_trims_db?.[row.id]??row.trim_db??0;
        const trimCell=node('td');trimCell.append(trim);
        const polarity=node('select');polarity.className='design-polarity';
        for(const [value,label] of [[1,'正'],[-1,'逆']]){const option=node('option',label);option.value=value;polarity.append(option);}
        polarity.value=report?.selected_polarities?.[row.id]??row.polarity??1;
        const polarityCell=node('td');polarityCell.append(polarity);
        const peq=node('td');
        for(let i=0;i<hatConfig.peq.max_filters;i++){
            const fields=node('div');fields.className='controls design-peq';
            const f=report?.selected_filters?.[row.id]?.[i];
            for(const [key,label,value,step] of [['frequency_hz','Hz',f?.frequency_hz,'0.1'],['gain_db','dB',f?.gain_db,'0.1'],['q','Q',f?.q,'0.1']]){
                const input=node('input');input.type='number';input.step=step;input.placeholder=label;input.setAttribute('aria-label',row.name+' '+label);input.dataset.key=key;input.value=value??'';
                fields.append(input);
            }
            peq.append(fields);
        }
        tr.append(node('th',row.name),cell,trimCell,polarityCell,peq);body.append(tr);
    }
}
function readManualDelays(){
    return Object.fromEntries([...$('hat-design-rows').rows].map(r=>[r.dataset.output,Math.round(Number(r.querySelector('.design-delay').value)*hatConfig.sample_rate/1000)]));
}
function readManualAdjustments(){
    return Object.fromEntries([...$('hat-design-rows').rows].map(r=>[r.dataset.output,{trim_db:Number(r.querySelector('.design-trim').value),polarity:Number(r.querySelector('.design-polarity').value)}]));
}
function readManualPEQ(){
    return Object.fromEntries([...$('hat-design-rows').rows].map(r=>[r.dataset.output,[...r.querySelectorAll('.design-peq')].flatMap(fields=>{
        const inputs=[...fields.querySelectorAll('input')];
        if(inputs.every(i=>i.value===''))return [];
        if(inputs.some(i=>i.value===''))throw Error('PEQの周波数・ゲイン・Qをすべて入力してください');
        return [{type:'PK',...Object.fromEntries(inputs.map(i=>[i.dataset.key,Number(i.value)]))}];
    })]));
}
$('hat-design-load').onclick=()=>{
    const report=displayedHatReport()?.report;
    if(!report?.selected_filters)return;
    const cross=report.crossover?.selected||Object.values(report.selected_crossovers||{}).flat()[0];
    if(cross){setCrossFields(cross);$('hat-cross-mode').value='manual';updatePurpose();}
    $('hat-design-rows').dataset.edited='true';
    renderDesignFields(report);
    $('hat-confirm').checked=false;
};
async function refreshSlots(){
    slotLoading=true;slotCheckedAt=Date.now();
    try{
        const slots=await api('/api/hat/slots'), buttons=$('hat-slots'),select=$('hat-slot-select'),previous=select.value;
        if(JSON.stringify(slotEntries)===JSON.stringify(slots))return;
        for(const id of ['hat-slot-a','hat-slot-b']){
            const field=$(id),old=field.value;
            field.replaceChildren(new Option('選択してください',''));
            for(const [key,item] of Object.entries(slots))if(item){
                const choice=new Option(key+' · '+item.name,key);
                choice.dataset.id=item.id;field.append(choice);
            }
            field.value=old;
        }
        slotEntries=slots;
        buttons.replaceChildren();select.replaceChildren();
        for(const [number,entry] of Object.entries(slots)){
            const button=node('button','スロット '+number+' · '+(entry?.name||'空き'));
            button.dataset.empty=String(!entry);button.dataset.slot=number;button.dataset.caption=button.textContent;
            button.disabled=true;
            button.onclick=async()=>{
                if(!entry||!confirm(entry.name+' をミュート状態で適用し、起動時の構成にしますか？'))return;
                try{await api('/api/hat/slot-activate',{slot:Number(number),confirmed:true},30000);await refreshSlots();await live();$('hat-slot-status').textContent='スロット '+number+' を適用しました。試聴・再生ボタンで再生できます。';}
                catch(e){$('hat-slot-status').textContent=e.message;}
            };
            buttons.append(button);
            const option=node('option','スロット '+number+' · '+(entry?.name||'空き'));option.value=number;select.append(option);
        }
        if(previous&&Object.hasOwn(slots,previous))select.value=previous;
        else select.value=Object.keys(slots).find(k=>!slots[k])||select.value;
    }catch(e){slotEntries=null;$('hat-slot-status').textContent=e.message;}
    finally{slotCheckedAt=Date.now();slotLoading=false;showActiveSlot(liveState);}
}
$('hat-slot-save').onclick=async()=>{
    const id=displayedHatReport()?.id;
    if(!$('hat-slot-select').value||!id||!canSaveSlot(displayedHatReport())||!confirm($('hat-slot-select').selectedOptions[0].textContent+' に表示中の構成 '+id.slice(0,8)+' を登録しますか？ 実測の合否にかかわらず保存し、現在の入力で呼び出します。'))return;
    try{await api('/api/hat/slot-save',{id,slot:Number($('hat-slot-select').value),name:$('hat-slot-name').value,confirmed:true},20000);$('slot-save-status').textContent='スロットを保存しました。再生画面で選択できます。';await refreshSlots();}
    catch(e){$('slot-save-status').textContent=e.message;}
};
refreshSlots();

for(const id of ['hat-cross-mode','hat-cross-frequency','hat-cross-family','hat-cross-order','hat-delay-manual','hat-peq-manual','hat-filter-mode','hat-timing','hat-diagnostic-optimization']){
    $(id).addEventListener('change',()=>{$('hat-confirm').checked=false;});
}
$('hat-design-rows').addEventListener('input',()=>{$('hat-design-rows').dataset.edited='true';$('hat-confirm').checked=false;});

$('hat-cross-family').addEventListener('change',()=>{
    const lr=$('hat-cross-family').value==='linkwitz_riley';
    for(const option of $('hat-cross-order').options)option.disabled=lr&&![4,8].includes(Number(option.value));
    if(lr&&![4,8].includes(Number($('hat-cross-order').value)))$('hat-cross-order').value='4';
});

const lineAPI='/api/hat/line-calibration';
function selectedLineReferences(output,skip){
    const entries=Object.entries(hatOptions?.line_references||{}).filter(([port,r])=>
        !skip&&(!output||port===output)&&r.source_run&&!r.error);
    if(!entries.length)return {message:'',payload:{}};
    const names=entries.map(([port,r])=>port.toUpperCase()+' '+r.source_run.slice(0,8));
    return {message:'電気測定の自動校正　'+names.join(' / ')+'\n基準と同じ機器・ケーブル・接続負荷であることを確認してください。不明な場合はキャンセルし「今回は校正しない」を選択してください。',
        payload:{line_wiring_confirmed:true,line_references:Object.fromEntries(entries.map(([port,r])=>[port,r.revision]))}};
}
function showLineReferences(){
    const root=$('hat-line-references');
    root.replaceChildren();
    if(!hatOptions?.line_references){
        root.append(node('p','電気校正はWebサービス更新後に利用できます。'));
        return;
    }
    for(const output of ['out7','out8']){
        const ref=hatOptions.line_references[output];
        const row=node('p',output.toUpperCase()+'　'+(ref?.error||(ref?
            ref.created_date+' · '+ref.source_run.slice(0,8)+' · '+ref.sample_rate+' Hz':'基準未登録')));
        if(ref){
            const clear=node('button','基準を解除');clear.type='button';
            clear.onclick=()=>changeLineReference(output,ref,null,$('hat-line-status'));
            row.append(' ',clear);
        }
        root.append(row);
    }
}
async function changeLineReference(output,ref,id,status){
    const action=id?'register':'clear';
    const message=id?'測定 '+id.slice(0,8)+' が専用端子の直結測定であることを確認し、'+(ref?'基準を置き換えますか？':'校正基準に登録しますか？'):
        '今後の測定用の基準を解除しますか？';
    if(!confirm(output.toUpperCase()+'　'+message+' 元の測定結果は残ります。'))return;
    try{
        const refs=await api(lineAPI,{action,output,id,revision:ref?.revision??null,confirmed:true});
        hatOptions.line_references=refs;
        showLineReferences();
        $('hat-loopback-confirm').checked=false;
        $('hat-line-status').textContent=output.toUpperCase()+(id?' の基準を登録しました。':' の基準を解除しました。');
        diagnosticRenderKey=hatResultKey=null;
        renderHatResults(displayedHatReport()?.report);
        updateStartState();
    }catch(e){status.textContent=e.message;}
}
async function loadLineResults(panels,individual){
    const id=displayedHatReport()?.id;
    if(!id||!panels.length)return;
    const containers=panels.map(([root])=>{const wrap=node('div');root.append(wrap);return wrap;});
    let results={},error='';
    try{
        if(hatOptions?.line_references)results=await api(lineAPI+'?id='+encodeURIComponent(id));
    }catch(e){error=e.message;}
    if(id!==displayedHatReport()?.id)return;
    panels.forEach(([,data],i)=>{
        const root=containers[i];
        if(!root.isConnected)return;
        const output=data.output,ref=hatOptions?.line_references?.[output];
        const status=node('p',error),view=node('div');
        root.append(status,view);
        renderLineView(view,id,data,results[output],false);
        if(!hatOptions?.line_references)return;
        if(individual&&id!==ref?.source_run){
            const register=node('button','この直結測定を '+output.toUpperCase()+' の基準に登録');
            register.type='button';
            register.onclick=()=>changeLineReference(output,ref,id,status);
            root.append(register);
        }
        if(ref?.source_run===id)status.textContent='現在の校正基準です。';
        else if(ref?.source_run&&results[output]?.source_run!==ref.source_run){
            const preview=node('button','現在の基準で一時比較');preview.type='button';
            preview.onclick=async()=>{
                if(!confirm(output.toUpperCase()+'　基準 '+ref.source_run.slice(0,8)+' と同じ機器・配線・負荷で収録したことを確認し、一時比較しますか？ 履歴は変更しません。'))return;
                try{
                    const value=await api(lineAPI,{action:'preview',output,id,revision:ref.revision,confirmed:true});
                    if(!value[output]?.applied)throw Error(value[output]?.reason||'比較できる電気測定がありません。');
                    status.textContent='';
                    renderLineView(view,id,data,value[output],true);
                    preview.hidden=true;
                    const reset=node('button','元の表示に戻る');reset.type='button';
                    reset.onclick=()=>{renderLineView(view,id,data,results[output],false);preview.hidden=false;reset.remove();};
                    root.append(reset);
                }catch(e){status.textContent=e.message;}
            };
            root.append(preview);
        }
    });
}
function renderLineView(root,id,data,value,preview){
    root.replaceChildren();
    const good=data.levels.filter(r=>r.valid&&r.frequency_hz?.length);
    if(!value?.applied){
        root.append(node('p','校正なし · '+(value?.reason||'往復特性（測定用DSP除外）')));
        if(good.length)drawDiagnosticLevels(root,good);
        return;
    }
    root.append(node('p',(preview?'一時比較':'自動校正')+' · 基準 '+value.created_date+' · '+value.source_run.slice(0,8)+
        ' · '+value.reference_hz+' Hz 比。共通の有効点で往復特性を差し引き、測定用DSPの効果を残します。歪み・SNR・出力レベルは原測定の値です。'));
    const label=node('label','周波数特性（Hz） '),select=node('select'),graph=node('div');
    for(const [key,name] of [['calibrated_db','校正後'],['raw_db','校正前（測定用DSP込み）'],['original','往復特性（測定用DSP除外・元の基準）']]){
        const option=node('option',name);option.value=key;select.append(option);
    }
    const range=value.levels.flatMap(r=>r.raw_db.concat(r.calibrated_db));
    select.onchange=()=>{
        graph.replaceChildren();
        if(select.value==='original')drawDiagnosticLevels(graph,good);
        else drawDiagnosticLevels(graph,value.levels,select.value,range);
    };
    label.append(select);root.append(label,graph);select.onchange();
    if(value.tones.length){
        const details=node('details'),table=node('table'),head=node('tr');
        details.append(node('summary','単音の振幅比較 · '+value.tones.length+' 点'));
        for(const title of ['Hz','校正前 dB','校正後 dB'])head.append(node('th',title));
        table.append(head);
        for(const t of value.tones){
            const row=node('tr');
            for(const v of [t.hz,t.raw_db.toFixed(3),t.calibrated_db.toFixed(3)])row.append(node('td',v));
            table.append(row);
        }
        details.append(table);root.append(details);
    }
    const save=node('button','校正前後のデータを保存（JSON）');save.type='button';
    save.onclick=()=>downloadHatJson({id,output:data.output,preview,calibration:value},'line-'+data.output+'-'+id.slice(0,8)+'.json');
    root.append(save);
}
function diagnosticModeLabel(mode){
    return ({thd:'THD・THD+N',levels:'音量別周波数特性',spl:'絶対音圧',spl_reference:'音圧校正',loopback:'ADC・DAC ループバック'})[mode]||mode;
}
function updateDiagnosticControls(rows,multipoint){
    const mode=$('hat-diagnostic-mode').value;
    const output=$('hat-diagnostic-output'), selected=output.value;
    const available=mode==='loopback'?[{id:'out7',name:'OUT 7 → IN 7'},{id:'out8',name:'OUT 8 → IN 8'}]:rows;
    const signature=available.map(r=>r.id+':'+r.name).join('|');
    if(output.dataset.signature!==signature){
        output.dataset.signature=signature;output.replaceChildren();
        for(const row of available){const option=node('option',row.name);option.value=row.id;output.append(option);}
        if([...output.options].some(o=>o.value===selected))output.value=selected;
    }
    const input=$('hat-diagnostic-input');
    if(hatConfig&&input.options.length!==hatConfig.physical_inputs){
        input.replaceChildren();for(let i=1;i<=hatConfig.physical_inputs;i++){const o=node('option','IN '+i);o.value=i;input.append(o);}
    }
    $('hat-diagnostic-output-row').hidden=mode==='spl_reference';
    $('hat-diagnostic-input-row').hidden=true;
    $('hat-loopback-confirm-row').hidden=mode!=='loopback';
    $('hat-line-settings').hidden=mode!=='loopback';
    $('hat-line-raw-row').hidden=!hatOptions?.line_references?.[output.value]?.source_run;
    $('hat-diagnostic-reference-row').hidden=$('hat-reference-confirm-row').hidden=mode!=='spl_reference';
    const guide={
        thd:'承認した出力の保護帯域内で短い単音を測定します。高調波とノイズを評価します。',
        levels:'確認済み音量から小幅に増音し、反応・クリップ・暗騒音を各段で確認します。',
        spl:'先に基準校正を行うと、保護帯域内の測定単音の音圧を dB SPL で表示します。',
        spl_reference:'既知の '+(hatOptions?.diagnostics?.reference_frequency_hz||1000)+' Hz音圧基準をUMIK-1に入力して録音します。DSPの音出しは行いません。',
        loopback:'専用ライン接続 OUT 7 → IN 7、OUT 8 → IN 8 の電気特性を測定します。'
    };
    $('hat-diagnostic-guide').textContent=(guide[mode]||'')+(mode==='spl'?(hatOptions?.spl_reference_registered?' · 基準登録済み（測定時に照合）':' · 基準未登録'):'');
    const d=hatOptions?.diagnostics;
    $('hat-diagnostic-conditions').textContent=d?('単音 '+d.tone_seconds+' 秒／'+d.harmonics+'次まで・音量別 '+d.levels+'段／最大 '+d.level_step_db+' dB刻み・自動補正制約 THD '+d.maximum_thd_percent+'%以下、音量別偏差 '+d.maximum_level_deviation_db+' dB以下'):'';
    const locked=busy||hatRunning||hatStarting||hatOfflineBusy||Boolean(hatPending);
    for(const id of ['hat-diagnostic-mode','hat-diagnostic-output','hat-diagnostic-input','hat-diagnostic-reference','hat-diagnostic-confirm','hat-loopback-confirm','hat-reference-confirm'])$(id).disabled=locked;
    $('hat-diagnostic-start').disabled=locked||!hatOptions?.diagnostics||
        (mode!=='spl_reference'&&!output.value)||(mode==='loopback'&&!$('hat-loopback-confirm').checked)||
        (mode==='spl_reference'&&!$('hat-reference-confirm').checked)||(mode==='spl'&&!hatOptions?.spl_reference_registered)||liveState?.muted!==true;
    $('hat-diagnostic-stop').disabled=!hatRunning;
    $('hat-diagnostic-download').disabled=!displayedHatReport()?.report?.diagnostic_only||!displayedHatReport()?.report?.complete;
    $('hat-diagnostic-optimization').disabled=locked||!hatOptions?.diagnostics;

    if(hatResultState?.report?.diagnostic_only)$('hat-diagnostic-status').textContent=hatResultState.failure?.reason||hatResultState.progress?.stage||'診断測定中';
}
for(const id of ['hat-diagnostic-mode','hat-diagnostic-output','hat-diagnostic-input','hat-diagnostic-reference']){
    $(id).addEventListener('change',()=>{
        $('hat-diagnostic-confirm').checked=false;$('hat-loopback-confirm').checked=false;$('hat-reference-confirm').checked=false;
        updateDiagnosticControls(hatConfig?.outputs?.filter(r=>r.enabled&&!r.muted&&r.approved)||[], $('hat-layout').value==='multi');
    });
}
$('hat-diagnostic-start').onclick=async()=>{
    if(hatStarting)return;
    hatStarting=true;
    $('hat-diagnostic-start').disabled=true;
    const mode=$('hat-diagnostic-mode').value;
    const request={mode,output:mode==='spl_reference'?null:$('hat-diagnostic-output').value,
        input_channel:mode==='loopback'?({'out7':7,'out8':8}[$('hat-diagnostic-output').value]):null,
        reference_spl:mode==='spl_reference'?Number($('hat-diagnostic-reference').value):null};
    try{
        const line=selectedLineReferences(request.output,mode!=='loopback'||$('hat-line-raw').checked);
        if(!confirm([line.message,'診断測定を開始します。測定条件と配線を確認し、現場で監視してください。'].filter(Boolean).join('\n')))return;
        const result=await api('/api/hat/start',{confirmed:true,
            ...line.payload,
            loopback_confirmed:mode==='loopback'&&$('hat-loopback-confirm').checked,reference_confirmed:$('hat-reference-confirm').checked,revision:hatRevision,
            options:{diagnostic_request:request,target_revision:hatOptions.revision,targets:['standard'],layout:'single',snr_mode:'quiet'}});
        hatToken=result.token;sessionStorage.setItem('raspi-hat-token',hatToken);
        hatRunning=true;sendHatHeartbeat();
        $('hat-history').value='';hatSelectedReport=null;
        $('hat-diagnostic-confirm').checked=false;$('hat-loopback-confirm').checked=false;$('hat-reference-confirm').checked=false;
        $('hat-diagnostic-status').textContent='診断測定開始';
    }catch(e){$('hat-diagnostic-status').textContent=e.message;}
    finally{hatStarting=false;}
};
$('hat-diagnostic-stop').onclick=$('hat-stop').onclick;
$('hat-diagnostic-download').onclick=()=>{const data=displayedHatReport();if(data?.report?.diagnostic_only&&data.report.complete)downloadHatJson({id:data.id,report:data.report},'raspi-drc-diagnostic-'+data.id.slice(0,8)+'.json');};
let diagnosticRenderKey=null;
function exclusionReason(tone){
    const band=tone.excluded_range_hz?.map(v=>v.toFixed(1)).join('–');
    return [tone.frequency_hz+' Hz',band?'除外 '+band+' Hz':'',tone.reason,tone.next_measurement].filter(Boolean).join(' · ');
}
function appendDiagnosticSummary(card,row){
    if(!row.diagnostics)return;
    for(const [label,measurement] of Object.entries(row.diagnostics)){
        card.append(node('p','歪み・音量依存 '+label+' · '+measurement.reason));
        if(measurement.quality_coverage){
            const q=measurement.quality_coverage;
            card.append(node('p','診断合格 '+q.diagnostic_bins+' / '+q.grid_bins+' 点 · 未合格単音 '+(q.excluded_tones||[]).length+' 件'));
            for(const tone of q.excluded_tones||[])card.append(node('p',exclusionReason(tone)));
        }
        const values=(measurement.thd||[]).filter(r=>r.valid).map(r=>r.thd_percent);
        if(values.length)card.append(node('p','THD 最大 '+Math.max(...values).toFixed(2)+'% · 音量別 '+(measurement.levels||[]).filter(r=>r.valid).length+'段'));
        const spl=(measurement.thd||[]).filter(r=>Number.isFinite(r.spl_db));
        if(spl.length)card.append(node('p','絶対音圧 '+spl.map(r=>r.frequency_hz+' Hz '+r.spl_db.toFixed(1)+' dB SPL').join(' · ')));
    }
}
function renderDiagnosticResults(report){
    const data=report?.diagnostics;
    const key=JSON.stringify([displayedHatReport()?.id,report?.complete,data||null]);
    if(key===diagnosticRenderKey)return;
    diagnosticRenderKey=key;
    const root=$('hat-diagnostic-results');root.replaceChildren();
    if(!data)return;
    root.append(node('h3',diagnosticModeLabel(data.mode)+' '+(data.name||'')));
    if(data.reference&&typeof data.reference==='object'){
        const value=data.reference;
        root.append(node('p','基準 '+value.reference_spl_db.toFixed(1)+' dB SPL / '+value.reference_rms_dbfs.toFixed(2)+' dBFS'));
    }
    if(Number.isFinite(data.spl_db))root.append(node('p',data.frequency_hz+' Hz · '+data.spl_db.toFixed(1)+' '+data.unit));
    if(typeof data.reference==='string')root.append(node('p',data.reference));
    if(data.quality_coverage){
        for(const tone of data.quality_coverage.excluded_tones||[]){
            root.append(node('p',exclusionReason(tone)));
        }
    }
    if(data.thd){
        const table=node('table'),head=node('tr');
        for(const label of ['周波数 Hz','高調波次数','THD %','THD+N %','SNR dB','出力ピーク dBFS','判定'])head.append(node('th',label));
        table.append(head);
        for(const row of data.thd){
            const tr=node('tr'),valid=row.valid;
            for(const value of [row.frequency_hz,row.harmonics??'—',valid?row.thd_percent.toFixed(2):'—',valid?row.thdn_percent.toFixed(2):'—',valid?row.snr_db.toFixed(1):'—',Number.isFinite(row.output_peak_dbfs)?row.output_peak_dbfs.toFixed(1):'—',row.status_label||(valid?(row.thd_resolved?'有効':'ノイズ床以下'):row.reason)])tr.append(node('td',value));
            table.append(tr);
        }
        const wrap=node('div');wrap.className='tablewrap';wrap.append(table);root.append(wrap);
    }
    if(data.levels){
        const good=data.levels.filter(r=>r.valid&&r.frequency_hz?.length);
        for(const r of data.levels){
            root.append(node('p',r.input_dbfs.toFixed(1)+' dBFS · '+(r.valid?'有効帯域 '+r.frequency_hz.length+' 点 · SNR '+r.snr_db.toFixed(1)+' dB · 出力 '+r.output_peak_dbfs.toFixed(1)+' dBFS':r.reason)));
            if(r.difference_db?.length)root.append(node('p','最低測定音量からの最大偏差 '+Math.max(...r.difference_db.map(Math.abs)).toFixed(2)+' dB'));
            if(data.mode==='loopback'&&r.apparent_marker_delay_ms?.length)root.append(node('p','観測マーカー遅れ '+r.apparent_marker_delay_ms.map(v=>v.toFixed(2)).join(' / ')+' ms（ALSAバッファ等を含む）'));
        }
        if(data.mode==='loopback'&&report.complete){
            loadLineResults([[root,data]],true);
        }else if(good.length){
            drawDiagnosticLevels(root,good);
        }
    }
}
function drawDiagnosticLevels(root,good,field=null,range=null){
    const canvas=node('canvas');canvas.width=850;canvas.height=240;
    canvas.setAttribute('aria-label','音量別の周波数特性');
    const ctx=canvas.getContext('2d'),left=55,right=830,top=14,bottom=210;
    const curves=good.map(r=>field?r[field]:r.electrical_response_db||r.response_db),all=range||curves.flat();
    const min=Math.floor(Math.min(...all)/5)*5-5,max=Math.ceil(Math.max(...all)/5)*5+5;
    const xx=f=>left+Math.log(f/20)/Math.log(20000/20)*(right-left);
    const yy=v=>bottom-(v-min)/(max-min)*(bottom-top);
    ctx.fillStyle='#18212a';ctx.fillRect(left,top,right-left,bottom-top);ctx.fillStyle='#b6c1cf';ctx.font='12px system-ui';
    for(const f of [20,50,100,200,500,1000,2000,5000,10000]){const x=xx(f);ctx.strokeStyle='#435260';ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,bottom);ctx.stroke();ctx.fillText(f,x,bottom+16);}
    const step=Math.max(5,Math.ceil((max-min)/35)*5);
    for(let v=min;v<=max;v+=step){const y=yy(v);ctx.strokeStyle='#435260';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();ctx.fillText(v+' dB',4,y+4);}
    const colors=['#75bfff','#86c9a0','#f7bd72'];
    for(let i=0;i<good.length;i++){
        ctx.strokeStyle=colors[i%colors.length];ctx.setLineDash(field&&i===2?[2,3]:i?[6,3]:[]);ctx.beginPath();
        good[i].frequency_hz.forEach((f,k)=>{const x=xx(f),y=yy(curves[i][k]);if(k&&f/good[i].frequency_hz[k-1]<(field?1.01:1.02))ctx.lineTo(x,y);else ctx.moveTo(x,y);});
        ctx.stroke();
        const legend=field?['実線','破線','点線'][i]+' · '+good[i].frequency_hz.length+' 点':colors[i%colors.length];
        root.append(node('p',good[i].input_dbfs.toFixed(1)+' dBFS · '+legend));
    }
    ctx.setLineDash([]);root.append(canvas);
}

$('hat-report-html').onclick=async()=>{
    const data=displayedHatReport();
    if(!canExport(data?.report)||data.report.diagnostic_only)return;
    try{
        const response=await fetch('/api/hat/report-html?id='+encodeURIComponent(data.id));
        if(!response.ok)throw Error('レポート生成に失敗しました');
        const link=node('a'),url=URL.createObjectURL(await response.blob());
        link.href=url;link.download='raspi-drc-report-'+(data.manifest?.created_date||new Date().toISOString().slice(0,10))+'.html';
        link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    }catch(error){$('hat-history-status').textContent=error.message;}
};

let designLibrary=null,libraryRequest=0,detailRequest=0,libraryLoading=false;
const archiveURL='/api/hat/design-history';
const optURL='/api/hat/optimization';

function referenceSlot(){
    return Number($('opt-base').value)||null;
}
function designSource(){
    return referenceSlot()?designLibrary?.reference_spatial?.primary:$('hat-offline-source').value;
}
function jointEnabled(){
    return Boolean(referenceSlot()&&designLibrary?.joint_supported&&$('opt-joint').checked);
}
function optMatches(){
    if(Boolean(optData?.reference?.joint_hash)!==jointEnabled())return false;
    return optData?.source===designSource()&&(optData.reference?.slot||null)===referenceSlot()&&
        JSON.stringify(optData.targets)===JSON.stringify(hatSelectedTargets())&&
        (optData.spatial||null)===spatialKey()&&(optData.quality||'normal')===$('opt-quality').value;
}
function syncOptimization(){
    const start=$('opt-start');
    const locked=optBusy||optData?.running||hatRunning||hatStarting||busy||hatOfflineBusy||hatPending;
    const ref=referenceSlot();
    $('opt-joint-label').hidden=!ref||!designLibrary?.joint_supported;
    $('opt-joint').disabled=$('opt-base').disabled=Boolean(locked||libraryLoading);
    const invalid=ref?(!spatialKey()||!hatRevision||!hatTargetPreview||workMode!=='saved'):$('hat-offline-start').disabled;
    start.disabled=Boolean(locked||libraryLoading||invalid);
    const desc=$('opt-base-guide');
    desc.hidden=!ref;
    $('quality-guide').hidden=Boolean(ref);
    if(ref)desc.textContent='基準スロットの改善 · '+(designLibrary?.reference_source||'').toUpperCase()+
        ' · 統合測定 '+(designSource()||'').slice(0,8)+' を使用。上の測定選択にかかわらず、この3地点の収録で低域を維持し、左右の位相とサブの遅延を調整します。';
    if(jointEnabled())desc.textContent+=' クロスと入出力EQも比較し、測定の不足帯域を表示します。';
    $('opt-refresh').disabled=optBusy;
    $('opt-quality').disabled=$('use-spatial').disabled=Boolean(optBusy||optData?.running||libraryLoading);
    if(!optData?.verified)return;
    const matches=optMatches()&&optData.compatible!==false;
    const guide=$('opt-guide');
    if(guide)guide.textContent=optData.compatible===false?'入力または設定が設計時と異なるため登録・適用できません。':
        !optData.targets?'旧版の候補です。「比較・履歴」から復元するか、再設計してください。':
        !matches?'表示中の候補と設計条件が異なります。元の条件を選ぶか、再設計してください。':
        optData.entry&&liveState?.muted!==true?'適用するには上部の「即時ミュート」を押してください。':
        optData.entry?'適用すると起動設定も更新されます。ミュートは維持されます。':'登録だけではDSPは変わりません。';
    if($('opt-save'))$('opt-save').disabled=Boolean(locked||libraryLoading||!matches);
    if($('opt-apply'))$('opt-apply').disabled=Boolean(locked||libraryLoading||!matches||liveState?.muted!==true||liveState?.state!=='Running');
}
function showJoint(box,s){
    const j=s.joint, winner=s.selected;
    if(Number.isFinite(j.actual_fir_cut_db)){
        box.append(node('p','入出力FIRの合算減衰 · 最大 '+j.actual_fir_cut_db.toFixed(3)+' dB / 上限 '+j.combined_fir_cut_db+' dB'));
        const c=s.confirmation;
        if(Number.isFinite(c?.sum_spread_after_db))box.append(node('p','確認用収録の合成予測 · 音量差を除いた凹凸 '+
            c.sum_spread_before_db.toFixed(3)+' → '+c.sum_spread_after_db.toFixed(3)+' dB'));
    }
    if(j.continuous){
        const c=s.confirmation;
        box.append(node('p','連続探索 · 実際の係数と整数遅延で '+j.continuous.tested+' 案を確認'));
        if(Number.isFinite(c?.weighted_after_db)){
            box.append(node('p','確認用収録 · 帯域別の凹凸 '+c.weighted_before_db.toFixed(3)+' → '+c.weighted_after_db.toFixed(3)+' dB'),
                node('p','目標より低い点の分類（平均レベル差を除外） · 干渉の可能性 '+c.dips.opposed+' 点 · 同方向 '+c.dips.aligned+' 点 · 判定保留 '+c.dips.unknown+' 点'));
        }
        if(j.impulse){
            const e=j.impulse;
            box.append(node('p','電気インパルス · ピークの '+e.window_ms+' ms前までと '+e.late_ms+' ms後以降のエネルギー比'),
                dataTable(['出力順','先行 dB','後続 dB'],e.before_db[0].map((_,i)=>[String(i+1),
                    ...[0,1].map(k=>e.before_db[k][i].toFixed(3)+' → '+e.after_db[k][i].toFixed(3))])));
        }
    }
    if(j.stereo_search){
        const stats=j.stereo_search;
        box.append(node('p','低域3地点で '+stats.low_screened.toLocaleString()+' 組を事前評価 · 左右別のサブ遅延とクロスを含む '+stats.tested.toLocaleString()+' 案を全帯域で比較'));
        if(winner?.allpass){
            box.append(node('p','全域通過フィルター '+Object.keys(winner.allpass).join(' / ')+' · '+winner.ap_hz.toFixed(2)+' Hz · Q '+winner.ap_q.toFixed(3)));
        }
        if(Number.isFinite(s.confirmation?.sum_tail_after_db)){
            const c=s.confirmation;
            box.append(node('p','確認用収録の合成予測 · 深い谷のRMS '+c.sum_tail_before_db.toFixed(3)+' → '+c.sum_tail_after_db.toFixed(3)+' dB'));
        }
    }
    if(j.frontier?.length){
        const options=node('details');
        options.append(node('summary','探索用収録で残した候補 '+j.frontier.length+' 案'),
            node('p','先頭の案だけを確認用収録で判定します。サブ遅延は基準からの変更量です。'),
            dataTable(['クロス Hz','サブ左 / 右（サンプル）','合成の凹凸 dB','深い谷 dB','左右差 dB','左右位相差 °','群遅延差 ms','低域位相差 °'],
                j.frontier.map(v=>[(v.frequency_hz||s.crossover_hz).toFixed(2),
                    (v.sub_pair||[v.sub_samples,v.sub_samples]).join(' / '),
                    ...[v.sum_spread_after_db,v.sum_tail_after_db,...v.after.slice(1)].map(x=>x.toFixed(3))])));
        box.append(options);
    }
    if(j.stereo)box.append(node('p','左右PEQとFIR位相 · '+j.stereo.tested+' 案のうち '+j.stereo.passed+' 案が設計時の条件を通過'));
    if(winner?.stereo){
        for(const [id,peaks] of Object.entries(winner.peqs)){
            box.append(node('p',id+' · '+peaks.map(p=>p.frequency_hz.toFixed(1)+' Hz / '+p.gain_db.toFixed(2)+' dB').join(' · ')));
        }
    }else if(winner){
        box.append(node('p','選定クロス '+(winner.frequency_hz||s.crossover_hz)+' Hz · PEQ変化（共通入力 / 左 / 右） '+
            (winner.peq_db||[0,0,0]).join(' / ')+' dB'));
        if(j.additional){
            const a=winner.extra_peak;
            box.append(node('p','追加PEQ · '+j.additional.tested+' 案を比較 · '+(a?
                a.output+' '+a.frequency_hz.toFixed(1)+' Hz / '+a.gain_db+' dB / Q '+a.q:'本数を維持')));
        }
    }
    const more=node('details');
    more.append(node('summary','連携探索の内訳と測定範囲'),
        dataTable(['第1反復','目標差 dB','左右差 dB','位相差 °','群遅延差 ms','低域位相差 °'],
            Object.entries({overall:'総合',image:'定位',bass:'低音',tone:'音色'}).filter(([k])=>j.profiles[k])
                .map(([k,v])=>[v,...(k==='overall'&&j.frontier?.length?j.frontier[0]:j.profiles[k]).after.map(x=>x.toFixed(3))])),
        dataTable(['クロス Hz','方式','通過 / 試行','見送り理由'],j.crossovers.map(x=>[x.frequency_hz,
            (x.family==='linkwitz_riley'?'LR':'BW')+x.order,x.passed+' / '+x.tested,x.reason||'—'])),
        dataTable(['左右FIR','タップ','振幅差 dB','見送り理由'],j.fir.map(x=>[
            x.kind==='minimum'?'最小位相＋遅延':'混合位相',x.taps,x.error_db.toFixed(3),x.reason||'—'])),
        node('p','保存測定の有効点数。欠測部分は補間していません。'),
        dataTable(['帯域 Hz','合成','左右共通','左右位相','低域3点'],j.coverage.map(x=>[x.hz.join('–'),...x.counts])));
    box.append(more);
}
function showRefinement(box,s){
    const ref=s.reference, result=s.confirmation;
    box.append(node('h4','基準スロット '+ref.slot+' · '+ref.name),
        node('p',s.trials+' 案を比較 · 基準クロス '+s.crossover_hz+' Hz · 補正後は予測値です。'));
    const names={delay:'サブ遅延のみ',phase:'左右FIR位相のみ',both:'位相と遅延'};
    if(s.joint){
        names.joint='連携探索';
        showJoint(box,s);
    }
    box.append(dataTable(['第1反復','左右位相差 °','群遅延差 ms','低域位相差 °','低域最大変化 dB'],
        [['基準',...s.baseline.slice(2).map(v=>v.toFixed(3)),'0'],
        ...Object.entries(names).map(([key,label])=>{
            const item=s.families[key];
            return item?[label,...item.after.slice(2).map(v=>v.toFixed(3)),Math.max(...item.max_db).toFixed(3)]:
                [label,'合格案なし','—','—','—'];
        })]));
    const detail=node('details');
    detail.append(node('summary','選外の理由'),node('p','入力・出力EQ制約で除外したFIR '+s.invalid_eq+' 組'));
    for(const [why,n] of Object.entries(s.joint?.rejected||{}))detail.append(node('p','連携探索 · '+why+' · '+n+' 案'));
    for(const [why,n] of Object.entries(s.rejected))detail.append(node('p',why+' · '+n+' 案'));
    box.append(detail);
    if(!result)return;
    const shifts=s.selected.sub_pair||[s.selected.sub_samples,s.selected.sub_samples];
    box.append(node('p','選定案 · '+names[s.selected.family]+' · サブ左 / 右 '+shifts.map(v=>(v>=0?'+':'')+v).join(' / ')+
        ' サンプル · 左右FIR振幅変化 最大 '+(s.selected.max_fir_delta_db||0).toFixed(3)+' dB'),
        node('p',result.reason?'現行維持 · '+result.reason:'第2反復でも改善。保存測定による予測で、車内での確認は未実施です。'),
        dataTable(['第2反復','基準','候補','差'],['目標差 dB','左右差 dB','左右位相差 °','群遅延差 ms','低域位相差 °'].map((label,i)=>
            [label,result.before[i].toFixed(3),result.after[i].toFixed(3),(result.after[i]-result.before[i]).toFixed(3)])),
        dataTable(['低域変化 dB','平均','クロス以下','最大絶対値','谷の変化'],['中央','左','右'].map((label,i)=>
            [label,...[result.mean_db,result.lower_db,result.max_db,result.dip_db].map(a=>a[i].toFixed(3))])));
}
function showOptimization(data){
    const box=$('opt-actions'),review=$('opt-review');
    box.replaceChildren();review.replaceChildren();
    $('opt-state').textContent=data.stage?'測定 '+data.source.slice(0,8)+' · '+data.stage:'';
    if(data.running){
        if(data.elapsed!=null)$('opt-state').append(' · '+data.elapsed+' 秒');
        const stop=node('button','最適化を中止');
        stop.className='danger';
        stop.onclick=()=>optimization('cancel',{id:data.id});
        box.append(stop);
        return;
    }
    if(data.summary?.reference)showRefinement(review,data.summary);
    if(!data.verified)return;
    const s=data.summary;
    if(data.elapsed!=null)$('opt-state').append(' · '+data.elapsed+' 秒');
    if(!s.reference){
        review.append(node('p',s.positions.map(hatPositionName).join(' / ')+' · '+(data.targets||[]).join(' + ')),
            node('p',timingLabel(s)),
            node('h4','目標からのずれ（予測・小さいほど良好）'));
        const table=node('table'),head=table.createTHead().insertRow(),body=table.createTBody();
        for(const title of ['出力','方式','補正前','補正後'])head.append(node('th',title));
        s.outputs.forEach((k,i)=>{
            const row=body.insertRow();
            const mode={off:'補正なし',hybrid:'併用',fir_linear:'線形FIR',fir_mixed:'混合FIR'}[s.modes[k]]||s.modes[k]?.toUpperCase();
            for(const label of [k.toUpperCase(),mode,s.before[i].toFixed(2)+' dB',s.after[i].toFixed(2)+' dB'])row.insertCell().textContent=label;
        });
        const wrap=node('div');wrap.className='tablewrap';wrap.append(table);
        review.append(wrap);
    }
    const guide=node('p');guide.id='opt-guide';
    review.append(node('p','電気検証合格 · 保存済み IN 7・8 波形と同時入力の負荷試験。車内での補正後実測は未実施です。'),guide);
    if(s.comparison_hash){
        const chart=node('div');review.append(chart);
        loadPlot(data.id,chart);
    }
    if(s.reference&&!data.reference){
        guide.textContent='新しい設計機能の反映は次のPi起動後です。';
        return;
    }
    const select=node('select');select.setAttribute('aria-label','登録先スロット');
    for(const [k,name] of Object.entries(data.slots))if(Number(k)!==s.reference?.slot)select.add(new Option('スロット '+k+' · '+name,k));
    select.value=String(data.entry?data.slot:Object.keys(data.slots).find(k=>Number(k)!==s.reference?.slot&&data.slots[k]==='空き')||select.value);
    const save=node('button','スロットに登録');save.id='opt-save';
    save.onclick=()=>{
        syncOptimization();
        if(!save.disabled&&confirm(select.selectedOptions[0].textContent+' の登録内容を検証済み候補で更新しますか？'))
            optimization('register',{id:data.id,revision:data.revision,slot:Number(select.value)});
    };
    box.append(select,save);
    if(data.entry){
        const apply=node('button','登録済みのスロット '+data.slot+' をDSPに適用');apply.id='opt-apply';
        apply.onclick=()=>{
            syncOptimization();
            if(!apply.disabled&&confirm('登録済みのスロット '+data.slot+' をミュート中にDSPと起動設定に適用しますか？'))
                optimization('apply',{id:data.id,entry:data.entry});
        };
        const playback=node('a','再生画面で確認 →');playback.href='#playback';
        box.append(apply,playback);
    }
}
async function optimization(action,extra={}){
    if(optBusy)return;
    optBusy=true;clearTimeout(optTimer);syncOptimization();
    $('opt-error').hidden=true;
    if(action)$('opt-state').textContent='処理中です…';
    try{
        optData=await api(optURL,action?{action,confirmed:true,...extra}:undefined,60000);
        showOptimization(optData);
        if(optData.running)optTimer=setTimeout(()=>optimization(),2500);
        if(action==='register'||action==='apply'){await refreshSlots();await live();}
    }catch(e){
        $('opt-state').textContent='';
        $('opt-error').hidden=false;$('opt-error').textContent=e.message+' 「状態を再確認」で最新の状態を取得できます。';
        optData=null;$('opt-review').replaceChildren();$('opt-actions').replaceChildren();
    }finally{optBusy=false;syncOptimization();}
}
$('opt-refresh').onclick=()=>optimization();
$('opt-start').onclick=()=>{
    updateOfflineButton();
    if($('opt-start').disabled)return;
    const label=referenceSlot()?$('opt-base').selectedOptions[0].textContent+' · '+designSource().slice(0,8):$('hat-offline-source').selectedOptions[0].textContent;
    if(confirm(label+' で総合設計と電気検証を開始しますか？ 登録と適用は別途確認します。'))
        optimization('start',{quality:$('opt-quality').value,spatial:spatialKey(),revision:hatRevision,target_revision:hatOptions.revision,targets:hatSelectedTargets(),id:designSource(),reference_slot:referenceSlot(),joint:jointEnabled(),slot_revision:designLibrary?.revision});
};

function spatialKey(){
    if(referenceSlot())return designLibrary?.reference_spatial?.key||null;
    const info=designLibrary?.spatial;
    return info&&info.primary===$('hat-offline-source').value&&$('use-spatial').checked?info.key:null;
}
function updateCoverage(){
    const info=referenceSlot()?designLibrary?.reference_spatial:designLibrary?.spatial;
    const matched=info&&info.primary===designSource();
    $('use-spatial').parentElement.hidden=Boolean(referenceSlot());
    $('spatial-info').hidden=!matched;
    $('spatial-hint').textContent=libraryLoading?'補足測定を照合中…':!designLibrary?
        '補足測定を取得できません。「比較・履歴」で更新してください。':!matched?
        '選択した基準測定のみを使います。別収録の3地点データは統合されません。':
        spatialKey()?'各地点の反復を照合し、位相と遅延の変更は別の反復でも改善した場合に限ります。':'基準測定だけで設計します。';
    if(!matched)return;
    const coverage=$('coverage');coverage.replaceChildren();
    const low=info.low_ranges.map(([a,b])=>a.toFixed(1)+'〜'+b.toFixed(1)).join('、');
    const range=info.door_ranges;
    const doors=Math.ceil(range[0][0])+'〜'+Math.floor(range.at(-1)[1]);
    coverage.append(dataTable(['使用する収録','中央','左','右'],[
        ['低域の相対位相','あり','あり','あり'],['中域の左右位相','あり','—','—'],['合成応答','あり','—','—']]),
        node('p','低域 '+low+' Hz（共通 '+info.low_count+' 点） · 中域 '+doors+' Hz 内の '+info.door_count+' 点。欠測は除外。'));
    const details=node('details');
    details.append(node('summary','統合元の測定ID'),node('p','中央合成 '+info.center.slice(0,8)+' · 中央ドア '+info.doors.slice(0,8)),
        node('p','低域 '+info.low_sources.map(x=>x.slice(0,8)).join(' · ')));
    coverage.append(details);
}
function dataTable(labels,rows){
    const wrap=node('div'),table=node('table');wrap.className='tablewrap design-table';
    const tr=table.createTHead().insertRow(),body=table.createTBody();
    for(const title of labels)tr.append(node('th',title));
    for(const columns of rows){
        const row=body.insertRow();
        for(const value of columns)row.insertCell().textContent=value;
    }
    wrap.append(table);return wrap;
}
function timingLabel(s){
    const text={confirmed:'時間調整前の同じ候補と比べて確認用の反復でも改善したため、変更を反映',holdout:'確認用の反復で改善せず、追加変更なし',no_gain:'全条件を満たす改善案がなく、追加変更なし'};
    if(s.reference)return '基準スロット '+s.reference.slot+' · 3地点の低域と中央2収録で比較';
    if(!s.spatial)return s.phase?'共通時間基準で遅延を探索しました。':'時間基準不足または改善が見込めないため、遅延の変更なし。';
    const delays=s.outputs.map(k=>s.delays[k]||0).join(' / ');
    return 'PEQ・FIR '+s.trials+' 案、位相・遅延など '+s.timing_trials+' 案。'+text[s.timing_result]+'。遅延 OUT 1〜4 順に '+delays+' サンプル（FIR内部遅延を除く）。'+
        (s.mixed_phase?'左右のFIR位相を追加調整。':'')+(s.crossover?.length?'クロス '+s.crossover[0].frequency_hz+' Hz。':'');
}
function drawComparison(data,box){
    const c=data.comparison;
    if(!c)return;
    const plot=node('div'),controls=node('div'),items=c.items;
    const delta=node('div');delta.className='delta-grid';
    const names=['目標差','左右差','左右位相差','群遅延差','低域位相差'];
    const units=['dB','dB','°','ms','°'];
    plot.className='playback-plot';controls.className='controls';
    const pick=node('select');pick.setAttribute('aria-label','比較スロット');
    pick.add(new Option('新候補と補正前のみ',''));
    items.slice(2).forEach((v,i)=>pick.add(new Option(v.label+' · '+v.name,String(i+2))));
    const redraw=()=>{
        const series=[items[0],items[1],{label:'目標カーブ',db:c.target}];
        if(pick.value)series.push(items[Number(pick.value)]);
        const svg=playbackSvg({frequency_hz:c.frequency,series,axisRows:[...items,series[2]]});
        delta.replaceChildren();
        const base=items[Number(pick.value)||0];
        const label=node('p','新候補と「'+base.label+'」の差。マイナスは誤差の減少、プラスは増加です。');
        delta.append(label);
        items[1].values.forEach((value,j)=>{
            const change=Number((value-base.values[j]).toFixed(2));
            const tile=node('div');
            tile.append(node('small',names[j]),node('strong',(change>0?'+':'')+change.toFixed(2)+' '+units[j]));
            tile.className=change<0?'decreased':change>0?'increased':'';
            delta.append(tile);
        });
        plot.replaceChildren(new DOMParser().parseFromString(svg,'image/svg+xml').documentElement);
    };
    if(items.length>2){
        const ref=c.reference_id?items.findIndex(v=>v.entry===c.reference_id):-1;
        pick.selectedIndex=ref>=2?ref-1:1;controls.append(pick);
    }
    const zoom=node('button','グラフを拡大');
    zoom.className='secondary';zoom.setAttribute('aria-pressed','false');
    zoom.onclick=()=>{
        const big=plot.classList.toggle('chart-zoomed');
        zoom.textContent=big?'標準サイズに戻す':'グラフを拡大';
        zoom.setAttribute('aria-pressed',String(big));
    };
    controls.append(zoom);
    pick.onchange=redraw;redraw();
    box.append(node('h3','中央の合成特性と設計時のスロット'),controls,delta,plot,
        node('small','補正前の第1反復の500 Hz〜2 kHz中央値を固定。合成の照合ができた周波数のみ表示。空白は欠測です。'),
        dataTable(['構成','目標差 dB','左右差 dB','左右位相差 °','群遅延差 ms','低域位相差 °'],
            items.map(x=>[x.label,...x.values.map(v=>v.toFixed(2))])),
        node('small','数値はRMS。位相・群遅延は中央2収録、低域は3地点のドアとサブの相対差。測定時の構成以外は予測です。'));
    if(c.common_points){
        box.append(node('p','全体の目標差には音量差も含まれます。共通 '+c.common_points+' 点のうち2 kHz以上は '+c.above_2k+' 点です。全帯域の音質順位は判定できません。'),
            dataTable(['構成','平均偏差 dB','偏差の標準偏差 dB'],items.map(x=>[x.label,x.mean_db.toFixed(2),x.spread_db.toFixed(2)])));
        const seats=node('details');
        seats.append(node('summary','地点別の低域位相差を見る'),
            dataTable(['構成','中央 °','左 °','右 °'],items.map(x=>[x.label,...x.seat_phase.map(v=>v.toFixed(2))])));
        box.append(seats);
    }
    const ir=items.filter(x=>x.electrical);
    if(ir.length){
        const details=node('details');
        details.append(node('summary','電気インパルス応答と出力レベルの比較'),
            dataTable(['構成','ピーク時刻 ms','線形ピーク上界 dBFS'],ir.map(x=>[x.label,
                x.electrical.peak_ms.map(t=>t.toFixed(2)).join(' / '),
                x.electrical.linear_bound_db.map(v=>v.toFixed(1)).join(' / ')])),
            node('small','OUT 1〜4 の順。主入力のフルスケール信号に対するリミッター前の保守的な上界です。車内の到達時間や実測音圧は含みません。'));
        box.append(details);
    }
    if(c.skipped.length)box.append(node('p','構成を照合できないため比較対象外のスロット '+c.skipped.join(' / ')));
}
async function loadPlot(id,box){
    try{drawComparison(await api(archiveURL+'?id='+id),box);}
    catch(e){box.textContent=e.message;}
}
async function refreshLibrary(){
    const seq=++libraryRequest;
    libraryLoading=true;syncOptimization();
    try{
        const data=await api(archiveURL,undefined,20000);
        if(seq!==libraryRequest)return;
        designLibrary=data;renderDesignList();
        const base=$('opt-base'),old=base.value;
        base.replaceChildren(new Option('新規設計',''));
        if(data.reference_spatial)for(const k of data.occupied){
            base.add(new Option('スロット '+k+' · '+data.slots[k],k));
        }
        if(data.reference_spatial&&data.occupied.includes(old))base.value=old;
        const extra=data.supplements||[];
        $('supplements').replaceChildren(node('p',extra.length+'件。中断した収録は一部の測定だけが残っている場合があります。'),
            dataTable(['日時','測定ID','測定点','区分'],extra.map(r=>[
                new Date(r.created*1000).toLocaleString('ja-JP'),r.id.slice(0,8),r.positions.map(hatPositionName).join(' / '),
                [r.reference?'共通基準':'',r.interrupted?'中断':''].filter(Boolean).join('・')])));
    }catch(e){
        if(seq===libraryRequest){
            designLibrary=null;$('library-status').textContent=e.message;
            $('library-actions').replaceChildren();$('library-detail').replaceChildren();
        }
    }finally{
        if(seq===libraryRequest){libraryLoading=false;updateCoverage();syncOptimization();}
    }
}
function renderDesignList(){
    const list=$('design-list'),old=list.value;
    const rows=(designLibrary?.designs||[]).filter(r=>!$('stars-only').checked||r.favorite);
    list.replaceChildren(...rows.map(r=>new Option((r.favorite?'★ ':'')+new Date(r.created*1000).toLocaleString('ja-JP')+
        (r.spatial?' · 3点統合':' · 基準測定')+' · '+r.stage+' · '+r.id.slice(0,8),r.id)));
    if(rows.some(r=>r.id===old))list.value=old;
    list.disabled=!rows.length;
    showDesign();
}
async function showDesign(){
    const id=$('design-list').value,seq=++detailRequest;
    const row=designLibrary?.designs?.find(d=>d.id===id),out=$('library-detail'),actions=$('library-actions');
    actions.replaceChildren();out.replaceChildren();
    $('library-status').textContent=row?'履歴を読み込み中…':$('stars-only').checked?'お気に入りはありません。':'総合最適化の履歴はまだありません。';
    if(!row||$('results').hidden)return;
    try{
        const data=await api(archiveURL+'?id='+id);
        if(seq!==detailRequest||data.id!==id)return;
        const labels=hatOptions?.targets||[];
        const tone=data.targets.map(id=>labels.find(t=>t.id===id)?.name||id).join(' + ');
        $('library-status').textContent=data.stage+' · 元の測定 '+data.source.slice(0,8)+' · '+(tone||'旧版の設計');
        if(data.summary.reference)showRefinement(out,data.summary);
        if(data.summary.sources&&data.summary.electrical){
            const ids=data.summary.sources;
            const sources=node('details');
            sources.append(node('summary','使用した保存データを確認'),node('p','基準 '+ids.primary.slice(0,8)+' · 中央合成 '+ids.center.slice(0,8)+' · 中央ドア '+ids.doors.slice(0,8)),
                node('p','低域 '+ids.low_sources.map(id=>id.slice(0,8)).join(' · ')),
                node('p','保存電気波形 '+data.summary.electrical.lines.map(id=>id.slice(0,8)).join(' · ')));
            out.append(sources);
        }
        if(row.verified){
            out.append(node('p',timingLabel(data.summary)));
            if(data.comparison)drawComparison(data,out);
            else out.append(node('p','この設計には中央合成の比較データがありません。'));
        }
        const star=node('button',row.favorite?'★ お気に入りを解除':'☆ お気に入りに追加');
        star.className='secondary';
        star.onclick=()=>archiveAction({action:'favorite',id,value:!row.favorite});
        actions.append(star);
        const source=node('button','元の基準測定で設計');source.className='secondary';
        source.onclick=()=>{requestedSource=row.source;location.hash='design';};
        actions.append(source);
        if(data.summary.reference&&!designLibrary.reference_spatial){
            out.append(node('p','基準測定と設定の照合が必要です。'));return;
        }
        if(!row.verified||!row.compatible){
            out.append(node('p',row.verified?'設定が変わったため、再設計が必要です。':'電気検証合格前の候補は復元できません。'));return;
        }
        const select=node('select');select.setAttribute('aria-label','履歴の復元先');
        select.add(new Option('復元先スロットを選ぶ',''));
        for(const [k,name] of Object.entries(designLibrary.slots))if(Number(k)!==data.summary.reference?.slot)select.add(new Option('スロット '+k+' · '+name,k));
        const save=node('button','履歴からスロットへ復元');
        const revision=designLibrary.revision;
        save.disabled=true;select.onchange=()=>{save.disabled=!select.value;};
        save.onclick=()=>{
            if(select.value&&confirm('設計 '+id.slice(0,8)+' で '+select.selectedOptions[0].textContent+' を上書きしますか？ DSPの適用状態は変わりません。'))
                archiveAction({action:'restore',slot:Number(select.value),revision,id});
        };
        actions.append(select,save);
    }catch(e){if(seq===detailRequest)$('library-status').textContent=e.message;}
}
async function archiveAction(values){
    for(const el of $('library-actions').children)el.disabled=true;
    try{
        designLibrary=await api(archiveURL,{...values,confirmed:true},30000);
        if(values.action==='restore'){await refreshSlots();await optimization();}
        renderDesignList();
    }catch(e){$('library-status').textContent=e.message+' 履歴を更新してください。';}
}
let requestedSource=null;
$('library-refresh').onclick=refreshLibrary;
$('design-list').onchange=showDesign;
$('stars-only').onchange=renderDesignList;
$('opt-joint').onchange=$('opt-quality').onchange=syncOptimization;
$('opt-base').onchange=()=>{updateCoverage();syncOptimization();};
$('use-spatial').onchange=()=>{updateCoverage();syncOptimization();};
function designNavigation(){
    if(!$('design').hidden||!$('results').hidden)refreshLibrary();
    if(!$('design').hidden)optimization();
}
window.addEventListener('hashchange',designNavigation);
followMeasureLink();
designNavigation();

async function slotTools(){
    const root=$('slot-tools'),status=$('slot-message');
    root.replaceChildren();status.textContent='登録を確認中…';
    try{
        const lib=await api(archiveURL,undefined,20000);
        const target=node('select'),source=node('select'),backup=node('select');
        for(const [el,title] of [[source,'登録済みスロット'],[target,'複製・復元先'],[backup,'バックアップ']]){
            el.setAttribute('aria-label',title);el.add(new Option(title+'を選択',''));
        }
        for(const [k,v] of Object.entries(lib.slots)){
            const text='スロット '+k+' · '+v;
            if(lib.occupied.includes(k))source.add(new Option(text,k));
            target.add(new Option(text,k));
        }
        for(const b of lib.backups)backup.add(new Option(new Date(b.created*1000).toLocaleString('ja-JP')+' · '+b.name,b.id));
        const name=node('input');name.maxLength=40;name.placeholder='新しい名前';name.setAttribute('aria-label','スロット名');
        const buttons={};
        for(const [action,text] of Object.entries({rename:'名前を変更',clear:'空きに戻す',copy:'複製する',backup:'バックアップを復元'})){
            const btn=buttons[action]=node('button',text);btn.className='secondary';
            btn.onclick=async()=>{
                const slot=Number(action==='backup'?target.value:source.value);
                const label=action==='backup'?backup.selectedOptions[0].text:source.selectedOptions[0].text;
                const dest=['copy','backup'].includes(action)?' → '+target.selectedOptions[0].text:action==='rename'?' → '+name.value.trim():'';
                if(!confirm(label+dest+' の操作「'+text+'」を実行しますか？ 再生中の構成は変更しません。'))return;
                for(const el of root.children)el.disabled=true;
                try{
                    await api(archiveURL,{confirmed:true,action,slot,revision:lib.revision,name:name.value,
                        destination:Number(target.value),id:backup.value},30000);
                    await refreshSlots();await slotTools();status.textContent='登録を更新しました。';
                }catch(e){status.textContent=e.message+' 閉じて開き直してください。';}
            };
        }
        function sync(){
            buttons.rename.disabled=!source.value||!name.value.trim();
            buttons.clear.disabled=!source.value;
            buttons.copy.disabled=!source.value||!target.value||source.value===target.value;
            buttons.backup.disabled=!backup.value||!target.value;
        }
        source.onchange=()=>{name.value=lib.slots[source.value]||'';sync();};
        target.onchange=backup.onchange=name.oninput=sync;
        root.append(source,name,buttons.rename,buttons.clear,target,buttons.copy,backup,buttons.backup);
        sync();status.textContent=lib.backups.length+'件のバックアップ';
    }catch(e){status.textContent=e.message;}
}
$('manage-slots').ontoggle=()=>{if($('manage-slots').open)slotTools();};

// Keep the original JSON text intact. Numeric round trips in JS can alter its checksum.
function slotTransfer(){
    const panel=$('transfer-slots'), source=$('transfer-source'), target=$('transfer-target');
    const file=$('transfer-file'), save=$('transfer-save'), download=$('transfer-export');
    const map=$('transfer-map'), status=$('transfer-status'), url='/api/hat/slot-transfer';
    let lib, preview, content, selectors, sequence=0;
    const request=body=>api(url,{revision:lib.revision,...body},30000);
    const fail=error=>{status.textContent=error.message;};
    async function open(){
        const check=++sequence;
        save.disabled=download.disabled=file.disabled=true;
        map.replaceChildren();status.textContent='';file.value='';preview=null;
        try{
            const data=await api(archiveURL,undefined,20000);
            if(check!==sequence)return;
            lib=data;
            source.replaceChildren(new Option('現在の登録構成','active'));
            target.replaceChildren(new Option('取り込み先',''));
            for(const [key,name] of Object.entries(lib.slots)){
                const label='スロット '+key+' · '+name;
                if(lib.occupied.includes(key))source.add(new Option(label,key));
                target.add(new Option(label,key));
            }
            download.disabled=file.disabled=false;
        }catch(e){fail(e);}
    }
    panel.ontoggle=()=>{if(panel.open)open();};
    download.onclick=async()=>{
        download.disabled=true;
        try{
            const data=await request({action:'export',slot:source.value==='active'?'active':Number(source.value)});
            const link=node('a');
            link.href=URL.createObjectURL(new Blob([data.content],{type:'application/json'}));
            link.download=data.filename;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000);
            status.textContent=data.filename;
        }catch(e){fail(e);}finally{download.disabled=false;}
    };
    function sync(){
        save.disabled=!preview||!target.value||selectors.some(([,el])=>!el.value)
            ||!selectors.some(([,el])=>el.value!=='-');
    }
    target.onchange=sync;
    const cross=list=>list.map(s=>s.type+' '+s.frequency_hz+' Hz').join(' / ');
    file.onchange=async()=>{
        const check=++sequence, input=file.files[0];
        map.replaceChildren();save.disabled=true;preview=null;status.textContent='';
        if(!input)return;
        try{
            if(input.size>2*1024*1024)throw Error('JSON · 2 MiB 上限');
            const text=await input.text(), data=await request({action:'preview',content:text});
            if(check!==sequence)return;
            content=text;preview=data;
            map.append(node('strong',data.name+' · '+data.created),
                node('p','左右入力EQは全出力に共通です。設定済みのクロスオーバーを優先します。'));
            for(const r of data.sources)map.append(node('p',r.id+' · '+r.band.join('–')+' Hz · '+r.cap+' dBFS · L/R '+r.route.join('/')+
                ' · PEQ '+r.peq+' · FIR '+r.fir+' · Delay '+r.delay+' · '+cross(r.crossover)));
            selectors=data.targets.map(r=>{
                const label=node('label',r.id+' · '+r.name+' · '+r.band.join('–')+' Hz · '+r.cap+' dBFS · L/R '+r.route.join('/')+' · '+cross(r.crossover));
                const el=node('select');
                el.add(new Option('移行元を選択',''));el.add(new Option('個別補正なし','-'));
                for(const item of data.sources)el.add(new Option(item.id+' · '+item.band.join('–')+' Hz · L/R '+item.route.join('/'),item.id));
                if(data.sources.some(s=>s.id===r.id&&String(s.band)===String(r.band)&&String(s.route)===String(r.route)))el.value=r.id;
                el.onchange=sync;label.append(el);map.append(label);return [r.id,el];
            });
            sync();
        }catch(e){preview=null;fail(e);}
    };
    save.onclick=async()=>{
        const mapping=Object.fromEntries(selectors.map(([id,el])=>[id,el.value==='-'?null:el.value]));
        const dest=target.selectedOptions[0].text;
        const warning=lib.occupied.includes(target.value)?dest+' を上書きします。既存の登録は退避します。\n':'';
        if(!confirm(warning+preview.name+' → '+dest+'\n'+selectors.map(([id,el])=>el.selectedOptions[0].text+' → '+id).join('\n')+
            '\nを取り込みますか？音声と起動設定は変わりません。'))return;
        save.disabled=file.disabled=target.disabled=true;
        try{
            await request({action:'import',slot:Number(target.value),confirmed:true,content,mapping,settings:preview.settings,profile:preview.profile});
            await refreshSlots();await open();
            if($('manage-slots').open)await slotTools();
            status.textContent=dest+' · 保存しました。適用はミュート後にスロットを選択してください。';
        }catch(e){fail(e);sync();}finally{file.disabled=target.disabled=false;}
    };
}
slotTransfer();
