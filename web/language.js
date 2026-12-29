// Presentation only. Preserve source strings, form values, and all job state.
(() => {
    'use strict';
    const select=document.getElementById('ui-language');
    const dictionary=window.dspEnglish;
    if(!select || !dictionary)return;
    const key='raspi-dsp.language';
    const original=new WeakMap();
    const attrs=['aria-label','title','placeholder','alt'];
    const japanese=/[ぁ-鿿]/;
    const parts=Object.keys(dictionary).filter(s=>s.length>=2&&japanese.test(s))
        .sort((a,b)=>b.length-a.length).map(s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'));
    const pattern=new RegExp(parts.join('|'),'gu');
    const english=()=>select.value==='en';
    function translate(text){
        if(!english()||!japanese.test(text))return text;
        const trimmed=text.trim();
        if(Object.hasOwn(dictionary,trimmed))return text.replace(trimmed,()=>dictionary[trimmed]);
        // Composite status labels contain identifiers and numeric values.
        // Leave the user-supplied part of slot labels intact.
        const slot=text.match(/^(.*?スロット\s*\d+\s*·\s*)(.+)$/u);
        if(slot&&slot[2].trim()&&slot[2]!=='空き'&&!/[？?]/.test(text))return translate(slot[1].trim())+' '+slot[2];
        return text.replace(pattern,s=>' '+dictionary[s]+' ')
            .replace(/(\d)秒/g,'$1 s').replace(/(\d)回/g,'$1 times')
            .replace(/(\d)分/g,'$1 min').replace(/。/g,'. ').replace(/（/g,'(').replace(/）/g,')')
            .replace(/ {2,}/g,' ').trim();
    }
    function update(el,field,value){
        if(!value)return;
        const saved=original.get(el)||{};
        const state=saved[field];
        const raw=state&&value===state.output?state.raw:value;
        if(!japanese.test(raw))return;
        const output=translate(raw);
        saved[field]={raw,output};
        original.set(el,saved);
        if(output!==value){
            if(field==='text')el.data=output;
            else el.setAttribute(field,output);
        }
    }
    function render(root){
        if(root.nodeType===Node.TEXT_NODE){
            if(!root.parentElement?.closest('script,style,textarea,[translate=no],#ui-language'))update(root,'text',root.data);
            return;
        }
        if(root.nodeType!==Node.ELEMENT_NODE||root.matches('script,style,textarea,[translate=no],#ui-language'))return;
        if(root.tagName==='OPTION'&&!root.hasAttribute('value'))root.value=root.value;
        for(const attr of attrs)if(root.hasAttribute(attr))update(root,attr,root.getAttribute(attr));
        for(const child of root.childNodes)render(child);
    }
    const observer=new MutationObserver(records=>{
        for(const r of records){
            if(r.type==='childList'){
                for(const child of r.addedNodes)if(child.isConnected)render(child);
            }else if(r.type==='attributes'){
                update(r.target,r.attributeName,r.target.getAttribute(r.attributeName));
            }else render(r.target);
        }
    });
    function apply(){
        document.documentElement.lang=english()?'en':'ja';
        render(document.documentElement);
    }
    select.addEventListener('change',()=>{
        try{localStorage.setItem(key,select.value);}catch{}
        apply();
    });
    try{select.value=localStorage.getItem(key)==='en'?'en':'ja';}catch{}
    apply();
    observer.observe(document.documentElement,{subtree:true,characterData:true,childList:true,attributes:true,attributeFilter:attrs});
    const confirmOriginal=window.confirm.bind(window);
    window.confirm=message=>{
        const localized=translate(message);
        return confirmOriginal(localized===message?message:localized+'\n\n'+message);
    };
})();
