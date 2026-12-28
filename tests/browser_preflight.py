"""Optional Playwright check. All HTTP requests including start/stop are intercepted."""
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
from script.raspi_drc import server
from script.raspi_drc.model import fingerprint,load

WEB=Path(__file__).resolve().parents[1]/'web'


def offline_fixture():
    import numpy as np
    from script.raspi_drc import offline_review as review
    from script.raspi_drc.numerics import core
    x=np.zeros(core.FS)
    origin=round(.15*core.FS)
    x[origin+96]=1.
    x[origin+480]=.35
    item=dict(ir=x,origin=origin,valid=(core.GRID>55)&(core.GRID<1200))
    row=review.time_pair(item,dict(fir=[0.]*48+[1.]))
    row.update(position='driver_center',side='left',corrected=True)
    repeat=review.repeat_sensitivity(np.zeros((1,2,2,50)),np.zeros((2,50)),['driver_center'])
    output=dict(frequency_hz=[100.,100.5,101.],before=[3.,2.,1.],predicted_after=[1.,1.,0.],
                target=[0.,0.,0.],validation_before_db=[2.],validation_after_db=[.5])
    return dict(id='a'*32,created_date='2026-12-24',positions=['driver_center'],joint_studies=[],
                selected='iir',modes=dict(iir=dict(score_db=1.,reason='模擬',outputs=dict(out1=output),filters=dict(out1=[{}]))),
                predicted=True,time_review=dict(rows=[row],validation_passed=False),
                input_eq_design=dict(reason='模擬比較',repeat_sensitivity=repeat),
                fir_comparisons=[dict(output='out1',mode='fir',taps=4096,reason='比較専用')])


def exercise(browser,width):
    cfg=load()
    options=server.hat_design_options(cfg)
    preview=server.hat_target_selection(['standard'],options)
    state=dict(revision=fingerprint(cfg),running=False,booting=False,pending=None)
    live=dict(available=True,muted=True,state='Running',output_channels=8,clipped_samples=0)
    sources=[dict(id='c'*32,positions=['driver_center'],created_at=2),
             dict(id='b'*32,positions=options['positions'],created_at=1)]
    optimization={}
    posts=[]
    errors=[]
    dialogs=[]
    def intercept(route):
        url=urlsplit(route.request.url)
        path=url.path
        if url.hostname!='mock.invalid':
            errors.append('external request')
            return route.abort()
        if path in ('/','/app.js','/style.css'):
            return route.fulfill(path=WEB/(path[1:] or 'index.html'))
        data={'/api/hat/options':options,'/api/settings':cfg,'/api/live':live,
              '/api/hat/offline-sources':sources,'/api/hat/optimization':optimization,
              '/api/hat/target-preview':preview,'/api/hat/status':state,
              '/api/measurement/filter-profile/manual':dict(profile=dict(outputs=[]),limits=dict(frequency_hz=[100,2000],gain_db=[-6,0],q=[1,3],max_filters=3)),
              '/api/hat/history':[],'/api/hat/slots':[],'/api/measurement/status':dict(busy=False)}.get(path,{})
        if route.request.method=='POST':
            payload=route.request.post_data_json
            posts.append((path,payload))
            if path=='/api/hat/optimization':
                assert payload['confirmed'] is True
                if payload['action']=='start':
                    optimization.update(stage='検証済み', verified=True, slots={'1':'既存','2':'空き'},
                        source=payload['id'], targets=payload['targets'], id='d'*32,revision='test',
                        summary=dict(positions=options['positions'],phase=False,modes=dict(out1='hybrid'),
                                     outputs=['out1'],before=[3.0],after=[1.5]))
                elif payload['action']=='register':
                    assert payload['slot']==2
                    optimization.update(slot=2, entry='e'*32, stage='登録済み')
                elif payload['action']=='apply':
                    assert payload['entry']==optimization['entry']
                    optimization.update(stage='適用操作完了')
                data=optimization
            if path=='/api/hat/offline-design':
                data=offline_fixture()
            if path=='/api/hat/start':
                data=dict(token='mock')
                state.update(id='a'*32,running=True,progress=dict(stage='マイク位置の移動待ち',
                    position='driver_left',confirmation='mock-wait'))
            if path=='/api/hat/resume-position':
                state.update(progress=dict(stage='合成独立時間基準 A',position='driver_left'))
            if path=='/api/stop':
                state.update(running=False,progress=dict(stage='復元済み'))
        route.fulfill(json=data)
    page=browser.new_page(viewport=dict(width=width,height=900),service_workers='block')
    page.set_default_timeout(6000)
    page.route('**/*',intercept)
    page.on('pageerror',lambda error:errors.append(str(error)))
    def approve(dialog):
        dialogs.append(dialog.message)
        dialog.accept()
    page.on('dialog',approve)
    try:
        page.goto('http://mock.invalid/#measure')
        page.wait_for_function('hatOptions!==null && !!hatTargetPreview && !!hatRevision')
        assert page.input_value('#hat-purpose')=='development'
        assert page.locator('#capture-positions li').count()==3
        assert not page.is_visible('#hat-offline-start')
        page.click('[data-work=other]')
        page.select_option('#hat-purpose','baseline')
        page.select_option('#hat-layout','driver_center')
        assert page.is_visible('#hat-acoustic-diagnostic')
        page.click('[data-work=capture]')
        assert not page.is_visible('#hat-acoustic-diagnostic')
        assert not any(path=='/api/hat/start' for path,_ in posts)
        page.wait_for_selector('#hat-start:enabled')
        assert page.eval_on_selector('#hat-layout','el=>el.disabled && el.value==="multi"')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.click('#hat-start')
        page.wait_for_selector('#hat-position-resume:enabled')
        start=[payload for path,payload in posts if path=='/api/hat/start']
        assert len(start)==1 and start[0]['options']['development']==options['development']
        assert not start[0]['options']['electrical_diagnostics'] and start[0]['options']['measurement_only']
        assert str(options['development']['sweeps']) in dialogs[0] and '独立位相' in dialogs[0]
        page.reload()
        page.wait_for_selector('#hat-position-resume:enabled')
        assert not any(p=='/api/hat/resume-position' for p,_ in posts)
        page.click('#hat-position-resume')
        page.wait_for_function("document.getElementById('hat-measure-status').textContent.includes('合成独立')")
        page.click('#hat-stop')
        page.wait_for_function("document.getElementById('hat-measure-status').textContent.includes('復元済み')")
        assert [path for path,_ in posts].count('/api/stop')==1
        page.click('[data-work=saved]')
        assert not page.is_visible('#hat-start')
        page.wait_for_selector('#hat-offline-start:enabled')
        assert page.input_value('#hat-offline-source')=='b'*32
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.click('#hat-offline-start')
        page.wait_for_selector('#hat-offline-results canvas',state='attached')
        assert page.locator('#hat-offline-results canvas').count()==2
        assert page.locator('#hat-offline-results a').get_attribute('href')=='/api/hat/offline-report?id='+'a'*32
        page.locator('#hat-offline-results summary').first.click()
        page.wait_for_selector('#hat-offline-results details canvas')
        assert '群遅延' in page.inner_text('#hat-offline-results')
        assert '反復間の変動' in page.inner_text('#hat-offline-results')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert [p['id'] for path,p in posts if path=='/api/hat/offline-design']==['b'*32]
        page.click('#opt-start')
        page.wait_for_selector('#opt-save:enabled')
        assert '1.50 dB' in page.inner_text('#opt-review')
        page.select_option('#hat-offline-source','c'*32)
        assert page.is_disabled('#opt-save')
        page.select_option('#hat-offline-source','b'*32)
        page.click('#opt-save')
        page.wait_for_selector('#opt-apply:enabled')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.click('#opt-apply')
        page.wait_for_function("document.getElementById('opt-state').textContent.includes('適用操作完了')")
        assert [p['action'] for path,p in posts if path=='/api/hat/optimization']==['start','register','apply']
        sources.clear()
        page.click('#hat-offline-refresh')
        page.wait_for_function("document.getElementById('hat-offline-status').textContent.includes('ありません')")
        assert page.is_disabled('#hat-offline-start')
        assert not page.locator('#hat-offline-results canvas').count()
        assert [path for path,_ in posts].count('/api/hat/start')==1
        assert not errors,errors
        print(width,'px approval, reload, resume, stop and offline charts OK')
    except Exception:
        print(errors,page.inner_text('#hat-ready'),page.inner_text('#hat-measure-status'),page.inner_text('#hat-alert'))
        raise
    finally:
        page.close()


if __name__=='__main__':
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(headless=True,args=['--disable-background-networking'])
        print('Chromium',browser.version)
        for width in (360,390,1280):
            exercise(browser,width)
        browser.close()
