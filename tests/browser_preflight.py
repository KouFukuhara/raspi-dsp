"""Optional Playwright check. All HTTP requests including start/stop are intercepted."""
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
from script.raspi_drc import server
from script.raspi_drc.model import fingerprint,load

WEB=Path(__file__).resolve().parents[1]/'web'


def exercise(browser,width):
    cfg=load()
    options=server.hat_design_options(cfg)
    preview=server.hat_target_selection(['standard'],options)
    state=dict(revision=fingerprint(cfg),running=False,booting=False,pending=None)
    live=dict(available=True,muted=True,state='Running',output_channels=8,clipped_samples=0)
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
              '/api/hat/target-preview':preview,'/api/hat/status':state,
              '/api/measurement/filter-profile/manual':dict(profile=dict(outputs=[]),limits=dict(frequency_hz=[100,2000],gain_db=[-6,0],q=[1,3],max_filters=3)),
              '/api/hat/history':[],'/api/hat/slots':[],'/api/measurement/status':dict(busy=False)}.get(path,{})
        if route.request.method=='POST':
            payload=route.request.post_data_json
            posts.append((path,payload))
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
        page.select_option('#hat-purpose','development')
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
        assert not errors,errors
        print(width,'px approval, reload, resume and stop OK')
    except Exception:
        print(errors,page.inner_text('#hat-ready'),page.inner_text('#hat-measure-status'),page.inner_text('#hat-alert'))
        raise
    finally:
        page.close()


if __name__=='__main__':
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(headless=True,args=['--disable-background-networking'])
        print('Chromium',browser.version)
        for width in (390,1280):
            exercise(browser,width)
        browser.close()
