"""Benchmark CamillaDSP file processing on synthetic paths, without any ALSA or network I/O."""
from copy import deepcopy
from datetime import date
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from .camilla import check_configuration, protected_preview
from .model import load, atomic_json
from .paths import CONFIG_DIR
from .trials import matrix, synthetic, synthetic_fir


def compile_case(case,folder):
    if case not in matrix():
        raise ValueError('試験構成不正')
    c=load(CONFIG_DIR/'mock_settings.json')
    c['hat_workflow']=deepcopy(load()['hat_workflow'])
    c['source']='airplay'
    c['airplay_capture_device']='hw:CARD=Mock,DEV=0'
    count=case['outputs']
    filters={}
    firs={}
    for i,row in enumerate(c['outputs']):
        if i>=count:
            row.update(enabled=False,muted=True)
            continue
        row.update(deepcopy(c['outputs'][0]),id=f'out{i+1}',physical_channel=i+1,
                   enabled=True,muted=False,route=[1,0] if i%2==0 else [0,1],
                   measurement_hz=[40,18000],correction_hz=[60,12000],protection_hz=[40,18000])
        filters[row['id']]=[dict(type='PK',frequency_hz=800,q=1.,gain_db=-2.)]
        if case['taps']:
            # A nonzero tail exercises every partition without changing safety limits.
            h=synthetic_fir(case['taps'])*.05
            h[0]+=.95
            firs[row['id']]=h.tolist()
    if firs:
        c['hat_workflow']['advanced']['fir_taps']=case['taps']
    native,_=protected_preview(c,c['airplay_capture_device'],c['airplay_capture_device'],
                               chunksize=case['chunk'],filters=filters,firs=firs)
    native['devices']=dict(samplerate=case['rate'],chunksize=case['chunk'],
        capture=dict(type='RawFile',channels=2,format='S32_LE',filename=str(folder/'input.raw')),
        playback=dict(type='File',channels=8,format='S32_LE',filename=str(folder/'output.raw')))
    return native


def run_case(case,folder,blocks=256):
    native=compile_case(case,folder)
    infile=folder/'input.raw'
    outfile=folder/'output.raw'
    cfg=folder/'offline.yml'
    atomic_json(cfg,native)
    frames=blocks*case['chunk']
    x=np.zeros((frames,2),dtype='<i4')
    x[::case['chunk']]=[2**23,2**22]
    x.tofile(infile)
    version=check_configuration(native)
    start=time.perf_counter()
    with (folder/'stderr').open('wb') as log:
        with subprocess.Popen(['camilladsp','-l','error',str(cfg)],stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL,stderr=log) as proc:
            # wait4.ru_maxrss may include the pre-exec Python process. Sample the
            # native image only, recording its own high water mark on Linux.
            high_water=0
            try:
                while True:
                    try:
                        lines=Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                        if lines[0].split()[-1]=='camilladsp':
                            high_water=max(high_water,*(int(line.split()[1]) for line in lines
                                           if line.startswith('VmHWM:')),0)
                    except (ProcessLookupError,FileNotFoundError):
                        pass
                    pid,status,usage=os.wait4(proc.pid,os.WNOHANG)
                    if pid:
                        proc.returncode=os.waitstatus_to_exitcode(status)
                        break
                    if time.perf_counter()-start>20:
                        raise TimeoutError('ファイル処理時間超過')
                    time.sleep(.002)
            except BaseException:
                proc.kill()
                raise
    wall=time.perf_counter()-start
    if proc.returncode:
        raise RuntimeError((folder/'stderr').read_text()[-500:])
    y=np.fromfile(outfile,dtype='<i4').reshape(-1,8)
    n=case['outputs']
    if (len(y)!=frames or np.any(y[:,n:]) or not np.all(np.any(y[:,:n],axis=0))
            or np.max(abs(y.astype(float)))>=2**31-1):
        raise ValueError('ファイル出力の長さ・割当・ピーク異常')
    duration=frames/case['rate']
    cpu=usage.ru_utime+usage.ru_stime
    return dict(case=case,version=version,seconds=duration,wall_seconds=wall,cpu_seconds=cpu,
                cpu_per_audio_percent=100*cpu/duration,sampled_rss_kib=high_water or None,
                impulse_peak_samples=int(np.argmax(abs(y[:case['chunk'],0]))),
                block_ms=case['chunk']*1000/case['rate'])


def benchmark():
    rows=[]
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='drc-file-test-') as tmp:
        for case in matrix():
            item=run_case(case,Path(tmp),blocks=480*1024//case['chunk'])
            item['synthetic']=synthetic(case,blocks=128)
            rows.append(item)
    return dict(created_date=date.today().isoformat(),source='synthetic_file_only',application_allowed=False,rows=rows)


if __name__=='__main__':
    print(json.dumps(benchmark(),allow_nan=False))
