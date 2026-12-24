"""Read-only verification of a Pi restore. No service, signal or DSP mutations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from script.raspi_drc import camilla,hat_profile
from script.raspi_drc.model import load,fingerprint
from script.raspi_drc.paths import CALIBRATION_DIR,RUNS_DIR


def require(ok,message):
    if not ok:
        raise SystemExit('STOP  '+message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registered',action='store_true',help='現用採用記録も照合する')
    parser.add_argument('--live-muted',action='store_true',help='起動後のミュート・音量・メーターも確認する')
    args=parser.parse_args()
    binary=Path('/usr/local/bin/camilladsp')
    require(binary.is_file(),'CamillaDSPなし')
    require(sha256(binary.read_bytes()).hexdigest()=='e04c7a6603e9482bab33c1e18afc41d3c07410b54ba9c246eda69f7e9cbaedfa',
            '記録済み4.1.3バイナリと不一致。配布元・版・機能を再確認')
    cfg=load()
    native=hat_profile.read(hat_profile.startup_path())
    print(camilla.check_configuration(native,executable=str(binary)))
    dev=native['devices']
    require(dev['samplerate']==cfg['sample_rate']==48000 and
            dev['playback']['device']==cfg['hat_workflow']['playback_device'] and
            dev['playback']['channels']==8 and dev['playback']['format']=='S32_LE','再生機器・形式不一致')
    expected_capture=cfg['airplay_capture_device'] if cfg['source']=='airplay' else cfg['hat_workflow']['playback_device']
    require(dev['capture']['device']==expected_capture,'入力経路不一致')
    for section in ('hat_measurement','usb_filter_trials'):
        require(not (RUNS_DIR/section/'active.json').exists(),'中断記録あり。起動前に元の状態を調査')
    require(hat_profile.pending() is None,'未解決の実機操作あり')
    if args.registered:
        record=hat_profile.saved_candidate()
        require(record and record['settings_hash']==fingerprint(cfg),'採用記録または設定ハッシュ不一致')
        root=hat_profile.directory(record['id'])
        manifest=hat_profile.read(root/'manifest.json')
        report=hat_profile.read(root/'report.json')
        candidate=hat_profile.read(root/'candidate.json')
        require(record['configuration_hash']==report['configuration_hash']==fingerprint(native)
                and manifest['configuration_hash']==fingerprint(candidate)
                and report['settings_hash']==manifest['settings_hash']==record['settings_hash'],
                '採用記録・設計・起動設定不一致')
        camilla.check_configuration(candidate,executable=str(binary))
        hat_profile.registered_caps(cfg,manifest)
        print('registered',record['id'])
    else:
        mapping=native.get('mixers',{}).get('silence',{}).get('mapping',[])
        require(len(mapping)==8 and all(r['mute'] and not r['sources'] for r in mapping)
                and native['pipeline']==[dict(type='Mixer',name='silence')],'全ch無音の初期構成ではありません')
    calibration=CALIBRATION_DIR/cfg['hat_workflow']['calibration_file']
    print('calibration',sha256(calibration.read_bytes()).hexdigest() if calibration.is_file() else 'なし・測定保留')
    if args.live_muted:
        with urlopen('http://127.0.0.1:8765/api/live',timeout=5) as response:
            live=json.load(response)
        require(live.get('available') and live['state']=='Running' and live['muted'] is True
                and live['volume_db']==-60 and live['clipped_samples']==0 and live['sample_rate']==48000
                and live['output_channels']==8 and len(live['output_peak_dbfs'])==8
                and all(x < -100 for x in live['output_peak_dbfs']),'実機が初期ミュート・無音条件に不一致')
        if args.registered:
            require(live['configuration_hash']==record['configuration_hash'],'実機と採用構成不一致')
        print('live muted, -60 dB, 8 quiet channels')
    print('OK  読み取り専用の確認完了。実配線・ゲイン・音響は未判定。')


if __name__=='__main__':
    main()
