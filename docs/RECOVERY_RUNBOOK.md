# Raspberry Pi 車載DSP　故障・SDカード交換時の復旧ランブック

2026-12-24 実機照合。対象は Raspberry Pi 5 Model B、RASPIAUDIO 8xIN+8xOUT、UMIK-1。新しい記録媒体に構築するための手順。以下の管理者コマンドは復旧作業時に管理者が実行する。稼働機へ一括投入しない。

**最初の合格点はアンプを切った状態で8出力すべてが無音になること。** 取り外し・装着は電源を切って行う。停車・エンジン停止・音源停止、アンプ電源またはリモートを物理的に切り、必要に応じライン出力を外す。配線、アンプゲイン、ネットワーク、保護回路、スピーカーが旧環境と一致するまで接続しない。音量のdBFS上限は実音圧や機器の耐入力を保証しない。

## 0　故障時の判断

| 状況 | 進め方 |
|---|---|
| OSだけ壊れた | 旧SDを保全する。別媒体から読み取り専用で救出し、退避セットを確認後、手順2へ。 |
| Pi本体を交換する | 同じPi 5でも機器ID・GPIO・ADC/DAC・入出力順・電源順序を再確認。手順2から始める。 |
| 採用データが欠落 | 手順6の全ミュート構成まで復旧できる。自動再生は有効化しない。 |
| 測定中に電源断 | active.json、元の設定、resolution.json、ログを一緒に保存する。別環境で調査し、目印だけ削除して再開しない。 |
| 異音、クリップ、勝手な復音、デバイス不一致 | アンプ側を直ちに遮断。手順9に進む。 |

## 1　正常時に別媒体へ退避

Gitには実際の採用状態、未コミット設定、全測定、OS設定、バイナリのすべては入らない。バックアップ先はPi本体とは別の、アクセスを制限したストレージを使う。暗号化と定期的な復元試験を推奨。秘密鍵、パスワード、Wi-Fi設定をリポジトリや通常の共有ZIPに入れない。LANの設定、リポジトリ取得先とアクセス手段は別に保管する。

測定停止・保留なしをWebで確認し、利用者の操作も止める。下の例は既にマウント済みの外付けストレージへ保存する。パスは実環境に合わせる。/mnt/dsp-backup がマウントされていなければ中止する。

```bash
set -eu
cd /home/user/raspi-dsp
mountpoint -q /mnt/dsp-backup
umask 077
B=/mnt/dsp-backup/$(date +%Y%m%d-%H%M%S)
mkdir -m 700 "$B"
test ! -e runs/hat_measurement/active.json
test ! -e runs/usb_filter_trials/active.json
.venv/bin/python script/restore-check.py --registered
df -h /mnt/dsp-backup
du -sh runs config calibration .wheelhouse
git rev-parse HEAD > "$B/REVISION"
git status --short > "$B/STATUS"
git bundle create "$B/project.bundle" --all
git bundle verify "$B/project.bundle"
git diff --binary HEAD -- script tests docs web requirements.txt > "$B/tracked-changes.patch"
tar -czf "$B/project-state.tgz" config calibration runs .wheelhouse
tar -czf "$B/worktree.tgz" script tests docs web requirements.txt README.md AGENTS.md REPORT.MD
cp /usr/local/bin/camilladsp "$B/camilladsp"
cp /home/user/camilladsp/camilladsp-linux-aarch64.tar.gz "$B/"
sudo tar -C / -czf - boot/firmware/config.txt etc/asound.conf etc/modules-load.d/open-drc.conf \
  etc/shairport-sync.conf etc/systemd/system/open-drc-dsp.service \
  etc/systemd/system/open-drc-dsp.service.d etc/systemd/system/shairport-sync.service.d \
  etc/systemd/system/raspi-dsp-web.service etc/systemd/system/raspi-dsp-web.service.d \
  etc/systemd/system/raspi-dsp-audio-boot.service > "$B/system-reference.tgz"
uname -a > "$B/kernel.txt"
dpkg-query -W > "$B/packages.txt"
cp docs/RECOVERY_RUNBOOK.md "$B/"
(cd "$B" && sha256sum *.tgz *.bundle *.patch *.txt *.md camilladsp *.tar.gz REVISION STATUS > SHA256SUMS && sha256sum -c SHA256SUMS)
sync
```

アーカイブ作成時のエラーや容量不足は失敗とする。元の配布アーカイブがない場合、配布元から検証済みのものを用意する。カーネルやaptパッケージもオフラインで復元する場合、動作したOSイメージ、必要なdebと依存パッケージを別途保管する。安全に電源を落としてから別のコンピューターでSD全体のイメージを取る方法もある。作成済みの別媒体で復元テストを行い、アンプを切ったまま確認する。

最優先は config/settings.json、config/raspiaudio_muted.yml、config/custom_target.json があればその実体、calibration/、runs/hat_measurement/ 内の採用元一式。adoption.json、candidate.json、report.json、manifest.json、参照先の設計・電気測定、係数ファイルを分離しない。日時別の退避を残す。Venvや実行中のプロセス状態は移植しない。

## 2　OS・ユーザー・配置

基準は64bit Trixie、実機の /etc/os-release は Debian GNU/Linux 13、aarch64、カーネル 6.18.68-v8-16k+、Python 3.13.5。Pi 5対応の検証済み Raspberry Pi OS 64-bit イメージを使う。違う版を使うときは別構成として動作確認が必要。無断のアップグレード、rpi-update、EEPROM書換えを行わない。

1. [Raspberry Pi公式のImager手順](https://www.raspberrypi.com/documentation/computers/getting-started.html)で、交換用の空のSDだけを指定する。旧媒体を上書きしない。ユーザー名 user、SSH鍵、信頼できるLANを設定。Pi交換後のSSHホスト鍵変更は現物で照合する。
2. HAT装着状態、ケーブル、電源容量・冷却を確認。初回起動はアンプを物理的に切ったまま行う。別ユーザー名の場合はunit内のユーザー・絶対パス・運用スクリプトをすべて整合させる。
3. 新規OSで必要なパッケージを確認する。下はネットワーク利用可能な新規OSでの例。対象のパッケージ版は退避リストと照合してから導入する。Shairport Syncがインストール時に起動しないよう先にマスクする。

```bash
cat /etc/os-release
uname -rm
sudo systemctl mask shairport-sync.service
sudo apt-get update
apt-cache policy python3 python3-venv alsa-utils shairport-sync avahi-daemon
sudo apt-get install --no-upgrade git python3 python3-venv alsa-utils shairport-sync avahi-daemon
sudo usermod -aG audio user
```

実機では alsa-utils 1.2.14-1+rpt1、shairport-sync 4.3.7-1。ログインし直して id で audio を確認する。システム全体の upgrade は不要。

```bash
# B は実際の退避ディレクトリに置換
B=/mnt/dsp-backup/年月日-時分秒
(cd "$B" && sha256sum -c SHA256SUMS)
cd /home/user
test ! -e raspi-dsp
git clone -b master "$B/project.bundle" raspi-dsp
cd raspi-dsp
git switch --detach "$(cat "$B/REVISION")"
git rev-parse HEAD
mkdir -p "$HOME/restore-review"
tar -xzf "$B/system-reference.tgz" -C "$HOME/restore-review"
tar -xzf "$B/project-state.tgz" -C "$HOME/restore-review"
tar -xzf "$B/worktree.tgz" -C "$HOME/restore-review"
```

退避がないときは手元の認証で確認済みの raspi-dsp リポジトリを取得し、手順6まで進める。bundleから復旧した直後はoriginが退避ファイルを指す。開発再開時に記録したGitリモートへ戻す。比較用に展開した旧OSのunitや設定を /etc に丸ごと戻さない。ローカルのコード差分はSTATUS、patch、worktree.tgzと照合し、必要なものだけ戻す。

## 3　HATとALSA

[メーカーのPi 5向け案内](https://forum.raspiaudio.com/t/8xout-8xin-out-for-raspberry-pi5-installation-guide/1273)と照合し、この実機で確認した設定は下記。HATはRASPIAUDIOで、ドライバー名にhifiberryが現れる。既存のconfig.txtを退避し、重複や競合するoverlayがないこと、対象カーネルに両dtboがあることを先に確認する。

```bash
ls /boot/firmware/overlays/{nospi10,hifiberry-dac8x}.dtbo
sudo cp -an /boot/firmware/config.txt /boot/firmware/config.txt.pre-dsp
sudoedit /boot/firmware/config.txt
```

```ini
[pi5]
dtoverlay=nospi10
dtoverlay=hifiberry-dac8x
[all]
```

上記は該当部分のみ。元の環境は大域の dtparam=audio=on で動作。別のHAT設定を追加せず、Pi固有の既存行を維持する。

```bash
printf '%s\n' snd-aloop | sudo tee /etc/modules-load.d/open-drc.conf
sudo reboot
```

再ログイン後に確認する。カード番号でデバイスを指定しない。

```bash
cd /home/user/raspi-dsp
cat /proc/asound/cards
cat /proc/asound/pcm
aplay -l
arecord -l
```

期待するカードは sndrpihifiberry（再生・録音両方）、Loopback、測定時は U18dB。HATは48 kHz・8ch・S32_LE、測定マイクは48 kHz・2ch・S24_3LE。列挙だけで配線・入出力レベルが正しいとはみなさない。マイク未接続のときは測定を保留する。

## 4　AirPlayの経路

[Shairport Syncの設定例](https://github.com/mikebrady/shairport-sync/blob/master/scripts/shairport-sync.conf)を参照。復旧時の /etc/asound.conf は以下を基準に既存設定と統合する。実機はShairportの44.1 kHz/S16をALSA plugで48 kHz/S32_LEに変換し、CamillaDSPはLoopbackの反対側を受け取る。測定用SUBDEV=1と通常再生SUBDEV=0を混ぜない。

```text
pcm.opendrc {
    type plug
    slave {
        pcm "hw:Loopback,0,0"
        format S32_LE
        rate 48000
        channels 2
    }
}
ctl.opendrc {
    type hw
    card Loopback
}
```

/etc/shairport-sync.conf の該当セクション。復旧確認中はサービスをマスクのままにする。

```text
general = {
    name = "OpenDRC";
    output_backend = "alsa";
    ignore_volume_control = "no";
    volume_max_db = 0;
};
alsa = {
    output_device = "opendrc";
    output_rate = 44100;
    output_format = "S16";
};
```

通常経路は hw:CARD=Loopback,DEV=1,SUBDEV=0 → DSP → hw:CARD=sndrpihifiberry,DEV=0。測定用はLoopback DEV=0,SUBDEV=1 へ書き、DEV=1,SUBDEV=1 をDSPが読む。RCAはHATの設定済み入力だけをWebで明示選択する。DACを直接使うプレーヤーや別DSPを起動しない。

## 5　CamillaDSPとPython

実機は [CamillaDSP v4.1.3](https://github.com/HEnquist/camilladsp/releases/tag/v4.1.3) の Linux aarch64、ビルド05e9cfc。退避した配布物または同じリリースのアーカイブを使う。下記ハッシュは正常機の実測値。異なればそこで中止し、配布元・アーキテクチャと版を再確認する。

```bash
set -eu
B=/mnt/dsp-backup/年月日-時分秒
mkdir -p "$HOME/camilladsp"
cd "$HOME/camilladsp"
cp "$B/camilladsp-linux-aarch64.tar.gz" .
echo 'd9a17092923ebfe5d20a770c6b6a7eb2268f9700f999bf604b9db09f518aca5a  camilladsp-linux-aarch64.tar.gz' | sha256sum -c -
tar -xzf camilladsp-linux-aarch64.tar.gz camilladsp
echo 'e04c7a6603e9482bab33c1e18afc41d3c07410b54ba9c246eda69f7e9cbaedfa  camilladsp' | sha256sum -c -
sudo install -m 0755 camilladsp /usr/local/bin/camilladsp
/usr/local/bin/camilladsp --version
ldd /usr/local/bin/camilladsp
cd /home/user/raspi-dsp
cp -a "$HOME/restore-review/.wheelhouse" .
./script/setup.sh
.venv/bin/python -m pip check
```

ldd に not found があれば不足ライブラリを照合して解消する。wheelがないときは対応するcp313/aarch64用のNumPy 2.4.6・SciPy 1.18.1を用意する。.wheelhouse を置くとsetup.shはオフライン動作する。requirements.txtを優先する。ネット経由のセットアップは、.wheelhouseが無い新規環境で許可された場合だけ行う。

## 6　最初は全出力を無音にする

ここからは全工程でアンプを遮断したままにする。Webのsystemd起動も採用構成の自動復帰を行う。初回はWebの自動起動も、raspi-dsp-audio-boot.service も使わない。下の例は新しい媒体だけで実施する。既存の動作機には実行しない。

1. 退避した config/settings.json を現物と照合。復旧中の入力は選択されているものを確認する。マイクのシリアルと向きが一致するときだけ校正を戻す。前の媒体の測定履歴はまだプロジェクト外に置く。
2. 旧USB機用の90-room-fir.conf、強制unmuteスクリプト、statefile.ymlを復元しない。旧来の99-raspiaudio.confに依存しない独立した復旧用unitを同梱した。同名のunitや追加設定がすでにある場合は先に管理者が内容を照合する。
3. ファイル名が raspiaudio_muted.yml でも中身が通常再生構成のことがある。Gitの初期ファイルを別名で保存してから、全8chの入力が空の構成を生成する。

```bash
set -eu
cd /home/user/raspi-dsp
test ! -e runs/hat_measurement/active.json
test ! -e runs/usb_filter_trials/active.json
test ! -e /etc/systemd/system/open-drc-dsp.service.d
test ! -e /etc/systemd/system/open-drc-dsp.service
mkdir -p "$HOME/restore-review"
cp -n config/raspiaudio_muted.yml "$HOME/restore-review/git-initial.yml"
.venv/bin/python -m script.raspi_drc.camilla \
  --capture hw:CARD=Loopback,DEV=1,SUBDEV=0 \
  --playback hw:CARD=sndrpihifiberry,DEV=0 --output "$HOME/restore-review/first-silent.yml"
camilladsp --check "$HOME/restore-review/first-silent.yml"
install -m 600 "$HOME/restore-review/first-silent.yml" config/raspiaudio_muted.yml
.venv/bin/python script/restore-check.py
sudo systemd-analyze verify "$PWD/config/systemd/open-drc-dsp.service"
sudo install -m 0644 config/systemd/open-drc-dsp.service /etc/systemd/system/
sudo systemctl daemon-reload
systemctl cat open-drc-dsp.service
```

この例はAirPlay選択時。RCA選択時だけ --capture を hw:CARD=sndrpihifiberry,DEV=0 に合わせる。restore-check.py が停止したら起動しない。unitの実効値に --mute、--gain=-60、-a 127.0.0.1、-p 1234、正しいYAMLがあり、復音処理がないことを確認する。

```bash
sudo systemctl start open-drc-dsp.service
systemctl is-active open-drc-dsp.service
ss -ltn | grep 1234
# 端末A。通常のSSHシェルで実行。systemd経由では起動しない
env -u INVOCATION_ID ./script/start.sh --host 127.0.0.1
```

```bash
# 端末B
cd /home/user/raspi-dsp
.venv/bin/python script/restore-check.py --live-muted
curl -fsS http://127.0.0.1:8765/api/hat/status | python3 -c 'import json,sys; v=json.load(sys.stdin); print(v["running"],v.get("pending"))'
```

合格は Running、ミュート有効、−60 dB、48 kHz、8出力無音、クリップ0、測定停止中、pendingなし。端末Aは Ctrl+C で終了。初回の無音確認だけで実際の配線や音質は確認できない。

## 7　採用済み設定を戻す

アンプを切り、端末AのWeb停止を確認してからDSPを停止する。未解決の測定、出力変更、アンプゲイン不明、復旧前と違う機器があるときはここで保留する。手元で設計した試験用YAML、旧USB環境、未採用のpartial_designやreplay_designを起動設定に流用しない。

```bash
set -eu
cd /home/user/raspi-dsp
sudo systemctl stop open-drc-dsp.service
R=$HOME/restore-review
test ! -e "$R/runs/hat_measurement/active.json"
test ! -e "$R/runs/usb_filter_trials/active.json"
test ! -e "$R/runs/hat_measurement/pending.json"
diff -u config/settings.json "$R/config/settings.json" || true
ls -l "$R/config/raspiaudio_muted.yml" "$R/calibration/"
```

上記の差を人が確認する。旧環境からの変更は必要なものだけ、ハードウェアと一致する場合に戻す。以下は退避先が完全で、旧設定と同じ物理構成のときだけ使う。新しい実測データがあれば統合せず一旦中止する。

```bash
set -eu
cd /home/user/raspi-dsp
R=$HOME/restore-review
test ! -e runs.pre-restore
mv runs runs.pre-restore
cp -a "$R/runs" ./runs
install -m 600 "$R/config/settings.json" config/settings.json
install -m 600 "$R/config/raspiaudio_muted.yml" config/raspiaudio_muted.yml
if test -f "$R/config/custom_target.json"; then install -m 600 "$R/config/custom_target.json" config/custom_target.json; fi
# シリアルと向きが同じUMIK-1でのみ実行する。異なる機器では測定保留
CAL=$(python3 -c 'import json; print(json.load(open("config/settings.json"))["hat_workflow"]["calibration_file"])')
test "$(basename "$CAL")" = "$CAL"
install -m 600 "$R/calibration/$CAL" "calibration/$CAL"
.venv/bin/python script/restore-check.py --registered
```

正常機の校正ファイルSHA-256は efaca0937c023ff23b7611d3beabbf200fc4b6f3724ad526b3c056c13258548c。異なるマイクに転用しない。測定機材が変わった場合は以前の測定音量承認も無効として扱う。採用IDとハッシュ不一致なら旧データの調査を優先し、手順9へ進む。

```bash
sudo systemctl start open-drc-dsp.service
env -u INVOCATION_ID ./script/start.sh --host 127.0.0.1
# 端末B
cd /home/user/raspi-dsp
.venv/bin/python script/restore-check.py --registered --live-muted
```

復旧時はWebの出力割当、OUT5～8無音、保護・リミッター、音源、ゲイン、遅延、左右を確認する。マイクなしの起動は可能だが測定には対応する校正が必要。出力はラインレベル。アンプへ戻す前に、監視下で別途承認した低レベルのループバック・出力順確認と物理ゲインの確認を行う。通常再生の音量を決めるまで復音しない。

## 8　通常運用へ戻す

**ここから先は有人で自動復音を明示的に許可した場合のみ。** 初回の自動起動試験もアンプを物理的に遮断する。hat-boot は登録済み構成を照合し、一度の起動につき一回、条件成立時に0 dBへ復帰する。Webをsystemdから起動しても同様の処理が動く。Webの起動だけで安全にミュートが維持されると考えない。

端末Aの一時Webを終了する。退避した追加設定のうち shairport-sync.service.d/opendrc.conf はDSP・avahi依存とaudioグループ、raspi-dsp-web.service.d/95-playback-priority.conf は音声起動の順序を指定する。バックアップがなければ以下の最小構成で作る。起動速度の最適化やcloud-initの変更は復旧条件に含めない。

```bash
cd /home/user/raspi-dsp
sudo install -m 0644 config/systemd/raspi-dsp-{web,audio-boot}.service /etc/systemd/system/
sudo install -d /etc/systemd/system/shairport-sync.service.d /etc/systemd/system/raspi-dsp-web.service.d
printf '%s\n' '[Unit]' 'Wants=open-drc-dsp.service avahi-daemon.service' 'After=open-drc-dsp.service avahi-daemon.service' '[Service]' 'SupplementaryGroups=audio' 'Restart=on-failure' 'RestartSec=5' | sudo tee /etc/systemd/system/shairport-sync.service.d/opendrc.conf
printf '%s\n' '[Unit]' 'Wants=raspi-dsp-audio-boot.service' 'After=raspi-dsp-audio-boot.service' '[Service]' 'Nice=5' | sudo tee /etc/systemd/system/raspi-dsp-web.service.d/95-playback-priority.conf
sudo systemctl unmask shairport-sync.service
sudo systemctl daemon-reload
sudo systemd-analyze verify open-drc-dsp.service raspi-dsp-web.service raspi-dsp-audio-boot.service shairport-sync.service
sudo systemctl enable open-drc-dsp raspi-dsp-web raspi-dsp-audio-boot avahi-daemon shairport-sync
```

再起動はアンプ遮断・音源停止・監視を再確認して管理者が行う。次の確認に合格してから車載での低音量確認へ進む。

```bash
systemctl is-active open-drc-dsp raspi-dsp-web raspi-dsp-audio-boot shairport-sync avahi-daemon
ss -ltn | grep -E ':(1234|8765) '
cd /home/user/raspi-dsp
.venv/bin/python script/restore-check.py --registered
curl -fsS http://127.0.0.1:8765/api/live | python3 -c 'import sys,json; d=json.load(sys.stdin); print({k:d.get(k) for k in ("state","muted","volume_db","clipped_samples","configuration_hash")})'
```

DSP WebSocketは127.0.0.1:1234のみ、Webは信頼済みLAN内の http://PiのIPアドレス:8765/ のみ。認証なしなのでインターネット公開・ポート転送禁止。停止と再投入の異音、CPU負荷、ドロップ、温度、クリップ、音源切替、校正と測定監視を段階的に確認する。

## 9　異常時の切り戻し

1. アンプを遮断し音源停止。ミュートと停止操作が可能なら実施する。未完了ジョブは正規の復元処理で解決し、証跡を保持する。
2. 新規復旧先でのみ下記を実行。旧構成と調査用ログを保持し、手順6の全無音YAMLに戻す。再起動による自動復音を防ぐ。

```bash
set -eu
cd /home/user/raspi-dsp
sudo systemctl disable --now raspi-dsp-web.service raspi-dsp-audio-boot.service shairport-sync.service
sudo systemctl disable --now open-drc-dsp.service
cp -n config/raspiaudio_muted.yml "$HOME/restore-review/previous-failed.yml"
camilladsp --check "$HOME/restore-review/first-silent.yml"
install -m 600 "$HOME/restore-review/first-silent.yml" config/raspiaudio_muted.yml
.venv/bin/python script/restore-check.py
```

| 症状 | 確認項目 |
|---|---|
| HATがない・DACだけ見える | 装着、overlay、対応カーネル、/proc/asound/pcm。カード番号の決め打ちを避ける。 |
| DSP起動失敗 | camilladsp --check、ldd、audioグループ、fuser -v /dev/snd/*、systemctl cat open-drc-dsp。旧USB用drop-inや二重起動を確認。 |
| Webで音声経路なし | systemctl status、journalctl -b -u open-drc-dsp -u raspi-dsp-web -n 40、127.0.0.1:1234、起動YAML。 |
| AirPlayが見えない | 信頼LAN・mDNS、avahi、shairport-sync、aplay -L のopendrc、LoopbackのSUBDEV。 |
| 登録不一致・再生復帰しない | 設定・採用元・候補・manifestを同じバックアップ世代に戻す。ハッシュを手で書き換えない。 |
| 右ドア同期失敗・低域欠測 | docs/OPERATION.mdの再解析手順を確認。音量を増やして解決しない。 |

## 10　復旧完了記録

日付、担当、OS・カーネル・CamillaDSP版、Gitリビジョン、採用ID、検証ハッシュ、物理配線、ゲイン確認、アンプ遮断時の起動試験と有人試聴の結果を REPORT.MD に要約する。秘密鍵・認証情報・巨大ログは記載しない。今回確認済みなのは正常機での読み取り検査、unit構文、全出力無音の一時構成の生成とオフライン構成検証。交換媒体の起動・実車での再生は別途検証する。
