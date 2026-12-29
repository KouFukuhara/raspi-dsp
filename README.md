# raspi-dsp

Raspberry Pi 5 + RASPIAUDIO 8xIN+8xOUT 向け車載DSP・音響補正の開発プロジェクト。
Raspberry Pi上で直接開発・検証する模擬DSP開発版です。

## 故障・SDカード交換からの復旧

[復旧ランブック](docs/RECOVERY_RUNBOOK.md) に、正常時の退避、HAT・ALSA・CamillaDSP・AirPlay・Webの再構築、全出力無音での起動、採用データの復元、切り戻しをまとめました。交換時は自動再生の設定より先にランブックを確認してください。

## Raspberry Piで開発を開始

Piのプロジェクトディレクトリで実行します。

```sh
./script/setup.sh
./script/test.sh
./script/start.sh
```

開発環境は Raspberry Pi 5、64-bit Debian 13、Python 3.13.5 です。Python 3.12以上とvenvが必要です。初回セットアップではARM64用の固定版wheelからプロジェクト直下に仮想環境を作成します。ブラウザは同じLAN内のPCまたはスマートフォンから `http://<PiのLAN IP>:8765` を開きます。認証は不要です。信頼できるLAN内で使用してください。

現在のPi用wheelはローカルの `.wheelhouse/` に保存済みです。`./script/setup.sh` はこのフォルダーがあれば自動で使用します。別のPiへ移す開発ZIPには含まれません。起動・測定・テストでは数値演算のスレッド数を1に制限します。

## Webの常時起動

Piの端末で初回のみサービスを登録します。

```sh
sudo ./script/install-web-service.sh
```

OS起動時にWebが起動し、異常終了時はsystemdが再起動します。ブラウザは同じLAN内からポート8765へ接続します。すでにサービスを起動している場合には、同じポートで手動起動する必要はありません。

## 車載 WebUI

「再生」「測定」「設計」「比較・履歴」「設定」の5画面を使います。測定停止と即時ミュートは全画面の上部にあります。「設計」では保存測定を選び、[総合最適化と電気検証](docs/MEASUREMENT_UI_PLAN.md)を実行できます。「比較・履歴」で測定履歴を選ぶと、実測・予測のグラフ、実測候補のスロット登録、[DDRC-24 と Dirac Live への書き出し](docs/DEVICE_EXPORT.md)を確認できます。

## フォルダー構成

| 場所 | 内容 |
|---|---|
| `script/` | セットアップ、起動、模擬測定、テスト、ZIP作成スクリプト |
| `script/raspi_drc/` | PythonのDSP・Webサーバー・設定検証・測定・解析コード |
| `script/raspi_drc/numerics/` | スイープ、同期、SNR、PEQ設計 |
| `config/` | 実機設定、模擬設定、現在の適用済み模擬PEQ |
| `web/` | HTML、CSS、JavaScript |
| `calibration/` | UMIK-1用90°校正ファイル |
| `tests/` | 独立した開発用回帰テスト |
| `docs/` | 操作・開発引継ぎ・移行方針・実機チェックリスト |
| `runs/` | 測定結果の保存先（新規実行で生成） |
| `AGENTS.md`・`REPORT.MD` | 開発要件と作業記録 |

旧miniDSPのファイルは移行元の `legacy/minidsp/` に保存されています。Pi上の実行コードは独立しています。

## 開発の再開

[開発引継ぎ](docs/DEVELOPMENT.md) を最初に確認してください。

- [操作・Piへの移行](docs/OPERATION.md)
- [移行方針](docs/MIGRATION.md)
- [実機検証チェックリスト](docs/PI_CHECKLIST.md)
- [開発要件](AGENTS.md)
- [開発記録](REPORT.MD)

現在のWebトップページはUSBテスト機器の実機測定画面です。既存のCamillaDSPの音声経路、メーター、接続機器、校正情報と測定条件を確認し、出力とマイク位置を選んで測定します。開始したブラウザを開いたまま現場で監視してください。監視接続が途絶えると測定を停止します。レベル探索と実測品質を満たした応答を表示し、生録音・品質・応答を `runs/usb_measurement/` に保存します。実測測定帯域・反復条件は `config/usb_measurement.json` から読み込みます。既存DSP設定へのフィルター適用は後続工程です。

模擬測定、PEQ設計、A/B/A2比較、出力別PEQの編集は `/mock` の開発画面で利用できます。

## USBテスト機器の開発診断

既存OpenDRCの2ch CamillaDSPが稼働中で、Sony UDA-1・Yamaha NS-10MM・UMIK-1を接続した試験環境向けです。`config/usb_level_test.json` の測定帯域、出力上限、増音幅、試行・時間上限を確認し、現場で音量を固定して監視できる状態でのみ実行します。

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m script.raspi_drc.usb_level_check --channel 1 --confirmed
```

初期レベルから信頼できる音響反応を確認した後、設定幅で段階増音します。出力、マイク、音響増分、暗騒音の異常やSNR未達の上限到達時は停止します。測定音と録音、各段階の結果は `runs/hardware_check/level_*` に保存します。成功時のレベルは本診断の測定帯域・マイク位置に依存します。車載HATおよび実フィルター適用のWebワークフローは後続工程です。

### USBテスト機器の周波数応答測定

Webトップの実機測定で左近接・右近接・リスニング位置を選び、表示された測定条件を確認して開始します。初回は左近接の単独測定を選び、アンプ音量固定、UMIK-1 7129322の90°校正と向きを確認してください。測定中はブラウザを開いた状態で現場監視を続けます。

設定は `config/usb_measurement.json` と `config/usb_level_test.json` にあります。200–12000 Hzの短いレベル探索（初期信号−30 dBFS、5 dB刻み、信号レベル上限0 dBFS）後、8秒スイープを各出力2回測定します。全測定の累積音出し上限は73秒、最終DSP出力ピーク上限は−30〜0 dBFS（既定0 dBFS）を5 dB刻みで選択できます。−30 dBFSを超える上限は追加の開始確認が必要です。初期信号と増音は基準FIR、保護処理済みのレベル試験・測定スイープの予測ピーク、選択上限から算出した入力レベル以下に制限し、各波形の再生前にも3 dBの出力余裕を確認します。試聴用の出力上限は `filter_trial_output_limit_dbfs` で設定します。同期、SNR、反復一致条件を満たす帯域の振幅応答を表示し、結果を `runs/usb_measurement/` に保存します。測定中は既存DSP構成を維持します。変更後の初期信号・増音幅・出力上限でのUSB実機測定は未実施です。

左右のリスニング位置測定が完了したら、Webの「候補を設計」でPEQ候補を生成できます。Piの別プロセスが各反復・左右共通の連続有効帯域を評価し、カット主体の候補と固定基準での実測・ターゲット・予測を比較します。候補は測定ディレクトリの `candidate.json` に保存されます。予測改善基準は `config/settings.json` の品質設定を使用し、実機採用には別途試験適用と再測定が必要です。CLIでも `.venv/bin/python -m script.raspi_drc.usb_design <測定ID>` を実行できます。

### 3点測定からの補正候補

リスニング中央・左位置・右位置を順に選び、各位置で左右個別の測定を完了します。中央から左右に同じ距離だけマイクを移動し、アンプ音量、配線、測定条件、マイクの向きを揃えます。各位置の音出しはWebの確認操作で開始します。

「PEQ補正候補」の測定履歴で3つの完了測定を選び、条件の一致を確認して「3点の候補を設計」を実行します。DSP構成とFIR係数、校正ファイルのハッシュ、測定条件が一致する測定のみ使用できます。左右・3点・各反復の共通有効帯域（離れた有効区間も含む）を使い、全点の応答に共通するカット候補を探索します。結果は中央測定の `candidate.json` に保存され、平均応答と各点の予測誤差を表示します。構成ハッシュを記録していない従来の中央測定は1点設計で利用できます。3点設計には中央も新たに測定してください。車内では運転席のリスニング3点を基本とし、近接測定は初回配線・ユニット確認や異常帯域の診断に利用します。

### 全有効出力の模擬測定（車載マルチch開発）

`./script/measure.sh --all` で模擬設定の有効な出力を順番に測定・設計・A/B/A2比較します。出力ID・物理DAC番号・測定/補正帯域は設定から取得し、各出力の結果を `runs/raspi_mock/<ID>/ch<物理番号>/` と一括結果 `report.json` に保存します。開発用の `/mock` 画面でも全有効出力を選択できます。実測USBの反復解析と共通の処理を使用します。車載HATでの音声入出力と実機適用は別途検証が必要です。

### 保護付きCamillaDSP構成のオフライン生成

```sh
.venv/bin/python -m script.raspi_drc.camilla --protected \
  --settings config/mock_settings.json \
  --capture hw:CARD=Mock,DEV=0 --playback hw:CARD=Mock,DEV=0 \
  --output runs/camilla_preview/mock4.yml
```

有効・承認済み出力だけを物理DACへ割り当てます。RCAは設定されたL/Rの物理入力、AirPlayはステレオ入力を使用します。出力ごとのButterworth HPF/LPFをネイティブのBiquad係数で実装し、保護フィルターの最大ピーク応答を評価して1 dBの計算余裕を置いたゲインを前置します。最終リミッターとメイン音量上限0 dBを設定し、未使用DACはゼロ出力となります。CamillaDSP 4.1.3の `--check` が成功した構成とmanifestを保存します（JSON表記はYAMLとして読み込めます）。仕様は [CamillaDSP v4.1.3](https://github.com/HEnquist/camilladsp/blob/v4.1.3/README.md) を参照しています。

上記は架空のデバイス・模擬保護設定を使う生成例です。車載設定は `config/settings.json` を使用し、配線・機器・保護値の確認を経て適用します。現時点の実機設定は全出力ミュートです。構成生成コマンドで実機の音声経路は操作されません。

新規生成するCamillaDSPフィルター名には作成日（Piのローカル日付）を `YYYY-MM-DD` 形式で付けます。PEQプロファイルのJSONにも設計日を記録し、Webからのエクスポート名は `raspi-drc-peq-2026-12-21-<測定ID>.json` の形式です。作成日を記録していない既存プロファイルは引き続き読み込めます。

測定専用の隔離構成も生成できます。

```sh
.venv/bin/python -m script.raspi_drc.camilla --measurement-output out1 \
  --settings config/mock_settings.json \
  --capture hw:CARD=Loopback,DEV=1,SUBDEV=1 \
  --playback hw:CARD=Mock,DEV=0 \
  --output runs/camilla_preview/mock_measure_out1.yml
```

専用ステレオ入力の左chを指定出力IDの物理DACだけに送り、残り7chをゼロにします。通常再生のRCA/AirPlay経路やルーティング係数から独立し、同じHPF/LPFを経由して測定用最終出力上限を強制します。manifestには測定帯域、初期レベル、計算上のピーク上限とゲインを記録します。測定音の入力振幅はこのゲインと保護フィルターの応答を考慮して決める必要があります。例のLoopback割当は仮の指定です。実機での専用経路割当、クロック補償、既存音源の停止、段階増音、適用・復元の制御は今後の接続試験で確認します。
