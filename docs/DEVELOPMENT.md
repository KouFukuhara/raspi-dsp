# Raspberry Pi上での開発

## 開発を再開する場合

[次回測定と開発の引き継ぎ](NEXT_MEASUREMENT_HANDOFF.md) と [作業記録の末尾](../REPORT.MD) を先に確認する。現在は実機での測定・補正機能がある。以下の初期記録は模擬版当時の説明を含む。

## 模擬版の初期記録

Pi単体完結を目標とした模擬DSPの開発版。スイープ、同期、SNR帯域判定、PEQ設計、模擬A/B/A2、出力別手動PEQ編集、保存とLAN Webを実装済み。RCA/AirPlayの入力選択と全ミュート構成生成、Webのsystemdサービス定義を追加済み。実機操作・音出しは未実装。実機設定は安全側のミュート構成とし、模擬設定は別ファイルで管理する。

開発方針は [AGENTS.md](../AGENTS.md)、最新作業は [REPORT.MD](../REPORT.MD) を参照する。

## 開発環境

プロジェクトルートで実行する。

```sh
./script/setup.sh
./script/test.sh
./script/start.sh
```

- 開発機は Raspberry Pi 5 ARM64 / Debian 13 / Python 3.13.5。Python 3.12以上で、NumPy/SciPyは `requirements.txt` の固定版をwheelで導入する。
- PiのPython実行ファイルを指定する場合は `RASP_DRC_PYTHON=python3 ./script/setup.sh`（仮想環境の初回作成時）。オフライン導入は `./script/setup.sh --no-index --find-links .wheelhouse`。
- 初回依存導入後、通常の模擬運用・解析ではネットワーク経由の外部サービスは不要。
- ソースの変更は直接行える。Pythonの再パッケージ化やインストールは不要。
- Webサーバーの待受開始に実機DSPやHATは不要。ブラウザはPiのLAN IP・ポート8765へ接続する。
- 起動・測定・テストではOPENBLAS_NUM_THREADSとOMP_NUM_THREADSを1に設定し、DSPと解析のCPU競合を抑える。HATと実機DSPの動作検証は別途必要。

## 変更箇所の目安

| 場所 | 用途 |
|---|---|
| `script/raspi_drc/model.py` | 設定、安全制約、原子的保存 |
| `script/raspi_drc/paths.py` | プロジェクトルートからのパス設定 |
| `script/raspi_drc/backend.py` | 模擬音声入出力・保護 |
| `script/raspi_drc/numerics/` | 旧コードから移植した同期・応答解析 |
| `script/raspi_drc/workflow.py` | 模擬測定と候補の採用・復元 |
| `script/raspi_drc/filters.py` | PEQ検証・模擬プロファイル |
| `script/raspi_drc/server.py` | Web API・計算ジョブ |
| `script/raspi_drc/camilla.py` | 全ミュートのオフライン構成プレビュー |
| `config/settings.json` | 実機設定 |
| `config/mock_settings.json` | 架空機器専用の測定設定 |
| `config/mock_filters.json` | 適用済み模擬PEQ |
| `web/` | Web表示・操作 |
| `calibration/` | 既存UMIK-1 90°校正データ |
| `tests/` | 自動テスト |

## 開発コマンド

```sh
./script/measure.sh --output out1
./script/test.sh
.venv/bin/python -m script.raspi_drc.camilla --help
python3 script/package.py
```

`script/package.py` は最新のコード・設定・校正・Web・ドキュメント・テストから転送ZIPを再生成する。旧miniDSP、仮想環境、キャッシュ、既存の大容量の模擬録音は含めない。測定履歴が必要な場合は別途 `runs/` をコピーする。

## 次の作業

1. [実機検証チェックリスト](PI_CHECKLIST.md) に従い、Pi OS、HAT、ALSAデバイス、チャンネル順、UMIK、CamillaDSPバージョンを確認する。
2. Pi側の保護付き音声経路、RCA/AirPlayの実機切替、UMIKの連続サンプル監視を開発する。
3. 実機音量の安全試験、単独・多点測定、適用と再測定・復元、反復最適化を開発する。
4. FIR、時間補正、負荷監視、systemd運用を追加する。

実機操作・音出し・電源設定・サービス操作はAGENTS.mdに従い具体的なユーザー承認を得て行う。実測開始時は校正ファイルとUMIKの個体・設置方向を確認する。
