# SSH接続Codexへの引き継ぎ（2026-12-22 23:28 JST更新）

次回は [2026-12-24の開発引き継ぎ](NEXT_MEASUREMENT_HANDOFF.md) と REPORT.MD 末尾を参照。以下の実機状態と承認は当時の記録。

## 2026-12-22の合成測定SNR改善と自動採否

- ユーザー方針はノイズ調査後回し、フィルター設計・実測補正を優先。今回の合成測定上限見直しを承認済み。各chの−5 dBFS絶対上限を基準に同時出力数分の安全減衰を適用し、合成A/B/A2は全4ch−17.04、左右2ch−11.02 dBFS/各ch、低レベルから段階試験する。時間基準測定は個別確認済みピークによる従来方式。
- 実車ジョブ970f49c604e64115bbca4d06fe3c563bと再開a2f9d8512a694ebd928d8d1afbdc61fd。合成レベル試験は全体26.38、左22.44、右21.45 dB SNRで全経路合格。合成IIR実測誤差は全体6.088→5.268 dB、左5.265→4.793、右4.923→4.653。ただし右100.8 Hz中心帯域未確認、左右差4.616→5.082 dBへ悪化で自動採用見送り。ハイブリッドも同理由で見送り。元常用候補 2f448d1d8b21407eb4496ed3eb51e3c5 を正常復元。
- 現在DSP Running・ミュートON・−60 dB・クリップ0、RCA、稼働/起動ハッシュ386c8432677d2dcba6d8f41917d2a174567618faa2387f3d8d68789f81a2eab1一致。実行中測定/pendingなし。補正は旧個別検証済み構成。
- 今回の主な実装はcombined.pyの合成測定既知波形ピーク方式・承認済み上限の使用・常用固定減衰なし変換、hat_workflow.pyの合成比較・個別/合成結果の再開、hat_profile.pyのネイティブ起動構成保存、関連テスト・UI・操作説明。対象回帰と最終全78回帰はすべて合格。詳細REPORT末尾。
- 次は右100.8 Hz付近の有効帯域と左右差を考慮した候補再設計・再比較。各群の測定は取得可能になったため、測定不能を理由に候補を強制採用する必要はない。固定減衰なし常用変換は自動実装済み（前段ハードリミッターの音質改善は残課題）。以下は以前の経緯。

## 21:05最新状態：充電中の無演奏ノイズ

- ユーザーはエンジン停止・車載バッテリー充電中、何も再生していないのにノイズが聞こえると報告。DSPミュートで小さくなるが残る。独立生RCA録音 `runs/hardware_check/rca_idle_noise_20261222_210441/report.json` はIN1/2 RMS約−61 dBFS、ピーク−41 dBFS、左右相関0.999918、主な周波数26.4/58.6/87.9/117.2 Hz等。充電器・電源/接地経路を疑うが未確定。
- ユーザーは今は充電停止不可。充電終了後、エンジン停止のまま同条件を再測定し、DSPミュート時/解除時を比較する。配線・保護設定は無断変更しない。
- 現在はRCA常用構成 `2f448d1d8b21407eb4496ed3eb51e3c5`、稼働ハッシュ386c8432677d2dcba6d8f41917d2a174567618faa2387f3d8d68789f81a2eab1、Running・メイン0 dB・**ミュートON**・クリップ0。測定用一時構成は復元済み。以前のミュートOFF記述はこの更新で置き換える。

## 21:02最新状態

- ユーザーが再生機器側で音量調整するためDSPの固定減衰廃止を指示。RCA補正ONの共通−19.27 dBゲインを同値の前段ピークリミッターに置換し、入力が閾値以下では等倍の経路に変更。最終−5 dBFS保護、HPF/LPFとPEQ/FIRは維持。大きな信号は前段でハードクリップするため、HU側入力レベルを管理する。
- 新常用登録ID `2f448d1d8b21407eb4496ed3eb51e3c5`、起動/稼働構成ハッシュ `386c8432677d2dcba6d8f41917d2a174567618faa2387f3d8d68789f81a2eab1`。Running・0 dB・ミュートOFF・クリップ0、OUT5〜8ゼロ。旧構成は新登録ディレクトリの previous_startup.json に保持。全4ch固定ゲイン0 dB、各前段リミット−19.2668 dBFS、最終−5 dBFS。新ゲインで合成実測は未実施。次は聴感と入力ピーク、エンジン稼働時ノイズを確認する。DA7Z最大4 Vrmsに対しHAT公称2.1 VrmsなのでHU最大音量は避け、必要なら適合する外部減衰器を検討。
- 現在の常用変換は実機構成に適用済み。将来の自動測定は固定ゲインで比較するので、常用への固定減衰なし変換を一般化することは今後の課題。以下は以前の経緯。

## 最新状態（下記20:52時点からの更新）

- ユーザーがオルタネーターノイズ対策RCAフィルターを外し、再生を指示。直結後6秒の生ADC録音 `runs/hardware_check/rca_filter_removed_20261222_205421/report.json` で左右相関0.90345、20〜100 Hz −54.75/−54.33 dBFS、8〜16 kHz −66.69/−66.77 dBFS、クリップ0。フィルター装着時に比べ低域に対する高域比が約25 dB改善（楽曲区間差あり）。中間フィルターがこもりに関与した可能性が高い。
- 20:55現在はRCA入力＋以前の個別検証済み常用補正ON。設定と起動ファイルを元のRCA常用構成に復元し、稼働・起動ハッシュ4b14cf080287b5b782bbacbcfafc2201bff09d1e195054b384d66b9aac539635一致。Running、0 dB、ミュートOFF、クリップ0、ジョブ/pendingなし。常用登録ID f2b614c3cf63497db6fdd310a60cff8c。実際の音楽聴感とエンジン稼働時のオルタノイズ確認が次の作業。安全保護は維持。
- 以下は20:52時点の経緯・参考手順であり、ノイズフィルターを外す操作とRCA復帰は完了済み。

## 次の目的

ALPINE DA7ZのFront L/R RCA入力だけ音がこもる問題を解決し、AirPlayと同等に明瞭なRCA再生を確保する。ユーザーによる比較試聴ではAirPlayは補正OFFもONも良好。RCA補正OFFでもこもる。RCA経路にオルタネーターノイズ対策フィルターが入っている可能性をユーザーが指摘。現在、一時バイパス試験の可否・再生開始をユーザーに確認中。物理操作はユーザーが行う。

## 現在の安全な停止点

- Web `http://127.0.0.1:8765/api/live` と `/api/hat/status` で確認済み。測定ジョブなし・pendingなし。DSP Running、AirPlay 2ch Loopback入力、0 dB、ミュートOFF、クリップ0。AirPlay音源は現在停止状態（全メーター無信号）。DSP構成ハッシュ `870635d6c7dfc6d1cf8eff724e3cde0e98c973d3423de84e95c9c9f68522dd63`。ユーザーの指示なしに音出し・音量や配線の変更を行わない。
- Piのeth0 192.168.2.2/24、Mac 192.168.2.1。wlan0無効、ネットワークは変更していない。Shairport Syncの広告名OpenDRC。MacからのAirPlay再生はユーザー確認済み。
- `config/settings.json` はAirPlay選択、起動ファイルは音源切替時の安全なAirPlay全ミュート構成。現在のAirPlay補正ONは試聴適用であり未常用登録。`runs/hardware_check/airplay_correction_on_20261222_204251/{original.json,candidate.json,manifest.json}` に候補と元構成を保存。試聴ゲインは全4ch −19.27 dB、各最終上限−5 dBFS。OUT1保護のみ、OUT2 FIR1024、OUT3/4 PEQ各2。OUT5〜8ゼロ。
- RCA常用登録の記録 `runs/hat_measurement/f2b614c3cf63497db6fdd310a60cff8c/`、元の測定 `runs/hat_measurement/dfef9460e3dd45eba04751b10b44ab31/`。RCA音源切替前の起動ファイル・settingsのバックアップは `runs/hardware_check/source_849a05c76209467484c23ef21c1e189f/{previous_startup.json,previous_settings.json}`。RCA構成ハッシュ4b14cf080287b5b782bbacbcfafc2201bff09d1e195054b384d66b9aac539635。補正係数を消去する必要なし。実測合成・時間差は未検証。再生入力経路を変える場合、音源設定と構成を照合すること。

## RCA生入力の検証済み事実

- DA7ZのFront L/RからHAT IN1/2へ接続。直接録音はAirPlay再生経路を維持したままHAT ADCだけを開くため、スピーカーへの測定信号送出はない。
- HAT `hw:CARD=sndrpihifiberry,DEV=0`、8ch/48kHz/S32_LE、ALSAミキサーのコントロール一覧は空、標準ドライバー構成。ADC物理ch割当は以前確認済み。
- RCA停止時のIN1/2 RMS約−103 dBFS。DA7Z再生時8秒の生録音では左右相関0.99944、帯域RMS 20〜100 Hz −46.5/−46.4 dBFS、1〜3 kHz −66.4/−66.1、8〜16 kHz −84.3/−84.1、クリップ0。別5秒でも左右相関0.99909、8〜16 kHzは低域より約34 dB低い。主な診断記録 `runs/hardware_check/rca_diagnostic_20261222_205005/report.json`。楽曲固有の帯域バランスは未分離だが、DSP前からモノラルに近く高域優勢ではない。
- メーカーDA7Z仕様はFront/Rearの4 V/10 kΩプリアウト、HAT公称入力2.1 Vrms。DA7Z最大出力時にADC入力を超える可能性があるため、直結試験は低音量・録音ピーク監視。実測中はクリップなし。

## 再開手順

1. ユーザーにノイズフィルターを外したか確認。停車・エンジン停止、HU再生停止中にユーザーがRCA中間フィルターだけバイパスし、Front L/R→IN1/2へ直結。低音量の同一楽曲を再生。DSPはAirPlay入力のままにしてRCA試験音を出力しない。
2. 同一条件のRCA生入力を `arecord -q -D hw:CARD=sndrpihifiberry,DEV=0 -t raw -f S32_LE -r 48000 -c 8 -d 8` で読み取り、Pythonでint32 little-endianを8chにreshape、2**31で正規化しピーク/RMS/左右相関/帯域別Welch積分を算出。生録音の全配列をモデルに渡さない。前回の帯域差と相関を照合し、改善すればフィルターが原因と判定する。楽曲の別区間は比較の限界を明記。
3. 改善しない場合、DA7Z音質調整→X-OVERのフロントHPF/LPF両方のスロープ0 dB/oct、レベル0 dB、EQフラット、フェーダー/バランス中央、必要ならDefeat ONを確認する。これはHUから外部DSPへのフルレンジプリアウト用の設定。直接駆動するスピーカーがないことを確認してから調整。取扱説明書34・36ページを参照。DefeatはMedia Xpander/EQ/bass engine SQを無効化するがX-OVERの設定は別確認。
4. 原因が解消したらユーザーの承認でRCAへ切替。保護・共通ゲインを維持した補正OFF/ONで再比較。AirPlayの個別計測補正と同じ係数は、音源以外の設定が一致する場合に再生成可能。ユーザーが希望すれば常用登録を検討する。

## 実装とテスト

- `combined.py` のA/B共通ヘッドルーム修正（全有効出力を同一ゲイン）、`config/settings.json` の quality.partial_band_retries=1、`measurement.py`、`numerics/core.py`、`feedback.py`、`hat_workflow.py`、`usb_level_check.py`、`model.py`、`hat_profile.py`、`web/app.js`、`docs/OPERATION.md` を更新。数値・再試行・合成安全経路の対象回帰合格。実車で品質不足を部分帯域として継続、4ch個別結果を保存し当時RCAで常用登録と再生を確認した。合成全体レベル上限SNR不足は残存。後続左右経路を保留しながら測定する追加修正は模擬テスト合格、実車未確認。
- 先の環境切替で判断の引継ぎに使用する詳細はプロジェクト直下 `REPORT.MD` の2026-12-22末尾を参照。巨大なrunsや生WAVは一括読み込みしない。

## 参照資料

- ALPINE DA7Z公式取扱説明書ダウンロード https://products.alpine.co.jp/om/owner/product?P1=8377 （DAFZ_OM.pdf 34/36ページ確認済み）
- ALPINE DA7Z仕様 https://alpine.co.jp/products/displayaudio/DA7Z?tabs=spec
- RASPIAUDIO 8xIN+8xOUT https://raspiaudio.com/product/8xin8xout/
- メーカーのALSAカード確認例 https://github.com/RASPIAUDIO/CamillaDSP/blob/main/docs/carte_raspiaudio_8x8.md

## 2026-12-23 00:03 — 最新常用登録

- 常用登録85a426bfcc7841728d74cd2a5120e4b7、測定元36aa3c6baa514c2a8fdc08baebcc1e2f。全体誤差5.836→5.528 dB、左5.292→4.741、右5.470→5.416、左右差4.603→3.430 dB。全体の通常自動採用閾値0.35 dBには届かず、ユーザーが左右バランス優先の登録を明示承認した。
- OUT1 1280 Hz −3 dB×2（Q2、2.8）、OUT3 100.8 Hz −3 dB×2（Q2.8）、OUT2/4保護のみ、OUT5〜8ゼロ。RCA、各ch固定再生ゲイン0 dB、前段ピーク制限−19.5604 dBFS、最終−5 dBFS。起動・稼働ハッシュ7e5a590c9840de5b7fc779bcb30e99a853410c2e2c368c8b3fe8b3963bba3d09一致。Running・クリップ0・−60 dB・ミュートON・ジョブなし。
- 合成レベル不足は承認済み各ch上限から算出した合成上限で解消。左右実測を用いた残差設計を実装。最新のテスト対象4件合格。通常の自動採用基準は従来どおり。時相補正・多点・音楽試聴・高入力時歪み・ノイズは引続き未確認。
