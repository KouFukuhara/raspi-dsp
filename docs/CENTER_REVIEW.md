# 中央1地点での低域候補の比較

保存データ専用。各コマンドはリポジトリ直下で実行し、標準出力のJSONを別に保存できる。測定開始、通常再生への登録、音源切替は行わない。

- REF は driver-phase-v1.zip。中央・左・右で各4出力2反復。位置をまたぐ複素平均は禁止。
- DIRECT は95 Hz LR4、遅延なし、PEQなしの中央比較ディレクトリ。
- DELAYED は同じ95 Hzで左右サブ54サンプル遅延、全出力共通PEQの旧比較。保護帯域、配線、マイク、レベルと極性が同じものを使う。
- FINAL は実際に再設計したPEQの中央比較。比較試験は通常極性、80 Hz基準→95 Hz候補→基準に復元、各2反復。

```sh
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m script.raspi_drc.center_review "$DIRECT"
.venv/bin/python -m script.raspi_drc.spatial_review "$REF" "$DIRECT"
.venv/bin/python -m script.raspi_drc.delay_search "$REF" "$DIRECT" "$DELAYED"
.venv/bin/python -m script.raspi_drc.center_review "$FINAL"
.venv/bin/python -m script.raspi_drc.residual_trial "$FINAL"
```

center_review は刺激一致、復元、信号品質と基準の再現性を検査する。500 Hz〜2 kHzの補正前中央値を固定し、約68〜200 Hzの目標誤差を比較する。約135 Hzを境に両側の悪化も判定する。center_pass は中央低域に限定した判定。残差補正は別途実測が必要。

低域探索は初回反復で候補を選び、2回目の反復で確認する。3地点予測は約68〜135 Hzの有効点のみ。delay_search のそれ以外の帯域は共通遅延の2条件をdBで補間した粗い推定で、左右独立の位相は不明。別収録の時間基準の誤差もあり、微小な順位差を実測改善として扱わない。CPUは最大4プロセス。発音時には実行しない。

測定用Web API の center_stage は、元の center_v2 条件に限定した任意指定。Pi上の固定候補JSONが必要。sub_samples は両サブ共通の0〜54、peq は全出力共通のカット2本以内。個別の保護、音量確認、監視、復元が必要。通常の自動探索では上側の測定済み隣接帯域も確認する。各段階の発音を無人で連続実行する機能はない。

## 左右ドア個別比較
- center_stage の追加項目 doors は out1/out2 を両方指定する。各出力に delay_samples と peq 1本（frequency_hz、q、gain_db）。共通低域PEQ 2本、サブ追加遅延0に限定。測定時は設定済みのスイープ長を最大8秒まで使用し、監視と総音出し時間制限は維持。
- door_review.screen_batches(root, target, batches, workers=4) は中央の shared-reference ディレクトリ、core.GRID 上の目標レベル、左右のPEQ候補リストの組を受け取る。再生中に実行しない。初回だけ元WAVから平滑化前の振幅を復元し、保存済みの共通基準位相と組み合わせる。複素合成後に平滑化する。各バッチ内の indices は0がPEQなし、1以降が候補順。解析結果は呼び出し内のメモリでのみ再利用する。
- この探索は位相の有効範囲を絞った中域の参考順位。合成、低域への影響と高域は独立した実測で確認する。center_review の合否は低域のみ。異なる位置や新たな録音には再解析が必要。
- door_phase_trial は center_v2 と center_stage.doors を指定した中央の比較用。左228 Hz、右865 Hzの2次オールパス（各Q8）を候補Bの最終リミッター前に一時挿入する。電気応答、安定性、インパルス応答上限、実信号ピークを検査する。再生プロファイルの自動生成には使用しない。
