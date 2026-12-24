# raspi-dsp 音響補正の設計レビュー

2026年12月24日　Raspberry Pi 5・RASPIAUDIO 8×8・UMIK-1・CamillaDSP 4.1.3

**常用時にリミッターが作動するかを先に確認し、欠測のある測定からも左右差を評価できる範囲を明示するのが優先です。** 今回の3点測定では、ドアとサブの合成録音がなく、左右差を評価する設計まで到達していません。常用設定には再設計で選ばれた右ドア以外の補正も入っています。保存済みの改善予測だけで、現在の音質や旧 miniDSP＋Dirac Live との差を説明することはできません。

対象は Pi の [コミット 4ffde3e][repo]、Pi 上の起動設定、常用登録記録、3点測定と既存再解析の要約です。添付の理論調査をもとに、関連ソース、テストの記述と公開資料を照合しました。今回の範囲は静的レビューです。新たな波形解析、候補の再計算、テスト実行、実機試験、設定変更は行っていません。行番号は Pi の当該版を指します。起動設定は Pi 上の作業ファイルに個別の変更があり、Git の内容だけでは常用状態を再現できません。

## 1. 今回の測定から判断できること

運転席シート中央・左・右で各2反復、静音モード、4秒スイープ、マイク90°。測定時の目標は「解像度重視＋奥行き志向」です。個別基準 A は12組中7組で2回合格、2組で初回のみ合格、3組で合格なし。欠測5組のうち4組が SNR 不足です。ここでの SNR はスイープ時の判定値で、静音時の基準は15 dBです。

| 出力 | 中央 | 左 | 右 | 保存済み再設計で共通に使えた帯域 |
|---|---|---|---|---|
| OUT1 左ドア | 2回合格 | 2回合格 | 初回同期不良 | 中央・左で約135–318、587–2,545 Hz |
| OUT2 右ドア | 16.0 → 11.0 dB | 2回合格 | 初回13.6 dB | 中央・左で約811–2,389 Hz。中央の2回目は帯域限定 |
| OUT3 左サブ | 19.1 → 2.7 dB | 2回合格 | 2回合格 | 再解析で含めた3地点には共通帯域なし |
| OUT4 右サブ | 2回合格 | 初回13.9 dB | 2回合格 | 中央・右で約56–103 Hz。左右サブの共有条件で選外 |

- **右ドアの原因**　この回の同期不良は運転席右での左ドアです。右ドアの欠測2組は SNR 不足で、正面からの角度、遮蔽、暗騒音の寄与は未分離です。運転席用設計の基準点には運転席中央を残し、座席間は原因を切り分ける追加点とするのが妥当です。
- **左サブが外れた経緯**　中央2回目の再解析で残ったのは82.8–97.4 Hzだけです。この幅は連続帯域に必要な上限周波数と下限周波数の比1.4に届きません。全地点の共通部分を使うため、中央を加えるとこの条件だけで候補が消えます。さらに OUT3 と OUT4 が共有グループなので右サブの探索も止まります。この再設計案には、左・右の2点に限定した評価結果はありません。[帯域判定][band]・[再解析の取込][replay]・[共有探索][search]
- **電気測定と車内測定**　OUT7・8のループバックは各2レベルが有効、歪み用トーンは各6件が有効です。車内の再解析対象トーン18件は元判定ですべて無効、うち13件に低周波残差優勢の記録があります。スピーカーの歪みが規定を超えた件数とは解釈できません。絶対音圧の基準は未登録です。[診断処理][diag]・[再解析の診断][tone]

### 予測と常用設定の対応

| 出力 | 再設計の候補と選定結果 | Piに常用登録されたPEQ |
|---|---|---|
| 左ドア | 249.6 Hz、−0.5 dB。中央＋0.035、左＋0.031 dBで選外 | 1,280 Hz、−3 dBを2段、Q 2.0／2.8 |
| 右ドア | 1,603.4 Hz、−0.5 dB。中央＋0.100、左＋0.073 dBで選定 | 同じ1段、Q 1.0 |
| 左サブ | 共通帯域不足で探索できず | 100.8 Hz、−3 dBを2段、いずれもQ 2.8 |
| 右サブ | 共有相手の帯域不足で選外 | PEQなし |

表の改善値は各地点の**2回目の基準録音に候補の応答を加えたときの、目標からのRMS誤差の減少予測**です。右ドア中央の2回目には、元判定が不合格の録音から帯域を限定して復元した `band_review_only` が使われています。選定では0.35 → 0.25 → 0.15 → 0.05 dBと進め、最初に成立した0.05 dBで止めています。2回目も有効帯域の決定と段階選定に使われるため、選定後の独立した効果確認は残っています。[候補作成][prepare]・[地点別評価][scores]・[段階選定][adaptive]

常用は AirPlay、48 kHz、80 Hz LR24、ドア側ハイパス・サブ側ローパス。4出力とも正極性、追加遅延0サンプル、FIRなし。左ドアと左サブはそれぞれ中心で計−6 dBの手動カットがあり、左右の処理量が異なります。特に100.8 Hzはクロス付近で、合成低域の評価に含める必要があります。左右の聴感差が縮んだかは未判定です。登録記録は `manual_design=true`、`individual_verified=false`、`combined_verified=false`。Web画面にも手動登録を区別する処理があります。[登録記録の読出し][saved]・[画面表示][ui]

## 2. 優先順位と設計上の指摘

### P0　測定と再生の前提をそろえる

**① 常用の入力リミッターと予測モデルの動作範囲が違います。** Pi の起動ファイルでは各出力がミキサー直後に −19.56 dBFS、末段に −5 dBFS の Limiter を持ち、両方とも `soft_clip=false` です。前段の値は信号が超えた部分を切り取るしきい値です。常用の固定ゲインは0 dBで、測定記録の共通ゲインは −20.34 dBです。線形モデルはリミッターが作動しない条件を仮定しています。[生成処理][limiter]・[共通上限][common]・[線形モデル][linear]・[CamillaDSP 4.1.3の仕様][camilla]

- **影響の仮説**　通常の音楽で前段しきい値を超えると、ピークや歪みが変わり得ます。現用音量で超える頻度は不明です。出力のクリップ件数だけから内部の作動頻度は分かりません。[CamillaDSPのカウンター][clip]
- **確認方法**　保護上限を維持し、比較時の音源、入力経路、ゲイン、音量を記録する。リミッター直前のピークと超過率を確認し、線形範囲の音量をそろえた比較と、通常使用時の作動状況を両方残す。前段の作動が確認された場合は、その影響を先に評価する。

**② 多点測定で中央に戻るときのピーク参照に不整合があります。** `compare_filters=true` の新規多点測定では各位置で `confirmed_peaks` を初期化します。全地点完了後、先頭位置に戻しても辞書は最終位置のままです。非仮想で時間整合を行う分岐はその辞書を `measure_timing` に渡し、2出力の上限計算に使います。中央で確認したピークより高い値を参照する可能性があります。出力別設定上限と同時出力分の減衰も適用されます。今回の欠測終了はこの分岐の手前です。[位置ループ][positions]・[中央復帰][return]・[時間測定][timing]・[上限計算][cap]

- **改善案と判定条件**　地点・経路に結びつけて確認ピークを保持し、中央に戻ったときは中央の確認記録を参照する。中央と右でピークを変えたモックで、測定順を入れ替えても中央の上限が変わらず、中央の確認記録がない場合は保留となることを確認する。
- **増音幅の確認事項**　今回の保存条件は5 dB刻みです。直結・不明出力の増音幅をさらに制限する `direct_step_db` は任意で、Pi設定には指定がありません。4出力の `network` は `none` です。実際の増音回数は別途確認が必要です。次回の承認画面で実効刻み、初期値、試行制限を合わせて確認できる設計が望まれます。[増音判定][level]・[既存テスト][leveltest]

### P1　欠測があっても、測れた範囲の意味を残す

**③ 経路別収録の改善は、暫定設計まで届いていません。** 直近の修正で、個別出力が欠けた場合も、対象の全出力を確認できた経路は合成基準 A を収録できます。以前の記録に基づく試行候補は中央が全体・左・右、左位置が左のみ、右位置がなしです。前回の実際の合成録音は0件です。合格した初回のピークを合成用の上限に使っても、欠けた反復は補えません。[経路判定][routes]・[確認ピーク][partialpeak]

| 障害が残る箇所 | 現在の動作と影響 | 改善案・確認条件 |
|---|---|---|
| 収録済みと分析可能の区別 | 反復が返れば `recorded`。有効マスクの共通部分が空でも、この状態だけでは見分けられない。[反復処理][takes]・[記録][routes] | 収録完了、反復共通帯域、クロス周辺の有効範囲、位相可否を別々に記録。反復で帯域が重ならない例を確認する。 |
| 後続地点の時間基準 | 一度でも `skipped_baselines` が入ると、後続の健全な地点でも固定基準の収録前に戻る。位置の順序が記録量に影響する。[固定基準の分岐][phasegate] | 時間に余裕があれば健全な地点の基準を診断用に残す。全点の位相補正は必要な観測がそろうまで保留する。 |
| 暫定設計と左右差 | 欠測終了時は個別出力中心の `partial_run_design` に進む。入力EQ設計は3点×左・右・全体の9経路と共通帯域が必要。中央で3経路そろっても左右差の正式判定に進めない。[欠測終了][partial]・[暫定設計][partialdesign]・[入力EQ][input] | 中央の左・右がそろえば共通帯域で左右のレベル差と形状差を表示。左単独の地点は左の応答のみ表示。全点採用に必要な空欄は残す。 |
| 履歴と再開 | 欠測終了は通常の `virtual-run-summary.json` 作成前。今回の測定先には履歴列挙用の要約がなく、直近ジョブが変わると履歴から追いにくい。既存の `retry_from` は元と同じ単一点に限定。[履歴][history]・[再開][retry] | 一部完了も履歴に出す。3地点の元記録から不足位置・経路を選び、構成・校正・刺激・ゲイン・現場条件を再確認できる場合だけ補足測定する。 |

**④ 左右差を扱える機能と、今回通った処理の差を明示します。** 入力EQ設計には左右の平均レベル差、周波数ごとの形状差、位相が使える場合の合成・クロス評価があります。今回の再設計は出力ごとのターゲット誤差に基づく小さなカットです。各出力の基準レベルを独立に決めるため、右ドア単体の誤差が減っても左右の音量差が改善したとは言えません。[左右差の目的関数][spatial]・[個別基準][anchor]・[再設計の採点][search]

**⑤ 80 Hzの電気設定と車内の音響合成を結びつける記録が必要です。** 現用は左入力から左ドアと左サブ、右入力から右ドアと右サブに送ります。合成の `all` は左右同相信号です。低域を単一のモノラル入力から分けるMSOの前提と、車内の左右独立信号では条件が異なります。合成の谷の確認には左右別と同相全体の実測、遅延・極性の比較には同一地点の共通時間基準が必要です。個別マーカー基準の位相を足し合わせると、相対到達時間を誤るおそれがあります。[合成経路][groups]・[位相の有効条件][phasevalid]・[MSOの入力条件][mso]・[MSOの時間基準][msotime]

### P2　評価指標と測定効率

**⑥ 入力EQの地点間ばらつき項は、現在の計算では候補を区別できません。** 左右それぞれで全地点へ同じ補正量を加えた後、地点方向の標準偏差を求めています。同一周波数での地点別誤差を x、共通の補正量を c とすると、標準偏差は `std(x + c) = std(x)` です。誤差の平均や左右差は変化します。現状の地点重みは均等で、記録される 0.5／0.25／0.25 は参照値です。[目的関数の設定][weights]・[採点式][spatial]

候補選択には地点ごとの目標誤差の最大値や、各地点で悪化した量を使う案が適します。地点間分散は、出力間の相対レベルや遅延を動かせる設計で比較します。中央重視と均等重みは同じ帯域・基準で比べ、左右位置の最悪値も示します。多点誤差の重み付けは車載向けの研究例があります。今回のデータで最適な重みは未決定です。[多点補正のレビュー][cecchi]・[既存の共同探索][joint]

**⑦ 反復の不足と、帯域の不一致を別々に説明します。** 現在の再設計で `反復不足または対象外` と表示される理由には、共有相手の共通帯域不足も含まれます。候補の根拠には地点、反復、元判定、採用帯域、除外を決めた出力、最小改善量を残すのが妥当です。中央の左サブのような狭い有効範囲は診断用に保存し、基準緩和で他地点の結果を上書きしない設計を推奨します。[候補生成][search]・[選定条件][adaptive]

### P3　高度な補正の判断

FIR、過剰位相、MIMO の研究用処理は既にあります。今回の保存データでは独立検証済みの合成位相と、現用に対する補正後の比較が欠けています。位相やMIMOの探索を広げる判断は、共通時間基準の再現性と、個別補正で残る誤差を見てから行えます。[位相の予測][phasestudy]・[MIMOの比較][mimo]

## 3. 理論調査の7項目と実装の照合

「実装済み」は該当する処理がソースにあることを表します。右端のテストは既存の検査内容を確認したものです。

| 観点 | 実装状況・コード根拠 | 理論との差、リスクと今後の検証 | 既存テストの参照先 |
|---|---|---|---|
| 測定品質・IR | **基礎処理は実装済み**。前後マーカー、ドリフト補正、校正、1/6オクターブSNRと平滑化。歪みは別トーンで評価。[解析][core] | [Farinaの指数スイープ法][farina]は弱非線形・ほぼ時不変な系を想定。現行のFFT伝達推定とトーン診断で、スイープから次数別IRまで分離したとは判定できない。低域残差と高調波を分けて評価する。 | `test_recovery.py:29,55`、`test_diagnostics.py:43,54` |
| 最小位相・過剰群遅延 | **部分実装**。ケプストラムによる最小位相、共通過剰位相、到来・反射・低域残響の固定時間窓を研究経路で扱う。[位相推定][phasecalc] | 欠落周波数の補間と帯域端の延長が位相推定に影響し得る。通常の再設計で[DRCの周波数依存窓][drc]や[REWの過剰群遅延][rew]を直接使う判定は未確認。窓・端条件を変えても残る特徴を調べる。 | `test_p3_phase.py:40,58,130` |
| 正則化・ゲイン制約 | **実装済みの制約と研究用の逆設計あり**。PEQ制限、帯域外漏れ、FIR合計カット、相対逆設計。[PEQ][peq]・[FIR制約][fir]・[逆設計][inverse] | 伝達関数推定の分母安定化、PEQ上限、[周波数依存の逆設計正則化][kirkeby]は目的が異なる。雑音、位置変動、帯域端で制約の効き方を比較する。 | `test_p0.py:168`、`test_p3_mimo.py:30,48` |
| クロス・時間整合 | **実装済み、今回の実車効果は不明**。固定クロス、試行比較、遅延・極性・トリムの共同探索、独立合成との位相照合。[クロス][xo]・[位相照合][phasecheck] | 80 Hz固定で測定。左右と同相全体の60–120 Hzを優先し、保護・音量をそろえて実測の谷、位相の再現性と予測差を比較する。 | `test_crossover.py:36,69,78`、`test_advanced_hat.py:114` |
| 多地点・多出力 | **部分実装**。共通帯域、反復を分けた評価、左右差の目的関数、固定配線でのMIMO研究処理あり。[仮想設計][virtual]・[入力EQ][input] | 欠測時の利用、地点間ばらつき項が課題。別反復での再現性と、設計に未使用の地点での再現性を区別する。 | `test_p1.py:24,127`、`test_p2.py:40,53` |
| FIR／IIR・負荷・遅延 | **候補設計と負荷判定を実装、今回の実負荷は不明**。最小・線形・混合位相と長さ比較、実時間の性能記録。[FIR設計][firfit]・[性能判定][perf] | 設定の1,024タップと1,024フレームの処理単位は別の値。現用はFIRなし。候補ごとの実遅延、ピーク、プリリンギング、処理時間、メモリ、音切れを記録して選ぶ。 | `test_advanced_hat.py:43,176`、`test_p3_trials.py:46` |
| 安全・復元・再測定 | **実装済み、条件別に要確認**。反応未確認時の停止、ミュート、原子的な登録、復元、A/B/A2実測判定。[レベル試験][level]・[登録][adopt]・[採否][accept] | 地点切替時のピーク参照と前段リミッターを優先。未検証の手動登録と実測合格を識別し、通信断・復元失敗時の状態も確認する。 | `test_hat_workflow.py:430,985,1000,1029`、`test_p2.py:158,214,236` |

## 4. 次の判断に必要な最小限の証拠

1. **実車測定の前に**　地点を戻す処理と確認ピークの対応、常用時の入力レベル、測定条件と常用条件の差を確認する。診断時の比較に必要な項目は音源、音量、保護、クロス、実効ゲイン、対象経路、マイク位置、校正、設定ID。
2. **中央での優先確認**　個別経路の応答確認を経て、左・右・同相全体で保護と80 Hz LR24を維持した基準 A、常用PEQを含む B、復元した A2 を比較する。低域は60–120 Hz、中域は両ドアに共通する約811–2,389 Hzを重点に、当日の有効範囲で評価する。Aの2反復と復元後のA2は別の役割を持つ。
3. **多点での採用判断**　中央で差が見えた場合も、左右位置での悪化を確認する。現行の実測判定では改善量が0.35 dB・設定値・基準変動の最大値以上、基準変動は最大1.0 dB、各評価点に悪化がないこと等を要求する。必須経路、個別の品質・保護条件も満たす必要がある。0.05 dBは予測案の選定下限に限る。[実測判定][accept]・[多点判定][multi]

## 5. 参照記録

Pi の `/home/user/raspi-dsp` を起点とします。実測IDと設計IDを別々に指定すれば、再設計の候補と手動登録の混同を防げます。

| 記録 | パスまたはID |
|---|---|
| 3点測定 | `runs/hat_measurement/acc503d98cdd4dd0bbe0102982bebd3a/report.json` |
| 暫定設計 | `runs/partial_design/00e2122ef05642649c4f3cb210b29f84/report.json` |
| 電気測定 | `86141ddff7ed4e8dbe15fcce75d1a167`。上記3点測定の `electrical_source_run` と `electrical_diagnostics` |
| 再解析 | `runs/acoustic_replay/480310174bb54e72abbe9a327c8c3952/report.json` |
| 再設計 | `runs/replay_design/dc1a2bd22ae449c79ed7c7f2054a4d09/report.json` |
| 常用登録 | `runs/hat_measurement/6faea3174c044c96977736a5c89f512c/` 内の `manifest.json`、`adoption.json`、Pi の `config/raspiaudio_muted.yml` |
| 判定条件 | `config/settings.json:221–240,326`、`config/replay_design.json:1–20`。測定時の上書きは各ジョブの `conditions.json` と `report.json` を優先 |

[repo]: https://github.com/KouFukuhara/raspi-dsp/tree/4ffde3ec54c518868a2b872efe559251a79e2002
[camilla]: https://github.com/HEnquist/camilladsp/blob/v4.1.3/README.md#limiter
[clip]: https://github.com/HEnquist/camilladsp/blob/v4.1.3/src/socketserver.rs#L873-L879
[mso]: https://www.andyc.diy-audio-engineering.org/mso/html/
[msotime]: https://www.andyc.diy-audio-engineering.org/mso/html/reference-manual/measuring.html
[cecchi]: https://www.mdpi.com/2076-3417/8/1/16
[farina]: https://aes.org/publications/elibrary-page/?id=10211
[drc]: https://drc-fir.sourceforge.net/doc/drc.html
[rew]: https://www.roomeqwizard.com/help/help_en-GB/html/minimumphase.html
[kirkeby]: https://aes.org/publications/elibrary-page/?id=12098
[band]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/feedback.py#L11-L21
[replay]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/replay.py#L155-L181
[search]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/replay_design.py#L59-L97
[diag]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/diagnostics.py#L199-L226
[tone]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/replay.py#L89-L117
[prepare]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/replay_design.py#L19-L52
[scores]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/replay_design.py#L204-L238
[adaptive]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/replay_design.py#L134-L184
[saved]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_profile.py#L47-L60
[ui]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/web/app.js#L74-L82
[limiter]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/camilla.py#L262-L289
[common]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/camilla.py#L316-L331
[linear]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/measurement_model.py#L34-L59
[positions]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L2161-L2176
[return]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L2229-L2256
[timing]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L1068-L1094
[cap]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/combined.py#L109-L120
[level]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/level_search.py#L25-L100
[leveltest]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/tests/test_p0.py#L131-L152
[routes]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L2033-L2082
[partialpeak]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L42-L63
[takes]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/measurement.py#L38-L78
[phasegate]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L2080-L2107
[partial]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L2229-L2242
[partialdesign]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/partial_run_design.py#L128-L176
[input]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/input_design.py#L188-L224
[history]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_profile.py#L81-L125
[retry]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L109-L134
[spatial]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/input_design.py#L243-L290
[anchor]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/numerics/core.py#L291-L293
[groups]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/combined.py#L16-L30
[phasevalid]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/measurement_model.py#L223-L231
[weights]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/input_design.py#L170-L185
[joint]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/alignment.py#L120-L161
[phasestudy]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/phase_study.py#L176-L207
[mimo]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/mimo_study.py#L96-L162
[core]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/numerics/core.py#L130-L267
[phasecalc]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/phase_study.py#L48-L120
[peq]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/filters.py#L56-L83
[fir]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/advanced.py#L35-L56
[inverse]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/acoustics.py#L178-L208
[xo]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/crossover.py#L97-L170
[phasecheck]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/measurement_model.py#L431-L463
[virtual]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/virtual_design.py#L56-L116
[firfit]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/advanced.py#L59-L173
[perf]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/trials.py#L53-L90
[adopt]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_profile.py#L394-L465
[accept]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/feedback.py#L24-L74
[multi]: https://github.com/KouFukuhara/raspi-dsp/blob/4ffde3ec54c518868a2b872efe559251a79e2002/script/raspi_drc/hat_workflow.py#L635-L676
