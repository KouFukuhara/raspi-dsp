# miniDSP DDRC-24 と Dirac Live への書き出し

WebUI の「結果・適用」で測定結果を選び、「miniDSP・Dirac Live に書き出す」を開く。表示中の測定IDと設計の状態を確認してダウンロードする。画面で編集中の PEQ やターゲットは含まれない。ファイルの作成日は保存した設計の日付を使う。出力操作で DSP の設定・採否・スロットは変わらない。

| 選択 | 出力内容 | 読み込み先 |
| --- | --- | --- |
| プリセット XML | 48 kHz・物理 OUT 1～4、左右配分、保護 HPF/LPF、PEQ、極性、ヘッドルームを含む出力ゲイン | DDRC-24 の [Device Console](https://docs.minidsp.com/product-manuals/ddrc-24/device-console.html) の IMPORT |
| 係数 ZIP | 出力別の PEQ とクロスの係数、設定表、手順書。対応条件を満たせば XML も同梱 | [PEQ の LOAD BIQUADS FILE](https://docs.minidsp.com/product-manuals/ddrc-24/dsp-reference/peq.html) と [Xover の Advanced](https://docs.minidsp.com/product-manuals/ddrc-24/dsp-reference/crossover.html) |
| 目標曲線 .targetcurve | 保存済みの相対目標レベルと補正範囲 | [Dirac Live の Filter Design](https://docs.minidsp.com/product-manuals/ddrc-24/dirac-live/filter-design.html) で Load target curve を選び、対象グループを指定 |

## 移行時の注意

- 既存プリセットをバックアップして、実機から切り離した状態で確認する。XML は試験用。機器の音量やミュート、CamillaDSP の出力リミッター、入力ピーク制限、Dirac Live の計算済みフィルターは移行できない。読み込みだけで安全な再生状態になる保証はない。機器の配線、未使用出力の切断、出力ゲイン、保護範囲、極性、バイパス、アンプ側の保護を確認する。
- XML は添付サンプルの setting 1.2.5、defn 2.0、dspversion 101 の構造から生成する。リンクは解除し、各出力の EQ を独立させる。コンプレッサーはサンプル共通の設定。元のサンプルにある 80 Hz のクロスやブースト・カット値は引き継がない。現物の Device Console と Dirac Live での読込・再生は未検証。
- XML か ZIP 内の個別係数を選ぶ。同じ補正を重複させない。個別の PEQ ファイルは全10段、クロスは全8段を含み、空き段も恒等係数で置換する。設定表の入力配分は線形倍率、出力ゲインはヘッドルームとトリムの合計。PEQ とクロスのテキストには出力ゲイン・極性・遅延を含めない。
- 4つのサンプルの遅延はすべてゼロ。非ゼロの遅延は ZIP の settings.csv に標本数と ms を記載する。DDRC-24 の[出力ディレイの範囲](https://docs.minidsp.com/product-manuals/ddrc-24/signal-flow/output-channels.html)と実際の丸めを確認する。保護に加えて別のクロスがある場合は、直列接続した全段を Xover 用係数に含める。これらの場合は XML の出力を保留する。
- FIR を含む場合は ZIP に IIR 部分のみを出力し、除外を明記する。入力 PEQ は各出力に合成する。異なる入力 EQ の混合、負のミキサー係数、段数超過、OUT 5 以降の使用、候補の整合性不良などはエラーにする。対応できない出力を無断で削ったり、物理チャンネルを詰め替えたりしない。
- Dirac Live は [旧形式の目標曲線](https://helpdesk.dirac.com/en/dirac-live/Can-I-load-a-target-curve-created-with-previous-versions-of-the-software-ad67)を読み込む。目標は元の設計点を使用し、0 Hz と 24 kHz まで両端のレベルを延長する。初期カーテンは既存の左右共同設計で使用した 71～16,000 Hz。表示中の下限・上限は書き出し専用で、スピーカーの保護帯域を変更しない。移行先で出力条件を先に設定し、その条件で測定・再設計する。

## オフライン検証

`tests/test_device_export.py` は生成 XML の構造、係数の十進・十六進表現、複素伝達関数、左右入力 EQ の配分、上限・欠測・不正ID・改変拒否、遅延・追加クロス・FIR の扱い、Dirac の制御点と範囲、読取専用 API を模擬データで検査する。書き出し時にも保存した候補のハッシュを照合する。FIR のない経路は、係数の単精度化前に保存した CamillaDSP 構成の線形伝達関数と照合する。音響測定の評価と機種間の変換精度は別々に扱う。
