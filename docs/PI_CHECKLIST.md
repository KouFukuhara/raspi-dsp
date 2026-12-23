# Raspberry Pi 実機検証チェックリスト

メーカーの [8xIN+8xOUT](https://raspiaudio.com/product/8xin8xout/) と [ALSA/CamillaDSP確認例](https://github.com/RASPIAUDIO/CamillaDSP/blob/main/docs/carte_raspiaudio_8x8.md)、[CamillaDSP 4.1.x仕様](https://www.camilladsp.com/docs/camilladsp/4.1.x/) を確認した。メーカー公称値は実機確認と区別する。

- [ ] Pi OS 64 bit、Pi 5、HAT・UMIKの識別、OS/ドライバー/CamillaDSP/Shairport Syncバージョン記録
- [ ] アンプを安全にミュートし、接地・入出力電圧・ゲイン・物理保護・電源順序を確認
- [ ] `aplay -l`、`arecord -l`、`aplay -L`、`arecord -L` でカードIDを確認
- [x] 8ch、48 kHz、S32_LEの同時入出力を全出力ミュートで検証（2026-12-21）
- [x] ADC物理IN1〜8とメーターのch番号の一致をユーザーの入力差し替えで確認（2026-12-21）
- [x] DAC OUT1/2の物理出力から両方のアンプ内蔵スピーカーの音が聞こえることをユーザー確認（2026-12-21、AirPlay、保護付き試験）
- [x] DAC OUT3/4の物理出力から両方のアンプ内蔵スピーカーの音が聞こえることをユーザー確認（2026-12-21、AirPlay、保護付き試験）
- [x] DAC OUT5/6の物理出力から両方のアンプ内蔵スピーカーの音が聞こえることをユーザー確認（2026-12-21、AirPlay、ベンチ全帯域試験）
- [x] DAC OUT7/8の物理出力から両方のアンプ内蔵スピーカーの音が聞こえることをユーザー確認（2026-12-21、AirPlay、ベンチ全帯域試験）
- [ ] DAC物理OUT1〜8の厳密な単独ch・左右対応を安全が確認できる負荷・ループバックで検証（全4ペアの音出し確認済み）
- [x] 全ミュートの構成を生成し、CamillaDSP 4.1.3のチェックオプションで検証（2026-12-21）
- [ ] 指定L/RのADC抽出、物理DAC割当、未使用chゼロ、保護HPF/LPFと出力上限を検証
- [ ] UMIKのID、入力ch、録音レート、校正、連続サンプル、クリップ、別クロックを検証
- [x] UMIK-1のALSA ID・USB ID、48 kHz/S24_3LE/2chの3秒連続録音を全出力ミュート下で確認（2026-12-21、144000フレーム）。USBシリアルは汎用値のため本体ラベルと校正ファイルの照合、音響反応・別クロックの確認は残る
- [x] 測定専用Loopback subdevice 1に切替、2chの内部信号を入力メーターで確認、8ch DAC全無音・クリップ0、元のRCA構成にミュート復元（2026-12-21）
- [ ] RCAとAirPlayの排他経路、Loopback、SRC、クロック補償、ミュート切替を検証
- [ ] 異常・通信断・再起動・電源断・負荷超過時のミュート/復元を検証
- [ ] 4/6/8ch、温度、CPU/RAM、xruns、FIR長を実機計測

実機コマンド・サービス変更・音出しはユーザーの具体的承認後に実施する。
