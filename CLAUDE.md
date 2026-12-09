# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 言語

- ユーザーとの会話・ドキュメントは日本語で書く。コードの識別子は英語にする。

## プロジェクト概要

コンポジットビデオ信号 (NTSC-J) を生成するゲーム機風の映像回路をシミュレーションする。色副搬送波の発振、タイミング生成、色差変調、Y/C/Sync の合成、出力段まで、すべてを **回路として定義** する。最終用途はエミュレータに組み込む実時間処理で、アナログビデオのグリッチ表現まで再現するのが理想。

- 現状 (2026-11-24): Phase 6 (実時間ランタイム、PyTorch / Triton のプロトタイプ) の後、本番のランタイム (Rust + wgpu、`native/runtime`) で
  鎖全体を動かした。GPU は Ref-1 込みで 1.5 ms / フィールド、パイプライン化した C ABI で CPU が止まるのは 0.8 ms (`docs/PLAN.md` §4.2・§4.3・§9)。
  エミュレータ組み込み API (毎フレームの画素の入力、表示の読み出し、C ヘッダ `native/runtime/include/compositesim_rt.h`) もある。
  低性能なエミュレータ機向けに、画素だけを TCP で送って PC 側で鎖全体を回す「リンク」のモード (`native/link` → `native/tv`) を作った
  (PLAN §4.3 の動作モード)。忠実さを保った縮約 (モード C、`--reduce`) は線形ブロックと変調器の表まで済み
  (GPU 1.48 → 1.13 ms、`--reduce 3e-6` で 1.07 ms)。出力段の F 群のカーネルの読み書きの並びを直し、縮めた線形ブロック n を
  F 群のカーネルに融合して 0.95 ms (0.91 ms)。線形ブロック a の窓を画素の種類ごとのスロットにし、論理信号を窓の模様の表にして
  0.83 ms (`--reduce 3e-6` で 0.77 ms、モード A は 1.20 ms)。出力段の F 群の区間を 28 にして 0.80 ms (0.74 ms、1.19 ms)。
  変調器の表の弱い項を 16 ビットにして 0.76 ms (3e-6 とモード A は変わらない)。出力段の F 群のウォームアップを 4 行にして
  0.74 ms (0.73 ms、1.16 ms)。漸化式の線形ブロックの入力を vec4 で読んで 0.72 ms (0.70 ms、1.14 ms)。
  低性能な GPU (680M、Snapdragon 8 Gen 2 級) 向けに、生成側を灰色の絵のまわりで線形化したモード L (`--light`) を作った
  (表示はモード C と PSNR 41〜54 dB。実機での計測はまだ)。遅いモードを出力のカーネルに融合して GPU 0.33 ms (生成側は 4 起動で、
  DRAM に書くのは出力だけ)。受像機の DRAM の読み書きを結果を変えない融合で 1 フィールド 125 → 80 MB ほどにして、
  GPU はモード C 0.68 ms (`--reduce 3e-6` で 0.67 ms、モード A 1.11 ms)、モード L 0.29 ms (PLAN §9)。
  モード L の既定を、段 2 を 4fsc で回す軽い受像機 (`receiver/light.py`) にして、G2 0.147 → 0.113 ms、GPU 計 0.24 ms (表示はモード C と PSNR 41〜46 dB)。
  CPU 側: 遅いパスを 1 フィールド 0.26〜0.30 → 0.14 ms に。1 フレームの GPU の仕事 (記録・送信・遅いパス・読み戻しの map) を鎖の中の
  作業のスレッドに移し、エミュレータのスレッドが止まるのは 1 フレーム 0.77〜0.93 → 0.15〜0.20 ms (`read_rgba`)、0.05 ms (`map_rgba`)。
  Vulkan では wgpu を通さずに、記録しておいたコマンドバッファを毎フレーム送る経路 (`native/runtime/src/vk.rs`) にして、
  1 フレームの CPU の仕事 (プロセス全体) が 1.1〜1.2 → 0.6〜0.65 ms (表示はビット単位で同じ)。
  参照回路 Ref-2 (デジタル位相選択型: 6fsc の両エッジで 12 相、2 レベルの切り替え) の Python 側を作り、ngspice・L0・受像機と比べた
  (PLAN §6.1)。Ref-2 を本番のランタイムに移した (生成側の GPU 0.18 ms、Ref2Model と 4.5e-6 V。PLAN §6.1・§9)。
  本番の Ref-1 の 480i で奇数のフレームの副搬送波の相が逆になっていたのを、Ref-2 と同じ `FramePhase` で直した (2026-11-29)。
  実機 (Snapdragon G3x Gen 2、AYANEO Pocket S) で測った: Ref-2 とモード L は 59.94 Hz に間に合う (1 GHz に換算した GPU の計
  6.3・4.0 ms)、モード C は間に合わない (16.5 ms)。携帯機の調速器は GPU が空く時間があるとクロックを上げない (PLAN §9)。
  パイプラインで次のフレームの G1 を前のフレームの後半より先に送り (調速器がクロックを上げる)、Adreno 向けにカーネルの形を
  調整して (共有メモリを減らす。出力段の表は Adreno ではテクスチャから読む。漸化式の Pc を vec4 で読み、ビットのタップを
  DAC のコードにまとめる) Ref-2 5.15 → 4.9 ms ほど、モード L 2.87 ms (1 GHz 換算)。
  実機の表示が PC と最大 6〜9 IRE 違い毎回も違っていたのを、同期分離のループの形を直して最大 3e-3 IRE・毎回同じにした。
  行列積のワークグループのメモリに vec4 を丸ごと書く形にして、モード C の GPU の計 16.2 → 11.2 ms ほど (1 GHz 換算。
  59.94 Hz にそろえると 746 MHz で 15.35 ms、600 フレーム中 28 が間に合わない)。変調器の表も Adreno ではテクスチャから読んで
  ref1.mod 3.34 → 2.77 ms、Adreno で表が大きいとき出力段の F 群のまとめて読む行を 4 にして F 群 1.88 → 1.43 ms。
  漸化式の rec_k の内側のループを 8 行までにして、モード C は 59.94 Hz で 600 フレームすべて間に合う (3 回。前は 22〜28 が落ちた)。
  参照回路 Ref-3 (エンコーダ IC 型: RGB の結合コンデンサとクランプ、同期からのワンショット、fsc の方形波と RC の移相器) の
  Python 側を作り、ngspice・受像機と比べた (PLAN §6.2)。Ref-3 を本番のランタイムに移した (クランプは写像の合成の 2 段の走査、
  V_x の下流は a の出力に足す線形ブロック x、変調器の表は U・V の 2 組。モード A で GPU 1.20 ms、Ref3Model と p-p の 4.9e-7。
  PLAN §6.2・§9)。Ref-3 のモード C (x は直流の利得 + 差分 ΔV_x で駆動される系を縮める) で GPU 0.84 ms (`--reduce 3e-6` も 0.84 ms)。
  x の直達だけの入力 V_k を行列積の窓から外し (gemm_y の累積の初期値で足す)、gemm_k の局所のスキャンをワークグループのメモリで
  回して、実機の 1 GHz で G1 + G2 13.5 ms (600 フレームすべて間に合う)。V_k はチャンクの先頭だけを書いて中の変化をテプリッツに
  畳み、13.35 ms。調速器が 860 MHz を選ぶと 14.8 ms で 11〜34 が落ちる (x を出力の組で 2 つに分ける形は重くなった。PLAN §9)。
  Ref-3 のモード L (§4.3 の設計 B1: V_x を灰色の値に止めた Ref-1 の軽い版 + 厳密な δV の走査 + 縮めた δV → y の系 xl) を作った
  (鎖の表示はモード A と PSNR 47〜55 dB)。xl の入力を、行の中で δV を直線とみなした行の差 3 本にし (誤差の上限 0.0074 IRE)、
  cl3 を行の終わりまでの合成を読むだけにして、実機の 1 GHz で G1 + G2 4.26 → 3.58 ms (600 フレームすべて間に合う。PLAN §9)。
  Ref-3 のモード C は 860 MHz では 1 フレームの余裕が 1〜2 ms しかなく、実機の揺らぎで 1〜3 % が落ちる (作業のスレッドを
  大きいコアに載せた。軽い受像機でも落ちる)。パイプラインの深さ 2 (`csrt_chain_set_depth`、表示が 1 フレーム遅れる) で
  600 フレーム中の落ちが 12〜18 → 0〜2、同じフレームを 2 回見せるのが 49〜87 → 0 (PLAN §4.3・§9)。
  fc85 (別のプロジェクトの仮想のゲーム機) のセッションの依頼で、fc85 のタイミング (6fsc の主クロック、228 fsc / ライン、XOR の
  複合同期) の Ref-3 の Python 側を作った (PLAN §6.3。段階 1)。段階 2 として本番のランタイムのモード A・C も作った (区間内の
  エッジの位置がサンプルの相 mod 16 で変わる分を、線形ブロック a の相ごとの入力の行列・クランプの相の表・F 群への相ごとの重みに。
  RTX 3090 Ti の GPU の計 1.17・0.87 ms)。受像機の表示の振幅を設定のライン周波数で決める形に直した。段階 3 のモード L も
  作った (画素の並びを 3 ドットの組に、基準の絵を「表示の中が灰色・外は黒」に、クランプの偏差を相の表に。表示はモード A と
  PSNR 48〜56 dB)。fc85 の実機の測定を受けて、深さ 1 で表示を読む順を submit の後にし (いつも遅れ 1 フレーム)、fc85 のモード L の
  ends を直して実機の 1 GHz 換算 4.14 → 3.57 ms。C ABI とバンドルに版の番号を付け、使う人向けの既知の制約を PLAN §12 に
  まとめた (2026-12-01)。版 1.0.0 の後、既存の映像に鎖をかける OBS のフィルタ (`native/obs`) を作った: 生成側は DAC を広げた
  回路 (横 768 ドット・各色 8 ビット、Ref-1・Ref-3)、実行中に変えるパラメータの C ABI (`csrt_chain_set_param`、受像機・伝送路)、
  240p・480i (PLAN §13、2026-12-08)。次は Phase 7 の残り。
- 決定事項、根拠、ロードマップ、進捗は `docs/PLAN.md` にある。設計判断を変えたときは `docs/PLAN.md` も更新する。
  制約が変わったら (新しい環境で測った、モードの対応を広げたなど) §12 と README の「既知の制約」も直す。

## コマンド

リポジトリ直下で、システムの Python 3.14 をそのまま使う (インストール不要。pytest の `pythonpath = ["."]` で import できる)。

- テスト全体: `python -m pytest -q` (ngspice との比較を含めて 5 分ほど。非線形の参照シミュレーションが重い)
  - 受像機とグリッチのテスト (`test_receiver.py`、`test_glitches.py`) は L0 を数フィールド流すので 1.5 分ほどかかる。
  - Ref-1 のテスト (`test_ref1.py`) は変調器の表を `out/cache` に保存して使い回す。表がなければ作成に 5 分ほどかかる。
  - ngspice との比較を除く: `python -m pytest -q -m "not ngspice"` (ngspice が見つからなければ自動でスキップ)
  - GPU のテストは CUDA がなければスキップ
  - モード L (`test_ref1_light.py`) は係数を `out/cache` に保存して使い回す。なければ作成に 2 分ほど (非線形の鎖を数フレーム)。
  - 軽い受像機 (`test_receiver_light.py`) は 10 秒ほど。縮約の単体 (`test_reduce.py`) は数秒。本番のランタイムのテスト (`test_native_rt.py`) は 1 分ほど (cargo がなく DLL もなければスキップ。CUDA 版との比較は CUDA がなければスキップ)。
    Ref-2 の本番の試験は Ref2Model の 2 フレームを `out/cache` に保存して使い回す (なければ 1 分ほど)。
    Ref-3 の本番の試験は Ref3Model の 2 フレーム (`scenario.ref3_run`) を同じく保存する (なければ 2 分ほど)。
    リンクの試験は `native/tv` を初回に cargo でビルドする (数分)。gcc がなければ C の例とリンクの試験はスキップ。
  - Ref-2 (`test_ref2.py`) は出力段の表と 1 フレームを `out/cache` に保存して使い回す (なければ 1 分ほど)。
  - Ref-3 (`test_ref3.py`) は変調器の表 2 組・出力段の表・1 フレームを `out/cache` に保存して使い回す (なければ 10 分ほど)。
  - Ref-3 のモード L (`test_ref3_light.py`) は係数を `out/cache/ref3_light_*.pkl` に保存して使い回す (なければ数分)。
  - fc85 (`test_fc85.py`) は出力段の表と 1 フレームを `out/cache` に保存する (変調器の表は Ref-3 と共用)。ngspice を含めて 2.5 分ほど。
    fc85 の本番のランタイム (`test_native_rt.py -k fc85`) は 20 秒ほど (モード L の試験を除く)。fc85 のモード L の係数は
    `out/cache/ref3_light_*.pkl` (dot_phase ごと、なければ 2 分ほど)。
    広い DAC と実行中のパラメータ (`test_native_rt.py -k "wide or params"`) は 1 分ほど (広い DAC の表の参照の 1 フレーム・
    変調器の表・モード L の係数を `out/cache` に保存して使い回す。なければ作る)。
  - ランタイムのテスト (`test_runtime.py`) は 15 秒ほど。受像機のテストは Rust の遅いパスを使う (cargo がなく DLL もなければスキップ)。
    Ref-1 のテストは表の参照の 1 フィールドを `out/cache` に保存して使い回す。
- 1 件だけ: `python -m pytest -q "tests/test_roundtrip.py::test_bar_vectors"`
- 往復デモ: `python -m compositesim roundtrip --pattern bars75 --timing 240p --yc comb --out out/bars75`
  - 理想エンコーダ → 理想受像機の往復を行う。
  - 計測値を表示し、`input.png` / `decoded.png` / `waveform.png` / `vectorscope.png` / `composite.npy` を `--out` に書き出す。
  - `--pattern` は bars75 | bars100 | ramp | multiburst | smooth。`--image PATH` で任意の画像も使える。
  - `out/` は git 管理外。
- ngspice との比較: `python -m compositesim golden [--circuit chroma_bpf] [--div 64]`
  - `compositesim/circuit/library.py` の線形ブロックを AC と過渡で比べ、誤差の表と図 (`out/golden/*_ac.png`、`*_tran.png`) を出す。
- コスト計測: `python -m compositesim bench [--chunk 70]`
  - 線形ブロックの 1 フィールドあたりの時間 (GPU 通常 / CUDA Graph、CPU 1 スレッド、float64 逐次) を出す。
  - `--nonlinear`: 出力段 (R3 / R2) と変調器 (位相別の表) の時間と誤差、DG / DP。表の作成を含めて 1 分ほど。
- DG / DP: `python -m compositesim dgdp`
  - 出力段に変調階段波を通し、ngspice・DK 参照 (M = 1, 4)・R3 の表・R2 の DG / DP を段ごとに出す。
- 主発振器: `python -m compositesim osc [--m 128]` (水晶のピアス発振の PSS、Floquet 乗数、電源の周波数感度)
- Ref-1: `python -m compositesim ref1 [--pattern bars75] [--grid osc|nominal]`
  - 1 フレームを生成し、同じ理想受像機 (直流再生 + AGC) で L0 と比べる (バー、バースト、遅延、PSNR)。画像と波形を `--out` (既定 `out/ref1`) に出す。
  - `--spice LINE`: ライン LINE の近くの短区間を回路全体の ngspice (最大刻み T/64) と比べる (1 ラインで 1.5 分ほど)。
  - `--calibrate`: 加算器の利得の調整値 (trim) を求める。
- Ref-2 (デジタル位相選択型): `python -m compositesim ref2 [--pattern palette|bars75|…] [--spice LINE] [--calibrate]`
  - パレットの全色の図 (既定) か、画像をパレットの最も近い色にしたものを 1 フレーム生成し、理想受像機で L0 (理想の色) と比べる。
    `--spice LINE` で回路全体の ngspice と比べる。出力は `--out` (既定 `out/ref2`)。
- Ref-3 (エンコーダ IC 型): `python -m compositesim ref3 [--pattern bars75] [--spice LINE] [--calibrate]` (引数は ref1 と同じ。出力は既定 `out/ref3`)。
- fc85 のタイミングの Ref-3: `python -m compositesim fc85 [--dot-phase K] [--pattern bars75] [--spice LINE]` (理想受像機はトラップ。出力は既定 `out/fc85`)。
- 受像機: `python -m compositesim receive [--source l0|ref1] [--yc trap|comb] [--ch KEY=VALUE ...] [--rx KEY=VALUE ...]`
  - 信号源 → 伝送路 (`ChannelConfig`) → 受像機 (`ReceiverConfig`) を数フレーム流し、フィールドごとの同期・色の状態を表示する。
  - 表示を `field_NNN.png` (480i は `frame.png` も) として `--out` (既定 `out/receive`) に出す。
  - 例: ゴースト `--ch length=150 --ch r_source=37.5 --ch r_load=150`、縦流れ `--rx v_free=65`、
    ジェイルバー `--ch crosstalk=0.5`、ハム `--ch hum_v=0.03 --ch hum_freq=50 --rx clamp=false`。
  - `--switch SKIP`: 途中で位相のそろっていない信号源に切り替える。
- 実時間ランタイム: `python -m compositesim runtime [--source ref1|ref2|l0] [--timing 240p|480i] [--yc trap|comb] [--ch …] [--rx …] [--passes N]`
  - 信号源 (Ref-1 の回路の GPU 版、または CPU で作った L0) → 伝送路 → 受像機を CUDA Graph と Rust の遅いパスで回す。
  - 1 フレームあたりの時間 (GPU 段 1、CPU、GPU 段 2、計) を表示し、表示を `--out` (既定 `out/runtime`) に出す。
  - `--passes 0`: OUT の固定点の回数を誤差の予算 (`--budget`、既定 1e-5) で自動選択する。
  - Rust の遅いパス (`native/slowpath`) は、初回 (またはソースが新しいとき) に cargo で自動ビルドされる。
  - `--native`: 本番のランタイム (Rust + wgpu) で回す。バンドルを `--out`/bundle に書き、GPU の時間 (G1 / G2)、同期の 1 フレーム、
    パイプライン (`--emu-ms`、既定 8 ms のエミュレータの時間をはさむ。`--depth 2` でパイプラインの深さ 2) で CPU が止まる時間を
    表示する。`--backend vulkan|dx12`。
  - `--anim`: Ref-1 の鎖で、動く四角の画素を毎フレーム渡し (`set_pixels`)、表示を読み (`read_rgba`)、`anim.gif` を出す。
  - `--source ref2`: Ref-2 の鎖 (`--native` だけ)。`--pattern palette` でパレットの全色、ほかの絵はパレットの最も近い色にする。
  - `--source ref3`: Ref-3 の鎖 (`--native` だけ、モード A・C・L。`--light` の DS の既定は 11、Ref-1 は 10)。
  - `--source fc85 [--dot-phase K]`: fc85 のタイミングの Ref-3 の鎖 (`--native` だけ、モード A・C・L。受像機はトラップ)。
    fc85 に渡すバンドルは `--out`/bundle (モード C は `--reduce`、モード L は `--light`)。
  - `--reduce [TOL]`: モード C。Ref-1 の線形ブロックを平衡化で縮め、変調器の表の弱い項を 16 ビットにするか落としたバンドルにする
    (誤差の上限 TOL [V]、既定 1e-7)。
  - `--light [DS]`: モード L。生成側を灰色の絵のまわりで線形化したバンドルにする (遅いモードの数 DS、既定 10)。
  - `--light-rx` / `--no-light-rx`: 受像機を軽い版 (段 2 を 4fsc) にするか。既定は `--light` のときだけ軽い版。
  - `--wide`: Ref-1・Ref-3 の DAC を広くする (横 768 ドット・各色 8 ビット、任意の映像向け。PLAN §13)。
  - `--align-picture`: Ref-1・Ref-3 の受像機の表示の窓を、生成回路の輝度の遅れ (同期に対して 341 ns、`path_delays`) だけ
    右にずらす (既定の窓は標準の信号で合わせた位置で、絵が右に寄り左端に黒い筋が出る。OBS のプリセットで使う)。
  - `--adjustable`: 伝送路を実行中に変えられる形でバンドルに書く。`--set NAME=VALUE` で最初のフレームの前に実行中のパラメータを
    変える (例 `rx.hue_deg=10`、`ch.length=30`。`--set` のときは使える項目と範囲を表示する)。
  - `native/runtime` も初回 (またはソースが新しいとき) に cargo で自動ビルドされる。動いている Python が DLL を読み込んでいるとビルドに失敗する。
- C の組み込み例 (`native/runtime` で): `gcc -O2 -std=c11 -Iinclude examples/emu_demo.c target/release/compositesim_rt.dll -o emu_demo.exe`、
  実行は `emu_demo BUNDLE FRAMES OUT.ppm [EMU_MS] [DEPTH]` (DLL を PATH に置く)。BUNDLE は Ref-1 の鎖 (`runtime --native` の `--out`/bundle でよい)。
  EMU_MS (例 8) でエミュレータの 1 フレームの仕事の代わりに回り続け、1 フレームで CPU が止まる時間を測る。
- 実機 (Android) での計測 (`native/runtime/examples/bench.rs`。PLAN §9):
  - Adreno では共有メモリを多く使うカーネルが遅い (表を共有メモリに写さない、まとめて読み書きする行を少なく)。カーネルの形を
    変えたら実機でも比べる。調速器が設定ごとに違うクロックを選ぶので、比べるのは同じクロックの計測どうし。
  - 環境変数 `CSRT_DUMP_WGSL=ディレクトリ` で、作ったシェーダを書き出す。
  - ビルド: `native/runtime` で `cargo ndk -t arm64-v8a -P 33 build --release --example bench` (`ANDROID_NDK_HOME` に NDK
    (`%LOCALAPPDATA%\Android\Sdk\ndk\28.2.13676358`)。`aarch64-linux-android` のターゲットと cargo-ndk は入れてある)。
    adb は `%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe`。
  - バンドル (`runtime --native` の `--out`/bundle) とバイナリを adb で `/data/local/tmp/csrt` に送り (送った後に chmod 755)、
    `csrt_bench BUNDLE --pix random --warm 10 --emu-ms 0` (Git Bash では `MSYS_NO_PATHCONV=1`。端末のパスが Windows のパスに化ける)。
    `--unpaced` で 59.94 Hz にそろえずに続けて回す (`CSRT_LOOKAHEAD=0` と比べる)。`--depth 2` でパイプラインの深さ 2。
    結果の `late_frames` (59.94 Hz に間に合わなかった) と `repeat`・`skip` (表示が 1 フレームずつ進まなかった) を見る。
  - 携帯機の GPU は負荷が続かないとクロックが上がらない (`--warm`)。時間はクロックにほぼ反比例するので、出力のクロックと一緒に見る。
    端末の性能モードで CPU・GPU の上限が変わる。adb のシェルから起動したプロセスは小さいコアに置かれやすい。
  - 結果の確かめ: `csrt_bench … --dump FILE` で最後の表示の YUV (2H × W × 3、f32) を書き出し、PC の同じ実行と比べる
    (直した後は Y の差が最大 3e-3 IRE、実機で 2 回回してもビット単位で同じ)。生成側だけは `examples/gendump.rs`
    (`csrt_gendump BUNDLE FRAMES OUT --pix random`、最後のフレームのコンポジット電圧)。カーネルを変えたら実機でも PC と比べる。
  - Adreno (A32) では、スレッドで回数の違うループの後のワークグループのスキャンが、ほかのウェーブの書く前の値を読んで壊れた
    (同期分離の `m_start`。回数をそろえて select で選ぶ形に直した。整数の小さな試験では再現せず、きっかけはまだ狭められて
    いない。PLAN §9)。バリアの前のループは、できるだけ回数をスレッドによらない形にする。
- Vulkan の検証レイヤー (Vulkan SDK 1.4.363.1 を入れてある): 環境変数 `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`、
  同期の検証は `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=1`・`VK_KHRONOS_VALIDATION_SYNCVAL_FULL_VALIDATION=1`、
  出力は `VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG` で標準出力に (`..._LOG_FILENAME` はインスタンスを作るたびに
  上書きされ、前のインスタンスの分が消える)。pytest は `-s` で出す (tv の試験は最初の行を読むので外す)。
  - `VUID-StandaloneSpirv-None-10684` (naga の SPIR-V の配列の装飾) は wgpu の経路でも出る既知のもの。GPU-AV は wgpu でも内部エラーで使えない。
- リンク (「送信だけ」のモード):
  - 受像側の PC: `native/tv` で `cargo build --release`、`csrt_tv BUNDLE [--listen 0.0.0.0:5730] [--headless FRAMES OUT.ppm]`
    (窓に表示、F11 で全画面。待ち受けを始めると標準出力に `listening ADDR`)。
  - エミュレータの機械の例: `native/link` で `gcc -O2 -std=c11 emu_send.c csrt_link.c [-lws2_32] -o emu_send`、
    `emu_send HOST PORT FRAMES [rgba|index8] [HZ]` (HZ = 59.94 でエミュレータの速さで送る)。
- OBS のフィルタ (`native/obs`。PLAN §13):
  - プリセット: `python native/obs/make_bundles.py [--only 240p,480i]` (`runtime --native --wide --adjustable …` で書き出し、
    `native/obs/build/bundles/<名前>` に写す)。
  - ビルド: `powershell -ExecutionPolicy Bypass -File native/obs/build.ps1 [-Install]` (MSVC の cl。libobs のヘッダは入っている
    OBS と同じ版のタグから `native/obs/deps` に取り、`obs.lib` は OBS の `obs.dll` の公開名から作る。`-Install` は
    `%ProgramData%\obs-studio\plugins\compositesim` に入れる。OBS を閉じてから)。
  - .ps1 は日本語を含むので UTF-8 の BOM 付きで保存する (PowerShell 5.1 は BOM がないと CP932 で読む)。native の引数に
    `/out:(Join-Path …)` と書くと式が評価されない (変数に入れてから `"/out:$x"`)。
  - GUI なしの確認: `native/obs/build/obs_smoke.exe OBS_DIR PLUGIN_DIR IMAGE OUT_PREFIX [PRESET] [SECONDS] [KEY=VALUE …]`
    (build.ps1 が作る。PATH に OBS の `bin\64bit` を足し、そこを作業のディレクトリにして実行する。画像のソースにフィルタを
    かけ、途中と最後の出力を `OUT_PREFIX_a.ppm`・`_b.ppm` に書く。途中で色相 +90° と雑音 30 mV にする。`osc=true osc_port=N`
    でその変更を OSC で送る)。試験は `python -m pytest -q tests/test_obs.py` (1 分ほど。OBS と `native/obs/deps` がなければスキップ)。
  - OBS の生の映像の出力 (raw video callback) は VIDEO_FORMAT_RGBA を頼んでもメモリ上は BGRA だった (ホストは BGRA を頼んで入れ替える)。

## コードの規約 (全モジュール共通)

- **時間と位相の基準** (`compositesim/timing.py`):
  - フレーム先頭のサンプル n = 0 を、1 ライン目の同期前縁の 50% 点とする。
  - 副搬送波の位相は、絶対サンプル番号 n から θ = 2πn/N で決める (N = samples_per_cycle)。フレーム番号は `frame_offset()` で絶対サンプル番号に換算する。
  - 水平方向の位置は「ライン先頭 (同期前縁) からの秒」で表す。
- **単位**: 内部は IRE、モジュール境界の信号はボルト (75 Ω 終端時、`VOLTS_PER_IRE`)。
- **色の規約**:
  - C = U sinθ + V cosθ。
  - ベクトルスコープは U を 0°、V を 90° にとる。
  - バーストは −U 軸 (180°)。
- **480i の行の対応**: 出力画像の偶数行 = 第 1 フィールド、奇数行 = 第 2 フィールド。
- **後のフェーズの回路モデルの評価**: 出力を同じ `IdealDecoder` と `measure` に通し、L0 (`IdealEncoder`) と比べる。

## 回路コンパイラの規約 (`compositesim/circuit/`)

- 流れ: `Circuit` (DSL) → `build_mna` (記述子形) → `to_state_space` → `ModalSystem` (ブロック・モーダル形) → `discretize(T)` → `DiscreteModal`。
  - 一括: `compile_modal(compile_circuit(ckt), T)`。
- 名前は大文字小文字を区別しない (内部は小文字)。素子名は SPICE の頭文字を含めずに書いてよい (`R("1", ...)` → `r1`)。
- 独立電源 (V / I) はすべて回路の入力。入力の順番は素子を追加した順。
- 離散時間の約束 (ZOH):
  - u[:, k] は区間 [kT, (k+1)T) の値。y[:, k] は時刻 kT の値で、D 項には u(kT) を使う。
  - 区間の途中のエッジは `tau[j, k]` (0 < τ < 1) で指定する。区間の最初の τT は前の値 u[:, k−1]。
  - `simulate` の初期状態の既定は、`u_prev` (既定は電源の DC 値) での定常状態。
- 配列の形: NumPy 参照実装は (入力数, サンプル数)、PyTorch バックエンドは (サンプル数, 入力数)。
- 新しい線形ブロックを足したら、`library.py` の `LINEAR_BLOCKS` に登録する。テスト (MNA・離散化・チャンク並列・ngspice 比較) が自動で全ブロックに広がる。

## 非線形回路の規約 (`circuit/devices.py`、`nonlinear.py`、`dk_table.py`、`phase_table.py`)

- 流れ: `NonlinearCircuit(ckt)` → `.dc()` (動作点) → `.linearize()` (`DKModel`) → `.discretize(T, hold, oversample=M)` (`DiscreteDK`) → `.simulate(u, u_prev=…)`。
  - D / Q 素子を含む回路を `compile_circuit` に渡すとエラーになる。
  - `hold` は入力名 → "zoh" / "foh"。既定は ZOH。なめらかな信号 (映像) は "foh" (サンプル間を直線) にする。入力名は電源の素子名 (`V("in", …)` なら "vin")。
  - `simulate` の y は絶対値。初期状態の既定は u_prev の一定入力での直流の動作点 (キャリアなどは定常になっていない)。
  - DK の参照は毎サンプル Newton 法で、1 ラインに数秒かかる (オフラインと検証専用)。
- デバイスの式は ngspice と同じにする。式を変えたら `test_golden_nonlinear.py` のデバイス単体の比較 (reltol=1e-10 の DC スイープ) で確かめる。
  - 寄生抵抗 (RB / RC / RE / RS) は内部節点 `"{素子名}#b"` などに展開される。
- 実行時の表現 (Newton 法を使わない) は 3 種類:
  - R3 (ポートが 2 次元まで): `build_table(dk, probe_ports(dk, 代表入力))` → `simulate_table` (float64 参照) / `R3Gpu` (M = 1 のみ)。
  - R2 (ハマースタイン形): `R2Model.build` → `R2Gpu`。DP は出ない。
  - 位相別の表 (格子に同期したキャリアで切り替わる回路): `build_phase_table(dk, drive, s_lo, s_hi)` → `PhaseTable` / `PhaseTableGpu`。
    `drive(s, k)` が信号とサンプル番号から全入力を作る。表の位相は k mod 8。
- 変調器 (ギルバートセル) はスイッチングで硬く、DK 参照に M = 16 以上が要る。信号が約 1.1 V を下回ると遮断して周期定常にならない。
- 過渡の比較は `golden.compare_transient_sampled` (格子点で比べる)。出力段の ngspice の誤差の床は 1.3e-5 程度。
- 区間内のエッジ (`tau`) を持つ入力で DK を途中から走らせるときは、`u_prev` に前のサンプルの入力を渡す (今のサンプルの値を渡すとエッジが消える)。
- ブロックの結合: 非線形ブロックの出力が区間内で滑らかでないとき (スイッチング) は、格子点の値ではなく、
  下流の状態への区間の駆動 Δ_k と格子点の値 e_k で渡す (`DiscreteDK.fine_drive_weights` → `FineDrive` → `ExtDrive`)。

## 発振器・デジタル部・Ref-1 の規約 (`oscillator.py`、`digital.py`、`ref1.py`、`ref1_sim.py`)

- PSS は `find_pss(circuit, M, initial=…)`。PPV は縁取り系の随伴 (モノドロミー行列の左固有ベクトルは使わない)。
- デジタル部: 主クロック (4fsc) の立ち上がりを偶数番のサンプル (n = 2c) に置く。出力は t_pd 遅れ、区間内の位置 τ のエッジになる。
  L0 と比べるときの `VideoTiming` はカウンタから作る (`TimingGenerator.video_timing()`)。
- Ref-1 は理想オペアンプ・理想バッファの出力で L1 (線形)・MOD (変調器、位相別の表)・OUT (出力段まで、R3 または DK 参照) に分ける。
  - MOD の表の出力は区間内の 16 点の値 (下流の回路によらない)。U と V は同じ表で、V の位相を 2 サンプル進める。
  - 変調器の信号は格子点の間を直線とみなすので、`simulate(vs_prefilter=True)` (既定) で s − Δ²s/12 の補正をかける。
  - 表のキャッシュ (`out/cache`) のキーには、回路・格子・キャリア・表を作るコードの中身を含める。
- 回路全体と ngspice を比べるときは、最大刻み T/64 にする (T/16 では ngspice の誤差が 3.5e-4 出る)。
  オペアンプを含む回路では ngspice 自身に 1e-4 V 程度の誤差がある (線形部は `eval_pwl` の厳密解で確かめる)。

## Ref-2 の規約 (`digital_ps.py`、`ref2.py`、`ref2_sim.py`。PLAN §6.1)

- デジタル部は 6fsc の両エッジ (半クロック h、12fsc) で動く。h の値は時刻 (2h/3)T + t_pd に出る。色相 i の方形波は (h + i) mod 12 < 6 で高
  (バーストは色相 6)。画素はパレットの番号 (輝度 × 16 + 色相)、DAC のコードの補数 nd0〜 を出す (反転加算器で戻す)。
- 半クロックは 2 サンプルに 3 つなので、1 つの区間にエッジが 2 つ入ることがある: `LogicSignals.tau2`・`mid`
  (前の値 → mid (位置 tau) → values (位置 tau2))。線形は `DiscreteModal.simulate(…, tau2=, mid=)`、DK (M = 1) は
  `DiscreteDK.second_edge_ext` の `ExtDrive` を `simulate` / `simulate_table` の `ext` に足す。ngspice のデッキも 2 つ目のエッジを入れる。
  t_pd/T が 1/3 の倍数だと止める (エッジが格子点に乗る)。
- 回路全体が 1 つの DK のブロック (出力段のトランジスタだけが非線形、解の表 R3)。利得の調整は trim 1 つ (白 714 mV)。
  同期の深さは DAC のコードの比で決まる。
- 理想の色 (`palette_yuv`) は方形波の直流と基本波。バーストは 38.2 IRE p-p (40 ではない)。
- 本番のランタイム (`runtime/ref2_rt.py` の `Ref2Split` → `export.export_ref2` → `native/runtime/src/ref2.rs`。PLAN §6.1):
  - Ref-1 の出力段と同じ分け方 (F 群 + 線形ブロック a・n + 固定点 2 回)。出力段の F 群のカーネルは `ref1.rs` の `out_kernels`
    を入力の形 `OutIn::Ya { p }` (a の出力 [q0, q1, r, kw…] だけ、遅れなし、kw の履歴も a の出力から) で共用する。
    F 群のカーネルを変えたら Ref-1 と Ref-2 の両方の試験で確かめる。
  - 区間内のエッジは区間の偶奇で位置が決まる: ビットの語 = E_0 (偶数の区間の終わりの値) | E_1 << B | M << 2B (半クロックが
    2 つある区間の間の値)。補数 (nd) のビット。タップ (信号, 遅れ) に対して時不変。前の値は (E_{1−φ}, 遅れ 1)。
  - ロジックの RC のモード (速く、N に駆動されない) は状態にせずタップに畳む (`fold_err` を確かめる)。N の効きが最大の
    `n_tol` 倍以下のモードは n に入れない。分けた形は `Ref2Split.simulate` (float64 の逐次) で Ref2Model と 1e-9 で一致させる。
  - デジタル部 (`ref2.bits`) は `PhaseSelectGenerator.codes` と同じ式 (同期 > バースト > 画素 > ブランキング)。デジタル部を変えたら両方を直す。
    副搬送波の相は (処理の先頭の相 + 処理の先頭からの h) mod 12。処理の先頭の相は G1 を送る前に `FramePhase::begin` が書く
    (480i はフレームの半クロックの数が 12 の倍数でなく、フレームごとに 0 と 6。240p は常に 0 で書かない)。
    G1 を送る経路 (`first_half`、`profile`、`ref1_run`) は必ず 1 回呼ぶ (Ref-1 の 480i も同じ `FramePhase` を使う)。
  - フレームの先頭の前は区間 0 の終わりのコードが一定 (直流の定常状態)。`Ref2Model.simulate` (区間 0 のエッジを入れない) と同じ。
  - 画素は回路のパレットの番号 (`PIX_INDEX8`、`PIX_CODE16` の下位 6 ビット)。RGBA8・パレットの設定はエラー。
    `pixel_size` の DAC のビット数は 0。リンクで送るときもパレットの番号 (パレットは送らない)。

## Ref-3 の規約 (`ref3.py`、`ref3_sim.py`。PLAN §6.2)

- Ref-1 の回路 (`Ref3(Ref1)`) に、RGB 入力の結合コンデンサとクランプ、IC のワンショット (bf)、U・V で別の移相器を足したもの。
  ブロックは CL (クランプ) → L1 → MOD_U・MOD_V (表 2 組) → OUT。ワンショットは論理信号 `bf` (`OneShot`、エッジは区間内の
  決まった位置 τ_a・τ_b) として `Ref3Model.signals` の最後に足す。バーストのゲートも bf (`Ref1.burst_signal`)。
- CL (`ClampModel`): チャンネルごとに [ロジックの RC、V_x] を区間のパターン (外・中・入り・出) ごとに厳密に離散化し、V_x の漸化式を
  `affine_scan` で解く。V_x は下流 (L1、OUT) へ FOH の入力 (直列の電圧源 x{ch}、入力名 vxr・vxg・vxb、`simulate_mixed`) で渡す。
- 初期状態は最初の入力での直流の定常状態で、結合コンデンサもその画素の電圧で始まる (クランプは 1 ラインで 21 % しか戻さない)。
  区間はフロントポーチ (`FRONT`、DAC が黒) から始める。映像期間の途中から始めると出力が実際には起きない範囲に動き、出力段の表の
  範囲を出て、ngspice も出力段が遮断して止まる。
- 移相器: キャリアが方形波で変調器がスイッチとして働くので、基本波の ±45° では U と V が直交しない (V の軸 69.7°)。V の C (`c_q_v`)
  と U の信号段の利得 (`trim_u`、バーストを含む) を `calibrate_quadrature` (変調器の DK の基本波) で合わせる。変調器・移相器・L1 を
  変えたら、`calibrate_quadrature` → `ref3 --calibrate` (trim) の順に合わせ直す。
- U と V の移相器は IC の入力バッファ (`_car_in`) から駆動する。ピンに直につなぐと、ロジックの出力抵抗を通して互いの負荷が効き、
  MOD_U・MOD_V のブロックに分けられない (変調器の出力で 2 % 違った)。ブロックの境界は理想バッファ・理想電源にする。
- 表のキャッシュのキーはブロックの回路の SPICE の文を含む (定数を変えると作り直す)。ngspice の回路全体ではクランプを B 電源
  (`clamp_spice_lines`) で足し、積分は Gear 法 (台形法は副搬送波のエッジで刻みが詰まって止まる)。
- 本番のランタイム (`runtime/ref3_rt.py` の `Ref3Split` → `export.export_ref3` → `ref1.rs` + `native/runtime/src/ref3.rs`。PLAN §6.2):
  - Ref-1 の分け方と同じ属性を持つ (`export_ref1` をそのまま使い、クランプ (`ref3.*`) と線形ブロック x を足す)。分けた形は
    `Ref3Split.simulate` (float64 の逐次) で Ref3Model と 1e-9 で一致させる。先頭は Ref-1 と同じくフレームの境目 + LATENCY。
  - bf はタイミングのビット 3 つ (値 bf、立ち上がりの印 bfr、立ち下がりの印 bff)。DigitalGpu の bgate は使わない (`static` は bgate がなくてよい)。
  - クランプ: V_{k+1} = (1 − E_p) V_k + R_k。DAC のロジックの RC は遅れ 2 までのタップに畳む (`clamp_tail` を確かめる)。GPU では写像
    (E, R) の合成を 2 段で走査する (ビットのカーネルに融合した 256 サンプルの合成 CA → `ref3.cl2` (1 ワークグループ) → `ref3.cl3`)。
    写像の式 (`cl_map`) と `Ref3Split.clamp_maps` をそろえる。VXB の行 HV + j が V_x[K + j + 1]。
  - 線形ブロック x (V_x → a の出力 [s_u, s_v, q0, q1, r] に足す、`x.acc` = 1、行列積だけ)。a の出力の最初の履歴 (ya_hist) には
    x の分 (`ya_extra`) を足す。V_x が OUT の F 群や直達に効く回路にしたら、分け方を直す (`Ref3Split` が止める)。
  - 変調器の表は 2 組 (`ref1.uv` = 2、表の位相の並び 2P の後ろが V)。U と V の表の格子 (lo・step・NS・J) は同じにする。
  - モード C (`export_ref3(reduce=…)`): a・b・n・変調器の表は Ref-1 と同じ関数 (`ref1_reduced` の b の範囲は U・V の両方、
    `_fac_bound` は bf・bfr・bff を 1 サンプルで変わる信号とし、`Ref3Split.fac_extra` (V_x の分) を足す)。x は
    `Ref3Split.x_reduced` (y = G(1) V_k + ΔV で駆動される系、ΔV の上限は `vx_bounds` = 全面白の絵の周期定常) で、系の入力は
    ΔV_{k+1} の 3 本 (遅れ 0)。V_k の分は直達だけなので行列積の窓に入れない: チャンクの先頭の V から `x.dirc` = G(1) を
    gemm_y の累積の初期値として足し (`linear::DirEpi`)、チャンクの中の変化はテプリッツの遅れ 1 以上に G(1) として畳む
    (`linear_block(cum=…)`)。cl3 が ΔV と、VXB の ΔV の面の後ろ (`LinearBlock::dir_off`) に x のチャンクの先頭の V_x を書く。
    V_{k+1} と V_k を別のタップのまま縮めると float32 の丸めが遅いモードに溜まる (7e-6 V)。クランプの R の係数が負になる
    回路にしたら、`vx_bounds` の単調性の議論が崩れる (止める)。x を出力の組 (q0・q1・r は輝度の向きの 1 本だけで駆動される) で
    2 つのブロックに分ける形は、実機で重くなった (PLAN §9)。
- モード L (`circuit/ref3_light.py` の `build_light3` → `export.export_ref3_light` → `light.rs` + `native/runtime/src/ref3l.rs`。PLAN §4.3):
  - y = Ref-1 の軽い版 (`ref1_light.pixel_model`。V_x は灰色の絵の周期定常 vxg に止める、`_Lin3`) + δV = V_x − vxg の分。
    `Light3Model.base` が Ref-1 の `LightModel` (`export_ref1_light` をそのまま使う)。分けた形は `simulate_light3` (float64)。
  - δV は厳密 (`clamp_dev`: パターンは bf とその前の値、δR は画素のコードの基準からの偏差の表 CT)。クランプの係数は
    `ClampModel.taps` (Ref3Split と共通)。WGSL の写像は `ref3::map_src` の偏差の形 (`dev`、基準の分 rref を引く)。
  - δV → y は 8 サンプルを 1 行にまとめた系 (`dv_lifted`) を e = ΔδV で駆動する形 (`dv_esystem`) にし、行の中で δV を直線と
    みなして入力を行の差 Δ 3 本にした系 (`dv_rowsystem`、G は `dirc`・`cum`) を縮めた xl (`tol` 既定 1e-6、チャンク 13 行)。
    直線とみなすのは忠実さを変える近似 (上限 `bound_row` 5.3e-5 V、`l1_gain(fast=…)`)。float64 の参照は `simulate_light3(row=True)`。
    `dv_response`・`dv_lifted`・`dv_esystem`・`dv_rowsystem` (`row_linear` の δV で) は 1e-12 で一致させる。
  - 出力段の遅いモードは実 1 個 + 複素の組なので ds は奇数 (既定 11)。直流から始めると最初の数フレームは線形化の誤差
    (出力の結合コンデンサの過渡) で大きくずれる。全体の鎖との比較は灰色の周期定常から (`test_ref3_light.py`) か 40 フレーム後。
  - ランタイム: `ref1l.out` の後に cl1 (1 スレッド 4 サンプル、`CL_P`。CA と、行の終わりまでの合成 RP を書く) → cl2
    (`ref3::cl2_src`) → cl3 (1 スレッド 1 行。行の先頭の δV は前の行の終わりと同じ式にし、Δ の和をチャンクの先頭の δV の差に
    合わせる。1 − E を f32 で掛け重ねない) → xl (`program_words` で生成側の出力の語の位置に `acc`)。xl のチャンクの先頭の δV は
    4 要素の間隔 (`LinearBlock::dir_stride` = 4)。
  - 回路・線形化・クランプを変えたら、`test_ref3_light.py` と `test_native_rt.py` の `test_light3_*` で確かめる。

## fc85 の規約 (`circuit/fc85.py`。PLAN §6.3)

- fc85 のセッションの依頼の鎖。回路と定数は Ref-3 と同じで、デジタル部 (`Fc85Generator`)・ワンショット (`Fc85OneShot`)・
  クランプのエッジの位置だけが違う (`Fc85Model(Ref3Model)`。`Ref3Model` の `gen`・`_one_shot`・`_clamp_taus`・`carrier`・
  `_probe_section` を差し替える)。
- 格子は 8fsc。主クロック m は 4m/3 + 2 サンプル (原点は Ref-1 の qa と同じ相。変調器の表を Ref-3 と共用し、`carrier` が確かめる)。
  ドット d の出力は (6 + 4K + 16d)/3 サンプル + t_pd に変わる (区間内の位置は 3 通り)。エッジは 1/3 サンプルの整数で求め、
  同じ類の位置は同じ浮動小数点の値にする (`ClampModel.pattern_ids` が照合する)。
- `dot_phase` K は 0〜5 に直す (K と K + 6 は同じ)。コードはラスタ全体 (262, 342, 3) で、DAC は HSYNC (ドット 0〜25) か
  VSYNC (ライン 0〜2) の間だけ 0 (`dac_on`。表示 (DISP) の範囲は fc85 がコードの 0 で決める)。`quantize` は既定の表示の範囲
  (`pic_x`・`pic_y`) の画像をラスタに置く。論理信号の式を変えたら `Fc85Config.rev` を上げる (フレームのキャッシュのキー)。
- 複合同期は HSYNC XOR VSYNC (`sync_dots`)。`VideoTiming.pulses` に同期パルスをそのまま渡す (L0・受像機の較正用)。
  `VideoTiming` の時刻の原点はライン 0 のドット 0 (実際の出力はサンプル 2 + 4K/3 + t_pd/T。L0 と比べるときは同期でそろえる)。
- 受像機はトラップが既定 (228 fsc のラインでは理想受像機のくし形は使えない)。表示の窓は `Fc85Generator.receiver_config`
  (既定は fc85 の窓: ドット 22〜341、ライン 19〜258。`f_h` も fc85 のライン周波数にする)。
- 本番のランタイム (`runtime/fc85_rt.py` の `fc85_split` → `Ref3Split` → `export_ref3`。PLAN §6.3):
  - 区間内のエッジの位置は処理の先頭からのサンプルの番号 mod 16 (`edge_period`、`Ref3Split.edge_P`) で決まる。線形ブロック a は
    相ごとの入力の行列 (`TapSystem.Bph`・`Dph`、`lti.phased`。`b_at`・`d_at` で行 k の行列)、クランプは相 × 種類のパターン
    (`ClampModel.taps_phased`、ランタイムは表 CLC を引く `ref3::map_src_phased`)、F 群への論理入力の重みは相ごと (`ref1.wl_wp`)。
    相 0 は処理の先頭なので、フレームとチャンクの長さは 16 の倍数 (a のチャンクは `divisor_near(…, mult=16)`)。
  - 相で変わる系は行列積のブロックだけ (`linear_block` が漸化式を止める)。縮約・`chunk_matrices`・`_fac_bound_phased` は
    相ごとの形。`Ref3Split` の P = 1 の経路 (Ref-3) は前と同じ式にしておく。
  - 処理の区切りはライン 1 の中ほど (`block_start`、VSYNC の中で画素がない) + LATENCY。チャンクはフレーム 477,888 サンプルの約数。
  - 分けた形は `test_native_rt.py` の `test_fc85_split_matches_model` (Fc85Model と 1e-9)、本番は `test_fc85_native_matches_split`
    (float64 の逐次と)、表示の位置は `test_fc85_chain_display` で確かめる。
- モード L (`build_light3(Fc85Model)`。PLAN §6.3): 画素の並びは `Fc85Generator.light_layout` (`ref1_light.PixelLayout`: 3 ドット
  = 16 サンプルの組、応答は組の中の位置 3 種類、入力はラスタの番号、x < xm は DAC が 0)。基準の絵は `light_reference` (既定の表示が
  灰色、外は黒。外の画素の δv は tv − tv(0)、クランプの δR は rref を戻す: `Light3Model.pin`、語のビット 3)。フレームの先頭は
  `light_start` (VSYNC の中)。クランプの偏差は相 × 種類の 64 パターン (`ref3l.ph`、表 CLC の 4 つ目の vec4 に rref、
  `map_src_phased(…, Some(3))`)。並びの式は `light_sample_pixels` (デジタル部) と突き合わせる (`build_light3` が止める)。
  - ランタイムは並びが Ref-1 の形でないときだけ (`ref1.GRP`・`OFFS` など、`light::Layout`) 組を回すシェーダを作る。Ref-1・
    Ref-3 のモード L のシェーダの文字列は変えない (`Layout::general` が偽の経路)。組の並びの `ref1l.ends` は 1 スレッド = 1 チャンクの
    4 列 (和は vec4。1 スレッドで全部の列を回すと実機で 8 倍遅い。Ref-1 の形は 1 スレッド 1 チャンクのほうが速い。PLAN §6.3)。
  - クランプの期間 (ドット 29〜42) に黒でない画素があると、V_x が大きく動き (縁の色 4 で 0.27 V)、線形化の誤差が最大 6 IRE・
    実効値 1 IRE、行の中で δV を直線とみなす誤差が 0.3〜0.6 IRE 出る (表示の中だけなら 1.5 IRE・0.28 IRE と 1e-6 V。
    `test_fc85.py` の `test_light_close_to_full`・`test_light_row_linear_error`)。保証の外 (モード A でも表の範囲を外れうる)。
  - 確かめる試験: `test_fc85.py` の `test_light_*` (並び、δV の厳密さ、非線形の鎖との差)、`test_native_rt.py` の
    `test_fc85_light_*` (WGSL と float64、鎖の表示をモード A と)。

## 受像機・伝送路の規約 (`receiver/`、`channel.py`、`scenario.py`)

- 受像機は生成側の格子 (fs) の上で動き、自分の発振器 (H、V、VCXO) の位相を連続時間 (サンプル単位の実数) で持つ。信号の再標本化はしない。
  表示の画素は、走査の時刻で 3 次補間して取り出す。
- 表示の縦横の振幅 (行の間隔 `y_pos` と走査の位相 th) は設定のライン周波数で決める (`Receiver.P_v` = fs / f_h。バンドルの `rx.P_nom`・
  遅いパスの `p_nom` もこの値)。ループの定数 (H-AFC、PLL、較正) は規格の周期 `P_nom` のまま。規格と違うライン周波数の信号
  (fc85 の 228 fsc) は設定の `f_h` を合わせる (合わせないと 240p の行の偶奇がフィールドの途中で入れ替わる)。
- 時刻はすべて受像機の内部の番号 (入力のサンプル番号 + `COMP_LATENCY` = 3)。速いパス 2 の出力は、さらに `d_out` だけ遅れる。
- 受像機の線形回路は FOH (`ModalSystem.discretize_foh` → `FohFilter`) で離散化する。
  - 入力は帯域制限の信号とみなし、7 タップの補償 FIR (`foh_compensator`) を状態の駆動の前に通す (D 項は格子点の値そのもの)。
  - `FohFilter` は実係数の 2 次の IIR の並列和で回す (区分線形入力の厳密解と 1e-14 で一致)。
- 三段構成 (§4.1):
  1. 速いパス 1: 結合、同期の路、色の路 (バーストの比較用)。
  2. 遅いパス (`_slow_step`): 受像機のラインごとに 1 回。V 積分と V 発振、H-AFC、クランプ、バースト PLL・ACC・キラー。
  3. 速いパス 2: 輝度、色、検波、表示。
  - 遅いパスはライン単位の値 (時刻、位相、利得) だけを作る。速いパス 2 はそれを引くだけ (`CarrierTrack`、`_clamp_at`)。
- H-AFC は、窓の中に通常でない幅のパルス (等化パルス、垂直同期) があるラインで比較を止める (`afc_vgate`)。
- 調整値 (同期の路の遅延、表示の窓、輝度の遅延線、ACC の目標) は、受像機を作るときに標準の信号で較正する (工場での調整に当たる)。
  - くし形の輝度の遅延線は、群遅延ではなく fsc の位相を色の BPF にそろえる (群遅延で合わせると平坦な色に色の 24 % が残る)。
- グリッチの評価: L0 を `scenario.run_chain` で流し、物理の予測 (反射係数、RC の時定数、ループの静的誤差など) と比べる (`test_glitches.py`)。
- 伝送路の入力は生成側の 75 Ω 終端の電圧。ケーブルは反射の和を小数遅延の FIR で実装し、遅れは `Channel.latency` サンプル。

## 実時間ランタイムの規約 (`runtime/`、`backend/scan_triton.py`、`native/slowpath/`)

- 1 回の処理は生成側の 1 フレーム (固定長 n)。GPU の部分は CUDA Graph に取り込む:
  - 状態はその場で書き換える (`copy_`)。スカラ (サンプル番号など) はデバイスのテンソルで持つ。グラフの中で CPU と同期しない。
  - 最初の 1 回は通常の実行 (Triton のコンパイル、履歴の初期化) にし、2 回目から取り込む (`capture()`)。
  - `torch.compile` は使わない (Windows で止まり、動いても遅くなった。PLAN §9)。
- 鎖 (`ChainRuntime`): G1 (信号源 → 伝送路 → 受像機の段 1) → CPU (Rust の遅いパス + 段 2 の表) → G2 (段 2 + 表示)。
  - 段 2 は段 1 より `lag` サンプル遅れて進む。遅いパスが確定する前を読んだら `late` を数える (0 であること)。
  - 段 2 の表は float64 の 1 本の配列 (`receiver_rt.py` / `rx_kernels.py` の冒頭に並び)。時刻は昇順で、後ろは +inf で埋める。
- `ReceiverRuntime` は NumPy 版の `Receiver` を継承する。回路・較正・定数は共有し、GPU 版は同じフィルタを FOH のタップ系 (`lti.foh_system`) にする。
  受像機の式を変えたら、`Receiver._slow_step` と `native/slowpath/src/lib.rs` の両方を直す (`slowpath.py` の PARAMS / RECORD の順番も)。
  段 2 や表示の式を変えたら、軽い受像機 (`receiver/light.py` の `LightReceiver`) と `receiver.rs` の dec = 2 の形もそろえる。
- 線形部 (`ChunkedLinear`、`StreamLti`):
  - `scan="auto"` (CUDA の float32) は、チャンクをまたぐ伝搬をモーダル形でスキャンする (`DiagScan`)。遅いモード (|λ|^{J·L} ≥ 1e-10) だけ走らせ、
    それより速いモードは射影で前の J チャンクの寄与だけを持つ (J = 1〜`max_terms`、低ランクの群をスキャンの「写す列」で)。
    固有ベクトルの条件が悪ければ Kogge–Stone に戻す。
  - 累乗は float64 で作って 1 回だけ丸める。float32 で累乗を掛け重ねない (誤差がべき数に比例して増える。同期の先端の保持は対数の領域で結合する)。
  - 遅れたタップ (lag ≤ チャンク長) があれば、信号の列の前に H 行 (最大の遅れ) の履歴を足した窓で読む (`taps`)。
    窓の積はチャンクの行と履歴の行の 2 つに分ける (コピーしない)。入力の前処理の FIR・遅延は `lti.fold_fir` でタップに畳み込む。
  - 信号を作るカーネルは `StreamLti.inbuf` に直接書き、`step()` (引数なし) で流す。
  - Triton の `%` は負の数に負の余りを返す (C と同じ)。リングの位置は負なら cap を足す (起動直後はサンプル番号が負)。
- `Ref1Gpu`: 出力は 2 サンプル遅れ (`LATENCY`)。n は生成側のフレームとチャンク長 (既定 35) の倍数。
  lti_a の |λ| = 0.645 の縮退に近い極の組は、チャンク 35 では中間のモード (J = 2) として扱う。
- 雑音の乱数は Triton の Philox (絶対サンプル番号とシード)。NumPy 版とは乱数列が違う (統計は同じ)。
- 本番の実装は Rust + wgpu (WGSL)。float64 を使わない形 (ライン基準の相対時刻) に直して移す (PLAN §4.3)。

## 本番ランタイムの規約 (`native/runtime/`、`runtime/export.py`、`runtime/native_rt.py`)

- Python がオフラインの係数・表・初期状態をバンドル (`manifest.json` + `data.bin`) に書き、Rust が読む (`export_chain`)。
  受像機・伝送路・Ref-1 の式や較正を変えたら、書き出し (`export_*`) と WGSL の生成 (`receiver.rs`、`channel.rs`、`ref1.rs`) の両方を直す。
- WGSL は Rust の文字列で定数を焼き込んで生成する。シェーダの中では float64 を使わない:
  - 段 2 の表の時刻は S2 (段 2 の先頭) からの相対値 (整数部 + f32 の小数部)。位相は u32 の固定小数点の周期 (wrap で足す)。
- 起動の列は `Program` (計算パスは 1 つ)。Vulkan では最初の `run` で 1 本のコマンドバッファに記録し (`Baked`)、毎回それを送る
  (下の「Vulkan を直接使う経路」)。ほかのバックエンドは毎フレーム wgpu で記録し直して送る。
  - 同じバッファの中の履歴の写しは `copy_within` / `prog.defer` で集め、最後に `prog.finish(gpu, pipes)` で 1 起動にまとめる
    (`finish` を呼ばずに `encode` すると assert で止まる)。
  - 自動レイアウトはシェーダで使わない束縛を落とす。条件で使わない束縛は `_ = &X;` で残す。1 次元の起動は 65535 グループまで。
  - フレームをまたぐ小さな状態 (同期分離など) は、フレームの偶奇で二重にする (読む側と書く側を分ける)。
- 起動の数を増やさない (GPU の時間。wgpu の経路では CPU の記録も 1 起動 4〜5 µs、送信は 1 回 40〜50 µs)。新しい処理は前後のカーネルに融合する。
- Vulkan を直接使う経路 (`vk.rs`。`Gpu::new` で既定。`CSRT_VK=0`、`checked`、窓のアプリ (`Gpu::from_adapter`) は wgpu。PLAN §4.3):
  - wgpu が作ったデバイス・キュー・バッファの生のハンドルを借り、パイプラインと記述子セットは自前で作る。SPIR-V は wgpu-hal と
    同じ naga の設定 (範囲検査なし、束縛は使うものを順に詰めた番号) で作り、wgpu の経路と表示がビット単位で同じ
    (`test_native_chain_vk_matches_wgpu`)。wgpu を上げたら wgpu-hal の `naga_options`・`compile_stage`・`create_pipeline_layout` と見比べる。
  - `Program` の操作は `dispatch`・`copy`・`append` で足す (記録したコマンドバッファを捨てる)。`ops` を直接いじらない。
  - 書き込み (`Gpu::write`) はステージングの区画に写してコピー (区画とコピーの並びが前と同じなら、コピーのコマンドバッファも使い回す)。
    読み戻し用のバッファ (`Gpu::readback`) は作ったときから map したまま。`Gpu::map_wait_sub`・`Gpu::unmap` を使う (直接 `unmap` しない)。
  - バッファは作るときに 0 を書く (wgpu の遅延の 0 初期化が効かない)。wgpu で送るとき (`Gpu::read`) は `Direct::quiesce` のロックを持つ。
  - 束縛はバッファと読むだけのテクスチャ (SAMPLED_IMAGE)。テクスチャは `Gpu::table_tex` が作るときに wgpu の起動 1 回で
    SHADER_READ_ONLY_OPTIMAL にし、記述子はその配置で読む (後から書くテクスチャは作らない。バリアに入れていない)。
  - 同期: 記録の先頭と最後に全体のバリア。中は、前のバリアの後に書いたバッファを読む・書く、または読んだバッファを書く操作の前だけ。
    書き込みのコピーは、同じ送信の中で前のコピーと書く範囲が重なるときだけ間にバリア。変えたら検証レイヤーの同期の検証で確かめる。
- 雑音は WGSL の Philox4x32-10 で、Triton の `tl.randn` と同じ列 (CUDA 版と一致する。シードは [0, 2^31))。
- エミュレータ向けは `csrt_chain_*` の C ABI。`submit` (パイプライン、表示は 1 フレーム遅れる) の後で `step` を使うときは `flush` する。
  - `submit` は 1 フレームの GPU の仕事を鎖の中の作業のスレッド (`chain.rs` の `Worker`、`Back::frame`) に渡すだけ。GPU の側
    (受像機・伝送路・G1/G2 のプログラム) は `Back` (Arc<Mutex>) にまとめ、呼び出し側が触るのは作業がないとき (`next_job`・`with_rx`)。
    `CSRT_WORKER=0` でスレッドを使わない (submit の中でこのフレームの G1 と前のフレームの後半)。
    作業のスレッドは Android・Linux で大きいコアに載せる (`pin_big_cores`: 最大クロックが一番低い群を除く。小さいコアでは
    G1 と G2 の間の遅いパスが 5 倍遅い。`CSRT_WORKER_BIG=0` で外す)。
  - G1 を 1 フレーム先に送る (PLAN §4.3): `submit(N)` は N を渡してから N − 1 を待ち、作業のスレッドは N − 1 の G1 の完了の
    前後に N が来ていれば G1(N) を先に送る (G1(N − 1) → G1(N) → G2(N − 1)。携帯機の調速器がクロックを上げるため)。
    遅いパスへの読み戻し (`rb_hc`・`rb_e`) と G1 のプログラムはブロックの偶奇で 2 つ、`Receiver::begin` は G1 用の番号 `kg` を
    進める。条件は B1 の cap ≥ 2n + lag (`Receiver::lookahead`)。`submit` で `Back` のロックを取らない (作業のスレッドが前の
    フレームの間ずっと持っていて、先に送れなくなる)。先に送った数は情報の `ahead`、`CSRT_LOOKAHEAD=0` で使わない。
    G1 と G2 で同じバッファを使うものを足すときは、G1(N) が G2(N − 1) より先に走っても壊れないかを確かめる
    (`test_chain_lookahead_matches_step` が、間を空けずに submit を続けた表示を同期と比べる)。
  - 画素とパレットは `set_pixels` で詰めて持ち (`Pixels::pack`)、次の仕事の最初に GPU に書く (`upload`)。送った後の G1 の pending writes に
    次のフレームの画素が混ざらないように、呼び出し側から GPU に直接書かない。
  - パイプラインの深さ D (`set_depth`・`csrt_chain_set_depth`、1 か 2、既定 1。PLAN §4.3): `submit(N)` は N − D を待つ
    (`in_flight` は古い順の列)。表示は N − D + 1 まで (`Disp::limit`)。D = 2 はちょうどそのブロックで、作業のスレッドが
    済ませていなければ読むときに待つ (`Disp::target`、作業のスレッドがブロックごとに `finished` を進めて `Condvar` で知らせる)。
    D = 1 は待たずに済ませた最新 (前と同じ)。作業のスレッドを使わないときは 1。重い機械 (実機の Ref-3 のモード C) 向けで、
    表示が 1 フレーム遅れる。情報の `depth`・`shown`、`csrt_bench --depth`、`runtime --native --depth`。
    表示を読む順は D = 1 は submit の後、D = 2 は submit の前 (`compositesim_rt.h`。D = 1 で先に読むと、作業のスレッドが
    遅れたとき 2 つ前のフレームになる)。例 (`emu_demo.c`)・`csrt_bench`・CLI もこの順。
  - 表示の読み戻し用のバッファは 3 枚 (ブロックの番号 mod 3 = `NB`、深さの上限 + 1)。作業のスレッドが G2 の完了を待って map し、
    次にそこへ写す G2 の前に unmap する (`Back::release`。G2 を流す経路 (`second_half`、`profile`) は必ず通す)。`read_rgba` は
    map 済みなら写すだけ、`map_rgba` は先頭のポインタを返す (次の submit・step まで有効)。状態 (`Disp`: バッファごとのブロックの
    番号と G2 の送信、map 済みか) は共有する。G1 の偶奇 (`slot`) と表示のバッファの番号 (frame mod 3) は別。
  - C ABI を変えたら、`include/compositesim_rt.h`、`native_rt.py` の argtypes、`examples/emu_demo.c` をそろえる
    (`test_c_header_demo` が gcc でビルドして ctypes と突き合わせる)。
  - 版 (PLAN §4.3): 今ある関数の引数・戻り値・意味・定数を変えたら C ABI の版を上げる (`CSRT_ABI_VERSION`・`lib.rs` の
    `ABI_VERSION`・`native_rt.ABI_VERSION`。関数を足すだけなら上げない)。前の版のランタイムとバンドルの組が読めなくなる
    (読み違える) 書き出し・読み込みの変更ではバンドルの版を上げる (`export.BUNDLE_FORMAT`・`bundle.rs` の `FORMAT`。版のない
    バンドルは 1)。バンドルに書く版はその項目を書いたときだけ上げる (`BundleWriter.need`。版 2 は広い DAC の画素と `ch.rt`、
    ほかは 1 のまま)。ランタイムは自分の版以下を読む。`test_versions` が 3 つの値の一致と、新しい版のバンドルを止めることを確かめる。
  - 画素は `set_pixels` (RGBA8 / DAC のコード u16 / パレット番号 u8)。GPU の `ref1.bits` が DAC のコード → 論理出力のビットにする
    (画素のビットは論理信号の並びで連続 (`ref1.pix_shift` から r0..rB−1, g…, b…) を前提とし、`export_ref1` が確かめる)。
  - 表示は描画のカーネル (`rx.render`) が描いた行の YUV と RGBA8 を書き、G2 の最後で RGBA8 を読み戻し用のバッファに写す。
    `read_rgba` は最後の G2 の送信 (`g2_sub`) だけを待つ。G2 と G1 は別の送信にする。
- リンク (「送信だけ」のモード): 送り手は C だけ (`native/link/csrt_link.{h,c}`、エミュレータの機械に GPU も Rust も要らない)、
  受け手は `native/runtime/src/link.rs` (通信の形式の説明もここ) と `native/tv` (窓のアプリ、ランタイムを rlib で使う)。
  - 通信の形式を変えたら、`link.rs`、`csrt_link.c`、`emu_send.c` をそろえ、版 (`VERSION`) を上げる
    (`test_link_tv_matches_local` が C の送り手 → `csrt_tv --headless` とローカルの鎖をビット単位で突き合わせる)。
  - 送り手の RGBA8 → DAC のコードは、GPU の `ref1.bits` と同じ式 ((v·2top + 255) / 510)。
  - 画素の形式の定数 (`CSRT_PIX_*`) は 2 つのヘッダで共通 (`CSRT_PIX_DEFINED` で 1 回だけ定義する)。
  - 切れ目は映像チップの出力 (画素)。波形を送る形にはしない (帯域と、生成回路の重さがエミュ機に残るため。PLAN §4.3)。
- 線形ブロック a の窓は画素の種類ごとのスロット (`export.window_plan`、`linear_block(typed=…)`、`TypedSpec`、PLAN §4.3):
  - 窓に通すのは画素のビットだけ。チャンクの種類 (窓の中で画素の番号が変わりうる行の組) ごとにスロットを作る。
  - 論理信号は窓の模様ごとの表 YT・BT で足す。チャンク 0 の履歴の行だけは語から足す (HYT・HBT。最初のフレームの b0 は周期の値と違う)。
  - gemm_k はタイル 60 チャンク (`export.TYPED_R`) の中で 4 行の組ごとに種類をそろえる。局所のスキャンはワークグループのメモリで行う。
  - gemm_y は行を種類ごとに並べる。行・種類・模様の表は 1 本の u32 のバッファ (TQ) にまとめる。
  - 組めなければ、2 サンプルの組のスロット (`hold=(P, φ)`、`{blk}.hold_p`・`hold_c0`、`GemmSpec::hold`) を使う。
    チャンク長は偶数 (`export.NATIVE_CHUNK_A` = 20)。
- 起動の並び全体の時間: 環境変数 `CSRT_PROFILE_SPAN=1` で、Vulkan の `profile` が本番と同じバリアで記録し、全体の時間を 1 つ
  (`(span)`) だけ返す。CLI の GPU の計 (起動ごとに測った和) は、起動の間の待ちと読み戻し用のバッファへのコピーを含まない
  (3090 Ti の Ref-3 モード C で G1 0.78 → 0.95 ms、G2 0.13 → 0.21 ms。PLAN §9)。並びを変える (バリアを減らす) 効果はこちらで見る。
- GPU の時間はバッファの配置で揺れる (出力段の F 群が ±10 %)。カーネルの変更の効果は、使わないバッファを足して配置を変えた
  何通りかで比べる (環境変数 `CSRT_PAD=ラベル=バイト数,…` で、そのラベルのバッファの前に足す。PLAN §9)。
- 線形ブロックは 2 通り (`export.linear_block` が選ぶ。`linear.rs`):
  - 行列積 (gemm_k → scan_fix → gemm_y): 窓 · Kc、テプリッツ Tw。
    ワークグループのメモリには vec4 を丸ごと書く (`GemmSpec::bvec`。Adreno では vec4 の成分を選んで書くと遅く、モード C の
    a.gemm_k が 5 倍遅かった)。B は列を 4 本ずつ詰めた写し (`KCV`・`TPV`、余りの列は 0) から vec4 で読み、f32 の A は
    4 行の組を vec4 で、ビットの窓は 4 行の語を vec4<u32> で置いて内側のループでビットを取り出す。ビット単位で同じ
    (`CSRT_GEMM_BV=0` で前の形)。
  - 出力に足す形 (`{name}.acc`、`GemmSpec::acc`): gemm_y が C + 積を書く (Ref-3 の x を a の出力に足す。行列積のブロックだけ)。
  - チャンクの先頭の直達の入力 (`{name}.dirc` = G (p × nd)、`GemmSpec::dir`・`DirEpi`): 出力に G · (チャンク s の入力) を足す。
    gemm_y が累積のレジスタの初期値にしてから K のループを回す (後処理で足すとレジスタが増えて、実機で 0.34 ms 重かった)。
    入力は入力のバッファの要素 `dir_off` (持ち主が決める) からチャンクごとに nd 本 (間隔 `dir_stride`、0 なら nd)。履歴のない f32 の入力の行列積のブロックだけ。
    チャンクの中の変化は書き出しでテプリッツに畳む (`linear_block(cum=…)`)。前の版のサンプルごとの `{name}.dir` は読まない。
  - gemm_k の後処理の局所のスキャンは、1 ワークグループ = 1 タイル (BM 64) ならワークグループのメモリで回す (`scan_sm`。DRAM の
    w の上で 64 行を逐次に読み書きするより速い。実機の Ref-3 の x.gemm_k 0.71 → 0.55 ms、ビット単位で同じ。`CSRT_SCAN_SM=0` で前の形)。
  - 漸化式 (rec_k → scan_fix → rec_free): 状態 ≤ `REC_MAX_D` (9) のとき。係数 (rA・rB・rC・rD・rX0) をシェーダに焼き込み、
    チャンクの中はゼロ状態から回す。チャンクの先頭の状態による分は w · Pc (float64 で作った表) で足す (大きな状態から float32 で回さない)。
    入力の行がチャンクの先頭で 16 B にそろうと (履歴 × 語数と L × 語数が 4 の倍数) rec_k は入力を vec4 で読む。そのため縮めた b は
    チャンク 56 (`export.NATIVE_CHUNK_B`)、受像機の r1・rd はチャンク 20 (`NATIVE_CHUNK_RX`) で履歴を 8 行にそろえる (`_pad_hist`)。
  - 漸化式のカーネルの内側のループは、rec_k が U ≤ 8 行、rec_out が U ≤ 4 行 (L の約数。`CSRT_REC_U` で上限を全部に。Adreno で
    U = L は遅く、rec_out は U 7 でも遅い。モード C の b.rec_k (L 56) は U 8 で 2 割速い。PLAN §9)。
  - 入力の語数が出力の数の半分以下 (受像機の r1) なら、出力を 1 回だけ書く (rec_k → scan_fix → rec_out。rec_k は終端の値だけ、
    rec_out が漸化式を回し直して w · Pc を足して書く。足す順は rec_free と同じでビット単位で同じ。調整用に `CSRT_REC_SINGLE`)。
    rec_out は Pc を (行、出力) ごとに列を vec4 に詰めた表 (`LinearBlock::pcv`) から読む (ビット単位で同じ。`CSRT_REC_PCV=0` でスカラー)。
  - ビット入力の漸化式は、同じ遅れの続いたビットの係数の列 [B; D] が 2 の累乗の比 (DAC のコードの重み) なら、読み込むときに
    1 つのタップにまとめる (`merge_bit_taps`。値 = (語 >> sig) & (2^w − 1)、Ref-2 の a は 40 → 8 タップ)。まとめるのは、ずれが
    組の列の最大の 1e-9 以下のときだけ。式は同じだが足す順が変わり、表示は前と f32 の丸めの分だけ違う (`CSRT_REC_MERGE=0` でまとめない)。
  - rec_free は倍率をかけてリングの面に書ける (`RingOut`、`program_ring`。受像機の rd → 表示のリング B2)。
- 受像機 (`receiver.rs`) の DRAM の読み書きを減らす形 (PLAN §9。カーネルを変えたら、モード A・C・L で表示が前とビット単位で同じかを見る):
  - 同期分離: sync1 が vin を詰めて書き (VB)、sync2・sync3 が読む。sync3 はしきい値を sync2 と同じ式 (`SYNC_M`) で作り直す
    (THR はブロックの最後のサンプルの値だけ)。
  - 段 1 → 段 2 のリング B1 は hp だけ。副搬送波の位相とキラーの利得は stage2_mid が表から作る (lookup は r2 の入力だけ書く)。
  - 遅いパスへの読み戻し (HC) は面ごと (hp の面と c の面、それぞれ hh + n)。遅いパス (`native/slowpath`) は信号を `Signal`
    (面ごとか交互、`sp_run_f32` の stride とオフセット) で読み、次のラインの窓を先読みする。VCXO の位相 φ は 2π で畳んで記録する。
  - 表示のリング B2 は面ごと (Y・U・V に cap ずつ)。輝度は stage2_mid がリングの位置 i + ny に、色は rd の rec_free が倍率 S をかけて書く。
- 軽い受像機 (`LightReceiver`、`export_receiver(light_rx=True)`、バンドルの `rx.dec` = 2。PLAN §4.3):
  - 段 2 の行 m = 内部の番号 S2 + 2m。r2 は 2 サンプルを 1 行にまとめた系 (`lti.lift2`、入力は 8fsc の並びのまま 1 行 2 語)。
    出力は [輝度 (相 `phy`)、色 (相 0)] (くし形で phy = 1 なら [色 (相 1)] を足して 3 つ)。
  - くし形 (`comb2_*`、4fsc の 1H)・検波・LPF (2T で離散化) と表示のリング (cap / 2 行、位置は表の語 1) は 4fsc。
    `n_y` は 4fsc の行、`d_out` は補償の FIR の遅れ (2 倍) を足した値。
  - 表示: 輝度は 8fsc の 3 次補間 (奇数の点は半サンプルの補間 `rx.hb`、片側 `HB_HALF` = 8)、色は 4fsc の 3 次補間。
    描く行がそろう判定と `gone` は窓の分 (2·HB_HALF サンプル) を足す。
  - 元の受像機 (dec = 1) の表示は前とビット単位で同じ (段 2 のくし形は `comb2_*`。前の版のバンドルは段 1 の値を使う)。
- 縮約 (モード C、`export.ref1_reduced`、`lti.reduce_balanced`): 平衡化 + 特異摂動 (直流は元と同じ)。入力の重みは実行時に取りうる範囲の上限。
  遅いモード (|λ| > 0.99) は分けて平衡化する (まとめると数値の誤差が上限を超える)。縮めるのはオフラインだけで、ランタイムのコードは同じ。
- 変調器の表は、項 (チャンネル t、成分 j: F か H_j) を u32 の枠に詰めた `ref1.mod_pk` と枠の並び `ref1.mod_slots`
  (`export.mod_terms`・`mod_pack`、Rust の `ModSlot`)。枠は f32 の項 1 つか、16 ビットの固定小数点の項 2 つ (刻み 2^e)。
  - モード C では項ごとに f32 / 16 ビット / 落とすを選ぶ (F は落とさない)。誤差の上限は、下流への L1 ノルム × (係数の最大、
    または刻みの半分) × 差の上限 (`_fac_bound`、画素は 6 サンプル一定) で、和が TOL 以下。モード A は全部 f32。
  - 16 ビットの語 qq は bitcast<f32>(qq | 0x4b000000) と fma で厳密に戻す (`mod_unpack` が同じ式)。
  - 1 セルの vec4 の数は 4 の倍数にしない (バンクの衝突で遅くなる。詰め物を 1 個足す)。
  - 表を引くカーネル (変調器・出力段の F 群) の時間は絵柄で変わる (雑音が最悪)。速さは最悪の絵柄でも見る (PLAN §9)。
- 出力段の F 群 (`ref1.out`、1 スレッド = 1 区間) は、ワークグループの区間の次の B 行の入出力をワークグループのメモリにまとめて
  読み書きする (スレッドごとに離れた行を読むと遅い)。本番の区間は 28 (`export.NATIVE_OUT_SEG`)、W は n を融合するとき 32・
  しないとき 16、B は融合するとき 2・しないとき 8 (`CSRT_OUT_WG`・`CSRT_OUT_B`。融合の B 2 は Adreno で 4 割速く、PC はほぼ同じ。PLAN §9)。
  ただし Adreno (`Gpu::adreno`) で表が 1 MB を超える (Ref-1 の 3.9 MB) と、融合の B は 4 (実機のモード C で F 群 2 回 1.88 →
  1.43 ms。Ref-2 の 0.25 MB の表は B 2 が速く、3090 Ti は B 4 で遅い)。B と W を変えても結果はビット単位で同じ
  (`test_ref1_out_batch_rows_identical`)。ワークグループのメモリは 16 KB 以内 (wgpu の既定の下限)。
- 出力段の F 群の表は、`Gpu::tex_tables` (Qualcomm のアダプタで既定、`CSRT_TEX=0/1`) ならテクスチャ (rgba32float、幅 n1・
  高さ n0) から `textureLoad` で読む (Adreno ではバッファの読み出しが L1 に乗らず、テクスチャが 1.9 倍速い。3090 Ti では遅い。
  実機の F 群は Ref-2 で 1 割速く、表が 3.9 MB のモード C は変わらない。PLAN §9)。束縛はバッファ (TAB を抜く) の後ろ (`Program::dispatch_tex`)。表を引く式 (`tab_lookup`) はバッファと足す順を
  同じにする (`test_tex_tables_match_buffer` がビット単位で比べる)。情報の `tex`。
- 変調器 (ref1.mod) の表も、`Gpu::tex_tables` ならテクスチャ (rgba32uint、幅 NS·nv・高さ P·NS) から読む (`mod_tex`、
  `CSRT_TEX_MOD=0/1`。実機で 3.34 → 2.77 ms。読み出しの回数で律速されている。PLAN §9)。読む値と足す順はバッファと同じだが、
  シェーダが違うとドライバの式の縮約の選び方が変わり、ビット単位では一致しないことがある (3090 Ti のモード A で Y 1.5e-5 IRE。
  `test_mod_tex_matches_buffer` は f32 の丸めの許容で比べる)。
- 本番の F 群のウォームアップは 4 行 (`export.NATIVE_OUT_WARM`。CUDA 版の 8 行によらない)。誤差は 1 行で 1/300 以下に縮み、
  `test_out_warmup_converges` が全区間の先頭を float64 で流して押さえる。出力段の回路や表を変えたらこの試験で確かめる。
- 線形ブロック n の直達項は、書き出しで F 群の DvN0・DyN1 に畳み込む (n の出力は C x だけ)。n が漸化式のブロックで、チャンクが
  区間と同じなら (モード C の既定)、n を F 群のカーネルに融合する (`LinearBlock::rec_fuse`・`program_scan`、`Ref1::fused`)。
  N と qN の行は読み書きせず、F 群が区間の終端の値を書き、2 回目は qN = w[s] · Pc[j] + C x_j をその場で作る。固定点は 2 回のまま
  (1 回目を前のフレームから予測して 1 回で終える案は、結合コンデンサの過渡と場面の切り替わりで誤差が大きく、使わない。PLAN §9)。
- 生成側の軽い版 (モード L、`circuit/ref1_light.py` → `export.export_ref1_light` → `light.rs`。PLAN §4.3):
  - y = W0 (灰色の絵の周期定常、非線形の鎖そのもの) + Σ 画素の偏差 δv × 応答 h_φ (FIR、長さ Lf) + 遅いモード ds 個 (既定 10)。
    φ は画素の先頭の絶対サンプル番号 mod 8 の 4 種類。δv は DAC の値に比例 (チャンネル 3 本、`tv`)。
  - ランタイム (`light.rs`): `ref1l.ends` (チャンクの中の注入による終端の値 b) → 線形ブロック `lt` の `program_scan` (w[s]) →
    `ref1l.out` (W0 + 長さ Lf + L − 1 の HT + w[s] · Pc を、受像機・伝送路の入力に直接書く。`Generator::program_into`)。
    次のフレームの z0 は 2 フレーム目からの ends が書く。表 (HT・ET) は書き出しで float64 から作る。束縛は 8 つまで (TV は HTV・ETV の後ろ)。
    `lt` の rec_k・rec_free は使わない (ブロックは繰り上がりの表・Pc・MM・z0 のためだけ)。
  - 係数は `build_light(model, ds)` (キャッシュ `out/cache/ref1_light_*.pkl`。周期定常の参照は `ref1_light_ref_*.pkl` で、キーは依存する
    関数のソース)。偏差の駆動は `_Lin.deviation` (区間内のエッジの位置 τ は基準と偏差の両方の和にする。片方だけにすると、
    もう片方でだけ変わるビットのエッジが区間の先頭に動く)。
  - ランタイムは `Generator` (`ref1.rs`) がバンドルの `ref1.light` で Ref-1 と選ぶ。画素の入力 (`Pixels`・`code_src`) は共通で、C ABI は同じ。
  - 回路・表・線形化を変えたら、`test_ref1_light.py` (float64 の式・線形化した鎖・非線形の鎖) と `test_native_rt.py` の
    `test_light_*` (WGSL と float64、鎖の表示をモード A と) で確かめる。
- 広い DAC (`ref1_sim.wide_digital()`: `dot_div` 1、横 768 ドット、各色 8 ビット。PLAN §13):
  - 画素のコードが 16 ビットを超えるので、バンドルの `ref1.pix_raw` は u32 の語 (`ref1.pix_fmt` = 3、`export._write_pix_codes`)。
    C ABI の画素は `CSRT_PIX_CODE32` か RGBA8 (リンクでは送れない)。
  - ドットが 2 サンプルなので線形ブロック a の窓の種類は 1 つ。gemm_y は bk > 16 なら tm を半分にする (`gemm_y_shape`。
    ワークグループのメモリが 16 KB を超えた)。
  - モード L の遅いモードは実 1 個 + 複素の組 (ds は奇数、既定 11)。`_reference` は |λ| > 0.999 の数で周期定常を撃つ。
  - Ref-3: V_x からの直達 (Dvu・Dyu) は消去の丸めの残りだけ (`Ref3Split` は行列のほかの入力の最大に対して 1e-12 で見る)。
- 実行中に変えるパラメータ (`params.rs`、C ABI の `csrt_chain_set_param`・`get_param`・`param_info`。PLAN §13):
  - 名前と範囲は `params::DEFS` (`rx.*` 14 個、`ch.*` 7 個)。`Chain::set_param` が値を持ち、変わったら次のブロックの `Job.params`
    (全体の写し) にする。`Back::begin_block` が伝送路 (`Channel::set_params`、G1 の前) と受像機 (`Receiver::queue_params`、
    G1 用の番号 kg で並べ、遅いパスがそのブロックの前に `apply_params`) に当てる。G1 を先に送るパイプラインでも同期と同じ
    ブロックから効く (`test_params_pipeline_matches_step`)。
  - 遅いパスの定数は `RxCfg::tune` が `Receiver.__init__` と同じ式・同じ演算の順で作る (バンドルの値のままならビット単位で同じ。
    `test_params_identity`・`test_params_match_export`)。受像機の定数の式を変えたら `RxCfg::tune` もそろえる。
    `SlowPath::set_tune` はループの状態を保つ (H の自走の周期が変わると、今の周期を同じ周波数だけずらす。まだ 1 ラインも
    回していなければ初期の H の位相 (`h_phase0` · 周期) も作り直し、その設定で書き出したバンドルと同じになる)。
  - ピクチャ (色相・色の濃さ・コントラスト・明るさ) は描画のカーネルが表示の YUV に掛ける (段 2 の表の頭の語 2〜7、バンドルに
    焼き込んだ値からの差。`RxCfg::picture`。バンドルの値なら恒等で、表示はビット単位で同じ)。
  - 受像機の設定はバンドルの `rx.cfg.*` から読む。バンドルのスカラは serde_json の `float_roundtrip` で読む (既定の読み方は最後の
    桁が丸まり、作り直した定数がバンドルの値と 1 ulp ずれて表示が 1.5e-5 IRE 変わった)。
  - 伝送路を変えられるのは調整できる形で書いたバンドル (`export_chain(adjustable=True)`、`ch.rt` = 1) だけ。FIR はケーブルの
    項目から Rust (`params::Cable::fir`) が `channel.py` と同じ式 (反射の数、Kaiser の窓の sinc、和の順) で作り、履歴は
    `export.CHANNEL_RT_H` (2048)、遅れは 16 に固定。ケーブルの長さの上限は反射 max_echoes 個がすべて履歴に入る長さ
    (既定の 64 個で 110 m ほど)。ハムの高調波と雑音の種はシェーダに焼き込む。chx (クロストーク) はいつも書く。
    `channel.py` の式を変えたら `Cable::fir` もそろえる (`test_params_channel` が焼き込んだ形と表示で比べる)。
  - 受像機の回路の形 (Y/C 分離、帯域、結合の時定数、fsc の調整など) は変えられない (回路コンパイラと工場での調整が要る。バンドルを分ける)。
- OBS のフィルタ (`native/obs/src/compositesim-obs.c`、C。PLAN §13):
  - 描画のスレッドで video_tick ごとに 1 回: 元の映像を元の大きさで描く → 画面の比の設定で 4:3 に合わせ、映像チップの画素の大きさに
    OBS の area の効果で縮める (線形の光で平均、透明は黒に重ねる) → 読み戻しの面 (ふつうは前のフレームの面。低遅延は今の面) →
    `set_pixels` → `submit` (低遅延は `step`) → `map_rgba` をテクスチャに写して描く (opaque の効果)。
  - 480i (映像チップの行 = 表示の行) は、OBS が 50 fps 以上なら 2 フレームを第 1 (偶数の行)・第 2 フィールド (奇数の行) にして
    1 回渡す (表示は 2 フレームごとに更新)。50 fps 未満なら 1 フレームを両方に。
  - 鎖の読み込み (シェーダを作る) は別のスレッドで、その間は元の映像をそのまま出す。描画のスレッドが鎖を入れ替える。
  - プラグインの UI の範囲と既定は `PD` の表 (範囲は `params::DEFS` の中、既定は `ReceiverConfig`・`ChannelConfig` の既定)。
    パラメータの名前を変えたら `PD` と data/locale もそろえる。
  - `compositesim_rt.dll` はプラグインの DLL と同じ場所に置く (OBS の `os_dlopen` が DLL の場所から依存を探す)。
  - 外部からの操作 (OSC、UDP。PLAN §13.5): 受けた値はフィルタの設定に書く (`obs_source_update`)。受け手のスレッドは大域の
    ロック `g_osc` を持ったまま書き、`cs_destroy` は `osc_sync` で同じロックを取って外す。OSC の設定 (`osc`・`osc_port`・
    `osc_remote`) を OSC から変えられるようにしない (`cs_update` が `g_osc` を取る)。設定の名前を足したら `osc_message` と
    data/locale の `Osc.Help` の一覧もそろえる。
- 試験用の `native_rt.ref1_run(pixels=…)` で、Ref-1 の生成側にフレームごとの画素 (RGBA8) を渡せる。
- 480i の Ref-1 はフレームのサンプル数 mod 8 = 4 で、副搬送波と変調器の表の相が処理ごとに 4 進む。n mod P ≠ 0 のときだけ
  変調器のカーネルが処理の先頭の相 FP[0] を足す (Ref-2 と同じ `FramePhase`、相の法 8。束縛はバッファの最後)。タイミングの
  ビットは処理がフレームの倍数なので毎回同じ。モード L は 480i に対応しない (`build_light` で止める)。
- 生成側の表の範囲外の数 (`ref1.oor`、PLAN §4.3): 変調器と出力段 (固定点の最後の回) のカーネルが u32 の累計に足す (0 に戻さない)。
  G1 の最後に `Receiver::copy_oor` で `rb_e` の後ろへ写し、遅いパスが差を取る (`OutOfRange`)。情報の `oor_mod`・`oor_out`
  (最後のフレーム)・`*_total`。表を引く式や範囲 (`lo`・`inv`・`NS`・`n0`・`n1`) を変えたら、数える条件
  (u ∈ [1, NS − 2] の外) もそろえ、`test_ref1_out_of_range_counts` で確かめる。
- 検証: `tests/test_native_rt.py` で NumPy 版 (受像機・伝送路) と CUDA 版 (雑音、Ref-1 の鎖) と描いた行で比べる。
  許容は Y 1e-3 IRE、U / V 2e-4 IRE (伝送路は、横の傾きに比例する分を足す。縮めた鎖は縮約の上限 × 3 × 受像機の利得 5 を足す)。
- DX12 は FXC では行列積のシェーダのコンパイルに 14 分以上かかる。既定 (backend "") は Vulkan を先に探す。DX12 で使うなら DXC (`dxcompiler.dll`) にする (未検証)。

## 最優先の制約

- **CPU 負荷を最小にする**: CPU はゲーム側のエミュレーションに回したい。毎サンプルの重い処理は GPU で並列に行い、本質的に逐次的な処理 (受像機の PLL、AC 結合などの遅い状態) はライン単位 (262 ステップ/フィールド程度) の軽い計算に落とす。
- **重い計算はオフライン (コンパイル時) に寄せる**: 実行時は事前計算した係数・表を使う固定処理だけにする。実行時に Newton 反復や可変ステップ積分を持ち込まない。
- **精度は ngspice と突き合わせて保証する**: 回路の詳細度はブロックごとに、精度予算内で最も軽い表現を実測で選ぶ。

## アーキテクチャの柱

1. **回路コンパイラ**: ネットリストを解析し、ブロックごとに離散時間モデル (モーダル IIR / FIR / 表) にコンパイルする。実行時に SPICE は使わない。
2. **時間軸 = 主発振器の位相**: 生成側は fs = N·fsc (既定 8fsc) の固定格子とする。受像機は独自の発振器を持ち、生成側の格子とは非同期にする (その揺らぎがグリッチの源になる)。
3. **線形部**: MNA → 状態空間 → 行列指数による厳密離散化 (ZOH)。デジタルのエッジはサブサンプル精度で解析的に挿入する。
4. **非線形部**: DK 法で非線形ポートに縮約し、実行時は表や静的非線形 + 線形で表す。
5. **発振器**: 周期定常解 (PSS) + 位相マクロモデル (PPV)。
6. **実行時の三段構成**: 生成パス (GPU 並列) → 遅い状態パス (線レート逐次) → 受像パス (GPU 並列)。
   - 線形部は、チャンク化スキャン (`backend/chunked.py`) で厳密にセグメント並列にできる (近似なし)。
   - 非線形部のライン / セグメント単位の並列化は、ウォームアップを重ねて計算することで成り立たせる。
   - 書くコードは、シェーダへ移植しやすいように、ライン独立・固定長ループ・表引き中心の形を保つ。
7. **正しさの階層**:
   - 最上位の正解は ngspice。
   - その下に NumPy 参照実装を置く。
   - 高速バックエンド (PyTorch GPU プロトタイプ → 本番シェーダ) は参照実装との一致で検証する。
   - 新しいブロックやバックエンドを足したら、必ず上位と突き合わせる。

## 環境

- Windows 11
- Python 3.14 / NumPy 2.4 / SciPy 1.17
- PyTorch 2.11+cu128 (triton-windows)
- RTX 3090 Ti
- Rust 1.96
- uv 0.6
- JAX は Windows ネイティブで GPU が使えないため、GPU 処理は PyTorch で行う。
- ngspice 47 は `%LOCALAPPDATA%\Programs\ngspice\Spice64\bin\ngspice_con.exe` にあり、ユーザー PATH に追加済み。
  - バッチ実行: `ngspice_con -b file.cir`
  - 新しいシェルでは PATH が反映されている。PATH が古いシェルでも、`circuit/spice.py` の `find_ngspice()` が上の場所を探す。
  - 過渡解析の比較では reltol を 1e-7 までにする。1e-8 にすると LC フィルタで "timestep too small" で止まる。
  - 段差の入力は区分線形 (エッジ幅 0.1 ns) で渡し、モデル側も同じ区分線形入力の厳密解 (`ModalSystem.eval_pwl`) で比べる。

## 間違えやすい規格・回路定数

- **NTSC**
  - fsc = 315/88 MHz (3.579545… MHz)
  - fH = 2·fsc/455 (4fsc では 910 サンプル/ライン)
  - 規格では 525 ライン、59.94 field/s
- **ゲーム機の 240p**: 262 ライン/フィールドで半ラインなし。非標準の fsc/fH 比 (227.5 以外) もありうる。そのため、タイミングは規格の定数ではなく回路のカウンタから導く。
- **NTSC-J の信号レベル**: セットアップ 0 IRE (黒 = ブランキング = 0 mV)。白 = 100 IRE = 714 mV、同期先端 = −40 IRE = −286 mV。
- **バースト**: −(B−Y) 軸 (180°)、40 IRE p-p、9 周期程度。
