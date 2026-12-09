# CompositeSim

コンポジットビデオ信号 (NTSC-J) を出すゲーム機風の映像回路を、**回路として定義して**シミュレーションする。
色副搬送波の発振、タイミング生成、色差変調、Y/C/Sync の合成、出力段、伝送路、受像機までを回路の素子とその接続で書き、
オフラインで離散時間のモデル (モーダル IIR・表) にコンパイルして、エミュレータの中で実時間に回す。
アナログビデオのグリッチ (ゴースト、縦流れ、ジェイルバー、ハム、色の揺れなど) は、回路の振る舞いとして現れる。

## 特徴

- **回路コンパイラ**: ネットリスト → MNA → 状態空間 → 行列指数による厳密な離散化 (線形部)。非線形部 (トランジスタ、
  ダイオード、ギルバートセル) は DK 法で非線形ポートに縮約し、表にする。主発振器は周期定常解 + 位相マクロモデル。
  実行時に SPICE や Newton 法は使わない。
- **精度の保証**: 最上位の正解は ngspice。NumPy の参照実装 → GPU のプロトタイプ (PyTorch / Triton) → 本番のシェーダの順に、
  上位と突き合わせて試験する。
- **受像機と伝送路**: 同期分離、H-AFC、V 発振、クランプ、Y/C 分離 (トラップ / くし形)、バースト PLL、ACC、キラー、復調。
  受像機は自分の発振器を持ち、生成側とは非同期に動く。伝送路はケーブルの反射、雑音、ハム、クロストーク。
- **本番のランタイム** (`native/runtime`、Rust + wgpu): 鎖全体を GPU で回し、CPU は受像機の線レートの逐次処理
  (1 フィールド 262 ステップ程度) だけを受け持つ。Vulkan では記録したコマンドバッファを毎フレーム送る。
  エミュレータ向けの C ABI (`native/runtime/include/compositesim_rt.h`) で、毎フレームの画素を渡して表示を読む。
- **参照回路**: Ref-1 (教科書的な構成: 水晶発振、カウンタ、ギルバートセルの変調器、エミッタフォロワの出力段)、
  Ref-2 (デジタル位相選択型: 6fsc の両エッジで 12 相、DAC)、
  Ref-3 (エンコーダ IC 型: RGB の結合コンデンサとクランプ、同期からのワンショット、fsc の方形波と RC の移相器)。
- **動作モード**: 回路そのまま (A)、忠実さを保った縮約 (C)、灰色の絵のまわりで線形化した軽い版 (L)、
  画素だけを TCP で送って別の PC で鎖全体を回す「リンク」(`native/link` → `native/tv`)。
- **OBS のフィルタ** (`native/obs`): 既存の映像 (OBS のソース) に鎖をかける。生成側は DAC を広げた回路 (横 768 ドット・
  各色 8 ビット)、240p と 480i。画質、受像機のループ (H・V ホールド、色の PLL など)、伝送路 (雑音、ハム、ケーブルの反射) を
  スライダーで変えられる (C ABI の `csrt_chain_set_param`)。OSC で外からも操作できる。

## 性能の目安

- RTX 3090 Ti: GPU は 1 フィールドあたりモード C で 0.7 ms ほど、モード L で 0.24 ms。
  エミュレータのスレッドが止まるのは 1 フレーム 0.2 ms 以下。
- Snapdragon G3x Gen 2 (AYANEO Pocket S、Adreno): Ref-2、モード L、モード C が 59.94 Hz に間に合う。

計測の詳細は [`docs/PLAN.md`](docs/PLAN.md) の §9。

## 構成

| 場所 | 内容 |
|---|---|
| `compositesim/` | Python の参照実装: 回路コンパイラ (`circuit/`)、Ref-1 / Ref-2 / Ref-3、受像機 (`receiver/`)、伝送路、ランタイムのプロトタイプと書き出し (`runtime/`) |
| `native/runtime/` | 本番のランタイム (Rust + wgpu)。C ヘッダと組み込みの例 (`examples/emu_demo.c`)、計測 (`examples/bench.rs`) |
| `native/slowpath/` | 受像機の遅いパス (Rust)。Python のプロトタイプから使う |
| `native/link/` | リンクの送り手 (C だけ。エミュレータの機械に GPU も Rust も要らない) |
| `native/tv/` | リンクの受け手 (窓のアプリ) |
| `native/obs/` | OBS のフィルタ (C)、プリセットを作るスクリプト、GUI なしの確認用のホスト |
| `tests/` | pytest の試験 (ngspice との比較を含む) |
| `docs/PLAN.md` | 決定事項、根拠、ロードマップ、計測の記録 |

## 必要なもの

- Python 3.12 以上と NumPy、SciPy、Matplotlib、Pillow (試験は pytest)
- 任意:
  - ngspice: 参照との比較
  - PyTorch (CUDA) と Triton: GPU のプロトタイプ
  - Rust (stable): 本番のランタイム
  - gcc: C の例とリンクの送り手
- 本番のランタイムには Vulkan か DX12 の GPU。

開発は Windows 11 で行っている (Android の実機でも計測している)。

## 使い方

リポジトリ直下で実行する (Python はインストール不要。出力は `out/` に書く)。

```sh
# 理想エンコーダ → 理想受像機の往復 (画像、波形、ベクトルスコープ)
python -m compositesim roundtrip --pattern bars75 --timing 240p --yc comb --out out/bars75

# 信号源 → 伝送路 → 受像機を数フレーム流す (例: ケーブルの反射によるゴースト)
python -m compositesim receive --source ref1 --ch length=150 --ch r_source=37.5 --ch r_load=150

# 本番のランタイム (Rust + wgpu) で鎖全体を回し、時間を測る。--out/bundle にバンドルを書く
#   モード C は --reduce、モード L は --light、Ref-2・Ref-3 は --source ref2・ref3
python -m compositesim runtime --native --yc comb --reduce --out out/runtime

# 線形ブロックを ngspice と比べる
python -m compositesim golden
```

`native/runtime` は初回に cargo で自動ビルドされる。エミュレータへの組み込みは
`native/runtime/include/compositesim_rt.h` と `native/runtime/examples/emu_demo.c` を参照。
ほかのコマンドとオプションは [`CLAUDE.md`](CLAUDE.md) の「コマンド」に一覧がある。

### OBS のフィルタ (Windows)

OBS Studio 32 と Visual Studio Build Tools (C++)、Rust が要る。

```sh
python native/obs/make_bundles.py                                   # プリセット (240p、240p 軽い版、480i、240p エンコーダ IC)
powershell -ExecutionPolicy Bypass -File native/obs/build.ps1 -Install   # ビルドして %ProgramData%\obs-studio\plugins に入れる
```

OBS でソースを右クリック →「フィルタ」→ エフェクトフィルタの「コンポジット映像 (CompositeSim)」。表示は 2 フレーム遅れる
(「低遅延」で 0 にできるが、OBS の描画のスレッドが GPU を待つ)。音声の同期オフセットで合わせる。

設定の「外部からの操作を受ける (OSC)」を入れると、OSC (UDP、既定のポート 9000) で設定を変えられる:

```
/compositesim/hue 30.0              OSC を受けるすべてのフィルタの色相を 30°
/compositesim/ゲーム画面/noise 50   ソース (かフィルタ) の名前が「ゲーム画面」のものの雑音を 50 mV
/compositesim/v_free/norm 0.4       0〜1 をスライダーの範囲に直す
/compositesim/preset "480i"         回路を変える (読み込みの間は元の映像)
/compositesim/reset                 調整を元に戻す
```

項目の名前はプロパティの画面に一覧がある (設定の名前と同じ。OBS の WebSocket の `SetSourceFilterSettings` でも同じ名前で変えられる)。
ポートがほかのプログラムとぶつかって受けられないときは、同じ欄にそう出る (ポートを変えるか、そのプログラムを閉じれば 2 秒ほどで受け始める)。

## 試験

```sh
python -m pytest -q                    # 全体 (ngspice との比較を含めて 5 分ほど)
python -m pytest -q -m "not ngspice"   # ngspice との比較を除く
```

ngspice、CUDA、cargo、gcc がない環境では、それを使う試験は自動でスキップされる。

## 状態

版 1.0.0 (2026-12-02、タグ `v1.0.0`)。Phase 1〜6 (規格・回路コンパイラ・非線形・発振器・受像機と伝送路・実時間ランタイム) は完了。Phase 7 は、
エミュレータ組み込み API、Ref-2、Ref-3、動作モード (C・L・リンク)、携帯機での計測まで済んだ。
研究枠と FPGA + ADC による校正は未着手。詳細は [`docs/PLAN.md`](docs/PLAN.md)。

C ABI (`CSRT_ABI_VERSION`、`csrt_abi_version()`) とバンドル (`manifest.json` の `format`) には版の番号があり、
組み違えると最初に止まる。

### 既知の制約

主なもの (全部と数字は [`docs/PLAN.md`](docs/PLAN.md) の §12):

- 受像機の定数は教科書的な値で、実機のテレビとは突き合わせていない。生成回路も特定の機種のものではない。
- 計測した GPU は RTX 3090 Ti と Adreno (Snapdragon G3x Gen 2) だけ。内蔵 GPU、Linux・macOS、Metal、DX12 (DXC) は未確認。
- モード L は生成側の非線形 (DG・DP など) を表さず (回路のままの鎖と PSNR 41〜56 dB)、480i に対応しない。
- タイミングと受像機の回路の形 (Y/C 分離、帯域) はバンドルを書くときに決まる。画質・受像機のループ・伝送路 (調整できる形の
  バンドル) は実行中に変えられる。フレームごとにタイミングが変わる本体は扱えない。
- OBS のフィルタは Windows (OBS 32.2.2、Vulkan の GPU) の SDR の映像でだけ確かめた。HDR の映像は SDR の面に描いてから
  通す (OBS の変換に任せる。確かめていない)。
- 表示は 1 フレーム遅れる (パイプラインの深さ 2 なら 2 フレーム)。表示の物理 (CRT の蛍光体など) は扱わない。

## ライセンス

[MIT](LICENSE)
