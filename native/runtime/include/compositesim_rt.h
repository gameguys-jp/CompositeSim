/*
 * compositesim_rt.h — CompositeSim の本番ランタイム (Rust + wgpu、native/runtime) の C ABI。
 *
 * 1 つの「鎖」は、信号源 (Ref-1 の回路、またはホストが渡すコンポジット信号) → 伝送路 → 受像機 → 表示。
 * 係数・表はバンドル (manifest.json + data.bin) から読む。バンドルは Python で書き出す
 * (compositesim.runtime.export.export_chain)。1 回の処理は生成側の 1 フレーム (240p なら 1 フィールド、262 ライン)。
 *
 * エミュレータの 1 フレームの流れ (Ref-1 の回路のとき。パイプラインの深さ 1 = 既定):
 *
 *     csrt_chain_set_pixels(c, framebuffer, ...);   // 映像チップの出力 (写して持つ。変えなければ前のまま)
 *     csrt_chain_submit(c, NULL, 0, err, len);      // このフレームを作業のスレッドに渡し、前のフレームが済むのを待つ
 *     csrt_chain_read_rgba(c, out, n, 0, 2, ...);   // 表示 (前のフレームのもの。submit が待ち終えていて写すだけ)
 *
 *   - submit は、1 フレームの GPU の仕事 (画素の書き込み → 段 1 → 遅いパス → 段 2) を鎖の中の作業のスレッドに渡し、
 *     前のフレームの仕事が終わるのを待って戻る (ふつうはエミュレータの 1 フレームの間に終わっていて待たない)。
 *   - read_rgba は、作業のスレッドが段 2 を送り終えた最新のフレームの表示を読む。submit の後に読めば、いつも前のフレーム
 *     (遅れ 1 フレーム)。submit の前に読むと、作業のスレッドが前のフレームをまだ済ませていないとき (GPU が遅い携帯機) に
 *     2 つ前のフレームになる (直後の submit はどのみち前のフレームを待つので、止まる時間はどちらの順でも同じ)。
 *     作業のスレッドは段 2 の完了を待って読み戻し用のバッファを map しておくので、read_rgba は写すだけ (240p のフィールドの行で
 *     0.08 ms ほど。submit の直後は作業のスレッドの段 1 の送信と重なって、PC で 0.05 ms ほど遅くなる)。
 *   - 先頭のポインタと行の間隔で画面を受け取るフロントエンド (RetroArch の video_refresh など) には、写さずに
 *     csrt_chain_map_rgba のポインタを渡せる (240p は行の間隔を 2 行分にするとフィールドの行になる)。
 *   - 1 フレームの GPU の仕事が 1 フレームの時間の近くまで重い機械 (携帯機で重い回路を回すとき) では、
 *     csrt_chain_set_depth(c, 2, ...) でパイプラインを 1 段深くする。submit は 2 つ前のフレームを待ち (作業のスレッドが
 *     1 フレームまで遅れても止まらない)、表示はいつも 2 つ前に渡したフレームまで (遅れが 1 フレーム増え、毎回そろう)。
 *     深さ 2 では表示を submit の前に読む (読む → 画素 → submit)。読むときに前のフレームを待つので、submit の後に読むと
 *     渡したばかりのフレームの 1 つ前を待つことになり、深さ 2 の余裕がなくなる。
 *   - 遅延 0 にしたいときは submit の後に csrt_chain_flush を呼ぶ (そのフレームの仕事が終わるまで待つ)。
 *   - csrt_chain_step は 1 フレームを呼び出し側のスレッドで同期で済ませる (検証用。submit の後で使うときは先に flush する)。
 *   - 環境変数 CSRT_WORKER=0 なら作業のスレッドを使わない (submit が前のフレームの遅いパスと段 2、このフレームの段 1 を送る)。
 *   - Vulkan では、段 1・段 2 のコマンドバッファを最初に 1 回だけ記録して毎フレーム送り直す (wgpu を通さない。1 フレームの CPU の
 *     仕事が 0.4 ms ほど減る)。環境変数 CSRT_VK=0 なら wgpu で毎フレーム記録して送る (表示はビット単位で同じ)。
 *
 * 戻り値が int32_t の関数は、成功で 0、失敗で 0 以外を返し、err (err_len バイト、NUL 終端の UTF-8) に理由を書く。
 * 同じ鎖を複数のスレッドから同時に呼ばないこと。
 */
#ifndef COMPOSITESIM_RT_H
#define COMPOSITESIM_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CsrtChain CsrtChain;

/* C ABI の版。今ある関数の引数・戻り値・意味・定数を、前の呼び出し側がそのままでは動かなくなる形で変えたときに上げる
   (関数を足すだけなら上げない)。呼び出し側は最初に csrt_abi_version() == CSRT_ABI_VERSION を確かめる (DLL と
   ヘッダの組み違え)。バンドルにも版があり (manifest.json の format)、ランタイムと違えば csrt_chain_new がエラーを返す。 */
#define CSRT_ABI_VERSION 1u
uint32_t csrt_abi_version(void);

#ifndef CSRT_PIX_DEFINED
#define CSRT_PIX_DEFINED
/* csrt_chain_set_pixels の画素の形式 (「送信だけ」のモードの native/link/csrt_link.h と共通) */
enum {
    CSRT_PIX_RGBA8 = 0,  /* uint32_t / 画素、R が下位のバイト。DAC のビット数に丸める (rint(v / 255 * top)) */
    CSRT_PIX_CODE16 = 1, /* uint16_t / 画素、DAC のコード r | g << B | b << 2B (B = DAC のビット数)。Ref-2 では下位 6 ビットがパレット番号 */
    CSRT_PIX_INDEX8 = 2, /* uint8_t / 画素、パレット番号 (csrt_chain_set_palette の RGBA8 を引く。Ref-2 では回路のパレットの番号) */
    CSRT_PIX_CODE32 = 3  /* uint32_t / 画素、DAC のコード r | g << B | b << 2B (3B が 16 を超える広い DAC。リンクでは送れない) */
};
#endif

/* バンドルのディレクトリから鎖を作る。backend は "" (既定: Vulkan、なければ Metal / DX12)、"vulkan"、"dx12"、"metal"。失敗なら NULL。
   DX12 は既定のシェーダコンパイラ (FXC) だとシェーダのコンパイルに十数分かかる。dxcompiler.dll を PATH に置くと DXC になる (未検証)。 */
CsrtChain *csrt_chain_new(const char *bundle_dir, const char *backend, char *err, size_t err_len);
void csrt_chain_free(CsrtChain *c);

/* out[4] = { 1 フレームのサンプル数 n, 表示の行数 2H, 表示の横の画素数 W, ホストが信号を渡す鎖なら 1 } */
void csrt_chain_size(const CsrtChain *c, uint32_t out[4]);

/* 生成回路の鎖: out[3] = { 映像チップの横の画素数, 行数, DAC のビット数 }。ホストが信号を渡す鎖では −1。
   Ref-2 (デジタル位相選択型) の鎖では DAC のビット数が 0: 画素は回路のパレットの番号 (0〜63、輝度 × 16 + 色相) で、
   CSRT_PIX_INDEX8 か CSRT_PIX_CODE16 (下位 6 ビット) だけを使う (RGBA8 と csrt_chain_set_palette はエラー)。 */
int32_t csrt_chain_pixel_size(const CsrtChain *c, uint32_t out[3]);

/* 次に送るフレームの画素 (映像チップの出力)。width × height は csrt_chain_pixel_size と同じにする。
   stride は行の間隔 (バイト)。データは呼び出しの中で写すので、戻った後に書き換えてよい。 */
int32_t csrt_chain_set_pixels(CsrtChain *c, const void *data, size_t n_bytes, uint32_t format, uint32_t width, uint32_t height,
                              size_t stride, char *err, size_t err_len);

/* パレット (RGBA8、count は 1〜256)。CSRT_PIX_INDEX8 で使う。Ref-2 の鎖ではエラー (パレットは回路で決まる)。 */
int32_t csrt_chain_set_palette(CsrtChain *c, const uint32_t *rgba, size_t count, char *err, size_t err_len);

/* 1 フレーム。input はホストが信号を渡す鎖のときだけ (n 個、生成側の 75 Ω 終端の電圧 [V])。Ref-1 の鎖では NULL, 0。
   submit: パイプライン (作業のスレッドに渡して待たずに戻る。表示は 1 フレーム遅れる)。step: 同期 (段 2 まで送ってから戻る)。 */
int32_t csrt_chain_submit(CsrtChain *c, const float *input, size_t n_in, char *err, size_t err_len);
int32_t csrt_chain_step(CsrtChain *c, const float *input, size_t n_in, char *err, size_t err_len);

/* パイプラインの深さ depth (1 か 2、既定 1。いつ変えてもよく、次の submit から効く)。submit は depth 個前に渡したフレームが
   済むのを待ち、read_rgba・map_rgba の表示は depth − 1 個前に渡したフレームまで (深さ 1 は submit の後、深さ 2 は次の submit の
   前に読む。どちらも遅れは depth フレームでそろう)。作業のスレッドを使わないとき (CSRT_WORKER=0) は 1。 */
int32_t csrt_chain_set_depth(CsrtChain *c, uint32_t depth, char *err, size_t err_len);

/* パイプラインに残ったフレームの仕事が終わるのを待つ (表示が最後に渡したフレームまで進む)。 */
int32_t csrt_chain_flush(CsrtChain *c, char *err, size_t err_len);

/* 段 2 を送り終えた最新のフレームの表示を RGBA8 (R が下位のバイト、A = 255) で読む。行は row0 から row_step おきで、
   n_out = ceil((2H − row0) / row_step) · W。240p (プログレッシブ) は row0 = 0, row_step = 2 でフィールドの行だけになる。 */
int32_t csrt_chain_read_rgba(const CsrtChain *c, uint32_t *out, size_t n_out, uint32_t row0, uint32_t row_step, char *err,
                             size_t err_len);

/* read_rgba と同じ表示 (2H 行 × W、RGBA8) を写さずに見る: *pix に先頭の画素を書く (行の間隔は W 画素 = 4W バイト)。
   次の submit・step・free まで有効で、それまで書き換わらない。 */
int32_t csrt_chain_map_rgba(const CsrtChain *c, const uint32_t **pix, char *err, size_t err_len);

/* 実行中に変えるパラメータ。名前は受像機・伝送路の設定の項目に "rx."・"ch." を付けたもの:
     rx.hue_deg (度), rx.saturation, rx.contrast (倍), rx.brightness (IRE): ピクチャ (表示の YUV に掛ける。段 2 は線形なので回路で
       変えたのと同じ)
     rx.h_hold (H 発振の自走の周波数のずれ、比), rx.v_free (V 発振の自走の周波数 Hz), rx.xtal_ppm (VCXO の水晶の偏差),
     rx.afc_fn, rx.afc_zeta, rx.apc_fn, rx.apc_zeta (H-AFC・バースト PLL の固有周波数 Hz と減衰係数),
     rx.acc, rx.killer, rx.clamp (0 / 1)
     ch.noise_rms, ch.hum_v (V), ch.hum_freq (Hz), ch.crosstalk, ch.length (m), ch.r_source, ch.r_load (Ω): 伝送路。調整できる形で
       書き出したバンドル (export_chain(adjustable=True)) だけ
   次の submit・step のフレームから効く (ループの状態はそのまま)。範囲は csrt_chain_param_info。範囲の外、このバンドルで
   使えない項目はエラー。 */
int32_t csrt_chain_set_param(CsrtChain *c, const char *name, double value, char *err, size_t err_len);

/* パラメータの今の値 (最後に set した値。初期値はバンドルの値)。名前がないか、このバンドルで使えなければ −1。 */
int32_t csrt_chain_get_param(const CsrtChain *c, const char *name, double *value);

/* 使えるパラメータの i 番目 (0 から): name に名前 (NUL 終端)、out[3] = { 下限, 上限, 今の値 }。i が数を超えたら −1。 */
int32_t csrt_chain_param_info(const CsrtChain *c, uint32_t i, char *name, size_t name_len, double out[3]);

/* 表示の YUV (IRE、2H · W · 3 個)。GPU の完了をすべて待つ (検証用)。 */
int32_t csrt_chain_read_yuv(const CsrtChain *c, float *out, size_t n_out, char *err, size_t err_len);

/* 状態と最後のフレームの CPU の時間 (JSON): gpu, frames, late, lines, worker (作業のスレッドなら 1),
   vk (Vulkan を直接使う経路なら 1。記録しておいたコマンドバッファを送る),
   oor_mod, oor_out (受け取った最後のフレームで、生成側の表の範囲を外れたサンプルの数: 変調器、出力段。外れた所は表の端の値で
   打ち切られ、回路からずれる。ふつうは 0), oor_mod_total, oor_out_total (その合計), encode1_us, wait1_us, slow_us,
   tables_us, encode2_us (ここまでは作業のスレッドの時間), total_us (submit / step の呼び出し), wait_worker_us (submit が前のフレームを待った時間),
   ahead (前のフレームの後半の前に、次のフレームの段 1 を送ったフレームの数の合計。GPU の仕事が 1 フレームに収まらないときに増える),
   tex (出力段の表をテクスチャから読むか。Adreno で 1。環境変数 CSRT_TEX = 0 / 1 で変える),
   depth (パイプラインの深さ), shown (最後に read_rgba・map_rgba で読んだ表示のフレームの番号。最初の submit / step が 0、
   まだ表示できるフレームがなかったら −1。1 ずつ進まなかったら、同じフレームを 2 回見せたか飛ばした),
   abi (C ABI の版), bundle_format (読んだバンドルの版) */
void csrt_chain_info(const CsrtChain *c, char *info, size_t info_len);

#ifdef __cplusplus
}
#endif

#endif /* COMPOSITESIM_RT_H */
