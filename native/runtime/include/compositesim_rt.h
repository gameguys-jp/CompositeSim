/*
 * compositesim_rt.h — CompositeSim の本番ランタイム (Rust + wgpu、native/runtime) の C ABI。
 *
 * 1 つの「鎖」は、信号源 (Ref-1 の回路、またはホストが渡すコンポジット信号) → 伝送路 → 受像機 → 表示。
 * 係数・表はバンドル (manifest.json + data.bin) から読む。バンドルは Python で書き出す
 * (compositesim.runtime.export.export_chain)。1 回の処理は生成側の 1 フレーム (240p なら 1 フィールド、262 ライン)。
 *
 * エミュレータの 1 フレームの流れ (Ref-1 の回路のとき):
 *
 *     csrt_chain_set_pixels(c, framebuffer, ...);   // 映像チップの出力 (変えなければ前のまま)
 *     csrt_chain_submit(c, NULL, 0, err, len);      // 前のフレームの遅いパスと段 2、このフレームの段 1 を送る (待たない)
 *     csrt_chain_read_rgba(c, out, n, 0, 2, ...);   // 表示 (1 フレーム前のもの)。段 2 の完了だけを待つ
 *
 *   - 遅延が 1 フレーム増えてよければ、read_rgba を次のフレームの submit の前に呼ぶと、GPU を待たない。
 *   - 遅延 0 にしたいときは submit の後に csrt_chain_flush を呼ぶ (段 1 の完了を待つ)。
 *   - csrt_chain_step は 1 フレームを同期で済ませる (検証用。submit の後で使うときは先に flush する)。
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

#ifndef CSRT_PIX_DEFINED
#define CSRT_PIX_DEFINED
/* csrt_chain_set_pixels の画素の形式 (「送信だけ」のモードの native/link/csrt_link.h と共通) */
enum {
    CSRT_PIX_RGBA8 = 0,  /* uint32_t / 画素、R が下位のバイト。DAC のビット数に丸める (rint(v / 255 * top)) */
    CSRT_PIX_CODE16 = 1, /* uint16_t / 画素、DAC のコード r | g << B | b << 2B (B = DAC のビット数) */
    CSRT_PIX_INDEX8 = 2  /* uint8_t / 画素、パレット番号 (csrt_chain_set_palette の RGBA8 を引く) */
};
#endif

/* バンドルのディレクトリから鎖を作る。backend は "" (既定: Vulkan、なければ Metal / DX12)、"vulkan"、"dx12"、"metal"。失敗なら NULL。
   DX12 は既定のシェーダコンパイラ (FXC) だとシェーダのコンパイルに十数分かかる。dxcompiler.dll を PATH に置くと DXC になる (未検証)。 */
CsrtChain *csrt_chain_new(const char *bundle_dir, const char *backend, char *err, size_t err_len);
void csrt_chain_free(CsrtChain *c);

/* out[4] = { 1 フレームのサンプル数 n, 表示の行数 2H, 表示の横の画素数 W, ホストが信号を渡す鎖なら 1 } */
void csrt_chain_size(const CsrtChain *c, uint32_t out[4]);

/* Ref-1 の回路の鎖: out[3] = { 映像チップの横の画素数, 行数, DAC のビット数 }。ホストが信号を渡す鎖では −1。 */
int32_t csrt_chain_pixel_size(const CsrtChain *c, uint32_t out[3]);

/* 次に送るフレームの画素 (映像チップの出力)。width × height は csrt_chain_pixel_size と同じにする。
   stride は行の間隔 (バイト)。データは呼び出しの中で写すので、戻った後に書き換えてよい。 */
int32_t csrt_chain_set_pixels(CsrtChain *c, const void *data, size_t n_bytes, uint32_t format, uint32_t width, uint32_t height,
                              size_t stride, char *err, size_t err_len);

/* パレット (RGBA8、count は 1〜256)。CSRT_PIX_INDEX8 で使う。 */
int32_t csrt_chain_set_palette(CsrtChain *c, const uint32_t *rgba, size_t count, char *err, size_t err_len);

/* 1 フレーム。input はホストが信号を渡す鎖のときだけ (n 個、生成側の 75 Ω 終端の電圧 [V])。Ref-1 の鎖では NULL, 0。
   submit: パイプライン (待たずに戻る。表示は 1 フレーム遅れる)。step: 同期 (段 2 まで送ってから戻る)。 */
int32_t csrt_chain_submit(CsrtChain *c, const float *input, size_t n_in, char *err, size_t err_len);
int32_t csrt_chain_step(CsrtChain *c, const float *input, size_t n_in, char *err, size_t err_len);

/* パイプラインに残ったフレームの遅いパスと段 2 を送る (表示が最後に渡したフレームまで進む)。 */
int32_t csrt_chain_flush(CsrtChain *c, char *err, size_t err_len);

/* 最後の段 2 の後の表示を RGBA8 (R が下位のバイト、A = 255) で読む。行は row0 から row_step おきで、
   n_out = ceil((2H − row0) / row_step) · W。240p (プログレッシブ) は row0 = 0, row_step = 2 でフィールドの行だけになる。 */
int32_t csrt_chain_read_rgba(const CsrtChain *c, uint32_t *out, size_t n_out, uint32_t row0, uint32_t row_step, char *err,
                             size_t err_len);

/* 表示の YUV (IRE、2H · W · 3 個)。GPU の完了をすべて待つ (検証用)。 */
int32_t csrt_chain_read_yuv(const CsrtChain *c, float *out, size_t n_out, char *err, size_t err_len);

/* 状態と最後のフレームの CPU の時間 (JSON): gpu, frames, late, lines, encode1_us, wait1_us, slow_us, tables_us, encode2_us, total_us */
void csrt_chain_info(const CsrtChain *c, char *info, size_t info_len);

#ifdef __cplusplus
}
#endif

#endif /* COMPOSITESIM_RT_H */
