/*
 * csrt_link.h — 「送信だけ」のモードの送り手 (エミュレータの機械に組み込む)。
 *
 * エミュレータの機械は映像チップの出力 (画素) を TCP で送るだけにして、受像側の PC のアプリ (native/tv の csrt_tv) が
 * 鎖全体 (Ref-1 の回路 → 伝送路 → 受像機) を回して表示する。GPU も Rust も要らない (csrt_link.c と、このヘッダだけ)。
 * 受像側の表示は、ローカルで csrt_chain_set_pixels に同じ画素を渡したときとビット単位で同じになる。
 *
 *   ビルド: cc -O2 -c csrt_link.c (Windows は -lws2_32 をリンクする)
 *
 * エミュレータの 1 フレームの流れ:
 *
 *     CsrtLink *l = csrt_link_open("192.168.0.10", CSRT_LINK_PORT, err, sizeof err);  // 起動時に 1 回
 *     ...
 *     csrt_link_send(l, framebuffer, n_bytes, CSRT_PIX_RGBA8, w, h, stride, err, sizeof err);  // 毎フレーム
 *
 *   - 画面が変わらなくても毎フレーム送る (受像側はフレーム 1 つで鎖を 1 フレーム進める。変わった行だけを送るので軽い)。
 *   - RGBA8 は送る前に DAC のコードに直す (受像側の回路の DAC のビット数で丸める。GPU と同じ式)。
 *   - 送るのはブロッキング。ネットワークが詰まると待つ (受像側が追いつかないときの背圧になる)。
 *
 * 戻り値が int32_t の関数は、成功で 0、失敗で 0 以外を返し、err (err_len バイト、NUL 終端の UTF-8) に理由を書く。
 * 通信の形式は native/runtime/src/link.rs に書いてある。
 */
#ifndef CSRT_LINK_H
#define CSRT_LINK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CSRT_LINK_PORT 5730

#ifndef CSRT_PIX_DEFINED
#define CSRT_PIX_DEFINED
/* 画素の形式 (compositesim_rt.h と同じ) */
enum {
    CSRT_PIX_RGBA8 = 0,  /* uint32_t / 画素、R が下位のバイト。DAC のビット数に丸める (rint(v / 255 * top)) */
    CSRT_PIX_CODE16 = 1, /* uint16_t / 画素、DAC のコード r | g << B | b << 2B (B = DAC のビット数) */
    CSRT_PIX_INDEX8 = 2, /* uint8_t / 画素、パレット番号 (csrt_link_set_palette の RGBA8 を引く) */
    CSRT_PIX_CODE32 = 3  /* uint32_t / 画素 (広い DAC)。リンクでは送れない (csrt_link_send はエラー) */
};
#endif

typedef struct CsrtLink CsrtLink;

/* 受像側 (host:port) につないで、回路の画素の大きさ (HELLO) を受ける。失敗なら NULL。 */
CsrtLink *csrt_link_open(const char *host, uint16_t port, char *err, size_t err_len);
void csrt_link_close(CsrtLink *l);

/* out[3] = { 横の画素数, 行数, DAC のビット数 } (受像側の回路の値。送る画素はこの大きさにする) */
void csrt_link_pixel_size(const CsrtLink *l, uint32_t out[3]);

/* パレット (RGBA8、count は 1〜256)。CSRT_PIX_INDEX8 で使う。次に送るフレームから効く。 */
int32_t csrt_link_set_palette(CsrtLink *l, const uint32_t *rgba, size_t count, char *err, size_t err_len);

/* 生成側の 1 フレームの画素を送る。width × height は csrt_link_pixel_size と同じにする。stride は行の間隔 (バイト)。 */
int32_t csrt_link_send(CsrtLink *l, const void *data, size_t n_bytes, uint32_t format, uint32_t width, uint32_t height, size_t stride,
                       char *err, size_t err_len);

/* out[2] = { 送ったフレームの数, 送ったバイト数 (見出しを含む) } */
void csrt_link_stats(const CsrtLink *l, uint64_t out[2]);

#ifdef __cplusplus
}
#endif

#endif /* CSRT_LINK_H */
