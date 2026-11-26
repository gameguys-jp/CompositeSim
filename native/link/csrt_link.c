/*
 * csrt_link.c — 「送信だけ」のモードの送り手 (csrt_link.h)。通信の形式は native/runtime/src/link.rs。
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "csrt_link.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET sock_t;
#define CLOSESOCK closesocket
#define SEND_FLAGS 0
#else
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
typedef int sock_t;
#define INVALID_SOCKET (-1)
#define CLOSESOCK close
#ifdef MSG_NOSIGNAL
#define SEND_FLAGS MSG_NOSIGNAL /* 受像側が閉じても SIGPIPE で落ちない */
#else
#define SEND_FLAGS 0
#endif
#endif

#define MAGIC 0x314C5343u /* "CSL1" */
#define VERSION 1u
#define T_HELLO 1u
#define T_FRAME 2u
#define T_PALETTE 3u
#define F_DELTA 1u
#define HEADER 24u
#define NO_FORMAT 0xffffffffu

struct CsrtLink {
    sock_t s;
    uint32_t pw, ph, bits;
    uint32_t seq;
    uint32_t prev_fmt; /* 前に送ったフレームの形式 (線の上の形式。NO_FORMAT: まだない) */
    uint8_t *prev;     /* 前に送ったフレーム (詰めた行) */
    uint8_t *buf;      /* 送るメッセージの作業域 (見出し + ビット列 + 行) */
    uint8_t *row;      /* 1 行の作業域 */
    uint64_t frames, bytes;
};

static void set_err(char *err, size_t len, const char *fmt, ...) {
    if (!err || len == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, len, fmt, ap);
    va_end(ap);
}

static void put16(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static uint32_t get16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
static uint32_t get32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

static void header(uint8_t *p, uint32_t kind, uint32_t flags, uint32_t seq, uint32_t format, uint32_t w, uint32_t h, uint32_t bytes) {
    put32(p, MAGIC);
    put16(p + 4, kind);
    put16(p + 6, flags);
    put32(p + 8, seq);
    put32(p + 12, format);
    put16(p + 16, w);
    put16(p + 18, h);
    put32(p + 20, bytes);
}

static int send_all(sock_t s, const uint8_t *p, size_t n) {
    while (n > 0) {
        int chunk = n > (1u << 30) ? (1 << 30) : (int)n;
        int k = (int)send(s, (const char *)p, chunk, SEND_FLAGS);
        if (k <= 0) {
#ifndef _WIN32
            if (k < 0 && errno == EINTR) continue;
#endif
            return -1;
        }
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

static int recv_all(sock_t s, uint8_t *p, size_t n) {
    while (n > 0) {
        int k = (int)recv(s, (char *)p, (int)n, 0);
        if (k <= 0) {
#ifndef _WIN32
            if (k < 0 && errno == EINTR) continue;
#endif
            return -1;
        }
        p += k;
        n -= (size_t)k;
    }
    return 0;
}

CsrtLink *csrt_link_open(const char *host, uint16_t port, char *err, size_t err_len) {
    char ps[16];
    struct addrinfo hints, *res = NULL, *ai;
    sock_t s = INVALID_SOCKET;
    CsrtLink *l = NULL;
    uint8_t h[HEADER];
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        set_err(err, err_len, "WSAStartup に失敗しました");
        return NULL;
    }
#endif
    snprintf(ps, sizeof ps, "%u", (unsigned)port);
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, ps, &hints, &res) != 0 || !res) {
        set_err(err, err_len, "%s を引けません", host);
        goto fail;
    }
    for (ai = res; ai; ai = ai->ai_next) {
        s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == INVALID_SOCKET) continue;
        if (connect(s, ai->ai_addr, (int)ai->ai_addrlen) == 0) break;
        CLOSESOCK(s);
        s = INVALID_SOCKET;
    }
    freeaddrinfo(res);
    if (s == INVALID_SOCKET) {
        set_err(err, err_len, "%s:%u につなげません (受像側の csrt_tv は動いていますか)", host, (unsigned)port);
        goto fail;
    }
    int one = 1, sndbuf = 4 << 20;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char *)&sndbuf, sizeof sndbuf);
#ifdef SO_NOSIGPIPE
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, (const char *)&one, sizeof one);
#endif
    if (recv_all(s, h, HEADER) != 0 || get32(h) != MAGIC || get16(h + 4) != T_HELLO) {
        set_err(err, err_len, "受像側の HELLO を受けられません");
        CLOSESOCK(s);
        goto fail;
    }
    if (get16(h + 6) != VERSION) {
        set_err(err, err_len, "通信の版が違います (受像側 %u、送り手 %u)", (unsigned)get16(h + 6), VERSION);
        CLOSESOCK(s);
        goto fail;
    }
    l = calloc(1, sizeof *l);
    if (!l) {
        CLOSESOCK(s);
        set_err(err, err_len, "メモリが足りません");
        goto fail;
    }
    l->s = s;
    l->bits = get32(h + 12);
    l->pw = get16(h + 16);
    l->ph = get16(h + 18);
    l->prev_fmt = NO_FORMAT;
    if (l->bits == 0 || 3 * l->bits > 16) {
        set_err(err, err_len, "DAC のビット数 %u は扱えません", (unsigned)l->bits);
        csrt_link_close(l);
        return NULL;
    }
    size_t row_max = (size_t)l->pw * 4, nb = (l->ph + 7) / 8;
    l->prev = malloc((size_t)l->ph * row_max);
    l->buf = malloc(HEADER + nb + (size_t)l->ph * row_max);
    l->row = malloc(row_max);
    if (!l->prev || !l->buf || !l->row) {
        set_err(err, err_len, "メモリが足りません");
        csrt_link_close(l);
        return NULL;
    }
    return l;
fail:
#ifdef _WIN32
    WSACleanup();
#endif
    return NULL;
}

void csrt_link_close(CsrtLink *l) {
    if (!l) return;
    if (l->s != INVALID_SOCKET) CLOSESOCK(l->s);
    free(l->prev);
    free(l->buf);
    free(l->row);
    free(l);
#ifdef _WIN32
    WSACleanup();
#endif
}

void csrt_link_pixel_size(const CsrtLink *l, uint32_t out[3]) {
    out[0] = l->pw;
    out[1] = l->ph;
    out[2] = l->bits;
}

void csrt_link_stats(const CsrtLink *l, uint64_t out[2]) {
    out[0] = l->frames;
    out[1] = l->bytes;
}

int32_t csrt_link_set_palette(CsrtLink *l, const uint32_t *rgba, size_t count, char *err, size_t err_len) {
    if (count == 0 || count > 256) {
        set_err(err, err_len, "パレットは 1〜256 個");
        return 1;
    }
    uint8_t *p = l->buf;
    header(p, T_PALETTE, 0, 0, 0, (uint32_t)count, 1, (uint32_t)(4 * count));
    for (size_t i = 0; i < count; i++) put32(p + HEADER + 4 * i, rgba[i]);
    if (send_all(l->s, p, HEADER + 4 * count) != 0) {
        set_err(err, err_len, "送れません (受像側が閉じた?)");
        return 1;
    }
    l->bytes += HEADER + 4 * count;
    return 0;
}

/* RGBA8 の 8 ビット → DAC のコード (GPU の ref1.bits と同じ: rint(v / 255 * top)) */
static uint32_t q(uint32_t v, uint32_t top) { return (v * 2 * top + 255) / 510; }

int32_t csrt_link_send(CsrtLink *l, const void *data, size_t n_bytes, uint32_t format, uint32_t width, uint32_t height, size_t stride,
                       char *err, size_t err_len) {
    size_t bpp_in;
    uint32_t wire;
    switch (format) {
    case CSRT_PIX_RGBA8: bpp_in = 4; wire = CSRT_PIX_CODE16; break;
    case CSRT_PIX_CODE16: bpp_in = 2; wire = CSRT_PIX_CODE16; break;
    case CSRT_PIX_INDEX8: bpp_in = 1; wire = CSRT_PIX_INDEX8; break;
    default: set_err(err, err_len, "画素の形式 %u は知りません", (unsigned)format); return 1;
    }
    if (width != l->pw || height != l->ph) {
        set_err(err, err_len, "画素の大きさ %u×%u が受像側の回路 (%u×%u) と違います", (unsigned)width, (unsigned)height, (unsigned)l->pw,
                (unsigned)l->ph);
        return 1;
    }
    size_t w_in = (size_t)width * bpp_in, row = (size_t)width * (wire == CSRT_PIX_CODE16 ? 2 : 1);
    if (stride < w_in || n_bytes < stride * (height - 1) + w_in) {
        set_err(err, err_len, "画素の配列が短いか、行の間隔が横幅より短い");
        return 1;
    }
    uint32_t top = (1u << l->bits) - 1;
    int delta = l->prev_fmt == wire;
    size_t nb = delta ? (height + 7) / 8 : 0;
    uint8_t *bitmap = l->buf + HEADER, *out = l->buf + HEADER + nb;
    if (delta) memset(bitmap, 0, nb);
    const uint8_t *src = (const uint8_t *)data;
    for (uint32_t r = 0; r < height; r++, src += stride) {
        uint8_t *cur = l->row;
        if (format == CSRT_PIX_RGBA8) {
            for (uint32_t x = 0; x < width; x++) {
                uint32_t c;
                memcpy(&c, src + 4 * (size_t)x, 4);
                uint32_t code = q(c & 255, top) | q((c >> 8) & 255, top) << l->bits | q((c >> 16) & 255, top) << (2 * l->bits);
                put16(cur + 2 * (size_t)x, code);
            }
        } else if (format == CSRT_PIX_CODE16) {
            for (uint32_t x = 0; x < width; x++) {
                uint16_t c;
                memcpy(&c, src + 2 * (size_t)x, 2);
                put16(cur + 2 * (size_t)x, c);
            }
        } else {
            memcpy(cur, src, row);
        }
        uint8_t *pr = l->prev + (size_t)r * row;
        if (!delta || memcmp(cur, pr, row) != 0) {
            memcpy(pr, cur, row);
            memcpy(out, cur, row);
            out += row;
            if (delta) bitmap[r / 8] |= (uint8_t)(1u << (r % 8));
        }
    }
    size_t body = (size_t)(out - (l->buf + HEADER));
    header(l->buf, T_FRAME, delta ? F_DELTA : 0, l->seq, wire, width, height, (uint32_t)body);
    if (send_all(l->s, l->buf, HEADER + body) != 0) {
        set_err(err, err_len, "送れません (受像側が閉じた?)");
        l->prev_fmt = NO_FORMAT; /* 受像側の前のフレームが分からなくなった */
        return 1;
    }
    l->prev_fmt = wire;
    l->seq++;
    l->frames++;
    l->bytes += HEADER + body;
    return 0;
}
