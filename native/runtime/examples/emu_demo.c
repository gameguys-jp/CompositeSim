/*
 * emu_demo.c — compositesim_rt の C ABI の使い方 (エミュレータの 1 フレームの流れ)。
 *
 *   gcc -O2 -std=c11 -Iinclude examples/emu_demo.c target/release/compositesim_rt.dll -o emu_demo.exe
 *   emu_demo BUNDLE FRAMES OUT.ppm [EMU_MS] [DEPTH]
 *
 * BUNDLE は Ref-1 の回路の鎖 (compositesim.runtime.export.export_chain(..., ref1=...))。
 * 映像チップの出力として、横の濃淡 (R)・縦の濃淡 (G)・B = 128 の上を動く白い四角 (RGBA8) を毎フレーム渡し、
 * 最後の表示 (フィールドの行) を PPM に書く。1 フレームで CPU が止まる時間 (表示の読み出し + 画素 + submit) を表示する。
 * EMU_MS (既定 0) を渡すと、フレームごとにその時間だけ回り続けて、エミュレータの 1 フレームの仕事の代わりにする
 * (その間に鎖の作業のスレッドが前のフレームを済ませる)。DEPTH (既定 1) はパイプラインの深さ (csrt_chain_set_depth)。
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 199309L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "compositesim_rt.h"

#define CHECK(call)                                              \
    do {                                                         \
        if ((call) != 0) {                                       \
            fprintf(stderr, "%s: %s\n", #call, err);             \
            return 1;                                            \
        }                                                        \
    } while (0)

static double now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e3 / (double)f.QuadPart;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec * 1e-6;
#endif
}

/* フレーム f の画素 (RGBA8、R が下位のバイト) */
static void make_frame(uint32_t *pix, uint32_t w, uint32_t h, uint32_t f) {
    uint32_t bx = (3 * f) % (w - 32), by = h / 2 - 16;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint32_t r = x * 255 / (w - 1), g = y * 255 / (h - 1), b = 128;
            if (x >= bx && x < bx + 32 && y >= by && y < by + 32) r = g = b = 255;
            pix[y * w + x] = r | (g << 8) | (b << 16) | 0xff000000u;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s BUNDLE FRAMES OUT.ppm [EMU_MS] [DEPTH]\n", argv[0]);
        return 2;
    }
    if (csrt_abi_version() != CSRT_ABI_VERSION) {
        fprintf(stderr, "DLL の C ABI の版 %u がヘッダの版 %u と違います\n", csrt_abi_version(), CSRT_ABI_VERSION);
        return 1;
    }
    char err[1024] = {0};
    CsrtChain *c = csrt_chain_new(argv[1], "", err, sizeof err);
    if (!c) {
        fprintf(stderr, "csrt_chain_new: %s\n", err);
        return 1;
    }
    uint32_t sz[4], ps[3];
    csrt_chain_size(c, sz);
    if (csrt_chain_pixel_size(c, ps) != 0) {
        fprintf(stderr, "Ref-1 の回路の鎖ではありません\n");
        return 1;
    }
    uint32_t w = ps[0], h = ps[1], dw = sz[2], rows = (sz[1] + 1) / 2;
    uint32_t *pix = malloc((size_t)w * h * 4);
    uint32_t *disp = malloc((size_t)rows * dw * 4);
    int frames = atoi(argv[2]);
    double emu_ms = argc > 4 ? atof(argv[4]) : 0.0;
    uint32_t depth = argc > 5 ? (uint32_t)atoi(argv[5]) : 1;
    CHECK(csrt_chain_set_depth(c, depth, err, sizeof err));
    double sum = 0.0, worst = 0.0;
    int counted = 0;
    for (int f = 0; f < frames; f++) {
        double te = now_ms();
        make_frame(pix, w, h, (uint32_t)f); /* ここがエミュレータの 1 フレーム */
        while (now_ms() - te < emu_ms) {
        }
        double t0 = now_ms();
        /* 深さ 2 は表示を submit の前に、深さ 1 は後に読む (どちらも遅れが depth フレームでそろう) */
        if (depth >= 2) CHECK(csrt_chain_read_rgba(c, disp, (size_t)rows * dw, 0, 2, err, sizeof err));
        CHECK(csrt_chain_set_pixels(c, pix, (size_t)w * h * 4, CSRT_PIX_RGBA8, w, h, (size_t)w * 4, err, sizeof err));
        CHECK(csrt_chain_submit(c, NULL, 0, err, sizeof err));
        if (depth < 2) CHECK(csrt_chain_read_rgba(c, disp, (size_t)rows * dw, 0, 2, err, sizeof err)); /* 前のフレームの表示 */
        double dt = now_ms() - t0;
        if (f >= 2) {
            sum += dt;
            counted++;
            if (dt > worst) worst = dt;
        }
    }
    CHECK(csrt_chain_flush(c, err, sizeof err));
    /* 最後の表示は写さずに見る (read_rgba(c, disp, rows * dw, 0, 2, ...) と同じ画素。行の間隔は dw 画素) */
    const uint32_t *shown = NULL;
    CHECK(csrt_chain_map_rgba(c, &shown, err, sizeof err));

    FILE *fp = fopen(argv[3], "wb");
    if (!fp) {
        fprintf(stderr, "%s を開けません\n", argv[3]);
        return 1;
    }
    fprintf(fp, "P6\n%u %u\n255\n", dw, rows);
    for (uint32_t y = 0; y < rows; y++) {
        const uint32_t *row = shown + (size_t)(2 * y) * dw; /* フィールドの行 (偶数行) */
        for (uint32_t x = 0; x < dw; x++) {
            unsigned char rgb[3] = {(unsigned char)(row[x] & 255), (unsigned char)((row[x] >> 8) & 255), (unsigned char)((row[x] >> 16) & 255)};
            fwrite(rgb, 1, 3, fp);
        }
    }
    fclose(fp);

    char info[2048];
    csrt_chain_info(c, info, sizeof info);
    printf("%s\n", info);
    if (counted) printf("1 フレームで CPU が止まる時間: 平均 %.3f ms、最大 %.3f ms (%d フレーム)\n", sum / counted, worst, counted);
    free(pix);
    free(disp);
    csrt_chain_free(c);
    return 0;
}
