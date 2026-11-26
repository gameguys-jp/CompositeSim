/*
 * emu_send.c — 「送信だけ」のモードの例 (エミュレータの機械の側)。受像側の PC では csrt_tv を動かしておく。
 *
 *   cc -O2 -std=c11 emu_send.c csrt_link.c -o emu_send            (Linux)
 *   gcc -O2 -std=c11 emu_send.c csrt_link.c -lws2_32 -o emu_send.exe (Windows / MinGW)
 *   emu_send HOST PORT FRAMES [rgba|index8] [HZ]
 *
 * rgba: emu_demo.c と同じ画素 (横の濃淡 (R)・縦の濃淡 (G)・B = 128 の上を動く白い四角、RGBA8)。
 * index8: 16 色のパレットの縞 (フレームごとに 1 つずつずれる)。FRAMES / 2 でパレットを逆順にする。
 * HZ: 送る速さ (既定 0 = 待たずに送る。エミュレータの代わりに 59.94 で送るなら 59.94)。
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 199309L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "csrt_link.h"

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

static void sleep_ms(double ms) {
    if (ms <= 0) return;
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec t = {(time_t)(ms / 1e3), (long)((ms - 1e3 * (double)(time_t)(ms / 1e3)) * 1e6)};
    nanosleep(&t, NULL);
#endif
}

/* emu_demo.c の make_frame と同じ */
static void make_rgba(uint32_t *pix, uint32_t w, uint32_t h, uint32_t f) {
    uint32_t bx = (3 * f) % (w - 32), by = h / 2 - 16;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint32_t r = x * 255 / (w - 1), g = y * 255 / (h - 1), b = 128;
            if (x >= bx && x < bx + 32 && y >= by && y < by + 32) r = g = b = 255;
            pix[y * w + x] = r | (g << 8) | (b << 16) | 0xff000000u;
        }
    }
}

static void make_index(uint8_t *pix, uint32_t w, uint32_t h, uint32_t f) {
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) pix[y * w + x] = (uint8_t)(((x >> 4) + 3 * (y >> 4) + f) & 15);
}

static void make_palette(uint32_t pal[16], int reversed) {
    for (uint32_t i = 0; i < 16; i++) {
        uint32_t k = reversed ? 15 - i : i;
        pal[i] = (k * 17) | ((255 - k * 17) << 8) | (((k * 53) & 255) << 16) | 0xff000000u;
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s HOST PORT FRAMES [rgba|index8] [HZ]\n", argv[0]);
        return 2;
    }
    char err[1024] = {0};
    int frames = atoi(argv[3]);
    int index8 = argc > 4 && strcmp(argv[4], "index8") == 0;
    double hz = argc > 5 ? atof(argv[5]) : 0.0;
    CsrtLink *l = csrt_link_open(argv[1], (uint16_t)atoi(argv[2]), err, sizeof err);
    if (!l) {
        fprintf(stderr, "csrt_link_open: %s\n", err);
        return 1;
    }
    uint32_t ps[3];
    csrt_link_pixel_size(l, ps);
    uint32_t w = ps[0], h = ps[1];
    void *pix = malloc((size_t)w * h * 4);
    uint32_t pal[16];
    double sum = 0.0, worst = 0.0, t_next = now_ms();
    for (int f = 0; f < frames; f++) {
        int rc;
        if (index8) {
            make_index(pix, w, h, (uint32_t)f);
            if (f == 0 || f == frames / 2) {
                make_palette(pal, f != 0);
                if (csrt_link_set_palette(l, pal, 16, err, sizeof err) != 0) {
                    fprintf(stderr, "csrt_link_set_palette: %s\n", err);
                    return 1;
                }
            }
        } else {
            make_rgba(pix, w, h, (uint32_t)f); /* ここがエミュレータの 1 フレーム */
        }
        double t0 = now_ms();
        if (index8)
            rc = csrt_link_send(l, pix, (size_t)w * h, CSRT_PIX_INDEX8, w, h, w, err, sizeof err);
        else
            rc = csrt_link_send(l, pix, (size_t)w * h * 4, CSRT_PIX_RGBA8, w, h, (size_t)w * 4, err, sizeof err);
        if (rc != 0) {
            fprintf(stderr, "csrt_link_send: %s\n", err);
            return 1;
        }
        double dt = now_ms() - t0;
        sum += dt;
        if (dt > worst) worst = dt;
        if (hz > 0) {
            t_next += 1e3 / hz;
            sleep_ms(t_next - now_ms());
        }
    }
    uint64_t st[2];
    csrt_link_stats(l, st);
    printf("%llu フレーム、1 フレーム平均 %.1f KB、送る時間 平均 %.3f ms、最大 %.3f ms\n", (unsigned long long)st[0],
           st[0] ? (double)st[1] / (double)st[0] / 1024.0 : 0.0, frames ? sum / frames : 0.0, worst);
    csrt_link_close(l);
    free(pix);
    return 0;
}
