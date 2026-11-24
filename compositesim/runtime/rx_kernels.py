"""受像機の段 2 の Triton カーネル (表引きと表示)。

表 (`ReceiverRuntime._fill_tables` が詰める float64 の 1 本の配列) の並び:
    [S2, 副搬送波 (t, φ, ω, 利得, オン) × ML, クランプ (t, v) × ML, 描くライン (走査の時刻, 周期, 行) × MD]
表の時刻は昇順で、後ろは +inf で埋める。引くのは「時刻 ≤ k の最後の行」(なければ先頭の行)。
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _last_le(t_ptr, x, ML: tl.constexpr, LOG2: tl.constexpr):
    """昇順の表 t (ML 行) で t[j] ≤ x となる最後の j (x < t[0] なら 0)。x はベクトル。"""
    j = tl.zeros(x.shape, dtype=tl.int32)
    for b in tl.static_range(LOG2 - 1, -1, -1):
        c = j + (1 << b)
        tc = tl.load(t_ptr + tl.minimum(c, ML - 1))
        j = tl.where((c < ML) & (tc <= x), c, j)
    return j


@triton.jit
def _lookup_kernel(tab_ptr, b1_ptr, cap, a_ptr, ph_ptr, gon_ptr, n, comp_lat, inv_tau_clamp, hue,
                   ML: tl.constexpr, LOG2: tl.constexpr, CLAMP: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """段 2 の入力: a = hp + クランプの補正、VCXO の位相 + 色相 (mod 2π)、利得 × オン。"""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    S2 = tl.load(tab_ptr)
    k = S2 + i.to(tl.float64)
    kc = k - comp_lat
    ct = tab_ptr + 1
    j = _last_le(ct, kc, ML, LOG2)
    t_j = tl.load(ct + j)
    phi = tl.load(ct + ML + j) + tl.load(ct + 2 * ML + j) * (kc - t_j)
    two_pi = tl.full([], 6.283185307179586, tl.float64)  # Python の float の定数は float32 になる
    phi = phi - two_pi * tl.floor(phi / two_pi)
    ph = phi.to(tl.float32) + hue
    gon = (tl.load(ct + 3 * ML + j) * tl.load(ct + 4 * ML + j)).to(tl.float32)
    ki = S2.to(tl.int64) + i
    pos = ki % cap
    pos = tl.where(pos < 0, pos + cap, pos)
    a = tl.load(b1_ptr + pos * 2, mask=m, other=0.0)
    if CLAMP:
        cl = tab_ptr + 1 + 5 * ML
        q = _last_le(cl, k, ML, LOG2)
        dt = (k - tl.load(cl + q)).to(tl.float32)
        a += (tl.load(cl + ML + q).to(tl.float32) * tl.exp(-dt * inv_tau_clamp)).to(tl.float32)
    tl.store(a_ptr + i, a, mask=m)
    tl.store(ph_ptr + i, ph, mask=m)
    tl.store(gon_ptr + i, gon, mask=m)


@triton.jit
def _render_kernel(tab_ptr, off_draw, th_ptr, b2_ptr, cap, disp_ptr, rows_ptr, W, H2,
                   MD: tl.constexpr, COLLECT: tl.constexpr, BW: tl.constexpr):  # fmt: skip
    """描くライン l (プログラム 0 番目の軸) の横 BW 画素: 走査の時刻で Y/U/V を 3 次補間して表示の行に書く。"""
    ln = tl.program_id(0)
    row = tl.load(tab_ptr + off_draw + 2 * MD + ln).to(tl.int32)
    if row < H2:
        ts = tl.load(tab_ptr + off_draw + ln)
        per = tl.load(tab_ptr + off_draw + MD + ln)
        x = tl.program_id(1) * BW + tl.arange(0, BW)
        mx = x < W
        th = tl.load(th_ptr + x, mask=mx, other=0.0)
        t = ts + th * per
        fi = tl.floor(t)
        mu = (t - fi).to(tl.float32)
        i0 = fi.to(tl.int64) - 1
        gone = tl.floor(ts + tl.load(th_ptr) * per) - 1 < 0  # 左端 (いちばん早い時刻) がバッファより前
        w0 = ((-0.5 * mu + 1.0) * mu - 0.5) * mu
        w1 = (1.5 * mu - 2.5) * mu * mu + 1.0
        w2 = ((-1.5 * mu + 2.0) * mu + 0.5) * mu
        w3 = (0.5 * mu - 0.5) * mu * mu
        for c in tl.static_range(3):
            acc = tl.zeros([BW], dtype=tl.float32)
            for q in tl.static_range(4):
                p = (i0 + q) % cap
                p = tl.where(p < 0, p + cap, p)
                d = tl.load(b2_ptr + p * 3 + c, mask=mx, other=0.0)
                wq = w0 if q == 0 else (w1 if q == 1 else (w2 if q == 2 else w3))
                acc += wq * d
            acc = tl.where(gone, 0.0, acc)
            tl.store(disp_ptr + (row * W + x) * 3 + c, acc, mask=mx)
            if COLLECT:
                tl.store(rows_ptr + (ln * W + x) * 3 + c, acc, mask=mx)


def lookup(tab, b1, cap, n, ML, comp_lat, tau_clamp, hue, clamp, a, ph, gon):
    BLOCK = 256
    _lookup_kernel[(triton.cdiv(n, BLOCK),)](tab, b1, cap, a, ph, gon, n, float(comp_lat), 1.0 / tau_clamp, float(hue),
                                             ML=ML, LOG2=int(ML).bit_length(), CLAMP=bool(clamp), BLOCK=BLOCK)  # fmt: skip


def render(tab, off_draw, th, b2, cap, disp, rows, W, H2, MD, collect):
    BW = 128
    _render_kernel[(MD, triton.cdiv(W, BW))](tab, off_draw, th, b2, cap, disp, rows, W, H2,
                                             MD=MD, COLLECT=bool(collect), BW=BW, num_warps=4)  # fmt: skip


# ---- 段 1・段 2 のつなぎ (くし形、リングへの書き込み、検波の入力) ------------------------------------------------------


@triton.jit
def _comb_at(y_ptr, stride_y, col, h_ptr, HC, f_ptr, k, m, OFF, NF: tl.constexpr, BLOCK: tl.constexpr):
    """1H 遅らせた c: Σ_j f[j] c[k − OFF − j]。c[i] は i ≥ 0 なら y[i, col]、負なら履歴 h[HC + i] (h は (HC,))。"""
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(NF):
        i = k - OFF - j
        vy = tl.load(y_ptr + tl.maximum(i, 0) * stride_y + col, mask=m & (i >= 0), other=0.0)
        vh = tl.load(h_ptr + HC + tl.minimum(i, -1), mask=m & (i < 0), other=0.0)
        acc += tl.load(f_ptr + j) * tl.where(i >= 0, vy, vh)
    return acc


@triton.jit
def _stage1_post_kernel(y_ptr, stride_y, ch_ptr, HC, f_ptr, OFF, k0_ptr, ring_ptr, cap, st_ptr, n,
                        COMB: tl.constexpr, NF: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """段 1 の出力 y (n, 3) = [hp, vs, c] → くし形 (c ← (c − c_1H)/2) → リング B1 と、ホストへ写す (n, 2) に [hp, c]。"""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    hp = tl.load(y_ptr + i * stride_y, mask=m, other=0.0)
    c = tl.load(y_ptr + i * stride_y + 2, mask=m, other=0.0)
    if COMB:
        c = 0.5 * (c - _comb_at(y_ptr, stride_y, 2, ch_ptr, HC, f_ptr, i, m, OFF, NF, BLOCK))
    r = (tl.load(k0_ptr) + i) % cap
    r = tl.where(r < 0, r + cap, r)  # (Triton の % は C と同じく負の余りを返す)
    tl.store(ring_ptr + r * 2, hp, mask=m)
    tl.store(ring_ptr + r * 2 + 1, c, mask=m)
    tl.store(st_ptr + i * 2, hp, mask=m)
    tl.store(st_ptr + i * 2 + 1, c, mask=m)


@triton.jit
def _stage2_mid_kernel(y_ptr, ch_ptr, HC, f_ptr, OFF, gon_ptr, ph_ptr, comb_gain, sat2, yb_ptr, DY, pin_ptr, n,
                       COMB: tl.constexpr, NF: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """段 2 の y (n, 2) = [輝度, 色] → くし形 → 輝度を yb[DY + i] に、検波の入力 [cg sin φ, cg cos φ] を pin (n, 2) に書く。"""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    y = tl.load(y_ptr + i * 2, mask=m, other=0.0)
    c = tl.load(y_ptr + i * 2 + 1, mask=m, other=0.0)
    if COMB:
        c = 0.5 * (c - _comb_at(y_ptr, 2, 1, ch_ptr, HC, f_ptr, i, m, OFF, NF, BLOCK))
        y = y - comb_gain * c
    tl.store(yb_ptr + DY + i, y, mask=m)
    cg = sat2 * tl.load(gon_ptr + i, mask=m, other=0.0) * c
    ph = tl.load(ph_ptr + i, mask=m, other=0.0)
    tl.store(pin_ptr + i * 2, cg * tl.sin(ph), mask=m)
    tl.store(pin_ptr + i * 2 + 1, cg * tl.cos(ph), mask=m)


@triton.jit
def _stage2_post_kernel(yb_ptr, d_ptr, tab_ptr, ring_ptr, cap, s, br, n, BLOCK: tl.constexpr):
    """リング B2 の [S2 + i] に [s·y + br, s·U, s·V] (y は遅延を合わせた輝度 yb[i]、[U, V] は検波の出力 d (n, 2))。"""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    y = tl.load(yb_ptr + i, mask=m, other=0.0)
    d0 = tl.load(d_ptr + i * 2, mask=m, other=0.0)
    d1 = tl.load(d_ptr + i * 2 + 1, mask=m, other=0.0)
    r = (tl.load(tab_ptr).to(tl.int64) + i) % cap
    r = tl.where(r < 0, r + cap, r)  # 起動直後は S2 < 0
    tl.store(ring_ptr + r * 3, s * y + br, mask=m)
    tl.store(ring_ptr + r * 3 + 1, s * d0, mask=m)
    tl.store(ring_ptr + r * 3 + 2, s * d1, mask=m)


def stage1_post(y, ch, f, off, comb, k0, ring, cap, staging, n):
    BLOCK = 512
    _stage1_post_kernel[(triton.cdiv(n, BLOCK),)](y, y.stride(0), ch, ch.shape[0], f, int(off), k0, ring, cap, staging, n,
                                                  COMB=bool(comb), NF=f.shape[0], BLOCK=BLOCK)  # fmt: skip


def stage2_mid(y, ch, f, off, comb, gon, ph, comb_gain, sat2, yb, dy, pin, n):
    BLOCK = 512
    _stage2_mid_kernel[(triton.cdiv(n, BLOCK),)](y, ch, ch.shape[0], f, int(off), gon, ph, float(comb_gain), float(sat2), yb,
                                                 int(dy), pin, n, COMB=bool(comb), NF=f.shape[0], BLOCK=BLOCK)  # fmt: skip


def stage2_post(yb, d, tab, ring, cap, s, br, n):
    BLOCK = 512
    _stage2_post_kernel[(triton.cdiv(n, BLOCK),)](yb, d, tab, ring, cap, float(s), float(br), n, BLOCK=BLOCK)
