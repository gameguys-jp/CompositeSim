"""チャンク並列の線形演算子 (`ChunkedLinear` のモーダル形) の Triton カーネル。

1. 対角のスキャン `DiagScan`: モードごとの 1 次漸化式 w[r] = μ w[r−1] + q[r] (複素) を、タイル (R·C 行) ごとに並列に解く。
   - 列 q は q[r] = b[r − shift] (r ≥ shift)、q[0] = z0 (shift = 1 のとき)。shift = 1 なら w[r] はチャンク r の先頭の状態
     (初期値 z0 から始める排他的なスキャン)、w[S] は終わりの状態になる。
   - 写すだけの列 (チャンクをまたいで数チャンクで減衰しきるモードの射影) は、列ごとのずらし h で
     w[r] = b[r − h] (r ≥ h)、w[h − 1] = z0、それより前は 0。
   - 3 回の起動: (A) タイルごとに 0 から始めたスキャンとタイルの終わりの値 (と写す列)、(B) タイルをまたぐ繰り越し
     (タイル数だけの逐次)、(C) 繰り越し μ^{j+1}·carry を足す。
2. エピローグ `epilogue`: Y = Y_zs + w @ P (チャンク内の零状態応答に、チャンクの先頭の状態からの応答を足す) を連続した出力に書く。

μ の累乗を掛け算の連鎖で作ると、μ を float32 に丸めた誤差 δ が μ^j で j 倍になる (|μ| ≈ 1 の遅いモード、結合容量などで
1e-5 に達する)。そこで累乗はすべて float64 で前計算した表から引き、丸めは 1 回 (繰り越しは 2 回) にする:

- タイル (R × C 行) を R 行 × C 列に並べ、行の中の和は テプリッツ T[c', c] = μ^{c−c'} (c ≥ c') との行列積。
- 行の終わりの値 E[r] から、行の先頭に入る状態 Σ_{r'<r} μ^{C(r−1−r')} E[r']。w[r, c] = (行の中の和) + μ^{c+1}·(それ)。
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

TILE_R = 32
TILE_C = 32
FAST_COLS = 8  # 写す列のプログラム 1 つが受け持つ列数
GROUP_MODES = 1  # スキャンのプログラム 1 つが順に回すモードの数


@triton.jit
def _scan_local_kernel(b_ptr, stride_b, z0_ptr, w_ptr, stride_w, end_ptr, p1_ptr, pc_ptr, sh_ptr, n_rows, n_tiles, n_modes,
                       n_groups, copy0, n_copy, SHIFT: tl.constexpr, R: tl.constexpr, C: tl.constexpr, GM: tl.constexpr,
                       FB: tl.constexpr):  # fmt: skip
    """(A) プログラム (g, t): モードの組 g (GM 個) のタイル t を 0 から始めてスキャンする。g ≥ n_groups は写す列。

    組のモードを 1 つのプログラムで順に回すのは、列の飛んだ読み書き (行ごとに数バイト) をキャッシュでまとめるため。
    """
    g = tl.program_id(0)
    t = tl.program_id(1)
    if g < n_groups:
        ir = tl.arange(0, R)
        ic = tl.arange(0, C)
        dd = ic[None, :] - ic[:, None]
        tm = dd >= 0
        d2 = ir[:, None] - 1 - ir[None, :]
        qm = d2 >= 0
        loc = ir[:, None] * C + ic[None, :]
        row = t * R * C + loc
        src = row - SHIFT
        m = (row < n_rows) & (src >= 0)
        mo = row < n_rows
        for k in range(GM):
            i = g * GM + k
            if i < n_modes:
                p1 = p1_ptr + i * 2 * (C + 1)
                pc = pc_ptr + i * 2 * (R + 1)
                Tr = tl.load(p1 + tl.maximum(dd, 0), mask=tm, other=0.0)
                Ti = tl.load(p1 + C + 1 + tl.maximum(dd, 0), mask=tm, other=0.0)
                Qr = tl.load(pc + tl.maximum(d2, 0), mask=qm, other=0.0)
                Qi = tl.load(pc + R + 1 + tl.maximum(d2, 0), mask=qm, other=0.0)
                Hr = tl.load(p1 + 1 + ic)  # μ^{c+1}
                Hi = tl.load(p1 + C + 1 + 1 + ic)
                br = tl.load(b_ptr + src * stride_b + i, mask=m, other=0.0)
                bi = tl.load(b_ptr + src * stride_b + n_modes + i, mask=m, other=0.0)
                if SHIFT:
                    br = tl.where(row == 0, tl.load(z0_ptr + i), br)
                    bi = tl.where(row == 0, tl.load(z0_ptr + n_modes + i), bi)
                lr = tl.dot(br, Tr, input_precision="ieee") - tl.dot(bi, Ti, input_precision="ieee")
                li = tl.dot(br, Ti, input_precision="ieee") + tl.dot(bi, Tr, input_precision="ieee")
                Er = tl.sum(tl.where(ic[None, :] == C - 1, lr, 0.0), axis=1)
                Ei = tl.sum(tl.where(ic[None, :] == C - 1, li, 0.0), axis=1)
                ar = tl.sum(Qr * Er[None, :] - Qi * Ei[None, :], axis=1)
                ai = tl.sum(Qr * Ei[None, :] + Qi * Er[None, :], axis=1)
                wr = lr + Hr[None, :] * ar[:, None] - Hi[None, :] * ai[:, None]
                wi = li + Hr[None, :] * ai[:, None] + Hi[None, :] * ar[:, None]
                tl.store(w_ptr + row * stride_w + i, wr, mask=mo)
                tl.store(w_ptr + row * stride_w + n_modes + i, wi, mask=mo)
                # タイルの終わり (いっぱいのタイルの最後の行) の値。最後のタイルの分は使わない
                er = tl.sum(tl.sum(tl.where(loc == R * C - 1, wr, 0.0), axis=1), axis=0)
                ei = tl.sum(tl.sum(tl.where(loc == R * C - 1, wi, 0.0), axis=1), axis=0)
                tl.store(end_ptr + (i * n_tiles + t) * 2, er)
                tl.store(end_ptr + (i * n_tiles + t) * 2 + 1, ei)
    else:
        jj = (g - n_groups) * FB + tl.arange(0, FB)
        mj = jj < n_copy
        col = copy0 + jj
        sh = tl.load(sh_ptr + jj, mask=mj, other=1)
        crow = t * R * C + tl.arange(0, R * C)  # (Triton は if の両側で同じ名前の型がそろっている必要があるので別の名前)
        csrc = crow[:, None] - sh[None, :]
        cm = (crow < n_rows)[:, None] & mj[None, :]
        q = tl.load(b_ptr + csrc * stride_b + col[None, :], mask=cm & (csrc >= 0), other=0.0)
        cz = tl.load(z0_ptr + col, mask=mj, other=0.0)
        q = tl.where(csrc == -1, cz[None, :], q)
        tl.store(w_ptr + crow[:, None] * stride_w + col[None, :], q, mask=cm)


@triton.jit
def _scan_carry_kernel(end_ptr, carry_ptr, pc_ptr, n_tiles, n_modes, R: tl.constexpr, BM: tl.constexpr):
    """(B) タイル t の先頭に入る状態 carry[t] = μ^{RC} carry[t−1] + E[t−1] (carry[0] = 0)。モードはベクトルで。"""
    im = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = im < n_modes
    pc = pc_ptr + im * 2 * (R + 1)
    mr = tl.load(pc + R, mask=mm, other=0.0)  # μ^{C·R}
    mi = tl.load(pc + R + 1 + R, mask=mm, other=0.0)
    cr = tl.zeros([BM], dtype=tl.float32)
    ci = tl.zeros([BM], dtype=tl.float32)
    for t in range(1, n_tiles):
        er = tl.load(end_ptr + (im * n_tiles + t - 1) * 2, mask=mm, other=0.0)
        ei = tl.load(end_ptr + (im * n_tiles + t - 1) * 2 + 1, mask=mm, other=0.0)
        nr = mr * cr - mi * ci + er
        ni = mr * ci + mi * cr + ei
        cr, ci = nr, ni
        tl.store(carry_ptr + (im * n_tiles + t) * 2, cr, mask=mm)
        tl.store(carry_ptr + (im * n_tiles + t) * 2 + 1, ci, mask=mm)


@triton.jit
def _scan_fix_kernel(w_ptr, stride_w, carry_ptr, p1_ptr, pc_ptr, n_rows, n_tiles, n_modes, R: tl.constexpr, C: tl.constexpr,
                     GM: tl.constexpr):  # fmt: skip
    """(C) タイル t ≥ 1 の行 (局所の番号 j = r·C + c) に μ^{j+1}·carry[t] を足す。μ^{j+1} = μ^{c+1}·μ^{C·r}。"""
    g = tl.program_id(0)
    t = tl.program_id(1) + 1
    ir = tl.arange(0, R)
    ic = tl.arange(0, C)
    row = t * R * C + ir[:, None] * C + ic[None, :]
    m = row < n_rows
    for k in range(GM):
        i = g * GM + k
        if i < n_modes:
            p1 = p1_ptr + i * 2 * (C + 1)
            pc = pc_ptr + i * 2 * (R + 1)
            Hr = tl.load(p1 + 1 + ic)
            Hi = tl.load(p1 + C + 1 + 1 + ic)
            Gr = tl.load(pc + ir)
            Gi = tl.load(pc + R + 1 + ir)
            cr = tl.load(carry_ptr + (i * n_tiles + t) * 2)
            ci = tl.load(carry_ptr + (i * n_tiles + t) * 2 + 1)
            # g = μ^{C·r}·carry、w += μ^{c+1}·g
            gr = Gr * cr - Gi * ci
            gi = Gr * ci + Gi * cr
            pr = w_ptr + row * stride_w + i
            pi = w_ptr + row * stride_w + n_modes + i
            wr = tl.load(pr, mask=m, other=0.0) + Hr[None, :] * gr[:, None] - Hi[None, :] * gi[:, None]
            wi = tl.load(pi, mask=m, other=0.0) + Hr[None, :] * gi[:, None] + Hi[None, :] * gr[:, None]
            tl.store(pr, wr, mask=m)
            tl.store(pi, wi, mask=m)


def power_tables(mu: np.ndarray, device, R: int = TILE_R, C: int = TILE_C) -> tuple[torch.Tensor, torch.Tensor]:
    """スキャンの累乗の表 (float64 で計算して float32 に丸める)。mu: 複素 (n_modes,)。"""
    mu = np.asarray(mu, dtype=complex)
    p1 = mu[:, None] ** np.arange(C + 1)[None, :]
    pc = (mu**C)[:, None] ** np.arange(R + 1)[None, :]

    def f(p):
        return torch.as_tensor(np.stack([p.real, p.imag], axis=1), dtype=torch.float32, device=device).contiguous()

    return f(p1), f(pc)


class DiagScan:
    """n_rows 行の対角のスキャン (形は固定。作業用の配列を持つので CUDA Graph に取り込める)。

    列の並び: [実部 (n_modes) | 虚部 (n_modes) | 写す列 (len(copy_shifts)) | 残り (触らない)]。
    copy_shifts: 写す列ごとのずらし (1 以上)。
    """

    def __init__(self, mu: np.ndarray, n_rows: int, device, copy_shifts=(), shift: int = 1, tile=(TILE_R, TILE_C), num_warps: int = 4):
        sh = np.asarray(copy_shifts, dtype=np.int32).reshape(-1)
        if sh.size and sh.min() < 1:
            raise ValueError("写す列のずらしは 1 以上")
        self.n_modes, self.n_fast, self.n_rows, self.shift = len(mu), int(sh.size), int(n_rows), int(shift)
        self.sh = torch.as_tensor(np.append(sh, 1), dtype=torch.int32, device=device)
        self.R, self.C, self.nw = int(tile[0]), int(tile[1]), int(num_warps)
        self.tables = power_tables(mu if len(mu) else np.zeros(1), device, self.R, self.C)
        self.n_tiles = triton.cdiv(self.n_rows, self.R * self.C)
        f32 = dict(dtype=torch.float32, device=device)
        self.end = torch.zeros((max(self.n_modes, 1), self.n_tiles, 2), **f32)
        self.carry = torch.zeros((max(self.n_modes, 1), self.n_tiles, 2), **f32)

    def __call__(self, b: torch.Tensor, w: torch.Tensor, z0: torch.Tensor | None = None) -> torch.Tensor:
        """b: (n_rows − shift 行以上, 列)、w: (n_rows, 列) に書く (b と w は別の配列。列は連続していること)。z0: (列,)。"""
        if b.stride(1) != 1 or w.stride(1) != 1:
            raise ValueError("列は連続していること")
        if (self.shift or self.n_fast) and z0 is None:
            raise ValueError("z0 が要る")
        p1, pc = self.tables
        nf_prog = triton.cdiv(self.n_fast, FAST_COLS)
        n_groups = triton.cdiv(self.n_modes, GROUP_MODES)
        if n_groups + nf_prog == 0:
            return w
        z0 = w if z0 is None else z0
        _scan_local_kernel[(n_groups + nf_prog, self.n_tiles)](
            b, b.stride(0), z0, w, w.stride(0), self.end, p1, pc, self.sh, self.n_rows, self.n_tiles, self.n_modes, n_groups,
            2 * self.n_modes, self.n_fast, SHIFT=self.shift, R=self.R, C=self.C, GM=GROUP_MODES, FB=FAST_COLS, num_warps=self.nw,
        )  # fmt: skip
        if self.n_modes and self.n_tiles > 1:
            BM = 16
            _scan_carry_kernel[(triton.cdiv(self.n_modes, BM),)](self.end, self.carry, pc, self.n_tiles, self.n_modes, R=self.R, BM=BM)
            _scan_fix_kernel[(n_groups, self.n_tiles - 1)](w, w.stride(0), self.carry, p1, pc, self.n_rows, self.n_tiles,
                                                          self.n_modes, R=self.R, C=self.C, GM=GROUP_MODES, num_warps=self.nw)  # fmt: skip
        return w


@triton.jit
def _epilogue_kernel(z_ptr, stride_z, w_ptr, stride_w, p_ptr, y_ptr, S, c, Lp,
                     BS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):  # fmt: skip
    """Y[s, j] = Z[s, j] + Σ_i w[s, i] P[i, j] (s < S, j < Lp)。Y は連続 (S, Lp)。"""
    s = tl.program_id(0) * BS + tl.arange(0, BS)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    ms = s < S
    mj = j < Lp
    acc = tl.load(z_ptr + s[:, None] * stride_z + j[None, :], mask=ms[:, None] & mj[None, :], other=0.0)
    for k0 in range(0, c, BK):
        k = k0 + tl.arange(0, BK)
        mk = k < c
        w = tl.load(w_ptr + s[:, None] * stride_w + k[None, :], mask=ms[:, None] & mk[None, :], other=0.0)
        p = tl.load(p_ptr + k[:, None] * Lp + j[None, :], mask=mk[:, None] & mj[None, :], other=0.0)
        acc += tl.dot(w, p, input_precision="ieee")
    tl.store(y_ptr + s[:, None] * Lp + j[None, :], acc, mask=ms[:, None] & mj[None, :])


def epilogue(z: torch.Tensor, w: torch.Tensor, P: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """out (S, Lp) = z (S, Lp、行の間隔は任意) + w (S 行以上, c) @ P (c, Lp)。"""
    S, Lp = out.shape
    c = P.shape[0]
    if z.stride(1) != 1 or w.stride(1) != 1 or not P.is_contiguous() or not out.is_contiguous():
        raise ValueError("列は連続していること")
    BS, BN, BK = 64, 64, 16
    _epilogue_kernel[(triton.cdiv(S, BS), triton.cdiv(Lp, BN))](z, z.stride(0), w, w.stride(0), P, out, S, c, Lp,
                                                               BS=BS, BN=BN, BK=BK, num_warps=4)  # fmt: skip
    return out
