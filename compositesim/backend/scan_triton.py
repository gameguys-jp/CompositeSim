"""複素のモードごとの 1 次漸化式 w[r] = μ w[r−1] + b[r] の並列スキャン (Triton)。

`ChunkedLinear` のチャンクをまたぐ状態の伝搬 (F = A^L) を、A を対角化した座標で行うのに使う。

μ の累乗を掛け算の連鎖で作ると、μ を float32 に丸めた誤差 δ が μ^j で j 倍になる (|μ| ≈ 1 の遅いモード、
結合容量などで 1e-5 に達する)。そこで累乗はすべて float64 で前計算した表から引き、丸めは 1 回だけにする:

- タイル (R × C 行) を R 行 × C 列に並べ、行の中の和は テプリッツ T[c', c] = μ^{c−c'} (c ≥ c') との行列積。
- 行の終わりの値 E[r] から、行の先頭に入る状態 cin[r] = μ^{C·r} carry + Σ_{r'<r} μ^{C(r−1−r')} E[r']。
- w[r, c] = (行の中の和) + μ^{c+1} cin[r]。タイルの最後の値を次のタイルの carry にする。
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

TILE_R = 32
TILE_C = 32


@triton.jit
def _mode_scan_kernel(b_ptr, w_ptr, p1_ptr, pc_ptr, n_rows, stride_r, n_modes, R: tl.constexpr, C: tl.constexpr):
    """モード i (プログラム) の列: 実部は列 i、虚部は列 n_modes + i。w は b と同じ並び。

    p1: (n_modes, 2, C + 1) μ^0..μ^C、pc: (n_modes, 2, R + 1) μ^{0}, μ^{C}, …, μ^{C·R} ([実部, 虚部])。
    """
    i = tl.program_id(0)
    ir = tl.arange(0, R)
    ic = tl.arange(0, C)
    p1 = p1_ptr + i * 2 * (C + 1)
    pc = pc_ptr + i * 2 * (R + 1)
    # 行の中のテプリッツ (行 c'、列 c)
    dd = ic[None, :] - ic[:, None]
    tm = dd >= 0
    Tr = tl.load(p1 + tl.maximum(dd, 0), mask=tm, other=0.0)
    Ti = tl.load(p1 + C + 1 + tl.maximum(dd, 0), mask=tm, other=0.0)
    # 行をまたぐ: Q[r, r'] = μ^{C(r−1−r')} (r' < r)
    d2 = ir[:, None] - 1 - ir[None, :]
    qm = d2 >= 0
    Qr = tl.load(pc + tl.maximum(d2, 0), mask=qm, other=0.0)
    Qi = tl.load(pc + R + 1 + tl.maximum(d2, 0), mask=qm, other=0.0)
    Gr = tl.load(pc + ir)  # μ^{C·r}
    Gi = tl.load(pc + R + 1 + ir)
    Hr = tl.load(p1 + 1 + ic)  # μ^{c+1}
    Hi = tl.load(p1 + C + 1 + 1 + ic)
    cr = tl.zeros([], dtype=tl.float32)
    ci = tl.zeros([], dtype=tl.float32)
    loc = ir[:, None] * C + ic[None, :]
    for t0 in range(0, n_rows, R * C):
        row = t0 + loc
        m = row < n_rows
        br = tl.load(b_ptr + row * stride_r + i, mask=m, other=0.0)
        bi = tl.load(b_ptr + row * stride_r + n_modes + i, mask=m, other=0.0)
        lr = tl.dot(br, Tr, input_precision="ieee") - tl.dot(bi, Ti, input_precision="ieee")
        li = tl.dot(br, Ti, input_precision="ieee") + tl.dot(bi, Tr, input_precision="ieee")
        Er = tl.sum(tl.where(ic[None, :] == C - 1, lr, 0.0), axis=1)
        Ei = tl.sum(tl.where(ic[None, :] == C - 1, li, 0.0), axis=1)
        ar = tl.sum(Qr * Er[None, :] - Qi * Ei[None, :], axis=1) + Gr * cr - Gi * ci
        ai = tl.sum(Qr * Ei[None, :] + Qi * Er[None, :], axis=1) + Gr * ci + Gi * cr
        wr = lr + Hr[None, :] * ar[:, None] - Hi[None, :] * ai[:, None]
        wi = li + Hr[None, :] * ai[:, None] + Hi[None, :] * ar[:, None]
        tl.store(w_ptr + row * stride_r + i, wr, mask=m)
        tl.store(w_ptr + row * stride_r + n_modes + i, wi, mask=m)
        last = tl.minimum(n_rows - t0, R * C) - 1
        cr = tl.sum(tl.sum(tl.where(loc == last, wr, 0.0), axis=1), axis=0)
        ci = tl.sum(tl.sum(tl.where(loc == last, wi, 0.0), axis=1), axis=0)


def power_tables(mu: np.ndarray, device, R: int = TILE_R, C: int = TILE_C) -> tuple[torch.Tensor, torch.Tensor]:
    """スキャンの累乗の表 (float64 で計算して float32 に丸める)。mu: 複素 (n_modes,)。"""
    mu = np.asarray(mu, dtype=complex)
    p1 = mu[:, None] ** np.arange(C + 1)[None, :]
    pc = (mu**C)[:, None] ** np.arange(R + 1)[None, :]

    def f(p):
        return torch.as_tensor(np.stack([p.real, p.imag], axis=1), dtype=torch.float32, device=device).contiguous()

    return f(p1), f(pc)


def mode_scan(b: torch.Tensor, tables: tuple[torch.Tensor, torch.Tensor], out: torch.Tensor | None = None,
              n_modes: int | None = None) -> torch.Tensor:  # fmt: skip
    """b: (n_rows, 列) の先頭 2·n_modes 列 [実部 | 虚部] (float32) をスキャンする。tables: `power_tables`。

    out=b でその場で計算してよい (各プログラムは自分の列のタイルを読んでから書く)。out の残りの列は変えない。
    """
    n_rows, c = b.shape
    n_modes = c // 2 if n_modes is None else n_modes
    if b.stride(1) != 1:
        raise ValueError("b の列は連続していること")
    w = torch.empty_like(b) if out is None else out
    if n_modes == 0:
        return w
    p1, pc = tables
    _mode_scan_kernel[(n_modes,)](b, w, p1, pc, n_rows, b.stride(0), n_modes, R=TILE_R, C=TILE_C, num_warps=4)
    return w
