"""固定長のブロックで回すストリーム処理の部品 (CUDA Graph に取り込めるように、状態はその場で更新する)。"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl


class StreamFir:
    """因果的な FIR y[k] = Σ_m h[m] x[k − m] (`receiver.filters.Fir` と同じ)。1 回の長さは n で固定。"""

    def __init__(self, h: np.ndarray, x_init: float, n: int, device, dtype=torch.float32):
        h = np.asarray(h, dtype=float)
        self.nh = len(h) - 1
        if n < self.nh:
            raise ValueError("ブロックが FIR より短い")
        self.n = n
        self.h = torch.as_tensor(h[::-1].copy(), dtype=dtype, device=device).view(1, 1, -1)
        self.buf = torch.full((self.nh + n,), float(x_init), dtype=dtype, device=device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.buf[self.nh :].copy_(x)
        y = torch.nn.functional.conv1d(self.buf.view(1, 1, -1), self.h).view(-1)
        if self.nh:
            self.buf[: self.nh].copy_(self.buf[self.n :])
        return y


class StreamDelay:
    """整数サンプルの遅延 (`receiver.filters.Delay` と同じ)。1 回の長さは n で固定。"""

    def __init__(self, d: int, x_init: float, n: int, device, dtype=torch.float32):
        self.d, self.n = int(d), n
        if n < self.d:
            raise ValueError("ブロックが遅延より短い")
        self.buf = torch.full((self.d + n,), float(x_init), dtype=dtype, device=device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.d == 0:
            return x
        self.buf[self.d :].copy_(x)
        y = self.buf[: self.n].clone()
        self.buf[: self.d].copy_(self.buf[self.n :])
        return y


class StreamFracDelay:
    """小数サンプルの遅延 (`receiver.filters.FracDelay` と同じ: 整数の遅延 + 2·half タップの補間 FIR)。"""

    def __init__(self, d: float, x_init: float, n: int, device, half: int = 16, dtype=torch.float32):
        from ..receiver.filters import frac_delay_taps

        n_int = int(np.floor(d))
        mu = d - n_int
        if n_int < half:
            raise ValueError(f"遅延 {d} は窓の片側 {half} 以上にしてください")
        if mu == 0.0:
            self.delay, self.fir = StreamDelay(n_int, x_init, n, device, dtype), None
        else:
            self.delay = StreamDelay(n_int - half + 1, x_init, n, device, dtype)
            self.fir = StreamFir(frac_delay_taps(mu, half), x_init, n, device, dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = self.delay(x)
        return y if self.fir is None else self.fir(y)


class Ring:
    """絶対番号で読み書きするリングバッファ (cap, c)。位置は (k mod cap)。"""

    def __init__(self, cap: int, c: int, device, dtype=torch.float32):
        self.cap = cap
        self.data = torch.zeros((cap, c), dtype=dtype, device=device)

    def write(self, k0: torch.Tensor, ar: torch.Tensor, x: torch.Tensor) -> None:
        """k0 (int64 の 0 次元か (1,)) から x (n, c) を書く。ar = arange(n)。"""
        self.data.index_copy_(0, torch.remainder(k0 + ar, self.cap), x)

    def read(self, k: torch.Tensor) -> torch.Tensor:
        return self.data[torch.remainder(k, self.cap)]


@triton.jit
def _add_noise_kernel(x_ptr, k0_ptr, n, seed, scale, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    k0 = tl.load(k0_ptr)
    r = tl.randn(seed, (k0 + i).to(tl.uint32))
    x = tl.load(x_ptr + i, mask=m, other=0.0)
    tl.store(x_ptr + i, x + scale * r, mask=m)


def add_noise_(x: torch.Tensor, k0: torch.Tensor, seed: int, scale: float) -> None:
    """x に白色雑音 (標準偏差 scale) をその場で足す。乱数は (seed, 絶対サンプル番号) で決まる (区切り方によらない)。"""
    n = x.shape[0]
    BLOCK = 1024
    _add_noise_kernel[(triton.cdiv(n, BLOCK),)](x, k0, n, int(seed), float(scale), BLOCK=BLOCK)
