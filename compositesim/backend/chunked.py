"""線形ブロックのセグメント並列・厳密評価 (PyTorch、GPU / CPU)。

線形系 x_{k+1} = A x_k + B u_k, y_k = C x_k + D u_k を、長さ L のチャンクに分けて評価する。
ウォームアップによる近似ではなく、逐次計算と (丸め誤差を除いて) 同じ結果になる。

1. チャンク内の零状態応答:   Y_s += U_s @ T        (T はインパルス応答のテプリッツ行列。D 項を含む)
2. チャンクが状態に残す分:   e_s  = U_s @ K        (K[jj] = A^{L-1-jj} B)
3. チャンク先頭の状態:       x_{s+1} = F x_s + e_s (F = A^L)。Kogge–Stone の並列プレフィックスで log2(S) 段
4. 先頭状態からの応答:       Y_s += x_s @ P        (P[k] = C A^k)

どれも行列積なので GPU で効率よく動き、カーネル数はチャンク数によらず O(log S) に収まる。
状態は実数形 (`DiscreteModal.to_real`) を使う。1 サンプルあたりの計算量は 2·(L·m·p + d·(m + p)) flop + スキャンの分。
"""

from __future__ import annotations

import numpy as np
import torch

from ..circuit.discretize import DiscreteModal


class ChunkedLinear:
    def __init__(self, dm: DiscreteModal, n_samples: int, chunk: int = 70, device: str | torch.device = "cuda", dtype: torch.dtype = torch.float32):
        if n_samples % chunk:
            raise ValueError(f"サンプル数 {n_samples} がチャンク長 {chunk} で割り切れません")
        A, B, C, D = dm.to_real()
        self.dm = dm
        self.n, self.L = n_samples, chunk
        self.S = n_samples // chunk
        self.d, self.m, self.p = A.shape[0], B.shape[1], C.shape[0]
        self.device, self.dtype = torch.device(device), dtype
        L, d, m, p = self.L, self.d, self.m, self.p

        # Ak[i] = A^i (i = 0..L)
        Ak = np.empty((L + 1, d, d))
        Ak[0] = np.eye(d)
        for i in range(1, L + 1):
            Ak[i] = A @ Ak[i - 1]
        CA = np.einsum("od,kde->koe", C, Ak[:L])  # (L, p, d): C A^k
        AB = np.einsum("kde,ej->kdj", Ak[:L], B)  # (L, d, m): A^k B
        h = np.einsum("od,kdj->koj", C, AB)  # (L, p, m): h[k] = C A^k B

        # テプリッツ: Tm[(jj, j), (k, o)] = h[k-1-jj][o, j] (jj < k)、D[o, j] (jj == k)
        Tm = np.zeros((L, m, L, p))
        for k in range(L):
            Tm[k, :, k, :] = D.T
            for jj in range(k):
                Tm[jj, :, k, :] = h[k - 1 - jj].T
        K = np.ascontiguousarray(AB[::-1].transpose(0, 2, 1)).reshape(L * m, d)  # K[(jj, j)] = (A^{L-1-jj} B)[:, j]
        P = CA.transpose(2, 0, 1).reshape(d, L * p)  # P[i, (k, o)] = (C A^k)[o, i]

        F = Ak[L]
        n_levels = int(np.ceil(np.log2(self.S + 1))) if self.S > 0 else 0
        Fpow = []
        Fp = F.copy()
        for _ in range(n_levels):
            Fpow.append(Fp.T.copy())  # 行ベクトル形で x @ F^T
            Fp = Fp @ Fp

        to = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)  # noqa: E731
        self.Tm = to(Tm.reshape(L * m, L * p))
        self.K = to(K)
        self.P = to(P)
        self.Fpow = [to(f) for f in Fpow]
        self.flops_per_sample = 2 * (L * m * p + d * m + d * p) + 2 * d * d * n_levels * (self.S + 1) / n_samples

    def initial_state(self, u_dc: np.ndarray | None = None) -> torch.Tensor:
        z = self.dm.initial_state(u_dc)
        return torch.as_tensor(self.dm.state_to_real(z), dtype=self.dtype, device=self.device)

    def forward(self, u: torch.Tensor, x0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """u: (N, m)、x0: (d,) → (y: (N, p), 終端状態: (d,))"""
        U = u.reshape(self.S, self.L * self.m)
        Y = U @ self.Tm
        if self.d == 0:
            return Y.reshape(self.n, self.p), x0
        w = torch.cat([x0[None, :], U @ self.K], dim=0)  # w[0] = x0, w[s+1] = e_s
        off = 1
        for Fp in self.Fpow:  # 包含的プレフィックス: w[s] = Σ_{r≤s} F^{s-r} w[r]
            w = torch.cat([w[:off], w[off:] + w[:-off] @ Fp], dim=0)
            off *= 2
        Y = Y + w[: self.S] @ self.P
        return Y.reshape(self.n, self.p), w[self.S]

    __call__ = forward


class GraphRunner:
    """CUDA Graph で forward を 1 回の起動にまとめる (カーネル起動のオーバーヘッドを除く)。"""

    def __init__(self, op: ChunkedLinear, warmup: int = 3):
        self.op = op
        self.u = torch.zeros((op.n, op.m), dtype=op.dtype, device=op.device)
        self.x0 = torch.zeros((op.d,), dtype=op.dtype, device=op.device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                op(self.u, self.x0)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.y, self.x_end = op(self.u, self.x0)

    def __call__(self, u: torch.Tensor, x0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.u.copy_(u)
        self.x0.copy_(x0)
        self.graph.replay()
        return self.y, self.x_end
