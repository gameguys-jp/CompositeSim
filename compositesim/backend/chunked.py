"""線形ブロックのセグメント並列・厳密評価 (PyTorch、GPU / CPU)。

線形系 x_{k+1} = A x_k + B u_k, y_k = C x_k + D u_k を、長さ L のチャンクに分けて評価する。
ウォームアップによる近似ではなく、逐次計算と (丸め誤差を除いて) 同じ結果になる。

1. チャンク内の零状態応答:   Y_s += U_s @ T        (T はインパルス応答のテプリッツ行列。D 項を含む)
2. チャンクが状態に残す分:   e_s  = U_s @ K        (K[jj] = A^{L-1-jj} B)
3. チャンク先頭の状態:       x_{s+1} = F x_s + e_s (F = A^L)。Kogge–Stone の並列プレフィックスで log2(S) 段
4. 先頭状態からの応答:       Y_s += x_s @ P        (P[k] = C A^k)

どれも行列積なので GPU で効率よく動き、カーネル数はチャンク数によらず O(log S) に収まる。

scan="modal" (CUDA で A を条件よく対角化できるときの既定): 3. を A の固有ベクトルの座標 (複素) で行う。
F が対角になるので、モードごとの 1 次漸化式を Triton のスキャンで解く (`scan_triton.DiagScan`)。
- 固有値分解は A の連結成分 (疎な配置) ごとに行う (別の成分の重根で基底があいまいにならないように)。
- J チャンク (terms) で減衰しきるモード (|λ|^{J·L} < 1e-10、ほぼ 0 の固有値や縮退に近い組を含む) はスキャンしない。
  x_s のその成分は Σ_{j<J} F^j P_n e_{s−1−j} (P_n = I − P_s、P_s は残りのモードへの射影) で、F^j P_n の低ランクの
  因子の座標を j + 1 行ずらして写すだけにする (固有ベクトルを使わないので、条件の悪い組でもよい)。
  J は 1 から増やし、遅いモードを条件よく対角化できる最小のものを選ぶ。
- 残りのモードは、実の固有値と共役対の片方 (虚部が正) だけを持ち、実の状態は x = Re(Ṽ z) (共役対は係数 2) で戻す。
- K と P は前もって座標を変えておくので、行列積の回数は変わらない。

taps (入力 j = 信号 s_j の lag_j サンプル前、lag ≤ L) を渡すと、入力は信号の列 (N + H, n_sig) (H = 最大の遅れ。
先頭の H 行は前の呼び出しの最後のサンプル) になる。チャンク s は行 [s·L, s·L + L + H) の重なった窓として読み、テプリッツと
K は窓の行に並べ替えておく (遅れたタップを組み立てない。FIR の前処理も遅れのタップとしてここに畳み込める)。
窓は「チャンクの L 行」と「その前の H 行」の 2 つの行列積に分けて読む (どちらも行の間隔 L·n_sig の、コピーの要らない形)。
状態は実数形 (`DiscreteModal.to_real`) を使う。1 サンプルあたりの計算量は 2·(L·m·p + d·(m + p)) flop + スキャンの分。
"""

from __future__ import annotations

import numpy as np
import torch

from ..circuit.discretize import DiscreteModal


class ChunkedLinear:
    def __init__(self, dm: DiscreteModal | None, n_samples: int, chunk: int = 70, device: str | torch.device = "cuda", dtype: torch.dtype = torch.float32, matrices=None,
                 scan: str = "auto", max_cond: float = 100.0, taps: list[tuple[int, int]] | None = None,
                 max_terms: int = 3):  # fmt: skip
        if n_samples % chunk:
            raise ValueError(f"サンプル数 {n_samples} がチャンク長 {chunk} で割り切れません")
        A, B, C, D = dm.to_real() if matrices is None else (np.asarray(m, dtype=float) for m in matrices)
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
        self.taps = taps
        self.H = 0
        if taps is not None:  # 窓の行 (jj + H − lag, 信号) に並べ替える
            if len(taps) != m:
                raise ValueError("taps の数が入力の数と違います")
            self.n_sig = 1 + max(sg for sg, _ in taps)
            H = self.H = max(lag for _, lag in taps)
            if H > L or min(lag for _, lag in taps) < 0:
                raise ValueError("タップの遅れは 0 以上、チャンク長以下")
            Tw = np.zeros((L + H, self.n_sig, L, p))
            Kw = np.zeros((L + H, self.n_sig, d))
            K3 = K.reshape(L, m, d)
            for j, (sg, lag) in enumerate(taps):
                Tw[H - lag : H - lag + L, sg] += Tm[:, j]
                Kw[H - lag : H - lag + L, sg] += K3[:, j]
            Tm = Tw
            K = Kw.reshape((L + H) * self.n_sig, d)

        F = Ak[L]
        n_levels = int(np.ceil(np.log2(self.S + 1))) if self.S > 0 else 0
        Fpow = []
        Fp = F.copy()
        for _ in range(n_levels):
            Fpow.append(Fp.T.copy())  # 行ベクトル形で x @ F^T
            Fp = Fp @ Fp

        to = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)  # noqa: E731
        self.Tm = to(Tm.reshape(-1, L * p))
        self.K = to(K)
        self._nh = self.H * (self.n_sig if taps is not None else 0)  # 窓の前の H 行の分の行列の行数
        self.P = to(P)
        self.Fpow = [to(f) for f in Fpow]
        self.modal = None
        if scan not in ("auto", "modal", "kogge"):
            raise ValueError(scan)
        if scan != "kogge" and d and self.device.type == "cuda" and dtype == torch.float32:
            md = None
            for J in range(1, max_terms + 1):
                md = _modal_coords(A, L, max_cond, terms=J)
                if md is not None:
                    break
            if md is None and scan == "modal":
                raise ValueError("A を条件よく対角化できません")
            if md is not None:
                self._init_modal(md, K, P, to)
        self.flops_per_sample = 2 * (L * m * p + d * m + d * p) + 2 * d * d * n_levels * (self.S + 1) / n_samples

    def _init_modal(self, md, K: np.ndarray, P: np.ndarray, to) -> None:
        from .scan_triton import DiagScan

        lam, W, Vt, groups = md  # z = W x、x = Re(Vt z) + Σ_j X_j (Y_j の座標を j 行ずらした値)
        d = self.d
        Kc = K @ W.T  # (L·m, dk)
        Pc = Vt.T @ P  # (dk, L·p)
        Kx, Px, X0, Xe = [Kc.real, Kc.imag], [Pc.real, -Pc.imag], [W.real.T, W.imag.T], [Vt.real.T, -Vt.imag.T]
        shifts = []
        for j, Xj, Yj in groups:
            Kx.append(K @ Yj.T)
            Px.append(Xj.T @ P)
            X0.append(Yj.T)
            Xe.append(Xj.T)
            shifts += [j] * Yj.shape[0]
        c = sum(k.shape[1] for k in Kx)
        pad = -c % 4  # 列数を 4 の倍数にする (行列積が整列したカーネルを使える。足した列は 0)
        if pad:
            Kx.append(np.zeros((K.shape[0], pad)))
            Px.append(np.zeros((pad, P.shape[1])))
            X0.append(np.zeros((d, pad)))
            Xe.append(np.zeros((pad, d)))
        c += pad
        f32 = dict(dtype=self.dtype, device=self.device)
        self.modal = dict(
            K=to(np.hstack(Kx)), P=to(np.vstack(Px)), W=to(np.hstack(X0)), V=to(np.vstack(Xe)), dk=len(lam),
            fast=bool(groups), terms=max([j for j, _, _ in groups], default=1), cols=c,
            scan=DiagScan(lam**self.L, self.S + 1, self.device, copy_shifts=shifts),
            b=torch.zeros((self.S, c), **f32), w=torch.zeros((self.S + 1, c), **f32), z0=torch.zeros((1, c), **f32),
        )  # fmt: skip

    @classmethod
    def from_matrices(cls, A, B, C, D, n_samples: int, chunk: int = 70, device="cuda", dtype=torch.float32,
                      taps: list[tuple[int, int]] | None = None, **kw) -> ChunkedLinear:  # fmt: skip
        """実数の状態空間 x_{k+1} = A x_k + B u_k、y_k = C x_k + D u_k から作る。kw は scan・max_cond。"""
        return cls(None, n_samples, chunk, device, dtype, matrices=(A, B, C, D), taps=taps, **kw)

    def initial_state(self, u_dc: np.ndarray | None = None) -> torch.Tensor:
        z = self.dm.initial_state(u_dc)
        return torch.as_tensor(self.dm.state_to_real(z), dtype=self.dtype, device=self.device)

    def forward(self, u: torch.Tensor, x0: torch.Tensor, n_valid: int | torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """u: (N, m)、x0: (d,) → (y: (N, p), 終端状態: (d,))。taps を渡したときは u: (N + H, n_sig) (先頭 H 行は前のサンプル)。

        n_valid (チャンク長の倍数) を渡すと、先頭の n_valid サンプルの後の状態を返す (残りは詰め物とみなす)。
        テンソルで渡せば CUDA Graph の中でも長さを変えられる。
        """
        if self.taps is None:
            U = (u.reshape(self.S, self.L * self.m), None)
        else:
            if u.shape != (self.n + self.H, self.n_sig) or not u.is_contiguous():
                raise ValueError("窓の入力は連続した (n + H, n_sig)")
            Lw = self.L * self.n_sig
            U = (u[self.H :].view(self.S, Lw), u[: self.n].view(self.S, Lw)[:, : self._nh] if self.H else None)
        Y = self._mm(U, self.Tm)
        if self.d == 0:
            return Y.reshape(self.n, self.p), x0
        if self.modal is not None:
            return self._forward_modal(U, Y, x0, n_valid)
        w = torch.cat([x0[None, :], self._mm(U, self.K)], dim=0)  # w[0] = x0, w[s+1] = e_s
        off = 1
        for Fp in self.Fpow:  # 包含的プレフィックス: w[s] = Σ_{r≤s} F^{s-r} w[r]
            w = torch.cat([w[:off], w[off:] + w[:-off] @ Fp], dim=0)
            off *= 2
        Y = Y + w[: self.S] @ self.P
        if n_valid is None:
            return Y.reshape(self.n, self.p), w[self.S]
        if isinstance(n_valid, torch.Tensor):
            return Y.reshape(self.n, self.p), w.index_select(0, (n_valid // self.L).view(1))[0]
        if n_valid % self.L:
            raise ValueError(f"n_valid {n_valid} がチャンク長 {self.L} の倍数ではありません")
        return Y.reshape(self.n, self.p), w[n_valid // self.L]

    def _mm(self, U, M, out=None):
        """窓の入力 U = (チャンクの行, 前の H 行 or None) と行列 M (窓の行の順) の積。"""
        Um, Uh = U
        nh = self._nh
        Y = torch.mm(Um, M[nh:], out=out)
        if Uh is not None:
            Y = torch.addmm(Y, Uh, M[:nh], out=Y)
        return Y

    def _forward_modal(self, U, Y, x0, n_valid):
        md = self.modal
        b, w, z0 = md["b"], md["w"], md["z0"]  # 作業用 (呼び出しをまたいで使い回す。CUDA Graph でも同じメモリ)
        torch.mm(x0[None, :], md["W"], out=z0)
        self._mm(U, md["K"], out=b)  # (S, 2·dk [+ 写す列] [+ 詰め物])
        md["scan"](b, w, z0[0])  # w[s] = チャンク s の先頭の状態の座標 (w[S] は終わり)
        Y = torch.addmm(Y, w[: self.S], md["P"], out=Y)
        if n_valid is None:
            idx = w[self.S]
        elif isinstance(n_valid, torch.Tensor):
            idx = w.index_select(0, (n_valid // self.L).view(1))[0]
        else:
            if n_valid % self.L:
                raise ValueError(f"n_valid {n_valid} がチャンク長 {self.L} の倍数ではありません")
            idx = w[n_valid // self.L]
        return Y.reshape(self.n, self.p), idx @ md["V"]

    __call__ = forward


def _components(A: np.ndarray) -> list[list[int]]:
    """A の非零の配置の連結成分。"""
    nz = (A != 0) | (A.T != 0)
    seen = np.zeros(len(A), bool)
    out = []
    for i in range(len(A)):
        if seen[i]:
            continue
        comp, todo = [], [i]
        seen[i] = True
        while todo:
            j = todo.pop()
            comp.append(j)
            for q in np.nonzero(nz[j] & ~seen)[0]:
                seen[q] = True
                todo.append(int(q))
        out.append(sorted(comp))
    return out


def _modal_coords(A: np.ndarray, L: int, max_cond: float, tiny: float = 1e-10, terms: int = 1):
    """チャンクをまたぐ伝搬 F = A^L の、遅いモードの座標。(λ, W, Ṽ, groups) か None (条件が悪いとき)。

    z = W x (遅いモード |λ|^{terms·L} ≥ tiny: 実の固有値と共役対の片方)、x = Re(Ṽ z) + Pn x (Pn は残りのモードへの射影)。
    groups: [(j, X_j, Y_j)] (j = 1..terms) は F^{j−1} Pn = X_j Y_j の低ランクの因子 (Pn x_s = Σ_j X_j Y_j q_{s−j+1})。
    成分ごとに左右の固有ベクトルを求め、固有値の条件数が max_cond を超えたら None。
    """
    import scipy.linalg

    d = len(A)
    lams, Ws, Vs = [], [], []
    for comp in _components(A):
        Ab = A[np.ix_(comp, comp)]
        lam, vl, vr = scipy.linalg.eig(Ab, left=True, right=True)
        if not np.all(np.isfinite(lam)):
            return None
        slow = np.abs(lam) ** (L * terms) >= tiny
        scale = np.maximum(np.abs(lam), 1e-300)
        real = np.abs(lam.imag) <= 1e-12 * scale
        keep = slow & (real | (lam.imag > 0))
        if int((slow & real).sum() + 2 * (slow & (lam.imag > 0)).sum()) != int(slow.sum()):
            return None
        for i in np.nonzero(keep)[0]:
            wl = vl[:, i].conj()
            s = wl @ vr[:, i]
            if abs(s) * max_cond < np.linalg.norm(wl) * np.linalg.norm(vr[:, i]):
                return None
            w = np.zeros(d, complex)
            v = np.zeros(d, complex)
            w[comp] = wl / s
            v[comp] = vr[:, i] * (1.0 if real[i] else 2.0)
            lams.append(lam[i] if not real[i] else complex(lam[i].real))
            Ws.append(w)
            Vs.append(v)
    lam = np.array(lams, dtype=complex)
    W = np.array(Ws).reshape(len(lams), d)
    Vt = np.array(Vs).reshape(len(lams), d).T
    Ps = (Vt @ W).real  # 遅いモードへの射影
    Pn = np.eye(d) - Ps
    # 確かめる: 遅いモードは F を対角にし、残りのモードは terms チャンクで無視できる
    F = np.linalg.matrix_power(A, L)
    G = (Vt * (lam**L)[None, :]) @ W
    scale = max(1.0, np.abs(F).max())
    if np.abs(F @ Ps - G.real).max() > 1e-7 * scale or np.abs(Ps @ Ps - Ps).max() > 1e-8:
        return None
    if np.abs(np.linalg.matrix_power(F, terms) @ Pn).max() > 1e-7 * scale:
        return None
    groups = []
    M = Pn
    s0 = np.linalg.norm(Pn, 2)
    for j in range(1, terms + 1):
        Uu, sv, Vh = np.linalg.svd(M)
        r = int(np.sum(sv > 1e-12 * max(s0, 1.0)))
        if r:
            groups.append((j, Uu[:, :r] * sv[:r], Vh[:r]))
        M = F @ M
    return lam, W, Vt, groups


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


class SegmentScan:
    """x_{k+1} = A x_k + g_k の、各区間 (長さ seg) の先頭の状態 x_{s·seg} (s = 0..S) を並列に求める。

    区間内の寄与は A の累乗との積和 (1 回の行列積)、区間をまたぐ部分は Kogge–Stone の並列プレフィックス
    (F = A^seg)。係数 (A の累乗) は作るときに float64 で計算しておく。遅いモード (結合容量など) の軌跡を求めるのに使う。
    """

    def __init__(self, A: np.ndarray, seg: int, n_seg: int, device="cuda", dtype=torch.float32):
        A = np.atleast_2d(np.asarray(A, dtype=float))
        d = A.shape[0]
        self.d, self.seg, self.S = d, seg, n_seg
        P = [np.eye(d)]
        for _ in range(seg):
            P.append(A @ P[-1])
        # W[(i, j), e] = (A^{seg−1−i})[e, j] なので E_s = g_s (seg·d) @ W
        W = np.concatenate([P[seg - 1 - i].T for i in range(seg)], axis=0)
        self.W = torch.as_tensor(W, dtype=dtype, device=device)
        Fs, F, off = [], P[seg], 1
        while off < n_seg + 1:
            Fs.append(torch.as_tensor(F.T.copy(), dtype=dtype, device=device))
            F, off = F @ F, off * 2
        self.Fs = Fs

    def __call__(self, g: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        """g: (N, d)、x0: (d,)。返り値 (S + 1, d)。"""
        E = g[: self.S * self.seg].reshape(self.S, self.seg * self.d) @ self.W
        w = torch.cat([x0[None, :], E], dim=0)
        off = 1
        for Fp in self.Fs:
            w = torch.cat([w[:off], w[off:] + w[:-off] @ Fp], dim=0)
            off *= 2
        return w
