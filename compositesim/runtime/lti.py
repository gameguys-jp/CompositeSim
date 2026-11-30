"""実行時の線形ブロック (GPU、ストリーム処理)。

どの線形ブロックも、入力の「タップ」(今のサンプル u_k、前のサンプル u_{k−1}、D 項用の別の入力など) を並べた
ベクトル v_k に対する実数の状態空間

    x_{k+1} = A x_k + B v_k、  y_k = C x_k + D v_k

に直して、`ChunkedLinear` (チャンク化スキャン、逐次計算と丸め誤差の範囲で一致) で評価する。

- FOH (`DiscreteFoh`、受像機): z_k = Φ z_{k−1} + Γ0 u_{k−1} + Γ1 u_k、y_k = c z_k + D u°_k。
  状態を s_k = z_{k−1} にとると A = Φ、B = [Γ1, Γ0, 0]、C = cΦ、D = [cΓ1, cΓ0, D] (v_k = [u_k, u_{k−1}, u°_k])。
- 区間内のエッジつきの ZOH (`DiscreteModal`、生成側のロジック入力): エッジの位置 τ がどのエッジでも同じ
  (クロック → 出力の遅延が一定) なら、区間 k の入力は [0, τT) で u_{k−1}、[τT, T) で u_k なので線形で、
  B = [Γ − G_τ, G_τ]、D = [0, D] (v_k = [u_k, u_{k−1}]、時刻 kT の値は u_{k−1})。G_τ は `edge_weight`。
- 複数のブロック (同じ入力を共有する別の出力など) はブロック対角にまとめて 1 回の評価にする (カーネル起動を減らす)。

- 入力の前処理の FIR や遅延 (受像機の補償 FIR など) は、生の信号の遅れたタップとして系に畳み込む (`fold_fir`)。

ストリーム処理では、前の呼び出しの終端状態と最後の H 個の入力 (遅れたタップ用) を持ち越す。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import scipy.linalg
import torch

from ..backend.chunked import ChunkedLinear
from ..circuit.discretize import DiscreteFoh, DiscreteModal


@dataclass
class TapSystem:
    """入力のタップに対する実数の状態空間。taps[j] = (信号の番号, 遅れ (サンプル))。

    Bph・Dph: 入力の行列がサンプルの相で変わる系 (fc85 のように区間内のエッジの位置が相で決まる論理入力)。(P, d, m)・(P, p, m) で、
    処理の先頭からのサンプル k の区間は Bph[k mod P]・Dph[k mod P] で駆動する (B・D は相 0 の値)。チャンク長は P の倍数にする。
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    taps: list[tuple[int, int]]
    Bph: np.ndarray | None = None
    Dph: np.ndarray | None = None

    @property
    def d(self) -> int:
        return self.A.shape[0]

    @property
    def period(self) -> int:
        """入力の行列の相の周期 (時不変なら 1)。"""
        return 1 if self.Bph is None else int(self.Bph.shape[0])

    def b_at(self, k: int) -> np.ndarray:
        return self.B if self.Bph is None else self.Bph[k % self.period]

    def d_at(self, k: int) -> np.ndarray:
        return self.D if self.Dph is None else self.Dph[k % self.period]

    def steady_state(self, v0: np.ndarray) -> np.ndarray:
        """一定のタップ入力 v0 での定常状態 (相で変わる系は、どの相でも駆動が同じであること)。"""
        if self.d == 0:
            return np.zeros(0)
        u = self.B @ v0
        if self.Bph is not None:
            us = self.Bph @ v0
            if np.abs(us - u).max() > 1e-12 * max(np.abs(u).max(), 1e-300):
                raise ValueError("一定の入力でも駆動が相で変わります")
        return np.linalg.solve(np.eye(self.d) - self.A, u)


def phased(A: np.ndarray, Bph: np.ndarray, C: np.ndarray, Dph: np.ndarray, taps: list[tuple[int, int]]) -> TapSystem:
    """相ごとの入力の行列 Bph (P, d, m)・Dph (P, p, m) の系 (P = 1 なら時不変)。"""
    Bph, Dph = np.asarray(Bph, dtype=float), np.asarray(Dph, dtype=float)
    if Bph.shape[0] == 1:
        return TapSystem(A, Bph[0], C, Dph[0], taps)
    return TapSystem(A, Bph[0], C, Dph[0], taps, Bph, Dph)


def _real(dm: DiscreteModal, Gam: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return dataclasses.replace(dm, Gam=np.asarray(Gam, dtype=complex)).to_real()


def foh_system(dm: DiscreteFoh, sig: int = 0, sig_out: int | None = None) -> TapSystem:
    """FOH の 1 入力ブロック。駆動の信号 sig (補償の FIR の後)、D 項の信号 sig_out (None なら sig)。"""
    base = DiscreteModal(dm.T, dm.Phi, dm.Gam1, dm.cont)
    A, B1, C, D = _real(base, dm.Gam1)
    _, B0, _, _ = _real(base, dm.Gam0)
    Ceff = C @ A
    so = sig if sig_out is None else sig_out
    B = np.hstack([B1, B0, np.zeros_like(B1)])
    Dm = np.hstack([C @ B1, C @ B0, D])
    return TapSystem(A, B, Ceff, Dm, [(sig, 0), (sig, 1), (so, 0)])


def zoh_edge_system(dm: DiscreteModal, tau: float, edge_inputs: list[bool] | None = None,
                    signals: list[int] | None = None) -> TapSystem:  # fmt: skip
    """ZOH の多入力ブロック。edge_inputs[j] の入力は、変化がいつも区間内の位置 tau で起こる (ロジック出力)。"""
    m = dm.Gam.shape[1]
    edge = [True] * m if edge_inputs is None else list(edge_inputs)
    sigs = list(range(m)) if signals is None else list(signals)
    G = np.zeros_like(dm.Gam)
    for j in range(m):
        if edge[j] and tau > 0:
            G[:, j] = dm.edge_weight(np.array([tau]), j)[:, 0]
    A, Bnow, C, D = _real(dm, dm.Gam - G)
    _, Bprev, _, _ = _real(dm, G)
    e = np.array(edge, dtype=bool)
    Dnow = np.where(e[None, :], 0.0, D)
    Dprev = np.where(e[None, :], D, 0.0)
    taps = [(s, 0) for s in sigs] + [(s, 1) for s in sigs]
    return TapSystem(A, np.hstack([Bnow, Bprev]), C, np.hstack([Dnow, Dprev]), taps)


def fold_fir(sys: TapSystem, defs: dict[int, tuple[int, np.ndarray]]) -> TapSystem:
    """信号 s が生の信号の FIR (defs[s] = (生の信号の番号, h)、s[k] = Σ_m h[m] raw[k − m]) のとき、生の信号のタップの系にする。

    遅延は h = [0, …, 0, 1]。タップ (s, lag) は生の信号のタップ (raw, lag + m) に h[m] の重みで分かれ、同じタップはまとめる。
    """
    taps: list[tuple[int, int]] = []
    cols: list[tuple[int, int, float]] = []  # (元の列, 新しい列, 重み)
    for j, (sg, lag) in enumerate(sys.taps):
        raw, h = defs[sg]
        for mm, hv in enumerate(np.asarray(h, dtype=float)):
            if hv == 0.0:
                continue
            t = (int(raw), int(lag + mm))
            if t not in taps:
                taps.append(t)
            cols.append((j, taps.index(t), float(hv)))
    order = sorted(range(len(taps)), key=lambda i: (taps[i][1], taps[i][0]))
    pos = {old: new for new, old in enumerate(order)}
    B = np.zeros((sys.B.shape[0], len(taps)))
    D = np.zeros((sys.D.shape[0], len(taps)))
    for j, i, hv in cols:
        B[:, pos[i]] += hv * sys.B[:, j]
        D[:, pos[i]] += hv * sys.D[:, j]
    return TapSystem(sys.A, B, sys.C, D, [taps[i] for i in order])


def stack(systems: list[TapSystem]) -> TapSystem:
    """出力を縦に並べたブロック対角の系 (タップは重複を除いて共有)。"""
    taps: list[tuple[int, int]] = []
    for s in systems:
        for t in s.taps:
            if t not in taps:
                taps.append(t)
    A = scipy.linalg.block_diag(*[s.A for s in systems]) if any(s.d for s in systems) else np.zeros((0, 0))
    d_tot = A.shape[0]
    p_tot = sum(s.C.shape[0] for s in systems)
    P = int(np.lcm.reduce([s.period for s in systems]))
    B = np.zeros((P, d_tot, len(taps)))
    C = np.zeros((p_tot, d_tot))
    D = np.zeros((P, p_tot, len(taps)))
    r = o = 0
    for s in systems:
        for q in range(P):
            Bq, Dq = s.b_at(q), s.d_at(q)
            for j, t in enumerate(s.taps):
                i = taps.index(t)
                B[q, r : r + s.d, i] += Bq[:, j]
                D[q, o : o + s.C.shape[0], i] += Dq[:, j]
        C[o : o + s.C.shape[0], r : r + s.d] = s.C
        r += s.d
        o += s.C.shape[0]
    return phased(A, B, C, D, taps)


def lift2(sys: TapSystem, outs: list[tuple[int, int]]) -> TapSystem:
    """2 サンプルを 1 行にまとめた系 (半分の速さで回す。結果は元の系と同じ)。

    行 m の入力の語 2s + w は、元の信号 s のサンプル 2m + w。状態は X[m] = x[2m]。
    outs[q] = (元の出力の番号, 相 e): 行 m の出力 q は、元の出力の サンプル 2m + e の値。
    X[m+1] = A² X[m] + A B v[2m] + B v[2m+1]、y[2m] = C X[m] + D v[2m]、y[2m+1] = C A X[m] + C B v[2m] + D v[2m+1]。
    """
    A, B, C, D = sys.A, sys.B, sys.C, sys.D
    taps: list[tuple[int, int]] = []
    cols = []  # (元の列 j, 相 e, 新しいタップの番号)
    for j, (s, lag) in enumerate(sys.taps):
        for e in (0, 1):
            q = e - lag
            w = q % 2
            t = (2 * s + w, (w - q) // 2)
            if t not in taps:
                taps.append(t)
            cols.append((j, e, taps.index(t)))
    d = A.shape[0]
    Bl = np.zeros((d, len(taps)))
    Cl = np.zeros((len(outs), d))
    Dl = np.zeros((len(outs), len(taps)))
    AB = A @ B
    for j, e, t in cols:
        Bl[:, t] += AB[:, j] if e == 0 else B[:, j]
    for r, (o, ph) in enumerate(outs):
        if ph == 0:
            Cl[r] = C[o]
            for j, e, t in cols:
                if e == 0:
                    Dl[r, t] += D[o, j]
        else:
            Cl[r] = C[o] @ A
            CB = C[o] @ B
            for j, e, t in cols:
                Dl[r, t] += CB[j] if e == 0 else D[o, j]
    order = sorted(range(len(taps)), key=lambda i: (taps[i][1], taps[i][0]))
    return TapSystem(A @ A, Bl[:, order], Cl, Dl[:, order], [taps[i] for i in order])


@dataclass
class Reduced:
    """`reduce_balanced` の結果。sys は縮めた系、Ti は元の状態 → 縮めた状態の写像 (定常でない初期状態用)。"""

    sys: TapSystem
    Ti: np.ndarray
    hsv: list[np.ndarray]  # 部分 (遅いモード、速いモード) ごとの、入力に重みをかけたハンケル特異値 (降順)
    bound: float  # 誤差の上限 2 Σ (捨てた σ) (重みをかけた入力の 2 ノルムに対する出力の 2 ノルム、出力の単位)


def _psd_factor(W: np.ndarray) -> np.ndarray:
    """半正定値の W = F Fᵀ となる F (固有値分解、負の丸めは 0 に)。"""
    lam, U = np.linalg.eigh(0.5 * (W + W.T))
    return U * np.sqrt(np.clip(lam, 0.0, None))


def _balance(A: np.ndarray, Bw: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """平方根法の平衡化。返り値 (σ, T, Ti) は σ > 0 の分だけ (T の列 / Ti の行は σ の降順)。"""
    Wc = scipy.linalg.solve_discrete_lyapunov(A, Bw @ Bw.T)
    Wo = scipy.linalg.solve_discrete_lyapunov(A.T, C.T @ C)
    Lc, Lo = _psd_factor(Wc), _psd_factor(Wo)
    U, s, Vt = np.linalg.svd(Lo.T @ Lc)
    kn = int(np.sum(s > 0))
    si = 1.0 / np.sqrt(s[:kn])
    return s[:kn], Lc @ Vt[:kn].T * si, (si[:, None] * U[:, :kn].T) @ Lo.T


def _residualize(Ab: np.ndarray, Bb: np.ndarray, Cb: np.ndarray, k: int):
    """平衡化した実現の後ろの状態を定常とみなして消す (特異摂動)。返り値 (A, B, C, ΔD)。"""
    kn = Ab.shape[0]
    if kn == k:
        return Ab, Bb, Cb, np.zeros((Cb.shape[0], Bb.shape[1]))
    A11, A12, A21, A22 = Ab[:k, :k], Ab[:k, k:], Ab[k:, :k], Ab[k:, k:]
    M = np.linalg.solve(np.eye(kn - k) - A22, np.hstack([A21, Bb[k:]]))
    MA, MB = M[:, :k], M[:, k:]
    return A11 + A12 @ MA, Bb[:k] + A12 @ MB, Cb[:, :k] + Cb[:, k:] @ MA, Cb[:, k:] @ MB


def reduce_balanced(sys: TapSystem, u_scale: np.ndarray | float, tol: float, order: int | None = None,
                    slow: float = 0.99, zero: float = 1e-13) -> Reduced:  # fmt: skip
    """平衡化と特異摂動で状態を減らす (直流の利得はそのまま)。

    u_scale: タップ入力ごとの振れ幅の上限 (同じ信号の遅れたタップも同じ値)。入力を u_scale 倍した系で
    ハンケル特異値 σ を求め、捨てた σ の和の 2 倍 (H∞ の誤差の上限) が tol 以下になるだけ捨てる
    (order を与えれば、残す状態の数)。

    1. 遅いモード (|λ| > slow) と速いモードを順序つきの実シュール形とシルベスタ方程式で分け、別々に平衡化する
       (|λ| ≈ 1 のモードとまとめるとグラミアンの桁が開き、上限より大きな数値の誤差が出る)。
    2. それぞれ平方根法で平衡化し、数値的に 0 の σ (全体の最大の zero 倍以下) の状態は除く (誤差は丸めの程度)。
    3. 両方の σ を合わせて小さい順に捨て、捨てる状態を定常とみなして消す (特異摂動)。離散時間の特異摂動は
       z = 1 (直流) で元の系と一致する。

    相で変わる系 (`TapSystem.Bph`) は、入力を相ごとに分けた時不変の系 (入力 P·m 本、サンプル k では相 k mod P の m 本だけが
    0 でない) として縮める。分けた入力の 2 ノルムは元の入力の 2 ノルムと同じなので、誤差の上限はそのまま成り立つ。
    """
    A, C = np.asarray(sys.A, dtype=float), np.asarray(sys.C, dtype=float)
    Pn = sys.period
    Bph = np.asarray(sys.Bph if sys.Bph is not None else sys.B[None], dtype=float)
    Dph = np.asarray(sys.Dph if sys.Dph is not None else sys.D[None], dtype=float)
    d, m = Bph.shape[1:]
    B = np.concatenate(list(Bph), axis=1)  # (d, Pn·m)
    D = np.concatenate(list(Dph), axis=1)
    w = np.tile(np.broadcast_to(np.asarray(u_scale, dtype=float), (m,)), Pn)
    if d == 0:
        return Reduced(sys, np.zeros((0, 0)), [], 0.0)
    # 1. 遅いモードを前に集めて分ける: P = Z [[I, X], [0, I]] で A をブロック対角に
    Ts, Z, k1 = scipy.linalg.schur(A, output="real", sort=lambda x, y: np.hypot(x, y) > slow)
    if 0 < k1 < d:
        X = scipy.linalg.solve_sylvester(Ts[:k1, :k1], -Ts[k1:, k1:], -Ts[:k1, k1:])
    else:
        X = np.zeros((k1, d - k1))
    P = Z.copy()
    P[:, k1:] += Z[:, :k1] @ X
    Pi = Z.T.copy()
    Pi[:k1] -= X @ Z.T[k1:]
    parts = []
    for sl in (slice(0, k1), slice(k1, d)):
        if sl.start == sl.stop:
            continue
        Ap, Bp, Cp = Pi[sl] @ A @ P[:, sl], Pi[sl] @ B, C @ P[:, sl]
        s, T, Ti = _balance(Ap, Bp * w, Cp)
        parts.append((s, Ti @ Ap @ T, Ti @ Bp, Cp @ T, Ti @ Pi[sl]))
    smax = max((p[0][0] for p in parts if len(p[0])), default=0.0)
    if not smax > 0:
        raise ValueError("可制御・可観測な状態がありません")
    # 2-3. 小さい σ から捨てる (数値的に 0 のものは数えずに除く)
    sv = sorted((v, j) for j, p in enumerate(parts) for v in p[0] if v > zero * smax)
    limit = len(sv) if order is None else max(len(sv) - int(order), 0)
    acc, n_drop = 0.0, 0
    for v, _ in sv[:limit]:
        if order is None and acc + 2.0 * v > tol:
            break
        acc += 2.0 * v
        n_drop += 1
    kept = sv[n_drop:]
    As, Bs, Cs, Tis = [], [], [], []
    Dr = D.copy()
    for j, (s, Ab, Bb, Cb, Tib) in enumerate(parts):
        kn = int(np.sum(s > zero * smax))
        k = sum(1 for _, jj in kept if jj == j)  # σ は降順なので、残すのは前の k 個
        Ar, Br, Cr, dD = _residualize(Ab[:kn, :kn], Bb[:kn], Cb[:, :kn], k)
        As.append(Ar)
        Bs.append(Br)
        Cs.append(Cr)
        Tis.append(Tib[:k])
        Dr = Dr + dD
    Ar = scipy.linalg.block_diag(*As)
    rho0 = np.abs(np.linalg.eigvals(A)).max()
    if Ar.shape[0] and np.abs(np.linalg.eigvals(Ar)).max() > rho0 * (1 + 1e-9) + 1e-12:
        raise ValueError("縮めた系が元の系より不安定になりました (σ の近い組を分けた可能性)")
    Bst = np.vstack(Bs)
    split = lambda M: np.stack([M[:, q * m : (q + 1) * m] for q in range(Pn)])  # noqa: E731
    sysr = phased(Ar, split(Bst), np.hstack(Cs), split(Dr), list(sys.taps))
    return Reduced(sysr, np.vstack(Tis), [p[0] for p in parts], acc)


class StreamLti:
    """`TapSystem` のストリーム評価 (GPU)。`step(signals (n, n_sig))` → y (n, p)。1 回の長さ n は固定 (チャンク長の倍数)。

    タップが信号そのもの (lag 0 で 0, 1, … の順) でなければ、信号の列の前に H 行 (最大の遅れ) の履歴を足した窓で評価する
    (`ChunkedLinear` の taps)。状態はその場で更新する (CUDA Graph で同じメモリを読み書きするため)。
    信号を作る側が `inbuf` (n, n_sig) に直接書けば、`step()` (引数なし) でコピーなしに評価できる。
    """

    def __init__(self, sys: TapSystem, n: int, chunk: int = 70, device="cuda", dtype=torch.float32,
                 x0_signals: np.ndarray | None = None):  # fmt: skip
        if n % chunk:
            raise ValueError(f"長さ {n} はチャンク長 {chunk} の倍数にしてください")
        self.sys, self.n, self.chunk = sys, n, chunk
        self.n_sig = 1 + max(s for s, _ in sys.taps)
        self.device, self.dtype = torch.device(device), dtype
        self.identity = [t for t in sys.taps] == [(i, 0) for i in range(self.n_sig)]
        taps = None if self.identity else sys.taps
        self.op = ChunkedLinear.from_matrices(sys.A, sys.B, sys.C, sys.D, n, chunk, device, dtype, taps=taps)
        u0 = np.zeros(self.n_sig) if x0_signals is None else np.asarray(x0_signals, dtype=float)
        v0 = np.array([u0[s] for s, _ in sys.taps])
        self.x = torch.as_tensor(sys.steady_state(v0), dtype=dtype, device=self.device)
        self.H = max(1, self.op.H)  # 履歴の行 (恒等のときも前のサンプルを 1 行持つ)
        self.sbuf = torch.zeros((self.H + n, self.n_sig), dtype=dtype, device=self.device)
        self.sbuf[: self.H] = torch.as_tensor(u0, dtype=dtype)
        self.inbuf = self.sbuf[self.H :]

    @property
    def prev(self) -> torch.Tensor:
        """前のサンプルの信号。"""
        return self.sbuf[self.H - 1]

    def step(self, sig: torch.Tensor | None = None) -> torch.Tensor:
        """sig (n, n_sig) を流す。None なら `inbuf` に書いてある信号を流す。"""
        if sig is not None:
            if sig.shape[0] != self.n:
                raise ValueError(f"長さ {sig.shape[0]} はブロック長 {self.n} と同じにしてください")
            if self.identity:
                y, x_end = self.op(sig, self.x)
                self.sbuf[self.H - 1].copy_(sig[-1])
                self.x.copy_(x_end)
                return y
            self.inbuf.copy_(sig)
        y, x_end = self.op(self.inbuf if self.identity else self.sbuf[self.H - self.op.H :], self.x)
        self.sbuf[: self.H].copy_(self.sbuf[self.n :])
        self.x.copy_(x_end)
        return y

    def set_state(self, x: np.ndarray | torch.Tensor, prev: np.ndarray | torch.Tensor | None = None) -> None:
        """状態と、前の H サンプルの信号 (一定値 prev)。"""
        self.x.copy_(torch.as_tensor(x, dtype=self.dtype, device=self.device))
        if prev is not None:
            self.sbuf[: self.H] = torch.as_tensor(prev, dtype=self.dtype, device=self.device)
