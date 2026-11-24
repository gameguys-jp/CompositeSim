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
    """入力のタップに対する実数の状態空間。taps[j] = (信号の番号, 遅れ (サンプル))。"""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    taps: list[tuple[int, int]]

    @property
    def d(self) -> int:
        return self.A.shape[0]

    def steady_state(self, v0: np.ndarray) -> np.ndarray:
        """一定のタップ入力 v0 での定常状態。"""
        if self.d == 0:
            return np.zeros(0)
        return np.linalg.solve(np.eye(self.d) - self.A, self.B @ v0)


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
    B = np.zeros((d_tot, len(taps)))
    C = np.zeros((p_tot, d_tot))
    D = np.zeros((p_tot, len(taps)))
    r = o = 0
    for s in systems:
        for j, t in enumerate(s.taps):
            i = taps.index(t)
            B[r : r + s.d, i] += s.B[:, j]
            D[o : o + s.C.shape[0], i] += s.D[:, j]
        C[o : o + s.C.shape[0], r : r + s.d] = s.C
        r += s.d
        o += s.C.shape[0]
    return TapSystem(A, B, C, D, taps)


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
