"""格子に同期したスイッチング回路 (平衡変調器など) の実行時表現 R2: 位相別の表 + 短い記憶の補正。

キャリアが主発振器から作られ、サンプル格子 (fs = N·fsc) に同期しているとき、回路は周期 P サンプル
(既定 8) の周期系になる。信号 s (色差など、1 入力) に対する出力 y[k] を、位相 φ = k mod P ごとの表で表す。

- Y(φ, s): s を一定にしたときの周期定常解 (PSS) の、位相 φ のサンプル値。
- G_j(φ, s) = ∂y[k] / ∂s[k−j]: その周期定常解のまわりの線形化 (LPTV) のインパルス応答 (j = 1..J)。
- F(φ, a, b): s が b で一定だった後、最後の 1 区間で a に変わったとき (FOH なので直線) の y[k]。
  s[k] = a、s[k−1] = b。F(φ, s, s) = Y(φ, s)。
- H_j(φ, a, b) = ∂y[k] / ∂s[k−j] (j ≥ 2): 同じ履歴 (b で一定 → 最後に a) のまわりの感度。

1 次元の形 (two_d=False):
    y[k] = Y(φ, s[k]) + Σ_{j=1..J} G_j(φ, s[k]) · (s[k−j] − s[k])
2 次元の形 (既定):
    y[k] = F(φ, s[k], s[k−1]) + Σ_{j=2..J} H_j(φ, s[k], s[k−1]) · (s[k−j] − s[k−1])

どちらも s が一定なら厳密。1 次元の形は s の変化に 1 次の精度で、なめらかな信号向き。
2 次元の形は直前の 1 区間の変化 (画素の境目のような段差) を非線形のまま表し、それより前の変化だけを 1 次で扱う
(誤差は 2 区間以上前の変化の 2 次)。
回路の記憶 (最も遅い時定数) が J サンプルより十分短いことが前提 (`decay` で確かめられる)。

実行時は逐次の状態を持たない。各サンプルが表引き (3 次 B スプライン) と J 回程度の積和だけで決まるので、
全サンプルを並列に計算できる。

表は、細かい刻み (オーバーサンプリング M) の DK 参照 (`DiscreteDK.simulate`) を一括 (バッチ) で走らせて作る。
- Y: s を一定にして warm サンプル走らせた後の 1 周期。
- G_j: s[k0] だけを ±δ ずらした中心差分。k0 の位相を 0〜P−1 に振ると、全位相の G_j がそろう。
- F、H_j: s = b で一定の状態 (時刻ごとに保存) から分岐し、最後の数区間だけを (a, b) の全組み合わせで計算する。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.ndimage

from .dk_table import bspline_weights
from .nonlinear import DiscreteDK, DKState

# drive(s (B, L), k (L,)) → u (B, m, L) または (u, tau): 信号のサンプル列とサンプル番号 (キャリアの位相) から、
# 回路の全入力 (と区間内のエッジの位置 tau (B, m, L)) を作る
Drive = Callable[[np.ndarray, np.ndarray], "np.ndarray | tuple[np.ndarray, np.ndarray]"]
# observe(dk, u, tau, u_prev, state) → (観測 (B, C, L), 終端の状態)
Observe = Callable[..., tuple[np.ndarray, DKState]]


@dataclass
class PhaseTable:
    period: int
    lo: float  # s の格子の始点
    step: float  # s の格子の間隔
    coef: np.ndarray  # (P, J + 1, n_s) B スプライン係数。チャンネル 0 が Y、j が G_j
    coef_f: np.ndarray | None = None  # (P, J, n_s, n_s) [F, H_2, …, H_J](φ, a = s[k], b = s[k−1]) の B スプライン係数
    output: int = 0
    decay: float | None = None  # 記憶の打ち切り位置での max|G_J| / max|G_1| (小さいほど J が十分)

    @property
    def memory(self) -> int:
        return self.coef.shape[1] - 1

    @property
    def n_s(self) -> int:
        return self.coef.shape[2]

    @property
    def hi(self) -> float:
        return self.lo + self.step * (self.n_s - 1)

    def _weights(self, s: np.ndarray):
        u = (np.asarray(s, dtype=float) - self.lo) / self.step
        i = np.clip(np.floor(u).astype(int), 1, self.n_s - 3)
        return i, bspline_weights(np.clip(u - i, 0.0, 1.0))

    def channels(self, s: np.ndarray, phase: np.ndarray) -> np.ndarray:
        """s (…), phase (…) → [Y, G_1, …, G_J] (…, J + 1)。"""
        i, w = self._weights(s)
        ph = np.asarray(phase) % self.period
        out = np.zeros(np.shape(s) + (self.memory + 1,))
        for a in range(4):
            out += w[..., a, None] * self.coef[ph, :, i - 1 + a]
        return out

    def channels_2d(self, a: np.ndarray, b: np.ndarray, phase: np.ndarray) -> np.ndarray:
        """[F, H_2, …, H_J](φ, a, b) (…, J)。"""
        ia, wa = self._weights(a)
        ib, wb = self._weights(b)
        ph = np.asarray(phase) % self.period
        out = np.zeros(np.shape(a) + (self.coef_f.shape[1],))
        for p in range(4):
            for q in range(4):
                c = self.coef_f[ph, :, ia - 1 + p, ib - 1 + q] if np.ndim(ph) else self.coef_f[ph][:, ia - 1 + p, ib - 1 + q].T
                out += (wa[..., p] * wb[..., q])[..., None] * c
        return out

    def __call__(self, s: np.ndarray, phase0: int = 0, s_prev: float | None = None) -> np.ndarray:
        """s (N,) または (B, N) のサンプル列 → y (同じ形)。s[0] のサンプル番号 (キャリアの位相) を phase0 とする。

        k < j の s[k − j] は s_prev (既定は s[0]) とする。
        """
        s = np.asarray(s, dtype=float)
        n = s.shape[-1]
        phase = np.arange(n) + phase0
        first = s[..., :1] if s_prev is None else np.full(s.shape[:-1] + (1,), float(s_prev))

        def past(j):
            return np.concatenate([np.repeat(first, min(j, n), axis=-1), s[..., : max(n - j, 0)]], axis=-1)

        if self.coef_f is None:
            ch = self.channels(s, phase)
            y = ch[..., 0].copy()
            for j in range(1, self.memory + 1):
                y += ch[..., j] * (past(j) - s)
            return y
        s1 = past(1)
        ch = self.channels_2d(s, s1, np.broadcast_to(phase, s.shape))
        y = ch[..., 0].copy()
        for j in range(2, self.memory + 1):
            y += ch[..., j - 1] * (past(j) - s1)
        return y

    def out_of_range(self, s: np.ndarray) -> int:
        u = (np.asarray(s, dtype=float) - self.lo) / self.step
        return int(((u < 1) | (u > self.n_s - 2)).sum())

    def fundamental(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """s を一定にしたときの周期定常解の基本波 (周期 P の 1 次) の振幅と位相 [deg]。変調器の AM/AM・AM/PM 特性。"""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        ph = np.arange(self.period)
        Y = self.channels(np.repeat(s[:, None], self.period, axis=1), ph[None, :])[..., 0]
        c = (Y * np.exp(-2j * np.pi * ph / self.period)).sum(axis=1) * 2 / self.period
        return np.abs(c), np.degrees(np.angle(c))


def _fit(vals: np.ndarray, axes: int = 1) -> np.ndarray:
    """最後の `axes` 個の軸 (s) に沿って 3 次 B スプラインの係数にする。"""
    out = np.empty_like(vals)
    for idx in np.ndindex(vals.shape[: vals.ndim - axes]):
        out[idx] = scipy.ndimage.spline_filter(vals[idx], order=3, mode="mirror")
    return out


def _repeat_state(st: DKState, r: int) -> DKState:
    return DKState(np.repeat(st.x, r, 0), np.repeat(st.N, r, 0), np.repeat(st.v, r, 0))


def _split_drive(out) -> tuple[np.ndarray, np.ndarray | None]:
    """drive の返り値 (u か (u, tau)) を分ける。"""
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


def _cat(parts):
    us, ts = zip(*parts)
    u = np.concatenate(us, axis=0)
    if all(t is None for t in ts):
        return u, None
    return u, np.concatenate([np.zeros_like(a) if t is None else t for a, t in zip(us, ts)], axis=0)


def grid_output(output: int = 0) -> Observe:
    """格子点の出力 `output` を観測する (既定の観測)。"""

    def observe(dk, u, tau, u_prev, state):
        y, st = dk.simulate(u, tau=tau, u_prev=u_prev, state=state)
        return y[:, output : output + 1, :], st

    return observe


def build_phase_table(
    dk: DiscreteDK,
    drive: Drive,
    s_lo: float,
    s_hi: float,
    period: int = 8,
    memory: int = 4,
    n_s: int = 33,
    warm: int = 32,
    delta: float = 1e-4,
    output: int = 0,
    two_d: bool = True,
) -> PhaseTable:
    """位相別の表を作る (出力 1 つ)。引数は `build_phase_tables` と同じ。"""
    tab = build_phase_tables(dk, drive, s_lo, s_hi, grid_output(output), period, memory, n_s, warm, delta, two_d)[0]
    tab.output = output
    return tab


def build_phase_tables(
    dk: DiscreteDK,
    drive: Drive,
    s_lo: float,
    s_hi: float,
    observe: Observe | None = None,
    period: int = 8,
    memory: int = 4,
    n_s: int = 33,
    warm: int = 32,
    delta: float = 1e-4,
    two_d: bool = True,
) -> list[PhaseTable]:
    """位相別の表を作る。dk は表を作るための参照 (細かい刻み M のもの)。s の範囲は [s_lo, s_hi] に余白を足す。

    - 表の位相 φ は drive に渡すサンプル番号 k の剰余 (k mod P) で、キャリアの位相に対応する。
    - drive は入力 u か (u, tau) を返す。tau は区間内のエッジの位置 (ロジック出力の伝搬遅延など)。
    - observe は観測する量 (既定は格子点の出力 0)。複数のチャンネルを返すと、チャンネルごとの表を返す。
      観測は、走らせた各サンプル k について、その時点までの波形だけで決まる量にすること (区間 [k−1, k] の駆動など)。
    """
    if warm % period or warm < 2 * period:
        raise ValueError("warm は周期の倍数 (2 周期以上) にしてください")
    observe = grid_output(0) if observe is None else observe
    # B スプラインが正しく効く内側 (端から 1 目盛り) に [s_lo, s_hi] が余裕をもって入るように 2 目盛り足す。
    # 足しすぎると、トランジスタの遮断 (周期定常に落ち着かない領域) に入ることがある
    pad = 2 * (s_hi - s_lo) / (n_s - 5)
    lo, hi = s_lo - pad, s_hi + pad
    grid = np.linspace(lo, hi, n_s)

    def run(parts, state=None, u_prev=None):
        u, tau = _cat(parts)
        return observe(dk, u, tau, u[:, :, 0] if u_prev is None else u_prev, state)

    def input_at(s_col: np.ndarray, t: int) -> np.ndarray:
        """サンプル t の入力 (B, m)。途中から走らせるときの u_prev (区間内のエッジは前の値から変わる)。"""
        return _split_drive(drive(s_col[:, None], np.array([t])))[0][:, :, 0]

    # ---- Y と G_j: 一括 [基準 (s 一定)] + [k0 = warm + ψ の s を ±δ] (ψ = 0..P−1) ----
    L = warm + period + memory + 1
    runs = [np.repeat(grid[:, None], L, axis=1)]
    for psi in range(period):
        for sgn in (1.0, -1.0):
            sv = np.repeat(grid[:, None], L, axis=1)
            sv[:, warm + psi] += sgn * delta
            runs.append(sv)
    y, _ = run([_split_drive(drive(np.concatenate(runs, axis=0), np.arange(L)))])
    C = y.shape[1]
    y = y.reshape(1 + 2 * period, n_s, C, L).transpose(2, 0, 1, 3)  # [c, run, s, k]
    base = y[:, 0]
    settle = np.abs(base[:, :, warm - period : warm] - base[:, :, warm : warm + period]).max(axis=(1, 2))
    Y = np.empty((C, period, n_s))
    for p in range(period):
        Y[:, (warm + p) % period] = base[:, :, warm + p]
    scale = np.abs(Y).max(axis=(1, 2))
    if np.any(settle > 1e-6 * np.maximum(scale, 1e-300)):
        raise ValueError(f"warm = {warm} サンプルでは周期定常に落ち着きません (1 周期の差 {settle.max():.2e})")
    G = np.zeros((C, period, memory + 1, n_s))
    for psi in range(period):
        dy = (y[:, 1 + 2 * psi] - y[:, 2 + 2 * psi]) / (2 * delta)
        for j in range(1, memory + 1):
            kk = warm + psi + j
            G[:, kk % period, j] = dy[:, :, kk]
    G[:, :, 0] = Y
    tabs = []
    for c in range(C):
        decay = float(np.abs(G[c, :, memory]).max() / max(np.abs(G[c, :, 1]).max(), 1e-300))
        tabs.append(PhaseTable(period, lo, (hi - lo) / (n_s - 1), _fit(G[c]), output=c, decay=decay))
    if not two_d:
        return tabs

    # ---- F と H_j: s = b で一定の状態から分岐 ----
    # 出力のサンプル番号を k = warm + φ' + 1 (φ' = 0..P−1)、分岐の始点を k − j − 1 とする (j = 1 が F)。
    # s[k − j] を動かすと、その前後の 2 区間 (FOH) が変わるので、始点は k − j − 1。
    # 始点の状態 (時刻 warm − J .. warm + P − 1) は、s = b の 1 本の走行を 1 サンプルずつ進めて集める。
    t_first = warm - memory
    uw, tw = _split_drive(drive(np.repeat(grid[:, None], t_first, axis=1), np.arange(t_first)))
    _, st = dk.simulate(uw, tau=tw, u_prev=uw[:, :, 0])
    states = {t_first: st}
    for t in range(t_first, warm + period - 1):
        u1, t1 = _split_drive(drive(grid[:, None], np.array([t])))
        _, st = dk.simulate(u1, tau=t1, u_prev=input_at(grid, t - 1), state=st)
        states[t + 1] = st
    a_ = np.tile(grid, n_s)  # 並び: b ごとに a を n_s 個
    b_ = np.repeat(grid, n_s)
    FH = np.empty((C, period, memory, n_s, n_s))  # [c, φ, ch, a, b]
    for j in range(1, memory + 1):
        sts, parts, prevs = [], [], []
        for ph0 in range(period):
            k = warm + ph0 + 1
            t0 = k - j - 1  # 始点。サンプル t0 .. k (j + 2 個) を走らせる
            base = np.repeat(b_[:, None], j + 2, axis=1)
            base[:, -1] = a_
            if j == 1:
                variants = [base]
            else:  # s[k − j] (始点の次のサンプル) を ±δ
                vp, vm = base.copy(), base.copy()
                vp[:, 1] += delta
                vm[:, 1] -= delta
                variants = [vp, vm]
            for v in variants:
                sts.append(_repeat_state(states[t0], n_s))
                parts.append(_split_drive(drive(v, np.arange(t0, k + 1))))
                prevs.append(input_at(b_, t0 - 1))
        # 始点の時刻は ph0 ごとに違うが、キャリアの値は drive に渡す k で決まるので、まとめて 1 回で走らせる
        ST = DKState(*(np.concatenate([getattr(x, f) for x in sts], axis=0) for f in ("x", "N", "v")))
        yb, _ = run(parts, ST, np.concatenate(prevs, axis=0))
        yk = yb[:, :, -1]  # (B, C)
        nv = 1 if j == 1 else 2
        yk = yk.reshape(period, nv, n_s * n_s, C)
        for ph0 in range(period):
            phi = (warm + ph0 + 1) % period
            val = yk[ph0, 0] if j == 1 else (yk[ph0, 0] - yk[ph0, 1]) / (2 * delta)  # (n_s², C)
            FH[:, phi, j - 1] = val.T.reshape(C, n_s, n_s).transpose(0, 2, 1)  # [c, a, b]
    for c in range(C):
        tabs[c].coef_f = _fit(FH[c], axes=2)
    return tabs


def validate_phase_table(tab: PhaseTable, dk: DiscreteDK, drive: Drive, s: np.ndarray, phase0: int = 0) -> tuple[float, np.ndarray, np.ndarray]:
    """信号 s (N,) で、表の出力と DK 参照を比べる。s[0] のサンプル番号を phase0 とする。

    返り値: (最大誤差 / 出力の最大振幅, y_table, y_ref)。DK の初期状態は直流の動作点でキャリアの過渡があるので、
    最初の 2 周期は比べない。
    """
    s = np.asarray(s, dtype=float)
    u, tau = _split_drive(drive(s[None, :], np.arange(len(s)) + phase0))
    y_ref, _ = dk.simulate(u[0], tau=None if tau is None else tau[0], u_prev=u[0, :, 0])
    y_ref = y_ref[tab.output]
    y_tab = tab(s, phase0)
    skip = 2 * tab.period
    sc = np.abs(y_ref[skip:]).max()
    return float(np.abs(y_tab - y_ref)[skip:].max() / sc), y_tab, y_ref
