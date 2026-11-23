"""DK 法の解の表 (実行時の表現 R3 の中身)。

DK の方程式 v = p + K N(v) の解 N*(p) は、予測値 p (端子電圧の次元、BJT 1 個なら 2 次元) だけの関数になる。
これを等間隔の格子で解いて、3 次 B スプラインの係数として持つ。実行時は Newton 法の代わりに表を引く
(1 次元なら 4 点、2 次元なら 16 点の積和)。

- 範囲: 代表的な入力で参照シミュレーションを走らせ、p が動く範囲に余白を足して決める (`probe_ports`)。
- 精度: 実際に通った点の近くで Newton 法の解と比べ、足りなければ格子を細かくする (`build_table`)。
- 範囲外の p は端の値で打ち切る (`PortTable.out_of_range` で数えられる)。
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import numpy as np
import scipy.ndimage

from .nonlinear import DiscreteDK


def bspline_weights(t: np.ndarray) -> np.ndarray:
    """3 次 B スプラインの重み (t ∈ [0, 1)、点 i−1, i, i+1, i+2)。形 (…, 4)。"""
    t2, t3 = t * t, t * t * t
    return np.stack([(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6], axis=-1)


@dataclass
class PortTable:
    lo: np.ndarray  # (n_v,) 格子の始点
    step: np.ndarray  # (n_v,) 格子の間隔
    coef: np.ndarray  # (n_0, …, n_{nv−1}, n_N) B スプライン係数
    max_error: np.ndarray | None = None  # 検証時の誤差 (チャンネルごと、絶対値)
    scale: np.ndarray | None = None  # チャンネルごとの値の幅

    @property
    def shape(self) -> tuple[int, ...]:
        return self.coef.shape[:-1]

    @property
    def n_v(self) -> int:
        return len(self.lo)

    @property
    def hi(self) -> np.ndarray:
        return self.lo + self.step * (np.array(self.shape) - 1)

    def _index(self, p: np.ndarray):
        u = (p - self.lo) / self.step
        n = np.array(self.shape)
        i = np.clip(np.floor(u).astype(int), 1, n - 3)
        t = np.clip(u - i, 0.0, 1.0)
        return i, t

    def out_of_range(self, p: np.ndarray) -> np.ndarray:
        """格子の内側 (B スプラインが正しく効く範囲) から外れた点の数を軸ごとに数える。"""
        u = (p - self.lo) / self.step
        n = np.array(self.shape)
        return ((u < 1) | (u > n - 2)).sum(axis=0)

    def point(self, p: np.ndarray) -> np.ndarray:
        """1 点 p (n_v,) → N (n_N,)。逐次の参照実装用 (`__call__` より 1 桁速い)。"""
        n = self.coef.shape
        ws, sl = [], []
        for a in range(self.n_v):
            u = (float(p[a]) - float(self.lo[a])) / float(self.step[a])
            i = min(max(math.floor(u), 1), n[a] - 3)
            t = min(max(u - i, 0.0), 1.0)
            t2, t3 = t * t, t * t * t
            ws.append(np.array([(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6]))
            sl.append(slice(i - 1, i + 3))
        blk = self.coef[tuple(sl)]
        if self.n_v == 1:
            return ws[0] @ blk
        if self.n_v == 2:
            return ws[0] @ np.tensordot(ws[1], blk, axes=(0, 1))
        raise NotImplementedError("表は 1〜2 次元まで")

    def __call__(self, p: np.ndarray) -> np.ndarray:
        """p (…, n_v) → N (…, n_N)。"""
        p = np.asarray(p, dtype=float)
        lead = p.shape[:-1]
        p2 = p.reshape(-1, self.n_v)
        i, t = self._index(p2)
        w = bspline_weights(t)  # (B, n_v, 4)
        out = np.zeros((p2.shape[0], self.coef.shape[-1]))
        if self.n_v == 1:
            for a in range(4):
                out += w[:, 0, a, None] * self.coef[i[:, 0] - 1 + a]
        elif self.n_v == 2:
            for a in range(4):
                for b in range(4):
                    out += (w[:, 0, a] * w[:, 1, b])[:, None] * self.coef[i[:, 0] - 1 + a, i[:, 1] - 1 + b]
        else:
            raise NotImplementedError("表は 1〜2 次元まで")
        return out.reshape(lead + (self.coef.shape[-1],))


def probe_ports(dk: DiscreteDK, u: np.ndarray, **kw) -> np.ndarray:
    """参照シミュレーションで、各サンプルの予測値 p を集める。形 (サンプル数, n_v)。"""
    _, _, _, ps = dk.simulate(u, return_ports=True, **kw)
    return ps.reshape(-1, ps.shape[-1])


def _solve_grid(dk: DiscreteDK, lo: np.ndarray, hi: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    axes = [np.linspace(a, b, n) for a, b, n in zip(lo, hi, shape)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(shape))
    v = _solve_continuation(dk, grid, shape)
    N = dk.model.residual(v)
    return N.reshape(tuple(shape) + (N.shape[-1],))


def _solve_continuation(dk: DiscreteDK, p: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """格子の各点で v = p + K N(v) を解く。最初の軸に沿って、隣の点の解を初期値にして外側へ進む (継続法)。"""
    n0 = shape[0]
    rest = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    P = p.reshape(n0, rest, -1)
    out = np.empty_like(P)
    start = int(np.argmin(np.abs(P[:, 0, 0])))  # 動作点 (p = 0) に近い列から始める
    out[start] = _solve_points(dk, P[start])
    for rng_ in (range(start + 1, n0), range(start - 1, -1, -1)):
        v = out[start]
        for k in rng_:
            v, _ = dk.solve_ports(P[k], v)
            out[k] = v
    return out.reshape(p.shape)


def build_table(
    dk: DiscreteDK,
    p_probe: np.ndarray,
    margin: float = 0.25,
    min_width: float = 0.05,
    shape: tuple[int, ...] | None = None,
    rtol: float = 1e-6,
    n_check: int = 2000,
    max_points: int = 1 << 18,
    seed: int = 0,
) -> PortTable:
    """N*(p) の表を作る。

    範囲は、参照シミュレーションで集めた p (`probe_ports`) の最小〜最大に余白 (幅の `margin` 倍、最低 `min_width` V)
    を足したもの。精度は、実際に通った点とその近く (格子 1 目盛り程度ずらした点) で Newton 法の解と比べ、
    誤差がチャンネルの幅の rtol 倍を超えれば格子を倍にする。
    範囲の箱の隅 (実際には通らない組み合わせ。例えばトランジスタの遮断) には接合容量の折れ目があり、
    そこで精度を上げようとすると表が大きくなりすぎるので、通る場所だけで判定する。
    """
    p_probe = np.asarray(p_probe, dtype=float)
    nv = p_probe.shape[1]
    lo, hi = p_probe.min(axis=0), p_probe.max(axis=0)
    pad = np.maximum((hi - lo) * margin, min_width)
    lo, hi = lo - pad, hi + pad
    shape = tuple(shape) if shape else (64,) if nv == 1 else (64, 16)
    rng = np.random.default_rng(seed)
    pick = p_probe[rng.choice(len(p_probe), size=min(n_check, len(p_probe)), replace=False)]
    while True:
        step = (hi - lo) / (np.array(shape) - 1)
        pc = np.vstack([pick, pick + step * (rng.random(pick.shape) - 0.5)])
        vc = _solve_points(dk, pc)
        Nc = dk.model.residual(vc)
        scale = np.maximum(Nc.max(axis=0) - Nc.min(axis=0), 1e-30)
        vals = _solve_grid(dk, lo, hi, shape)
        coef = vals.copy()
        for ch in range(vals.shape[-1]):
            coef[..., ch] = scipy.ndimage.spline_filter(vals[..., ch], order=3, mode="mirror")
        tab = PortTable(np.asarray(lo, float), step, coef)
        err = np.abs(tab(pc) - Nc).max(axis=0)
        tab.max_error, tab.scale = err, scale
        if np.all(err <= rtol * scale) or np.prod(shape) * 2 > max_points:
            return tab
        shape = tuple(2 * n - 1 for n in shape)


def _solve_points(dk: DiscreteDK, p: np.ndarray) -> np.ndarray:
    """ばらばらの点 p で解く。動作点からの直線の継続法 (p を 0 から目標まで少しずつ動かす) で初期値を作る。"""
    v = np.zeros_like(p)
    for a in np.linspace(0.0, 1.0, 9)[1:]:
        v, _ = dk.solve_ports(a * p, v)
    return v


def simulate_table(dk: DiscreteDK, tab: PortTable, u: np.ndarray, u_prev: np.ndarray | None = None, state=None,
                   tau: np.ndarray | None = None, ext=None):  # fmt: skip
    """R3 の参照実装 (float64、逐次): `DiscreteDK.simulate` の Newton 法を表引きに置き換えたもの。

    GPU 実装の検算と、表の誤差だけを切り分けるのに使う。返り値は (y (p, N), 範囲外の点の数)。
    `tau`、`ext` は `DiscreteDK.simulate` と同じ (区間内のエッジ、外から与える駆動)。
    """
    if dk.M != 1:
        raise ValueError("表引きの実行時表現はオーバーサンプリングなし (M = 1) で作ってください")
    u = np.atleast_2d(np.asarray(u, dtype=float))[None]
    tau = None if tau is None else np.atleast_2d(np.asarray(tau, dtype=float))[None]
    up = dk.nlc.u_dc if u_prev is None else np.asarray(u_prev, dtype=float)
    up = up[None, :]
    st = state or dk.initial_state(up[0])
    ut, tf, upt = dk._fine_inputs(u, tau, up)
    w, pu, yu = dk._drives(ut, tf, upt)
    if ext is not None:
        Nf = ut.shape[2]
        w, pu, yu = w + ext.part("w", Nf, 1), pu + ext.part("pu", Nf, 1), yu + ext.part("yu", Nf, 1)
    x, Nk = st.x.copy(), st.N.copy()
    Nprev = Nk.copy()
    n = ut.shape[2]
    y = np.empty((n, dk.nlc.p))
    ps = np.empty((n, dk.nlc.n_v))
    for k in range(n):
        y[k] = (x @ dk.Cy.T + yu[k] + Nk @ dk.DyN1.T + Nprev @ dk.DyN0.T)[0]
        xt = x @ dk.Ad.T + w[k] + Nk @ dk.BN0.T
        p = xt @ dk.Cv.T + pu[k] + Nk @ dk.DvN0.T
        ps[k] = p[0]
        Nn = tab.point(p[0])[None, :]
        x = xt + Nn @ dk.BN1.T
        Nprev, Nk = Nk, Nn
    return y.T + dk.model.op.y[:, None], int(tab.out_of_range(ps).sum())
