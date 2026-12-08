"""Ref-1 の軽い版 (モード L、`docs/PLAN.md` §4.3): 生成側を灰色の絵のまわりで線形化した表現。

低性能な GPU (680M、Adreno 740 など) 向けに、生成側の非線形 (変調器の表、出力段の F 群) を実行時に回さない。
基準の絵 (すべての画素がコード 2^{B−1}) の周期定常の出力 W0 は非線形の鎖そのもの (float64、表の参照) で、
画素の偏差 δv の分だけを線形の応答で足す:

    y[i] = W0[i] + Σ_p h_{φ_p}[i − t_p] · δv_p  (速い部分、FIR。0 ≤ i − t_p < Lf)
                 + C_s x_s[i]                     (遅いモード、x_s[t_p + Lf] に G_{φ_p} δv_p を注入)

- 線形化: L1 (厳密に線形) → 前置フィルタ → 変調器の表の微分 (基準の軌道の中心差分) → 出力段の閉ループ
  (表の微分 J は灰色の有効画面の平均で一定)。系は副搬送波の周期 8 サンプルで時変なので、画素の応答は
  画素の先頭の位相 (t_p の絶対サンプル番号 mod 8、画素は偶数のサンプルで始まるので 4 種類 φ) で決まる。
- 画素の応答はチャンネルごとに DAC の値に比例する (ビットの重み w を応答から求め、δv = Σ (b_i − b_i^ref) w_i)。
- 応答の後ろは出力段の閉ループの自由応答。遅いモード (|λ| の大きい順に ds 個、結合コンデンサと LPF の鋭い極) は
  漸化式で、残りの速いモードは Lf で切る (切った誤差の上限 `bound` を tol 以下にする)。
- 線形化の誤差 (非線形の残り) は軽い版の本質的な誤差: 灰色から遠い絵 (飽和した色、黒地の画面の端) で数 IRE の
  過渡になる (100 % カラーバーを理想受像機で復号した絵で最大 7/255)。速い部分の切り捨てと float32 の誤差はそれよりずっと小さい。
"""

from __future__ import annotations

import dataclasses
import inspect
import pickle
from pathlib import Path

import numpy as np
import scipy.linalg as sla

from .ref1_sim import CACHE_DIR, Ref1Model, _cut, _foh_prefilter, _hash, drive_from_fine


@dataclasses.dataclass(frozen=True)
class PixelLayout:
    """モード L の画素の並び (サンプルはフレームの中)。

    画素は組 (行 r、列 j) にまとめる。組の先頭 (組の最初の画素のコードが出る区間) は s0 + spl·r + dot·j で、組の中の画素 g
    (0 ≤ g < grp) のコードは組の先頭から offs[g] サンプルの区間で出る (Ref-1 は 1 組 1 画素、fc85 は 3 ドット = 16 サンプル)。
    画素の応答の種類は、組の先頭の副搬送波の位相 (nph 種類、Ref-1 は 4、fc85 は 1) × 組の中の位置 g。
    画素の入力はラスタ (raster の形 (行, 列)) で、組の画素 g は平らにした pb + ps·r + grp·j + g 番目。組の中の位置
    x = grp·j + g が xm より前の画素は DAC が 0 (入力を読まない)。基準の絵は rect (行 [r0, r1)、位置 x [x0, x1)) の中が灰色
    (コード 2^{B−1})、外は黒 (None ならすべて灰色)。
    """

    s0: int
    spl: int
    dot: int
    width: int  # 1 行の組の数
    height: int
    raster: tuple[int, int]
    ps: int
    grp: int = 1
    offs: tuple[int, ...] = (0,)
    nph: int = 4
    pb: int = 0
    xm: int = 0
    rect: tuple[int, int, int, int] | None = None

    @property
    def simple(self) -> bool:
        """Ref-1 の形 (1 組 1 画素、ラスタは組の並びそのもの、すべての画素が灰色の基準)。"""
        return (self.grp == 1 and self.nph == 4 and self.pb == 0 and self.xm == 0 and self.rect is None
                and self.ps == self.width and self.raster == (self.height, self.width))  # fmt: skip

    def phase(self, t: np.ndarray) -> np.ndarray:
        """組の先頭の絶対サンプル番号 t → 位相の種類 (nph = 4: (t mod 8) / 2、nph = 1: 0)。"""
        t = np.asarray(t)
        return (t % 8) // 2 if self.nph == 4 else np.zeros_like(t)

    def index(self, r, j, g=0):
        """組 (r, j) の画素 g の入力の番号 (平らにしたラスタ)。"""
        return self.pb + self.ps * np.asarray(r) + self.grp * np.asarray(j) + np.asarray(g)

    def inside(self, r, x) -> np.ndarray:
        """行 r・組の中の位置 x の画素の基準が灰色か。"""
        r, x = np.asarray(r), np.asarray(x)
        if self.rect is None:
            return np.ones(np.broadcast(r, x).shape, dtype=bool)
        r0, r1, x0, x1 = self.rect
        return (r >= r0) & (r < r1) & (x >= x0) & (x < x1)

    def ref_codes(self, B: int) -> np.ndarray:
        """基準の絵 (ラスタ (行, 列, 3))。"""
        out = np.zeros(self.raster + (3,), dtype=np.int64)
        r, j, g = np.meshgrid(np.arange(self.height), np.arange(self.width), np.arange(self.grp), indexing="ij")
        x = self.grp * j + g
        on = (x >= self.xm) & self.inside(r, x)
        out.reshape(-1, 3)[self.index(r, j, g)[on]] = 1 << (B - 1)
        return out

    def mid(self) -> tuple[int, int]:
        """画素の応答と出力段の微分をとる所 (基準が灰色の範囲の真ん中の組 (r, j))。"""
        if self.rect is None:
            return self.height // 2, self.width // 2
        r0, r1, x0, x1 = self.rect
        return (r0 + r1) // 2, ((x0 + x1) // 2) // self.grp

    def segment(self) -> slice:
        """灰色の有効画面 (出力段の微分の平均をとる所。フレームの中のサンプル)。"""
        r = self.mid()[0]
        x0 = 0 if self.rect is None else self.rect[2]
        a = self.s0 + self.spl * r + self.dot * (-(-x0 // self.grp)) + 300
        if self.rect is not None and a + 1000 > self.s0 + self.spl * r + self.dot * (self.rect[3] // self.grp):
            raise ValueError("灰色の範囲が出力段の微分の平均をとるには狭い")
        return slice(a, a + 1000)

    def sample_pixels(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """フレームの中のサンプル (区間) で出ている画素の入力の番号 (n,) (−1 は画素なし) と、その画素の基準が灰色か (n,)。"""
        t = np.arange(n) - self.s0
        r = np.floor_divide(t, self.spl)
        o = t - r * self.spl
        j = np.floor_divide(o, self.dot)
        g = np.searchsorted(np.asarray(self.offs), o - j * self.dot, side="right") - 1
        x = self.grp * j + g
        ok = (t >= 0) & (r < self.height) & (o < self.dot * self.width) & (x >= self.xm)
        return np.where(ok, self.pb + self.ps * r + x, -1).astype(np.int64), ok & self.inside(r, x)


def pixel_layout(gen, T: float, a0: int, n: int) -> PixelLayout:
    """生成側の画素の並び (fc85 は `light_layout`、Ref-1 は等間隔の画素 (`pixel_geometry`))。"""
    if hasattr(gen, "light_layout"):
        return gen.light_layout(T, a0, n)
    s0, spl, dot = pixel_geometry(gen, T, a0, n)
    W, H = gen.cfg.width_px, gen.timing.height
    return PixelLayout(s0=s0, spl=spl, dot=dot, width=W, height=H, raster=(H, W), ps=W)


@dataclasses.dataclass
class LightModel:
    """軽い版の係数。サンプルの番号 i はフレームの中 (絶対サンプル番号 a0 + f·n + i)。"""

    n: int
    a0: int
    w0: np.ndarray  # (n,) 基準の絵の周期定常の出力 [V]
    ref: int  # 基準のコード
    tv: np.ndarray  # (3, 2^B) コード → δv (基準が灰色の画素。黒の画素は tv − tv[:, 0])
    h: np.ndarray  # (種類, 3, Lf) 速い部分 (t_p からのサンプル k、δv = 1 あたり)。種類 = 位相 φ · grp + 組の中の位置 g
    k0: int  # t_p = 組の先頭 − k0 (前置フィルタが 1 サンプル先を見るので、応答は画素の先頭より前から始まる)
    As: np.ndarray  # (ds, ds) 遅いモード
    Cs: np.ndarray  # (ds,)
    G: np.ndarray  # (種類, 3, ds) x_s[t_p + Lf] への注入 (δv = 1 あたり)
    x_init: np.ndarray  # (ds,) フレーム 0 の先頭の遅い状態 (直流の動作点 − 周期定常)
    s0: int  # 組 (0, 0) の先頭 (フレームの中のサンプル)
    spl: int  # 行の間隔 [サンプル]
    dot: int  # 組の幅 [サンプル]
    width: int  # 1 行の組の数
    height: int
    dac_bits: int
    bound: float  # 速い部分を Lf で切った誤差の上限 [V]
    info: dict
    lay: PixelLayout | None = None  # 画素の並び (None なら Ref-1 の形)

    @property
    def lf(self) -> int:
        return self.h.shape[2]

    @property
    def ds(self) -> int:
        return self.As.shape[0]

    @property
    def layout(self) -> PixelLayout:
        if self.lay is not None:
            return self.lay
        return PixelLayout(s0=self.s0, spl=self.spl, dot=self.dot, width=self.width, height=self.height,
                           raster=(self.height, self.width), ps=self.width)  # fmt: skip

    @property
    def kinds(self) -> int:
        """応答の種類の数 (位相 × 組の中の位置)。"""
        return self.layout.nph * self.layout.grp

    def phase(self, r: np.ndarray, j: np.ndarray) -> np.ndarray:
        """組 (行 r、列 j) の位相の種類 φ (Ref-1: 先頭の絶対サンプル番号 mod 8 の半分)。"""
        return self.layout.phase(self.a0 + self.s0 + self.spl * np.asarray(r) + self.dot * np.asarray(j))

    def ref_codes(self) -> np.ndarray:
        """基準の絵 (ラスタ)。"""
        return self.layout.ref_codes(self.dac_bits)

    def dv(self, codes: np.ndarray) -> np.ndarray:
        """画素のコード (ラスタ (行, 列, 3)) → 組の画素の δv (H, W, grp, 3)。"""
        lay = self.layout
        c = np.asarray(codes, dtype=np.int64)
        if c.shape != lay.raster + (3,):
            raise ValueError(f"画素のコードはラスタ {lay.raster}")
        r, j, g = np.meshgrid(np.arange(self.height), np.arange(self.width), np.arange(lay.grp), indexing="ij")
        x = lay.grp * j + g
        cc = c.reshape(-1, 3)[lay.index(r, j, g)]
        cc[x < lay.xm] = 0  # DAC が 0 の画素
        d = np.stack([self.tv[ch][cc[..., ch]] for ch in range(3)], axis=-1)
        out = ~lay.inside(r, x)
        d[out] -= self.tv[:, 0]  # 基準が黒の画素
        return d


class _Lin:
    """`Ref1Model` の部品 (float64) で、非線形の鎖と線形化した鎖を回す道具。"""

    def __init__(self, model: Ref1Model):
        self.model, self.gen, self.T = model, model.gen, model.T
        self.dk = dk = model.out_dk
        self.tab = model.out_table()
        op, names = dk.model.op.u, dk.nlc.input_names
        self.fixed = {"cc": 5.0, "cu": op[names.index("vcu")], "cv": op[names.index("vcv")]}
        self.oi = dk.nlc.output_names.index("out")
        self.y_op = float(dk.model.op.y[self.oi])

    def gray(self) -> np.ndarray:
        """基準の絵 (Ref-1 はすべての画素がコード 2^{B−1}。fc85 は既定の表示の範囲が灰色で外が黒、`light_reference`)。"""
        if hasattr(self.gen, "light_reference"):
            return self.gen.light_reference()
        B = int(self.gen.cfg.dac_bits)
        return np.full((self.gen.timing.height, self.gen.cfg.width_px, 3), 1 << (B - 1), dtype=np.int64)

    def layout(self, a0: int, n: int) -> PixelLayout:
        lay = pixel_layout(self.gen, self.T, a0, n)
        if not np.array_equal(lay.ref_codes(int(self.gen.cfg.dac_bits)), self.gray()):
            raise AssertionError("画素の並びの基準の範囲が基準の絵と違います")
        return lay

    def gray_segment(self, a0: int, n: int) -> slice:
        """灰色の有効画面 (J の平均をとる所。フレームの中のサンプル)。"""
        return self.layout(a0, n).segment()

    def inputs(self, a: int, n: int, codes):
        m = self.model
        sig = self.gen.signals(a, n + 1, self.T, codes)
        u1, t1 = m._inputs(m.l1_inputs, sig, {"cc": 5.0})
        u2, t2 = m._inputs(m.out_inputs, sig, self.fixed)
        return u1, t1, u2[:, :n], t2[:, :n]

    def front(self, u1, t1):
        vs, _ = self.model.l1.simulate(u1, t1, u_prev=u1[:, 0])
        return _foh_prefilter(vs[0]), _foh_prefilter(vs[1])

    def mod_ext(self, a: int, n: int, su, sv):
        m = self.model
        Du, eu = drive_from_fine(m.fd_u, m.mod(su, a))
        Dv, ev = drive_from_fine(m.fd_v, m.mod(sv, a + 2))
        return _cut(m.fd_u.ext(Du, eu - m.fd_u.u_op) + m.fd_v.ext(Dv, ev - m.fd_v.u_op), n)

    def drives(self, u2, t2, ext):
        dk = self.dk
        ut, tf, upt = dk._fine_inputs(u2[None], t2[None], u2[:, 0][None])
        w, pu, yu = dk._drives(ut, tf, upt)
        Nf = ut.shape[2]
        return (w + ext.part("w", Nf, 1))[:, 0], (pu + ext.part("pu", Nf, 1))[:, 0], (yu + ext.part("yu", Nf, 1))[:, 0]

    def out_nl(self, w, pu, yu, X):
        """出力段 (表) を回す。X = (x, N, N_prev)。返り値: (y [V]、端子の値 p (n, 2)、終わりの X)。"""
        dk, tab, oi = self.dk, self.tab, self.oi
        Ad, BN0, BN1, Cv, DvN0 = dk.Ad, dk.BN0, dk.BN1, dk.Cv, dk.DvN0
        Cy, DyN0, DyN1 = dk.Cy[oi], dk.DyN0[oi], dk.DyN1[oi]
        x, N, Np = (np.array(v, dtype=float) for v in X)
        n = w.shape[0]
        y, ps = np.empty(n), np.empty((n, 2))
        yo = yu[:, oi]
        for k in range(n):
            y[k] = Cy @ x + yo[k] + DyN1 @ N + DyN0 @ Np
            xt = Ad @ x + w[k] + BN0 @ N
            p = Cv @ xt + pu[k] + DvN0 @ N
            ps[k] = p
            Nn = tab.point(p)
            x = xt + BN1 @ Nn
            Np, N = N, Nn
        return y + self.y_op, ps, (x, N, Np)

    def deviation(self, a: int, n: int, ref_in, codes, eps: float = 1e-3):
        """基準の入力 ref_in (`inputs(a, n, 基準の画素)`) のまわりで、画素を codes にした偏差の出力段への駆動 (dw, dpu, dyu)。

        L1 と出力段の入力は厳密に線形。変調器は基準の軌道のまわりの中心差分 (O(eps²))。
        """
        U1, T1, U2, T2 = ref_in
        V1, Tt1, V2, Tt2 = self.inputs(a, n, codes)
        # エッジの位置 τ (t_pd、どのビットも同じ) は両方の和にする (変化のない所の τ は効かない。片方だけにすると、
        # もう片方だけで変わるビットのエッジが区間の先頭に動いてしまう)
        Tt1, Tt2 = np.maximum(T1, Tt1), np.maximum(T2, Tt2)
        sa, sb = self.front(V1, Tt1)
        sr, ss = self.front(U1, Tt1)
        dsu, dsv = sa - sr, sb - ss
        ep = self.mod_ext(a, n, sr + eps * dsu, ss + eps * dsv)
        em = self.mod_ext(a, n, sr - eps * dsu, ss - eps * dsv)
        e0 = self.mod_ext(a, n, sr, ss)
        wd1, pd1, yd1 = self.drives(V2, Tt2, e0)
        wd0, pd0, yd0 = self.drives(U2, Tt2, e0)

        def fd(x, y):
            return np.asarray((x - y) / (2 * eps)).reshape(-1, n).T

        return wd1 - wd0 + fd(ep.w, em.w), pd1 - pd0 + fd(ep.pu, em.pu), yd1 - yd0 + fd(ep.yu, em.yu)

    def jacobian(self, ps: np.ndarray) -> np.ndarray:
        """表の微分 dN/dp (n, NN, 2) (中心差分)。"""
        h = np.asarray(self.tab.step) * 1e-3
        J = np.empty((len(ps), self.dk.BN0.shape[1], 2))
        for j in range(2):
            e = np.zeros(2)
            e[j] = h[j]
            J[:, :, j] = (self.tab(ps + e) - self.tab(ps - e)) / (2 * h[j])
        return J

    def closed_loop(self, J: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """一定の J での出力段の閉ループ (状態 [x, N, N_prev]): (A, C)。"""
        dk, oi = self.dk, self.oi
        d, NN = dk.Ad.shape[0], dk.BN0.shape[1]
        Z = np.zeros
        G = dk.Cv @ dk.BN0 + dk.DvN0
        A = np.block([
            [dk.Ad + dk.BN1 @ J @ dk.Cv @ dk.Ad, dk.BN0 + dk.BN1 @ J @ G, Z((d, NN))],
            [J @ dk.Cv @ dk.Ad, J @ G, Z((NN, NN))],
            [Z((NN, d)), np.eye(NN), Z((NN, NN))],
        ])  # fmt: skip
        C = np.concatenate([dk.Cy[oi], dk.DyN1[oi], dk.DyN0[oi]])
        return A, C

    def out_lin(self, J, dw, dpu, dyu):
        """一定の J で線形化した出力段 (入力の組をまとめて回す)。dw (m, n, d) など。返り値 (y (m, n)、状態 (m, n, D))。"""
        dk, oi = self.dk, self.oi
        A, C = self.closed_loop(J)
        d, NN = dk.Ad.shape[0], dk.BN0.shape[1]
        m, n = dw.shape[:2]
        X = np.zeros((m, n, A.shape[0]))
        y = np.empty((m, n))
        xk = np.zeros((m, A.shape[0]))
        for k in range(n):
            X[:, k] = xk
            y[:, k] = xk @ C + dyu[:, k, oi]
            x, N = xk[:, :d], xk[:, d : d + NN]
            xt = x @ dk.Ad.T + dw[:, k] + N @ dk.BN0.T
            p = xt @ dk.Cv.T + dpu[:, k] + N @ dk.DvN0.T
            Nn = p @ J.T
            xk = np.concatenate([xt + Nn @ dk.BN1.T, Nn, N], axis=1)
        return y, X


def pixel_geometry(gen, T: float, a0: int, n: int) -> tuple[int, int, int]:
    """画素の先頭のサンプル (フレームの中) が s0 + spl·r + dot·j に並ぶことを確かめ、(s0, spl, dot) を返す。"""
    cfg = gen.cfg
    off, _ = gen.edge_offset(T)
    k = np.arange(a0, a0 + n)
    c = np.floor_divide(k - off, 2) % gen.counts_per_frame
    line, pos = c // 910, c % 910
    row = gen._row[line]
    ok = (row >= 0) & (pos >= cfg.pic_start) & (pos < cfg.pic_end)
    pix = np.where(ok, row * cfg.width_px + (pos - cfg.pic_start) // cfg.dot_div, -1)
    W, H = cfg.width_px, gen.timing.height
    first = np.full(W * H, -1)
    idx = np.nonzero(pix >= 0)[0]
    starts = idx[np.r_[True, pix[idx[1:]] != pix[idx[:-1]]]]
    if len(starts) != W * H or np.any(np.diff(pix[starts]) != 1) or pix[starts[0]] != 0:
        raise NotImplementedError("画素がフレームの中で行の順に 1 回ずつ並んでいません")
    first[pix[starts]] = starts
    dot = 2 * cfg.dot_div
    s0 = int(first[0])
    spl = int(first[W] - first[0]) if H > 1 else 0
    rr, jj = np.divmod(np.arange(W * H), W)
    if np.any(first != s0 + spl * rr + dot * jj) or np.any(np.diff(starts) < dot):
        raise NotImplementedError("画素の先頭が等間隔に並んでいません")
    return s0, spl, dot


def _slow_split(A: np.ndarray, ds: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """|λ| の大きい ds 個のモードの不変部分空間 (実シュール形 + シルベスタで分ける): (A_s, 基底 V_s, 射影 P_s)。"""
    lam = np.linalg.eigvals(A)
    mag = np.sort(np.abs(lam))[::-1]
    if ds <= 0:
        return np.zeros((0, 0)), np.zeros((A.shape[0], 0)), np.zeros((0, A.shape[0]))
    if mag[ds - 1] - mag[ds] < 1e-9 * mag[ds - 1]:
        raise ValueError(f"遅いモードの境目 (ds = {ds}) で |λ| が重なっています")
    thr = np.sqrt(mag[ds - 1] * mag[ds])
    T, Q, sdim = sla.schur(A / thr, output="real", sort="ouc")
    if sdim != ds:
        raise ValueError(f"遅いモードの数が合いません ({sdim} ≠ {ds})")
    T = T * thr
    T11, T12, T22 = T[:ds, :ds], T[:ds, ds:], T[ds:, ds:]
    Y = sla.solve_sylvester(T11, -T22, -T12)
    P = np.hstack([np.eye(ds), -Y]) @ Q.T
    V = Q[:, :ds]
    return T11, V, P


def _shoot(lin: _Lin, drv, X, As, V, P, n: int, iters: int, log, first=None) -> tuple[np.ndarray, np.ndarray, tuple, list[float]]:
    """周期定常 (遅いモードだけ縮約したモノドロミーで撃つ)。返り値 (y、p、先頭の X、遅いモードの残差の列)。

    first: X から回した 1 フレーム目の結果 (y, p, 終わりの X) があれば使う。
    """
    D = np.linalg.matrix_power(As, n)
    corr = np.linalg.solve(np.eye(len(As)) - D, D)
    res = []
    for it in range(iters + 1):
        y, ps, Xe = first if (it == 0 and first is not None) else lin.out_nl(*drv, X)
        r = np.concatenate(Xe) - np.concatenate(X)
        res.append(float(np.abs(P @ r).max()))
        log(f"  周期定常 {it}: 遅いモードの残差 {res[-1]:.2e}")
        if it == iters:
            break
        Xn = np.concatenate(Xe) + V @ (corr @ (P @ r))
        d, NN = lin.dk.Ad.shape[0], lin.dk.BN0.shape[1]
        X = (Xn[:d], Xn[d : d + NN], Xn[d + NN :])
    return y, ps, X, res


def _reference(model: Ref1Model, lin: _Lin, a0: int, n: int, seg: slice, gray: np.ndarray, shoot_iters: int, cache: bool,
               log) -> dict:  # fmt: skip
    """基準の絵の周期定常 (非線形の鎖、表の参照)。返り値 dict(y0, X0 (先頭の状態), X_dc (直流の動作点), Jm, res)。"""
    code = [inspect.getsource(f) for f in (_Lin.inputs, _Lin.front, _Lin.mod_ext, _Lin.drives, _Lin.out_nl, _Lin.jacobian,
                                           _Lin.closed_loop, _slow_split, _shoot, _reference)]  # fmt: skip
    key = _hash(model.ref.out().to_spice(), model.ref.mod().to_spice(), model.ref.l1().to_spice(), model.T, a0, n,
                seg.start, seg.stop, int(gray.flat[0]), shoot_iters, code, (Path(__file__).parent / "ref1_sim.py").read_bytes(),
                "light-ref-v1")  # fmt: skip
    path = CACHE_DIR / f"ref1_light_ref_{key}.pkl"
    if cache and path.exists():
        return pickle.loads(path.read_bytes())
    dk = lin.dk
    m0 = 512  # L1・変調器・前置フィルタの過渡 (|λ| ≤ 0.65、記憶 4 サンプル) を捨てる分
    u1, t1, u2, t2 = lin.inputs(a0 - m0, m0 + n, gray)
    su, sv = lin.front(u1, t1)
    ext = lin.mod_ext(a0 - m0, m0 + n, su, sv)
    w, pu, yu = lin.drives(u2, t2, ext)
    drv = (w[m0:], pu[m0:], yu[m0:])
    st = dk.initial_state(u2[:, m0].copy())
    X_dc = (st.x[0].copy(), st.N[0].copy(), st.N[0].copy())
    # 直流の動作点から 1 フレーム回し、有効画面の J の閉ループの遅いモード (結合コンデンサ、|λ| > 0.999。4 ビットの DAC は
    # 2 個、広い DAC は 1 個) で周期定常を撃つ
    log("基準の絵 (灰色) の 1 フレーム目…")
    y1, ps1, Xe1 = lin.out_nl(*drv, X_dc)
    A_cl, _ = lin.closed_loop(lin.jacobian(ps1[seg]).mean(0))
    As, V, P = _slow_split(A_cl, int((np.abs(np.linalg.eigvals(A_cl)) > 0.999).sum()))
    y0, ps0, X0, res = _shoot(lin, drv, X_dc, As, V, P, n, shoot_iters, log, first=(y1, ps1, Xe1))
    Jt = lin.jacobian(ps0[seg])
    Jm = Jt.mean(0)
    out = dict(y0=y0, X0=X0, X_dc=X_dc, Jm=Jm, res=res, jac_spread=float(np.abs(Jt - Jm).max() / np.abs(Jm).max()))
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(out))
    return out


def build_light(model: Ref1Model, a0: int | None = None, ds: int = 10, tol: float = 1e-5, K: int = 6000,
                shoot_iters: int = 2, cache: bool = True, log=None) -> LightModel:  # fmt: skip
    """軽い版の係数を作る (float64)。a0: フレーム 0 の先頭の絶対サンプル番号 (既定は `frame_offset(0)`)。

    ds: 遅いモード (漸化式) の状態の数。tol: 速い部分を切る誤差の上限 [V] (どの画素の並びでも)。
    基準の絵の周期定常は非線形の鎖を数フレーム回して求める (数分)。結果は `out/cache` に保存する。
    """
    log = log or (lambda *_: None)
    gen, T = model.gen, model.T
    fsc = 1.0 / (8 * T)
    vt = gen.video_timing(fsc)
    n = vt.samples_per_frame
    a0 = vt.frame_offset(0) if a0 is None else int(a0)
    if n % 8:
        raise NotImplementedError("フレームのサンプル数が副搬送波の周期 (8) の倍数でない (フレームごとに位相が変わる)")
    key = _hash(model.ref.out().to_spice(), model.ref.mod().to_spice(), model.ref.l1().to_spice(), T, a0, n, ds, tol, K,
                shoot_iters, Path(__file__).read_bytes(), "light-v1")  # fmt: skip
    path = CACHE_DIR / f"ref1_light_{key}.pkl"
    if cache and path.exists():
        return pickle.loads(path.read_bytes())
    lin = _Lin(model)
    gray = lin.gray()
    seg = lin.gray_segment(a0, n)
    rf = _reference(model, lin, a0, n, seg, gray, shoot_iters, cache, log)
    lm = pixel_model(lin, a0, n, rf, np.concatenate(rf["X_dc"]) - np.concatenate(rf["X0"]), ds, tol, K, log)
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(lm))
    return lm


def pixel_model(lin: _Lin, a0: int, n: int, rf: dict, xd: np.ndarray, ds: int, tol: float, K: int, log) -> LightModel:
    """画素の部分 (`build_light` の本体。Ref-3 の軽い版 `ref3_light` も使う)。

    rf: 基準の絵の周期定常 (y0、Jm、jac_spread、res)。xd: フレーム 0 の先頭の出力段の閉ループの状態の、周期定常からのずれ
    (遅いモードの初期値 x_init = P · xd)。画素の応答は `lin.inputs`・`lin.deviation`・`lin.out_lin` で求める。
    """
    gen = lin.gen
    B = int(gen.cfg.dac_bits)
    ref = 1 << (B - 1)
    lay = lin.layout(a0, n)
    W, H, Gp = lay.width, lay.height, lay.grp
    gray = lin.gray()
    s0, spl, dot = lay.s0, lay.spl, lay.dot
    r_mid, j0 = lay.mid()
    nk = lay.nph * Gp  # 応答の種類 (位相 × 組の中の位置)
    y0, Jm = rf["y0"], rf["Jm"]
    A_cl, C_cl = lin.closed_loop(Jm)
    As, V, P = _slow_split(A_cl, ds)
    x_init = P @ xd

    # ---- 画素の応答 (線形化した鎖、行 r_mid の nph 個の組 (位相の違う組) の画素 = 種類、各チャンネルの各ビット) ----
    log("画素の応答…")
    devs = []  # (種類の画素 q (組 j0 + q // grp の画素 q mod grp), チャンネル c, ビット i)
    for q in range(nk):
        for c in range(3):
            for i in range(B):
                devs.append((q, c, i))
    first = s0 + spl * r_mid + dot * j0  # 組 (r_mid, j0) の先頭 (フレームの中)
    m1 = 64
    wa = a0 + first - m1  # 窓の先頭 (絶対)
    nw = m1 + lay.nph * dot + K
    ref_in = lin.inputs(wa, nw, gray)
    drv, sign = [], []
    for q, c, i in devs:
        cd = gray.copy()
        ix = np.unravel_index(int(lay.index(r_mid, j0 + q // Gp, q % Gp)), lay.raster)
        cd[ix + (c,)] ^= 1 << i
        sign.append(1.0 if (cd[ix + (c,)] >> i) & 1 else -1.0)  # ビット 0 → 1 なら +
        drv.append(lin.deviation(wa, nw, ref_in, cd))
    sign = np.array(sign)
    m = len(devs)
    yl, Xl = lin.out_lin(Jm, *(np.stack([d_[j] for d_ in drv]) for j in range(3)))
    yl *= sign[:, None]
    Xl *= sign[:, None, None]
    # 応答の始まり (組の先頭 = 窓の m1 + dot·(q // grp))
    starts = np.array([m1 + dot * (q // Gp) for q, _, _ in devs])
    pre = max(int(np.abs(yl[t, : starts[t] - 3]).max() > 0) for t in range(m))
    if pre:
        raise ValueError("画素の応答が組の先頭の 3 サンプルより前から始まっています")
    nz = [int(np.nonzero(np.abs(yl[t]) > 1e-14 * np.abs(yl[t]).max())[0][0]) - starts[t] for t in range(m)]
    k0 = max(0, -min(nz))
    # ビットの重み (チャンネルの中で応答が比例する。MSB の重み 2^{B−1})
    R = yl.reshape(nk, 3, B, nw)
    wts = np.empty((3, B))
    prop = 0.0
    for c in range(3):
        for q in range(nk):
            base = R[q, c, B - 1]
            for i in range(B):
                r_ = float(R[q, c, i] @ base / (base @ base))
                if q == 0:
                    wts[c, i] = r_ * 2 ** (B - 1)
                prop = max(prop, float(np.abs(R[q, c, i] - wts[c, i] / 2 ** (B - 1) * base).max() / np.abs(base).max()))
    codes_all = np.arange(1 << B)
    bits = (codes_all[:, None] >> np.arange(B)) & 1
    tv = np.stack([(bits - ((ref >> np.arange(B)) & 1)) @ wts[c] for c in range(3)])
    # 種類 (組の先頭の位相 φ · grp + 組の中の位置) ごとの応答 (δv = 1 あたり): MSB の応答 / 2^{B−1}
    lim = nw - max(starts) - k0
    resp = np.empty((nk, 3, lim))
    Xr = np.empty((nk, 3, lim, A_cl.shape[0]))
    seen = set()
    for q in range(nk):
        kind = int(lay.phase(a0 + first + dot * (q // Gp))) * Gp + q % Gp
        seen.add(kind)
        for c in range(3):
            t = devs.index((q, c, B - 1))
            st_ = starts[t] - k0
            resp[kind, c] = yl[t, st_ : st_ + lim] / 2 ** (B - 1)
            Xr[kind, c] = Xl[t, st_ : st_ + lim] / 2 ** (B - 1)
    if len(seen) != nk:
        raise NotImplementedError(f"{lay.nph} つの組の位相がそろいません")

    # ---- 速い部分の長さ Lf: 遅いモードで後ろを表して、残り (速いモードの自由応答) の上限が tol 以下 ----
    log("速い部分の長さ…")
    pw_ = np.empty((lim, ds))
    Mk = np.eye(ds)
    for k in range(lim):
        pw_[k] = (C_cl @ V) @ Mk
        Mk = As @ Mk
    dvmax = np.abs(tv).max(axis=1)
    if lay.rect is not None:  # 基準が黒の画素の δv は tv − tv[:, 0]
        dvmax = np.maximum(dvmax, np.abs(tv - tv[:, :1]).max(axis=1))
    lf = None
    for Lf in range(48, lim - 1000, 4):
        g = Xr[:, :, Lf] @ P.T  # (種類, 3, ds)
        tail = resp[:, :, Lf:] - np.einsum("kd,pcd->pck", pw_[: lim - Lf], g)
        # 組の中の画素は同じ組の先頭から応答するので足し、位相の種類は最大
        tl = np.abs(tail).sum(axis=2).reshape(lay.nph, Gp, 3).sum(axis=1).max(axis=0)
        b = float((tl * dvmax).sum())
        if b <= tol:
            lf = Lf
            break
    if lf is None:
        raise ValueError(f"速い部分を {lim - 1000} サンプルで切れません (ds = {ds}、tol = {tol})")
    G = Xr[:, :, lf] @ P.T
    info = dict(Jm=Jm, jac_spread=rf["jac_spread"], shoot_res=rf["res"], bit_prop=prop, wts=wts, k0=k0,
                lam=np.abs(np.linalg.eigvals(As)), lam_next=np.sort(np.abs(np.linalg.eigvals(A_cl)))[::-1][ds])  # fmt: skip
    lm = LightModel(
        n=n, a0=a0, w0=y0, ref=ref, tv=tv, h=resp[:, :, :lf].copy(), k0=k0, As=As, Cs=C_cl @ V, G=G, x_init=x_init,
        s0=s0, spl=spl, dot=dot, width=W, height=H, dac_bits=B, bound=b, info=info, lay=None if lay.simple else lay,
    )  # fmt: skip
    t_first = s0 - k0
    t_last = s0 + spl * (H - 1) + dot * (W - 1) - k0
    if t_first < 0 or t_last + lf > n:
        raise NotImplementedError("画素の応答がフレームの外にはみ出します")
    return lm


def simulate_light(lm: LightModel, frames: list[np.ndarray], x0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """軽い版の式そのもの (float64、本番のランタイムの検証用)。frames: フレームごとの画素のコード (ラスタ (行, 列, 3))。

    返り値: (出力 (フレーム数, n)、終わりの遅い状態)。x0 は最初のフレームの先頭の遅い状態 (既定は `x_init`)。
    """
    from scipy.signal import fftconvolve, lfilter

    n, lf = lm.n, lm.lf
    Gp, nph = lm.layout.grp, lm.layout.nph
    x = lm.x_init.copy() if x0 is None else np.asarray(x0, dtype=float)
    lam, Vc = np.linalg.eig(lm.As)
    Vi = np.linalg.inv(Vc)
    cs = lm.Cs @ Vc
    rr, jj = np.meshgrid(np.arange(lm.height), np.arange(lm.width), indexing="ij")
    t = (lm.s0 + lm.spl * rr + lm.dot * jj - lm.k0).reshape(-1)
    phi = lm.phase(rr, jj).reshape(-1)
    out = np.empty((len(frames), n))
    for f, codes in enumerate(frames):
        dv = lm.dv(codes).reshape(-1, Gp, 3)
        y = lm.w0.copy()
        inj = np.zeros((n, lm.ds))
        for p in range(nph):
            sel = phi == p
            for g in range(Gp):
                kind = p * Gp + g
                for c in range(3):
                    u = np.zeros(n)
                    u[t[sel]] = dv[sel, g, c]
                    y += fftconvolve(u, lm.h[kind, c])[:n]
                np.add.at(inj, t[sel] + lf - 1, dv[sel, g] @ lm.G[kind])
        # x[k+1] = A x[k] + inj[k]、y += C x[k] (モード座標で 1 次の再帰。lfilter の zi = z[0])
        zin = inj @ Vi.T
        z0 = Vi @ x
        ys = np.zeros(n, dtype=complex)
        ze = np.empty(len(lam), dtype=complex)
        for mm in range(len(lam)):
            # z[k] = λ z[k−1] + zin[k−1]、z[0] = z0
            zz, zf = lfilter([0.0, 1.0], [1.0, -lam[mm]], zin[:, mm], zi=[z0[mm]])
            ys += cs[mm] * zz
            ze[mm] = zf[0]
        out[f] = y + ys.real
        x = (Vc @ ze).real
    return out, x
