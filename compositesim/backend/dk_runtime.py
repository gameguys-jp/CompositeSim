"""非線形ブロックの実行時表現 (GPU): R3 (DK 法 + 解の表) と R2 (静的非線形 + 線形)。

R3: `DiscreteDK` の漸化式で、毎サンプルの非線形方程式を表引き (`PortTable`) に置き換えたもの。
    非線形の漸化式は逐次的なので、フィールドを長さ `seg` の区間に分け、各区間を直前 `warm` サンプルの
    ウォームアップから並列に計算する (Triton のカーネル。1 スレッド = 1 区間)。
    - 速い状態 (1 サンプルで十分減衰する) はウォームアップで追いつく。
    - 遅い状態 (結合容量など。区間内ではほとんど動かない) は区間ごとに一定とし、区間の先頭の値を
      線形のスキャン (`SegmentScan`) で求める。非線形部の出力 N に依存するので、必要なら 2 回まわす。
    - 中間の速さの状態があるとウォームアップが足りないので、作るときにエラーにする。
R2: 遅い状態を止めたときの静特性 g(u) (1 次元の表) を入力に掛けてから、動作点で線形化した系に通す
    (ハマースタイン形)。全部が並列 (表引き + チャンク並列の線形スキャン)。振幅の非線形 (DG) は表せるが、
    レベルで変わる位相 (DP) は表せない。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage
import torch
import triton
import triton.language as tl

from ..circuit.dk_table import PortTable
from ..circuit.nonlinear import DiscreteDK
from .chunked import ChunkedLinear, SegmentScan


def _pow2(n: int, lo: int = 2) -> int:
    return max(lo, 1 << max(0, int(np.ceil(np.log2(max(n, 1))))))


@triton.jit
def _bw(t, A: tl.constexpr):
    """3 次 B スプラインの重み (点 i−1+A)。"""
    if A == 0:
        return (1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0
    elif A == 1:
        return (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0
    elif A == 2:
        return (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0
    else:
        return t * t * t / 6.0


@triton.jit
def _matvec(x, M):
    """行ベクトルの束 x [BLOCK, K] と行列 M [R, K] → x M^T [BLOCK, R]。"""
    return tl.sum(x[:, None, :] * M[None, :, :], axis=2)


@triton.jit
def _dk_r3_kernel(
    w_ptr, pu_ptr, yu_ptr, pseg_ptr, yseg_ptr, x0_ptr, n0_ptr,
    ad_ptr, bn0_ptr, bn1_ptr, cv_ptr, dvn0_ptr, cy_ptr, dyn0_ptr, dyn1_ptr,
    coef_ptr, lo0, inv0, n0, lo1, inv1, n1,
    y_ptr, nout_ptr,
    n_seg, seg_len, warm,
    D: tl.constexpr, NV: tl.constexpr, NN: tl.constexpr, P: tl.constexpr,
    TAB2: tl.constexpr, STORE_N: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    s = pid * BLOCK + tl.arange(0, BLOCK)
    lane = s < n_seg
    iD = tl.arange(0, D)
    iV = tl.arange(0, NV)
    iN = tl.arange(0, NN)
    iP = tl.arange(0, P)
    Ad = tl.load(ad_ptr + iD[:, None] * D + iD[None, :])
    BN0 = tl.load(bn0_ptr + iD[:, None] * NN + iN[None, :])
    BN1 = tl.load(bn1_ptr + iD[:, None] * NN + iN[None, :])
    Cv = tl.load(cv_ptr + iV[:, None] * D + iD[None, :])
    DvN0 = tl.load(dvn0_ptr + iV[:, None] * NN + iN[None, :])
    Cy = tl.load(cy_ptr + iP[:, None] * D + iD[None, :])
    DyN0 = tl.load(dyn0_ptr + iP[:, None] * NN + iN[None, :])
    DyN1 = tl.load(dyn1_ptr + iP[:, None] * NN + iN[None, :])
    # 遅い状態の寄与は区間の両端の値を直線で結ぶ (区間内の変化も 2 次の精度で追う)
    pseg0 = tl.load(pseg_ptr + s[:, None] * NV + iV[None, :], mask=lane[:, None], other=0.0)
    pseg1 = tl.load(pseg_ptr + (s + 1)[:, None] * NV + iV[None, :], mask=lane[:, None], other=0.0)
    yseg0 = tl.load(yseg_ptr + s[:, None] * P + iP[None, :], mask=lane[:, None], other=0.0)
    yseg1 = tl.load(yseg_ptr + (s + 1)[:, None] * P + iP[None, :], mask=lane[:, None], other=0.0)
    inv_len = 1.0 / seg_len.to(tl.float32)
    x = tl.load(x0_ptr + iD)[None, :] + tl.zeros([BLOCK, D], dtype=tl.float32)
    Nk = tl.load(n0_ptr + iN)[None, :] + tl.zeros([BLOCK, NN], dtype=tl.float32)
    Np = Nk
    start = s * seg_len - warm
    for i in range(0, warm + seg_len):
        k = start + i
        act = lane & (k >= 0)
        kc = tl.maximum(k, 0)
        f = (i - warm) * inv_len
        if i >= warm:
            yu = tl.load(yu_ptr + kc[:, None] * P + iP[None, :], mask=act[:, None], other=0.0)
            y = _matvec(x, Cy) + yu + yseg0 + f * (yseg1 - yseg0) + _matvec(Nk, DyN1) + _matvec(Np, DyN0)
            tl.store(y_ptr + kc[:, None] * P + iP[None, :], y, mask=act[:, None])
            if STORE_N:
                tl.store(nout_ptr + kc[:, None] * NN + iN[None, :], Nk, mask=act[:, None])
        w = tl.load(w_ptr + kc[:, None] * D + iD[None, :], mask=act[:, None], other=0.0)
        xt = _matvec(x, Ad) + w + _matvec(Nk, BN0)
        pu = tl.load(pu_ptr + kc[:, None] * NV + iV[None, :], mask=act[:, None], other=0.0)
        f1 = f + inv_len  # 端子電圧は次のサンプル (t_{k+1}) の値
        p = _matvec(xt, Cv) + pu + pseg0 + f1 * (pseg1 - pseg0) + _matvec(Nk, DvN0)
        # 表引き (3 次 B スプライン)
        p0 = tl.sum(tl.where(iV[None, :] == 0, p, 0.0), axis=1)
        u0 = (p0 - lo0) * inv0
        i0 = tl.minimum(tl.maximum(tl.floor(u0).to(tl.int32), 1), n0 - 3)
        t0 = tl.minimum(tl.maximum(u0 - i0.to(tl.float32), 0.0), 1.0)
        acc = tl.zeros([BLOCK, NN], dtype=tl.float32)
        if TAB2:
            p1 = tl.sum(tl.where(iV[None, :] == 1, p, 0.0), axis=1)
            u1 = (p1 - lo1) * inv1
            i1 = tl.minimum(tl.maximum(tl.floor(u1).to(tl.int32), 1), n1 - 3)
            t1 = tl.minimum(tl.maximum(u1 - i1.to(tl.float32), 0.0), 1.0)
            for a in tl.static_range(4):
                wa = _bw(t0, a)
                for b in tl.static_range(4):
                    wb = _bw(t1, b)
                    idx = ((i0 - 1 + a) * n1 + (i1 - 1 + b)) * NN
                    c = tl.load(coef_ptr + idx[:, None] + iN[None, :], mask=lane[:, None], other=0.0)
                    acc += (wa * wb)[:, None] * c
        else:
            for a in tl.static_range(4):
                wa = _bw(t0, a)
                c = tl.load(coef_ptr + ((i0 - 1 + a) * NN)[:, None] + iN[None, :], mask=lane[:, None], other=0.0)
                acc += wa[:, None] * c
        xn = xt + _matvec(acc, BN1)
        x = tl.where(act[:, None], xn, x)
        Np = tl.where(act[:, None], Nk, Np)
        Nk = tl.where(act[:, None], acc, Nk)


def split_states(dk: DiscreteDK, warm: int, seg: int, fast_tol: float = 1e-7, slow_tol: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """速い状態 (|a|^warm < fast_tol) と遅い状態 (区間 + ウォームアップの間の変化 < slow_tol) に分ける。"""
    a = dk.state_rates()
    fast = a**warm < fast_tol
    slow = (1.0 - a) * (seg + warm) < slow_tol
    bad = ~(fast | slow)
    if bad.any():
        raise ValueError(f"速くも遅くもない状態があります (|a| = {a[bad]})。warm を長くするか、区間を短くしてください")
    return fast, slow


def _pad(M: np.ndarray, rows: int, cols: int) -> np.ndarray:
    out = np.zeros((rows, cols))
    out[: M.shape[0], : M.shape[1]] = M
    return out


class R3Gpu:
    """R3 の GPU 実装 (float32)。forward(u (N, m)) → y (N, p)。入力の種類 (ZOH / FOH) は DiscreteDK に従う。

    区間の途中のエッジ (tau) は未対応 (ZOH の入力は格子点で変わるものとする)。
    """

    def __init__(self, dk: DiscreteDK, tab: PortTable, n_samples: int, seg: int = 70, warm: int = 8, device="cuda", block: int = 16, num_warps: int = 1):
        if dk.M != 1:
            raise ValueError("M = 1 の DiscreteDK を使ってください")
        if n_samples % seg:
            raise ValueError(f"サンプル数 {n_samples} が区間長 {seg} で割り切れません")
        if tab.n_v > 2:
            raise ValueError("表は 2 次元まで")
        self.dk, self.tab = dk, tab
        self.n, self.seg, self.warm, self.block, self.num_warps = n_samples, seg, warm, block, num_warps
        self.S = n_samples // seg
        self.device = torch.device(device)
        fast, slow = split_states(dk, warm, seg)
        self.fast, self.slow = fast, slow
        F, Sl = np.nonzero(fast)[0], np.nonzero(slow)[0]
        nlc = dk.nlc
        self.m, self.p, self.nv, self.nN = nlc.m, nlc.p, nlc.n_v, dk.K.shape[1]
        self.D, self.NV, self.NN, self.P = _pow2(len(F)), _pow2(self.nv), _pow2(self.nN), _pow2(self.p)
        f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=self.device)  # noqa: E731
        D, NV, NN, P = self.D, self.NV, self.NN, self.P
        self.mats = [
            f32(_pad(dk.Ad[np.ix_(F, F)], D, D)), f32(_pad(dk.BN0[F], D, NN)), f32(_pad(dk.BN1[F], D, NN)),
            f32(_pad(dk.Cv[:, F], NV, D)), f32(_pad(dk.DvN0, NV, NN)), f32(_pad(dk.Cy[:, F], P, D)),
            f32(_pad(dk.DyN0, P, NN)), f32(_pad(dk.DyN1, P, NN)),
        ]  # fmt: skip
        # 入力の前処理 (行列積で並列に): 速い状態への駆動、端子電圧と出力への直達
        self.Wz = f32((dk.Bz + dk.Bf0)[F].T)
        self.W1 = f32(dk.Bf1[F].T)
        self.Pu = f32(dk.Dvu.T)
        self.Yu = f32(dk.Dyu.T)
        self.u_op = f32(dk.model.op.u)
        self.y_op = f32(dk.model.op.y)
        # 遅い状態
        self.Wzs, self.W1s = f32((dk.Bz + dk.Bf0)[Sl].T), f32(dk.Bf1[Sl].T)
        self.BN0s, self.BN1s = f32(dk.BN0[Sl].T), f32(dk.BN1[Sl].T)
        self.Cvs, self.Cys = f32(dk.Cv[:, Sl].T), f32(dk.Cy[:, Sl].T)
        self.n_slow = len(Sl)
        self.scan = SegmentScan(dk.Ad[np.ix_(Sl, Sl)], seg, self.S, device) if len(Sl) else None
        # 表
        coef = tab.coef.astype(np.float32)
        coef = np.concatenate([coef, np.zeros(coef.shape[:-1] + (NN - self.nN,), np.float32)], axis=-1)
        self.coef = f32(coef)
        shp = tab.shape
        self.tabp = (float(tab.lo[0]), float(1 / tab.step[0]), int(shp[0]))
        self.tabp += (float(tab.lo[1]), float(1 / tab.step[1]), int(shp[1])) if tab.n_v == 2 else (0.0, 1.0, 4)
        self._F, self._Sl = F, Sl
        self.flops_per_sample = 2 * (D * D + 2 * D * NN + NV * D + NV * NN + P * D + 2 * P * NN) + (16 if tab.n_v == 2 else 4) * 2 * NN
        self.flops_per_sample *= (seg + warm) / seg

    def initial_state(self, u_prev: np.ndarray | None = None):
        """(速い状態, 遅い状態, 残差 N) の初期値 (一定入力 u_prev の定常状態)。"""
        st = self.dk.initial_state(u_prev)
        f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=self.device)  # noqa: E731
        xf = np.zeros(self.D)
        xf[: len(self._F)] = st.x[0, self._F]
        n0 = np.zeros(self.NN)
        n0[: self.nN] = st.N[0]
        return f32(xf), f32(st.x[0, self._Sl]), f32(n0)

    def forward(self, u: torch.Tensor, state, passes: int = 2, slow_traj: torch.Tensor | None = None):
        """u: (N, m) の入力 (絶対値)。state = initial_state() の返り値。

        遅い状態は、1 回目は `slow_traj` (区間の先頭ごとの値、(S + 1, n_slow)。無ければ state の値で一定) を使い、
        2 回目以降は前の回の N から線形スキャンで求め直した軌跡を使う。区間内は両端の値を直線で結ぶ。
        返り値: (y (N, p), 遅い状態の区間先頭の軌跡 (S + 1, n_slow))。
        """
        xf0, xs0, n0 = state
        ut = u - self.u_op
        nxt = torch.cat([ut[1:], ut[-1:]], dim=0)
        w = ut @ self.Wz + nxt @ self.W1
        if w.shape[1] < self.D:
            w = torch.nn.functional.pad(w, (0, self.D - w.shape[1]))
        pu = nxt @ self.Pu
        yu = ut @ self.Yu
        pu = torch.nn.functional.pad(pu, (0, self.NV - self.nv)).contiguous()
        yu = torch.nn.functional.pad(yu, (0, self.P - self.p)).contiguous()
        w = w.contiguous()
        traj = slow_traj if slow_traj is not None else xs0[None, :].expand(self.S + 1, -1)
        y = torch.empty((self.n, self.P), dtype=torch.float32, device=self.device)
        nout = torch.empty((self.n, self.NN), dtype=torch.float32, device=self.device)
        for it in range(passes):
            pseg = torch.nn.functional.pad(traj @ self.Cvs, (0, self.NV - self.nv)).contiguous()
            yseg = torch.nn.functional.pad(traj @ self.Cys, (0, self.P - self.p)).contiguous()
            grid = (triton.cdiv(self.S, self.block),)
            _dk_r3_kernel[grid](
                w, pu, yu, pseg, yseg, xf0, n0, *self.mats, self.coef, *self.tabp, y, nout,
                self.S, self.seg, self.warm,
                D=self.D, NV=self.NV, NN=self.NN, P=self.P, TAB2=self.tab.n_v == 2,
                STORE_N=self.n_slow > 0, BLOCK=self.block, num_warps=self.num_warps,
            )  # fmt: skip
            if self.n_slow and (it + 1 < passes or slow_traj is None):
                Nk = nout[:, : self.nN]
                Nn = torch.cat([Nk[1:], Nk[-1:]], dim=0)
                g = ut @ self.Wzs + nxt @ self.W1s + Nk @ self.BN0s + Nn @ self.BN1s
                traj = self.scan(g, xs0)
        return y[:, : self.p] + self.y_op, traj

    __call__ = forward


# ---- R2: 静的非線形 (表) + 線形 ---------------------------------------------------------------------------------


@dataclass
class R2Model:
    """ハマースタイン形: 入力 j を静特性 g で歪ませてから、動作点の線形系に通す (1 入力 1 出力の非線形)。

    y = y_op + L{ũ'},  ũ'_j = (g(u_j) − g(u_op)) / g'(u_op)、他の入力は線形のまま。
    L は DK 系で N = 0 としたもの (動作点での小信号の系、遅いモードを含む)。
    """

    dk: DiscreteDK
    j: int  # 歪ませる入力
    lo: float
    step: float
    coef: np.ndarray  # 静特性 (正規化済み ũ') の B スプライン係数
    gain: float  # g'(u_op)

    @classmethod
    def build(cls, dk: DiscreteDK, input_name: str, u_lo: float, u_hi: float, n: int = 513, output: int = 0) -> R2Model:
        j = dk.nlc.input_names.index(input_name)
        fast = dk.state_rates() ** 16 < 1e-7
        grid = np.linspace(u_lo, u_hi, n)
        U = np.repeat(dk.model.op.u[None, :], n, axis=0)
        U[:, j] = grid
        ys = dk.quasi_static(U, fast)[:, output]
        y0 = dk.quasi_static(dk.model.op.u[None, :], fast)[0, output]
        h = 1e-6
        Uh = np.repeat(dk.model.op.u[None, :], 2, axis=0)
        Uh[0, j] -= h
        Uh[1, j] += h
        yh = dk.quasi_static(Uh, fast)[:, output]
        gain = (yh[1] - yh[0]) / (2 * h)
        vals = (ys - y0) / gain  # 等価な (線形化した) 入力の偏差
        coef = scipy.ndimage.spline_filter(vals, order=3, mode="mirror")
        return cls(dk, j, u_lo, (u_hi - u_lo) / (n - 1), coef, gain)

    def predistort(self, uj: np.ndarray) -> np.ndarray:
        """入力の絶対値 → 線形系に入れる偏差 ũ'。"""
        tab = PortTable(np.array([self.lo]), np.array([self.step]), self.coef[:, None])
        return tab(np.asarray(uj, dtype=float)[..., None])[..., 0]

    def linear_matrices(self):
        """ũ_k と ũ_{k+1} を並べた入力に対する実数の状態空間 (A, B, C, D)。"""
        dk = self.dk
        B = np.hstack([dk.Bz + dk.Bf0, dk.Bf1])
        D = np.hstack([dk.Dyu, np.zeros_like(dk.Dyu)])
        return dk.Ad, B, dk.Cy, D

    def initial_state(self) -> np.ndarray:
        return np.zeros(self.dk.d)  # 動作点 (偏差 0)

    def simulate(self, u: np.ndarray) -> np.ndarray:
        """float64 の参照 (逐次)。u: (m, N) の絶対値。動作点から始める。"""
        ut = np.atleast_2d(np.asarray(u, dtype=float)) - self.dk.model.op.u[:, None]
        ut[self.j] = self.predistort(u[self.j])
        A, B, C, D = self.linear_matrices()
        aug = np.vstack([ut, np.concatenate([ut[:, 1:], ut[:, -1:]], axis=1)])
        x = self.initial_state()
        y = np.empty((C.shape[0], ut.shape[1]))
        for k in range(ut.shape[1]):
            y[:, k] = C @ x + D @ aug[:, k]
            x = A @ x + B @ aug[:, k]
        return y + self.dk.model.op.y[:, None]


class R2Gpu:
    """R2 の GPU 実装: 表引き (要素ごと) → チャンク並列の線形スキャン。"""

    def __init__(self, r2: R2Model, n_samples: int, chunk: int = 70, device="cuda"):
        self.r2 = r2
        A, B, C, D = r2.linear_matrices()
        self.lin = ChunkedLinear.from_matrices(A, B, C, D, n_samples, chunk, device, torch.float32)
        self.device = torch.device(device)
        f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=self.device)  # noqa: E731
        self.coef = f32(r2.coef)
        self.u_op = f32(r2.dk.model.op.u)
        self.y_op = f32(r2.dk.model.op.y)
        self.n_coef = len(r2.coef)

    def predistort(self, uj: torch.Tensor) -> torch.Tensor:
        uu = (uj - self.r2.lo) / self.r2.step
        i = torch.clamp(torch.floor(uu), 1, self.n_coef - 3)
        t = torch.clamp(uu - i, 0.0, 1.0)
        i = i.long()
        t2, t3 = t * t, t * t * t
        w = [(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6]
        return sum(w[a] * self.coef[i - 1 + a] for a in range(4))

    def forward(self, u: torch.Tensor, x0: torch.Tensor | None = None):
        ut = u - self.u_op
        ut = torch.cat([ut[:, : self.r2.j], self.predistort(u[:, self.r2.j])[:, None], ut[:, self.r2.j + 1 :]], dim=1)
        aug = torch.cat([ut, torch.cat([ut[1:], ut[-1:]], dim=0)], dim=1)
        x0 = torch.zeros(self.lin.d, dtype=torch.float32, device=self.device) if x0 is None else x0
        y, x_end = self.lin(aug, x0)
        return y + self.y_op, x_end

    __call__ = forward


# ---- R2 (同期スイッチ回路): 位相別の表 -----------------------------------------------------------------------------


@triton.jit
def _phase_table_kernel(
    s_ptr, y_ptr, coef_ptr, coef_f_ptr, n, phase0, s_prev, lo, inv_step,
    P: tl.constexpr, J: tl.constexpr, NS: tl.constexpr, TWO_D: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = k < n
    s0 = tl.load(s_ptr + k, mask=m, other=0.0)
    ph = (k + phase0) % P
    u0 = (s0 - lo) * inv_step
    i0 = tl.minimum(tl.maximum(tl.floor(u0).to(tl.int32), 1), NS - 3)
    t0 = tl.minimum(tl.maximum(u0 - i0.to(tl.float32), 0.0), 1.0)
    y = tl.zeros([BLOCK], dtype=tl.float32)
    if TWO_D:
        # y = F(s[k], s[k−1]) + Σ_{j=2..J} H_j(s[k], s[k−1]) · (s[k−j] − s[k−1])。表は [φ, ch, a, b]
        s1 = tl.load(s_ptr + k - 1, mask=m & (k >= 1), other=s_prev)
        u1 = (s1 - lo) * inv_step
        i1 = tl.minimum(tl.maximum(tl.floor(u1).to(tl.int32), 1), NS - 3)
        t1 = tl.minimum(tl.maximum(u1 - i1.to(tl.float32), 0.0), 1.0)
        for c in tl.static_range(J):
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for a in tl.static_range(4):
                wa = _bw(t0, a)
                for b in tl.static_range(4):
                    idx = ((ph * J + c) * NS + i0 - 1 + a) * NS + i1 - 1 + b
                    acc += wa * _bw(t1, b) * tl.load(coef_f_ptr + idx, mask=m, other=0.0)
            if c == 0:
                y += acc
            else:
                sj = tl.load(s_ptr + k - c - 1, mask=m & (k >= c + 1), other=s_prev)
                y += acc * (sj - s1)
    else:
        # y = Y(s[k]) + Σ_{j=1..J} G_j(s[k]) · (s[k−j] − s[k])。表は [φ, ch, s]
        for c in tl.static_range(J + 1):
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for a in tl.static_range(4):
                acc += _bw(t0, a) * tl.load(coef_ptr + (ph * (J + 1) + c) * NS + i0 - 1 + a, mask=m, other=0.0)
            if c == 0:
                y += acc
            else:
                sj = tl.load(s_ptr + k - c, mask=m & (k >= c), other=s_prev)
                y += acc * (sj - s0)
    tl.store(y_ptr + k, y, mask=m)


class PhaseTableGpu:
    """`PhaseTable` の GPU 実装 (float32、全サンプル並列)。forward(s (N,)) → y (N,)。

    1 フィールドを 1 回の起動で計算する。前のフィールドの続きなら、直前のサンプル値を s_prev に渡す
    (記憶 J サンプルぶんの履歴は s_prev で一定とみなす)。
    """

    def __init__(self, tab, device="cuda", block: int = 512):
        self.tab, self.block = tab, block
        self.device = torch.device(device)
        f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=self.device)  # noqa: E731
        self.coef = f32(tab.coef)
        self.two_d = tab.coef_f is not None
        self.coef_f = f32(tab.coef_f) if self.two_d else self.coef

    def forward(self, s: torch.Tensor, phase0: int = 0, s_prev: float | None = None) -> torch.Tensor:
        s = s.contiguous()
        n = s.shape[0]
        y = torch.empty_like(s)
        sp = float(s[0]) if s_prev is None else float(s_prev)
        t = self.tab
        _phase_table_kernel[(triton.cdiv(n, self.block),)](
            s, y, self.coef, self.coef_f, n, int(phase0) % t.period, sp, float(t.lo), float(1 / t.step),
            P=t.period, J=t.memory, NS=t.n_s, TWO_D=self.two_d, BLOCK=self.block,
        )  # fmt: skip
        return y

    __call__ = forward
