"""Ref-3 の軽い版 (モード L、`docs/PLAN.md` §4.3・§6.2): 生成側を灰色の絵のまわりで線形化した表現。

Ref-1 のモード L (`ref1_light`) に、RGB の入力の結合コンデンサの電圧 V_x の、灰色の絵からの偏差 δV の分を足す:

    y = W0 + (画素の偏差の応答。V_x は灰色の絵の値に止める) + (δV の応答)

- 画素の部分は Ref-1 と同じ形 (`LightModel`: FIR + 遅いモード)。V_x は灰色の絵の周期定常 (フレームの周期) に止める。
- δV は厳密: クランプの漸化式 (`ClampModel`) は画素について線形で、パターン (bf) は画素によらないので、偏差も同じ漸化式
  δV_{k+1} = (1 − E_p) δV_k + δR_k に従う。δR は灰色からのコードの偏差の分 (遅れ 0..2 のタップ、`ClampModel.taps`)。
  灰色の V_x そのものは要らない。
- δV → y は線形化した鎖 (L1 は厳密、変調器は基準の軌道のまわりの中心差分、出力段は一定の J の閉ループ)。変調器があるので
  副搬送波の周期 8 サンプルで時変: 格子点 k (位相 φ = 絶対サンプル番号 mod 8) の δV の応答は出力 k − 1 から始まり、
  Lv サンプルの FIR (L1・変調器の過渡) の後は出力段の閉ループの状態 (注入 X_φ) の自由応答 (残りは上限で確かめる)。
- δV は小さい (|δV| ≤ 3 mV、1 サンプルの変化 ≤ 1e-5 V) ので、δV の分の線形化の誤差は画素の部分よりずっと小さい。

本番のランタイムでは、δV → y を 8 サンプルを 1 行にまとめた時不変の系 (`dv_lifted`) にし、ΔδV で駆動される形
(`dv_esystem`。直流の分 G は行の先頭の δV に掛ける) に直し、行の中で δV を直線とみなして入力を行の差 3 本にした系
(`dv_rowsystem`。誤差は上限で押さえる) を縮める (`runtime.export.export_ref3_light`)。
"""

from __future__ import annotations

import dataclasses
import inspect
import pickle
from pathlib import Path

import numpy as np
import scipy.signal

from .ref1 import V_LOGIC
from .ref1_light import LightModel, _Lin, _shoot, _slow_split, pixel_layout, pixel_model, simulate_light
from .ref1_sim import CACHE_DIR, _cut, _foh_prefilter, _hash, drive_from_fine
from .ref3_sim import CLAMP_INPUTS, ClampModel, Ref3Model, affine_scan, bf_edge_phases, simulate_mixed

PERIOD = 8  # 副搬送波の周期 [サンプル]
CLAMP_LAGS = 3  # δR に効くコードの遅れ 0..2


@dataclasses.dataclass
class Light3Model:
    """Ref-3 の軽い版の係数。サンプルの番号はフレームの中 (絶対サンプル番号 a0 + f·n + i)。"""

    base: LightModel  # 画素の部分 (V_x は灰色の絵の値)。w0 は灰色の絵の出力
    # ---- クランプの偏差 δV_{k+1} = (1 − E_p) δV_k + δR_k ----
    # パターン p は bf の種類 (0 外、1 中、2 入り、3 出)。エッジの位置が相で変わる回路 (fc85) は 4 · 相 + 種類
    # (相はフレームの中のサンプル mod P)
    E: np.ndarray  # (パターン,) パターンの E
    Cc: np.ndarray  # (パターン, 3, B) パターン、遅れ、ビット → R の係数 [V] (`ClampModel.taps`)
    CT: np.ndarray  # (パターン, 3, 2^B) パターン、遅れ、コード → δR (灰色のコードからの偏差の分) [V]
    pat: np.ndarray  # (n,) サンプルのパターン (bf の値と区間内のエッジ。フレームの周期)
    bf: np.ndarray  # (n,) bf の値 (パターンは bf[k] と bf[k − 1])
    pix: np.ndarray  # (n,) サンプルの画素の入力の番号 (平らにしたラスタ、−1 は画素なし)
    dv0: np.ndarray  # (3,) フレーム 0 の先頭の δV
    vb: float  # |δV| の上限
    eb: float  # |ΔδV| (1 サンプルの変化) の上限
    # ---- δV → y ----
    hv: np.ndarray  # (8, 3, Lv) 格子点の位相 φ の δV = 1 の、出力 k − 1 + m の応答
    xv: np.ndarray  # (8, 3, D) 出力 k − 1 + Lv の出力段の閉ループの状態 (以後 x' = A x、y = C x)
    A: np.ndarray  # (D, D)
    C: np.ndarray  # (D,)
    z0: np.ndarray  # (D,) フレーム 0 の先頭の δV の系の状態 (一定の δV0 の周期定常)
    bound: float  # δV の分の FIR を Lv で切った誤差の上限 [V]
    info: dict
    pin: np.ndarray | None = None  # (n,) サンプルの画素の基準が灰色か (None ならすべて。黒の画素の δR は CT + rref)
    @property
    def n(self) -> int:
        return self.base.n

    @property
    def a0(self) -> int:
        return self.base.a0

    @property
    def lv(self) -> int:
        return self.hv.shape[2]

    def phase(self, k: np.ndarray) -> np.ndarray:
        """フレームの中の格子点 k の副搬送波の位相 (絶対サンプル番号 mod 8)。"""
        return (self.a0 + np.asarray(k)) % PERIOD

    @property
    def rref(self) -> np.ndarray:
        """(パターン, 3) 基準のコード (灰色) の R の分 (黒の画素の δR は CT + rref)。"""
        B = self.Cc.shape[2]
        return self.Cc @ ((self.base.ref >> np.arange(B)) & 1)


class _Lin3(_Lin):
    """`Ref3Model` の部品 (float64) で、非線形の鎖と線形化した鎖を回す道具。V_x は灰色の絵の周期定常 vxg に止める。"""

    def __init__(self, model: Ref3Model, vxg: np.ndarray, a0: int, v_dc: np.ndarray):
        super().__init__(model)
        self.vxg, self.a0f, self.nf = vxg, int(a0), vxg.shape[1]
        self.v_dc = v_dc
        self.foh1 = [model.l1_inputs.index(k[1:]) for k in CLAMP_INPUTS]
        self.foh2 = [model.out_inputs.index(k[1:]) for k in CLAMP_INPUTS]

    def vx(self, a: int, m: int) -> np.ndarray:
        """灰色の絵の V_x (3, m)、絶対サンプル a から (フレームの周期)。"""
        return self.vxg[:, (a - self.a0f + np.arange(m)) % self.nf]

    def inputs(self, a: int, n: int, codes):
        """Ref-1 と同じ形 (u2, t2 は n 列)。u1 は FOH の V_x の終わりの値のために n + 2 列 (`front` が使う)。"""
        m = self.model
        sig = m.signals(a, n + 2, codes)
        vx = self.vx(a, n + 2)
        u1, t1 = m._inputs(m.l1_inputs, sig, {"cc": 5.0})
        u1[self.foh1] = vx
        u2, t2 = m._inputs(m.out_inputs, sig, self.fixed)
        u2[self.foh2] = vx
        return u1, t1, u2[:, :n], t2[:, :n]

    def front(self, u1, t1):
        m = self.model
        N = u1.shape[1] - 1
        vs = simulate_mixed(m.l1, m.l1_foh, u1[:, :N], t1[:, :N], u1[:, 0], self.foh1, u1[self.foh1])
        return _foh_prefilter(vs[0]), _foh_prefilter(vs[1])

    def mod_ext(self, a: int, n: int, su, sv):
        m = self.model
        Du, eu = drive_from_fine(m.fd_u, m.mod_u(su, a))
        Dv, ev = drive_from_fine(m.fd_v, m.mod_v(sv, a))
        return _cut(m.fd_u.ext(Du, eu - m.fd_u.u_op) + m.fd_v.ext(Dv, ev - m.fd_v.u_op), n)

    def dev_vx(self, a: int, n: int, ref_in, dvx: np.ndarray, eps: float = 1e-3):
        """基準の入力 ref_in のまわりで、V_x を dvx (3, n + 2、格子点の値、FOH) だけずらした偏差の出力段への駆動 (dw, dpu, dyu)。"""
        U1, T1, U2, T2 = ref_in
        V1, V2 = U1.copy(), U2.copy()
        V1[self.foh1] += dvx
        V2[self.foh2] += dvx[:, :n]
        sr, ss = self.front(U1, T1)
        sa, sb = self.front(V1, T1)
        dsu, dsv = sa - sr, sb - ss
        ep = self.mod_ext(a, n, sr + eps * dsu, ss + eps * dsv)
        em = self.mod_ext(a, n, sr - eps * dsu, ss - eps * dsv)
        e0 = self.mod_ext(a, n, sr, ss)
        wd1, pd1, yd1 = self.drives(V2, T2, e0)
        wd0, pd0, yd0 = self.drives(U2, T2, e0)

        def fd(x, y):
            return np.asarray((x - y) / (2 * eps)).reshape(-1, n).T

        return wd1 - wd0 + fd(ep.w, em.w), pd1 - pd0 + fd(ep.pu, em.pu), yd1 - yd0 + fd(ep.yu, em.yu)


# ---- クランプ -------------------------------------------------------------------------------------------------


def clamp_periodic(model: Ref3Model, a0: int, n: int, codes: np.ndarray, frames: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """一定の絵 codes の V_x の周期定常 (3, n) (フレームの中のサンプル k の格子点の値) と、最初の直流の値 V_dc (3,)。

    直流の定常状態 (最初の入力) から frames フレーム回し、最後の 2 フレームの差で周期定常を確かめる。
    """
    B = int(model.gen.cfg.dac_bits)
    X: list = [None] * 3
    last = prev = None
    v_dc = np.zeros(3)
    u_prev: list = [None] * 3
    pix = [f"{ch}{i}" for ch in "rgb" for i in range(B)]
    for f in range(frames):
        sig = model.signals(a0 + f * n, n + 1, codes)
        # パターン (エッジの位置が何通りでも。Ref-3 は `ClampModel.patterns` と同じ)
        pat = model.clamp.pattern_ids(sig.values[sig.index("bf")], sig.tau[sig.index("bf")],
                                      sig.tau[[sig.index(nm) for nm in pix]].max(axis=0))  # fmt: skip
        vx = []
        for c, ch in enumerate("rgb"):
            u = V_LOGIC * np.stack([sig.values[sig.index(f"{ch}{i}")] for i in range(B)]).astype(float)
            up = u[:, 0] if u_prev[c] is None else u_prev[c]
            v, X[c] = model.clamp.run(u[:, :n], up, pat[:n], X[c])
            if f == 0:
                v_dc[c] = v[0]
            u_prev[c] = u[:, n - 1]
            vx.append(v[:n])
        prev, last = last, np.array(vx)
    if np.abs(last - prev).max() > 1e-12 + 1e-9 * np.abs(last).max():
        raise ValueError(f"V_x が周期定常になっていません ({np.abs(last - prev).max():.1e})")
    return last, v_dc


def sample_pixels(gen, T: float, a0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """フレームの中のサンプルで出ている画素の入力の番号 (平らにしたラスタ、−1 は画素なし) と、その画素の基準が灰色か
    (デジタル部から求める。`PixelLayout.sample_pixels` の式と突き合わせる)。"""
    if hasattr(gen, "light_sample_pixels"):
        return gen.light_sample_pixels(T, a0, n)
    cfg = gen.cfg
    off, _ = gen.edge_offset(T)
    k = np.arange(a0, a0 + n)
    c = np.floor_divide(k - off, 2) % gen.counts_per_frame
    line, pos = c // 910, c % 910
    row = gen._row[line]
    ok = (row >= 0) & (pos >= cfg.pic_start) & (pos < cfg.pic_end)
    pix = np.where(ok, row * cfg.width_px + (pos - cfg.pic_start) // cfg.dot_div, -1).astype(np.int64)
    return pix, pix >= 0


def clamp_dev(lm: Light3Model, codes: np.ndarray, dv_start: np.ndarray) -> np.ndarray:
    """1 フレームの δV (n + 1, 3) (格子点 0..n)。codes: 画素のコード (ラスタ (行, 列, 3))。dv_start: 先頭の δV。"""
    n = lm.n
    p = lm.pat
    c = np.asarray(codes, dtype=np.int64).reshape(-1, 3)
    rref = lm.rref if lm.pin is not None else None
    R = np.zeros((n, 3))
    for lag in range(CLAMP_LAGS):
        src = np.arange(n) - lag
        ok = src >= 0
        ok[ok] = lm.pix[src[ok]] >= 0
        kk = np.nonzero(ok)[0]
        for ch in range(3):
            R[kk, ch] += lm.CT[p[kk], lag, c[lm.pix[src[kk]], ch]]
        if rref is not None:  # 基準が黒の画素: CT は灰色からの偏差なので、基準の分を戻す
            ob = kk[~lm.pin[src[kk]]]
            R[ob] += rref[p[ob], lag][:, None]
    out = np.empty((n + 1, 3))
    for ch in range(3):
        out[:, ch] = affine_scan(1.0 - lm.E[p], R[:, ch], dv_start[ch])
    return out


# ---- δV → y ---------------------------------------------------------------------------------------------------


def dv_lifted(lm: Light3Model) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """δV → y を 8 サンプルを 1 行にまとめた時不変の系 (A, B, C, D) にする (行の先頭はフレームのサンプル 8k)。

    入力の行 j は u[j] = δV[j + 1] (3 チャンネル)。まとめた行の入力は u[8k..8k+7] (24)、出力は y[8k..8k+7] (8)。
    状態は [出力段の閉ループの状態 z (D)、u の履歴 u[i−1..i−(Lv−1)] (3 (Lv − 1))] (履歴を状態に入れて窓の履歴をなくす)。
    """
    lv, D = lm.lv, lm.A.shape[0]
    hs = lv - 1
    if hs < 1:
        raise ValueError("Lv ≥ 2")
    S = D + 3 * hs
    phi = lambda r, m: (lm.a0 + r - m + 1) % PERIOD  # noqa: E731 (u[8k + r − m] の格子点の位相)
    Phi, Gam = np.eye(S), np.zeros((S, 3 * PERIOD))
    CL, DL = np.zeros((PERIOD, S)), np.zeros((PERIOD, 3 * PERIOD))
    for r in range(PERIOD):
        Ar = np.zeros((S, S))
        Ar[:D, :D] = lm.A
        Ar[:D, D + 3 * (hs - 1) : D + 3 * hs] = lm.xv[phi(r, lv - 1)].T  # z' += X · u[i + 1 − Lv] (履歴の最後)
        Ar[D + 3 :, D : D + 3 * (hs - 1)] = np.eye(3 * (hs - 1))  # 履歴をずらす
        Br = np.zeros((S, 3))
        Br[D : D + 3] = np.eye(3)
        Cr = np.zeros(S)
        Cr[:D] = lm.C
        for m in range(1, lv):
            Cr[D + 3 * (m - 1) : D + 3 * m] = lm.hv[phi(r, m), :, m]
        Dr = lm.hv[phi(r, 0), :, 0]
        Er = np.zeros((3, 3 * PERIOD))
        Er[:, 3 * r : 3 * r + 3] = np.eye(3)
        CL[r] = Cr @ Phi
        DL[r] = Cr @ Gam + Dr @ Er
        Phi = Ar @ Phi
        Gam = Ar @ Gam + Br @ Er
    return Phi, Gam, CL, DL


def dv_esystem(lm: Light3Model) -> dict:
    """`dv_lifted` を、行の差 e[j] = δV[j + 1] − δV[j] で駆動される形に直す (厳密)。

    まとめた行 k の入力 U_k[r] = δV[8k] + Σ_{r' ≤ r} e[8k + r'] なので、状態 ξ = x − M δV[8k] (M = (I − A)^{-1} B 1) は
    ξ' = A ξ + (B L − M S) E_k、出力 Y_k = C ξ + G δV[8k] + D L E_k (G = C M + D 1: 一定の δV の周期定常の出力の位相ごとの利得)。
    返り値: {"A", "B", "C", "D" (e の系), "G" (8, 3), "cum" (8, 24: 前の行の e の和に掛ける G), "M" (状態の直流)}。
    """
    A, B, C, D = dv_lifted(lm)
    one = np.kron(np.ones((PERIOD, 1)), np.eye(3))  # (24, 3)
    low = np.kron(np.tril(np.ones((PERIOD, PERIOD))), np.eye(3))  # (24, 24)
    ssum = np.kron(np.ones((1, PERIOD)), np.eye(3))  # (3, 24)
    M = np.linalg.solve(np.eye(A.shape[0]) - A, B @ one)
    G = C @ M + D @ one
    return {"A": A, "B": B @ low - M @ ssum, "C": C, "D": D @ low, "G": G, "cum": np.tile(G, (1, PERIOD)), "M": M}


def dv_rowsystem(lm: Light3Model) -> dict:
    """`dv_esystem` の入力を、行の差 Δ_k = δV[8k + 8] − δV[8k] (3) だけにした系 (行の中で δV を直線とみなす:
    e[8k + r] = Δ_k / 8、`row_linear`)。本番のランタイムの xl はこの系を縮めたもの (入力が 1 行 24 本から 3 本)。

    直線とみなした差は、e の行の中の平均からのずれ P0 e の応答 (e の系の入力に P0 を掛けた系 (A, B0, C, D0))。
    |e| ≤ eb なので、差の上限は eb × (その系の L1 ノルムの出力ごとの和の最大) (`runtime.export.export_ref3_light` が求める)。
    返り値: {"A", "B" (S, 3), "C", "D" (8, 3), "G", "cum" (8, 3: 前の行の Δ に掛ける G), "B0", "D0" (差の系の入力 24)}。
    """
    es = dv_esystem(lm)
    one = np.kron(np.ones((PERIOD, 1)), np.eye(3))  # (24, 3)
    P0 = np.eye(3 * PERIOD) - one @ one.T / PERIOD  # 行の中の平均を引く
    return {"A": es["A"], "B": es["B"] @ one / PERIOD, "C": es["C"], "D": es["D"] @ one / PERIOD, "G": es["G"], "cum": es["G"],
            "B0": es["B"] @ P0, "D0": es["D"] @ P0}  # fmt: skip


def row_linear(dv: np.ndarray) -> np.ndarray:
    """δV (格子点 0..n、(n + 1, 3)) を、8 サンプルの行 (フレームのサンプル 8k..8k + 8) の中で直線にしたもの (行の境目の値はそのまま)。"""
    n = dv.shape[0] - 1
    k = np.arange(n + 1)
    b = k // PERIOD * PERIOD
    nb = np.minimum(b + PERIOD, n)
    return dv[b] + ((k - b) / PERIOD)[:, None] * (dv[nb] - dv[b])


def dv_response(lm: Light3Model, u: np.ndarray, uh: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """δV → y (float64、時変の FIR + 閉ループの状態)。u: 行 j = δV[j + 1] (n, 3)、uh: 前の Lv − 1 行、z: 先頭の状態。

    返り値 (y (n,)、次の uh、次の z)。
    """
    n, lv = u.shape[0], lm.lv
    uu = np.concatenate([uh, u])  # 行 t ↔ フレームの行 t − (Lv − 1)
    ph = lm.phase(np.arange(len(uu)) - (lv - 1) + 1)
    y = np.zeros(n)
    inj = np.zeros((n, lm.A.shape[0]))
    for p in range(PERIOD):
        sel = ph == p
        for c in range(3):
            x = np.where(sel, uu[:, c], 0.0)
            y += scipy.signal.fftconvolve(x, lm.hv[p, c])[lv - 1 : lv - 1 + n]
        # z[i + 1] = A z[i] + X_φ · u[i + 1 − Lv] (uu の行 i)
        s = np.nonzero(sel[:n])[0]
        inj[s] += uu[s] @ lm.xv[p]
    ys, ze = _lti_run(lm.A, lm.C, inj, z)
    return y + ys, uu[n:], ze


def _lti_run(A: np.ndarray, C: np.ndarray, inj: np.ndarray, z0: np.ndarray, Lb: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """z[i + 1] = A z[i] + inj[i]、y[i] = C z[i] (i < n) の厳密な計算 (float64)。返り値 (y、z[n])。

    A は対角にできるとは限らない (閉ループの N_prev の 0 の固有値) ので、Lb サンプルの区間ごとに累乗の表で回す。
    """
    n, D = inj.shape
    nb = -(-n // Lb)
    pad = np.zeros((nb * Lb, D))
    pad[:n] = inj
    blk = pad.reshape(nb, Lb, D)
    Ap = [np.eye(D)]
    for _ in range(Lb):
        Ap.append(A @ Ap[-1])
    CA = np.array([C @ Ap[t] for t in range(Lb)])  # (Lb, D): C A^t
    h = np.zeros((Lb, Lb, D))  # y[t] への inj[t'] (t' < t) の分 C A^{t − 1 − t'}
    for t in range(1, Lb):
        h[t, :t] = CA[t - 1 :: -1][:t]
    F = np.array([Ap[Lb - 1 - t] for t in range(Lb)])  # (Lb, D, D): 区間の終わりへの A^{Lb − 1 − t}
    forced = np.einsum("tsd,bsd->bt", h, blk)
    r = np.einsum("sde,bse->bd", F, blk)
    zs = np.empty((nb + 1, D))
    zs[0] = z0
    AL = Ap[Lb]
    for b in range(nb):
        zs[b + 1] = AL @ zs[b] + r[b]
    y = (forced + zs[:nb] @ CA.T).reshape(-1)[:n]
    rem = n - (nb - 1) * Lb
    ze = Ap[rem] @ zs[nb - 1] + sum(Ap[rem - 1 - t] @ blk[nb - 1, t] for t in range(rem))
    return y, ze


def initial_state(lm: Light3Model) -> dict:
    """フレーム 0 の先頭の状態 (画素の遅いモード x、δV、δV の系の履歴 uh と状態 z)。"""
    return {"x": lm.base.x_init.copy(), "dv": lm.dv0.copy(), "uh": np.tile(lm.dv0, (lm.lv - 1, 1)), "z": lm.z0.copy()}


def simulate_light3(lm: Light3Model, frames: list[np.ndarray], state: dict | None = None, row: bool = False) -> tuple[np.ndarray, dict]:
    """軽い版の式そのもの (float64、本番のランタイムの検証用)。frames: フレームごとの画素のコード (H, W, 3)。

    返り値 (出力 (フレーム数, n)、終わりの状態)。state は `initial_state` の形 (既定はフレーム 0 の先頭)。
    row: δV → y に渡す δV を行の中で直線にする (本番のランタイムの xl と同じ形、`dv_rowsystem`。δV そのものは厳密)。
    """
    st = {k: np.array(v, copy=True) for k, v in (state or initial_state(lm)).items()}
    yp, x_end = simulate_light(lm.base, frames, x0=st["x"])
    out = np.empty_like(yp)
    for f, codes in enumerate(frames):
        dv = clamp_dev(lm, codes, st["dv"])
        du = row_linear(dv) if row else dv
        yv, st["uh"], st["z"] = dv_response(lm, du[1:], st["uh"], st["z"])
        out[f] = yp[f] + yv
        st["dv"] = dv[-1]
    st["x"] = x_end
    return out, st


# ---- 係数を作る ------------------------------------------------------------------------------------------------


def _reference3(model: Ref3Model, lin: _Lin3, a0: int, n: int, seg: slice, gray: np.ndarray, shoot_iters: int, cache: bool,
                log) -> dict:  # fmt: skip
    """灰色の絵の周期定常 (非線形の鎖、表の参照。V_x は灰色の周期定常)。返り値 dict(y0, X0, X_dc, Jm, res, jac_spread)。

    X_dc は鎖の初期状態 (最初の入力での直流の動作点。V_x は DAC の出力 V_dc)。
    """
    code = [inspect.getsource(f) for f in (_Lin3.inputs, _Lin3.front, _Lin3.mod_ext, _Lin.drives, _Lin.out_nl, _Lin.jacobian,
                                           _Lin.closed_loop, _slow_split, _shoot, _reference3, clamp_periodic)]  # fmt: skip
    r = model.ref
    key = _hash(r.out().to_spice(), r.mod_u().to_spice(), r.mod_v().to_spice(), r.l1().to_spice(), model.T, a0, n, seg.start,
                seg.stop, gray.tobytes(), shoot_iters, code, (Path(__file__).parent / "ref3_sim.py").read_bytes(),
                lin.vxg.tobytes(), type(model.gen).__name__, repr(model.gen.cfg), "ref3-light-ref-v2")  # fmt: skip
    path = CACHE_DIR / f"ref3_light_ref_{key}.pkl"
    if cache and path.exists():
        return pickle.loads(path.read_bytes())
    dk = lin.dk
    m0 = 512  # L1・変調器・前置フィルタの過渡を捨てる分
    u1, t1, u2, t2 = lin.inputs(a0 - m0, m0 + n, gray)
    su, sv = lin.front(u1, t1)
    ext = lin.mod_ext(a0 - m0, m0 + n, su, sv)
    w, pu, yu = lin.drives(u2, t2, ext)
    drv = (w[m0:], pu[m0:], yu[m0:])
    udc = u2[:, m0].copy()
    udc[lin.foh2] = lin.v_dc
    st = dk.initial_state(udc)
    X_dc = (st.x[0].copy(), st.N[0].copy(), st.N[0].copy())
    log("基準の絵 (灰色) の 1 フレーム目…")
    y1, ps1, Xe1 = lin.out_nl(*drv, X_dc)
    A_cl, _ = lin.closed_loop(lin.jacobian(ps1[seg]).mean(0))
    # 撃つのは結合コンデンサのモード (|λ| > 0.999。Ref-3 の出力段は 1 つで、その次は |λ| 0.996 の複素の組)
    As, V, P = _slow_split(A_cl, int((np.abs(np.linalg.eigvals(A_cl)) > 0.999).sum()))
    y0, ps0, X0, res = _shoot(lin, drv, X_dc, As, V, P, n, shoot_iters, log, first=(y1, ps1, Xe1))
    Jt = lin.jacobian(ps0[seg])
    Jm = Jt.mean(0)
    out = dict(y0=y0, X0=X0, X_dc=X_dc, Jm=Jm, res=res, jac_spread=float(np.abs(Jt - Jm).max() / np.abs(Jm).max()))
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(out))
    return out


def build_light3(model: Ref3Model, a0: int | None = None, ds: int = 11, tol: float = 1e-5, K: int = 6000, shoot_iters: int = 2,
                 cache: bool = True, log=None, clamp_tol: float | None = None) -> Light3Model:  # fmt: skip
    """軽い版の係数を作る (float64)。a0: フレーム 0 の先頭の絶対サンプル番号 (既定は `frame_offset(0)`。fc85 は
    `light_start` (VSYNC の中。画素の応答がフレームの境目をまたがない))。

    ds: 画素の遅いモードの数 (出力段の閉ループは実の 1 つの後が複素の組なので奇数)。tol: 画素の速い部分を切る誤差の上限 [V]。
    δV の FIR は、切った誤差の上限が tol / 100 以下になる
    長さ Lv にする。基準の絵の周期定常は非線形の鎖を数フレーム回して求める (数分)。結果は `out/cache` に保存する。
    clamp_tol: クランプの DAC の RC をタップに畳んで落とす分の上限 [V / サンプル] (既定は 1e-15、相で変わる回路 (fc85) は
    区間の遅い位置の画素のエッジが減りきらないので 1e-13。`runtime.fc85_rt.fc85_split` と同じ)。
    """
    log = log or (lambda *_: None)
    gen, T = model.gen, model.T
    vt = gen.video_timing(1.0 / (8 * T))
    n = vt.samples_per_frame
    if a0 is None:
        a0 = gen.light_start if hasattr(gen, "light_start") else vt.frame_offset(0)
    a0 = int(a0)
    if n % PERIOD:
        raise NotImplementedError("フレームのサンプル数が副搬送波の周期 (8) の倍数でない (480i はモード L に対応していない)")
    Pe = int(getattr(gen, "edge_period", 1))  # 区間内のエッジの位置が決まる相の周期 (fc85 は 16)
    if n % Pe:
        raise NotImplementedError("フレームのサンプル数がエッジの相の周期の倍数でない")
    clamp_tol = (1e-15 if Pe == 1 else 1e-13) if clamp_tol is None else clamp_tol
    r = model.ref
    key = _hash(r.out().to_spice(), r.mod_u().to_spice(), r.mod_v().to_spice(), r.l1().to_spice(), T, a0, n, ds, tol, K,
                shoot_iters, Path(__file__).read_bytes(), (Path(__file__).parent / "ref1_light.py").read_bytes(),
                (Path(__file__).parent / "ref3_sim.py").read_bytes(), type(gen).__name__, repr(gen.cfg), clamp_tol,
                "light3-v2")  # fmt: skip
    path = CACHE_DIR / f"ref3_light_{key}.pkl"
    if cache and path.exists():
        return pickle.loads(path.read_bytes())
    B = int(gen.cfg.dac_bits)
    ref = 1 << (B - 1)
    lay = pixel_layout(gen, T, a0, n)
    W, H = lay.width, lay.height
    full = lambda v: np.full(lay.raster + (3,), v, dtype=np.int64)  # noqa: E731
    # ---- V_x: 基準の絵 (灰色)・白・黒の周期定常 ----
    log("V_x の周期定常…")
    vxg, v_dc = clamp_periodic(model, a0, n, lay.ref_codes(B))
    vxw, _ = clamp_periodic(model, a0, n, full((1 << B) - 1))
    vxk, _ = clamp_periodic(model, a0, n, full(0))
    lin = _Lin3(model, vxg, a0, v_dc)
    gray = lin.gray()
    seg = lin.gray_segment(a0, n)
    rf = _reference3(model, lin, a0, n, seg, gray, shoot_iters, cache, log)
    Jm = rf["Jm"]
    A_cl, C_cl = lin.closed_loop(Jm)

    # ---- クランプの偏差 ----
    sig = model.signals(a0, n)
    bfv = sig.values[sig.index("bf")].astype(np.int64)
    if Pe == 1:
        E, Cc, tail = model.clamp.taps(B)
    else:  # パターン = 4 · 相 + 種類 (相はフレームの中のサンプル mod Pe)
        E4, C4, tail = model.clamp.taps_phased(B, gen.edge_taus(a0, T), *bf_edge_phases(sig, Pe))
        E, Cc = E4.reshape(-1), C4.reshape(4 * Pe, CLAMP_LAGS, B)
    if tail > clamp_tol:
        raise ValueError(f"クランプの DAC の RC をタップに畳む誤差 {tail:.2e} V / サンプルが大きすぎます")
    if (Cc < 0).any():
        raise NotImplementedError("クランプの R の係数に負の値があります (|δV| の上限を白と黒で押さえられない)")
    codes_all = np.arange(1 << B)
    dbits = ((codes_all[:, None] >> np.arange(B)) & 1) - ((ref >> np.arange(B)) & 1)  # (2^B, B)
    CT = np.einsum("plb,cb->plc", Cc, dbits)
    kind = ClampModel.patterns(bfv, sig.tau[sig.index("bf")]).astype(np.int64)
    edge = bfv != np.roll(bfv, 1)
    if not np.array_equal(kind, np.where(edge, np.where(bfv == 1, 2, 3), bfv)):
        raise NotImplementedError("bf のパターンが値とその前の値で決まりません (エッジが区間の境目にある)")
    pat = kind + 4 * (np.arange(n) % Pe)
    pix, pin = sample_pixels(gen, T, a0, n)
    fp, fi = lay.sample_pixels(n)
    if not (np.array_equal(fp, pix) and np.array_equal(fi, pin)) or np.any(pix[n - CLAMP_LAGS + 1 :] >= 0):
        raise NotImplementedError("サンプルの画素が画素の並びの式と合わないか、フレームの終わりに画素があります")
    rref = Cc @ ((ref >> np.arange(B)) & 1)  # (パターン, 3)
    # |δV| の上限: 漸化式は δV と δR について単調で、δR は白 (すべてのビットが 1) で最大・黒で最小 (C ≥ 0) なので、
    # どの絵の並びでも δV は「白の周期定常 + 先頭のずれ」と「黒の …」の間にある
    dw, dk_ = vxw - vxg, vxk - vxg
    d0 = v_dc - vxg[:, 0]
    vb = float(max((dw.max(axis=1) + np.maximum(0.0, d0 - dw[:, 0])).max(),
                   (-dk_.min(axis=1) + np.maximum(0.0, dk_[:, 0] - d0)).max()))  # fmt: skip
    rb = np.zeros(n)
    for lag in range(CLAMP_LAGS):
        has = np.roll(pix, lag) >= 0
        black = np.where(np.roll(pin, lag), 0.0, rref[pat, lag])  # 基準が黒の画素は CT + rref
        rb += np.where(has, np.abs(CT[pat, lag] + black[:, None]).max(axis=-1), 0.0)
    eb = float((E[pat] * vb + rb).max())

    # ---- δV → y (行 r_mid の真ん中、8 つの位相 × 3 チャンネルの格子点の δV = 1) ----
    log("δV の応答…")
    s0, spl, dot = lay.s0, lay.spl, lay.dot
    r_mid, j_mid = lay.mid()
    first = s0 + spl * r_mid + dot * j_mid
    m1 = 64
    Kv = 256
    wa = a0 + first - m1
    nw = m1 + PERIOD + Kv
    ref_in = lin.inputs(wa, nw, gray)
    devs = []
    for q in range(PERIOD):
        for c in range(3):
            d = np.zeros((3, nw + 2))
            d[c, m1 + q] = 1.0
            devs.append(lin.dev_vx(wa, nw, ref_in, d))
    yl, Xl = lin.out_lin(Jm, *(np.stack([d_[j] for d_ in devs]) for j in range(3)))
    for t_ in range(len(devs)):
        if np.abs(yl[t_, : m1 + t_ // 3 - 1]).max() > 0:
            raise ValueError("δV の応答が格子点の 1 サンプル前より前から始まっています")
    lv, bnd = None, None
    for L_ in range(8, Kv - 64, 4):
        worst = 0.0
        for t_ in range(len(devs)):
            st_ = m1 + t_ // 3 - 1  # 出力 k − 1
            x = Xl[t_, st_ + L_].copy()
            res = 0.0
            for j in range(st_ + L_, nw - 1):
                res += abs(yl[t_, j] - C_cl @ x)
                x = A_cl @ x
            worst = max(worst, res)
        if 3 * worst * vb <= tol / 100:
            lv, bnd = L_, 3 * worst * vb
            break
    if lv is None:
        raise ValueError("δV の FIR を切れません")
    hv = np.empty((PERIOD, 3, lv))
    xv = np.empty((PERIOD, 3, A_cl.shape[0]))
    for q in range(PERIOD):
        phi = (wa + m1 + q) % PERIOD
        for c in range(3):
            t_ = 3 * q + c
            st_ = m1 + q - 1
            hv[phi, c] = yl[t_, st_ : st_ + lv]
            xv[phi, c] = Xl[t_, st_ + lv]
    dv0 = v_dc - vxg[:, 0]
    lm = Light3Model(base=None, E=E, Cc=Cc, CT=CT, pat=pat, bf=bfv.astype(np.uint8), pix=pix, dv0=dv0, vb=vb, eb=eb, hv=hv, xv=xv,
                     A=A_cl, C=C_cl, z0=np.zeros(A_cl.shape[0]), bound=float(bnd),
                     info=dict(lv=lv, vb=vb, eb=eb, clamp_tail=tail), pin=None if lay.rect is None else pin)  # fmt: skip
    lm.base = LightModel(n=n, a0=a0, w0=None, ref=ref, tv=None, h=None, k0=0, As=None, Cs=None, G=None, x_init=None, s0=s0,
                         spl=spl, dot=dot, width=W, height=H, dac_bits=B, bound=0.0, info={},
                         lay=None if lay.simple else lay)  # fmt: skip
    # δV の系の先頭の状態: 一定の δV0 の周期定常 (まとめた系の状態の z の部分)
    Al, Bl, _, _ = dv_lifted(lm)
    one = np.kron(np.ones((PERIOD, 1)), np.eye(3))
    xs = np.linalg.solve(np.eye(Al.shape[0]) - Al, Bl @ one @ dv0)
    lm.z0 = xs[: A_cl.shape[0]].copy()

    # ---- 画素の部分 (V_x は灰色。遅いモードの初期値は δV の系の分を除く) ----
    xd = np.concatenate(rf["X_dc"]) - np.concatenate(rf["X0"]) - lm.z0
    lm.base = pixel_model(lin, a0, n, rf, xd, ds, tol, K, log)
    lm.info.update(jac_spread=rf["jac_spread"], shoot_res=rf["res"])
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(lm))
    return lm
