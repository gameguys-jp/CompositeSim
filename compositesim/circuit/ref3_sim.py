"""Ref-3 (エンコーダ IC 型) のブロック分割シミュレーションと、ngspice・L0 との比較 (PLAN §6.2)。

流れ (Ref-1 と同じ分け方に、クランプのブロック CL とワンショットを足したもの):
1. デジタル部 (Ref-1 の `TimingGenerator`) → ロジック出力。IC のワンショット (`OneShot`) が同期の後縁から bf を作る
   (エッジは区間内の決まった位置 τ_a、τ_b)。
2. CL (`ClampModel`): チャンネルごとに、ロジックの RC + DAC + 結合コンデンサ (クランプで切り替わる) を区間ごとに厳密に解き、
   V_x (結合コンデンサの電圧 + V_ref) の格子点の値を出す。
3. L1 (線形、厳密): 画素・bf (ZOH + τ) と V_x (FOH) → 変調器の信号 vsu、vsv。
4. MOD_U・MOD_V (位相別の表、U と V で別): 信号 → 出力段のブロック OUT への「区間ごとの駆動」と格子点の値。
5. OUT (DK 法、M = 1): 画素・同期 (ZOH + τ)、V_x (FOH)、変調器からの駆動 (`ExtDrive`) → コンポジット出力。
"""

from __future__ import annotations

import dataclasses
import pickle
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.signal

from . import spice
from .digital import DigitalConfig, LogicSignals, TimingGenerator
from .discretize import DiscreteFoh, DiscreteModal, ModalSystem, advance
from .dk_table import PortTable, build_table, simulate_table
from .mna import compile_circuit
from .nonlinear import DiscreteDK, FineDrive, NonlinearCircuit
from .phase_table import build_phase_tables
from .ref1 import V_LOGIC
from .ref1_sim import CACHE_DIR, LineLevels, ModTables, _cut, _foh_prefilter, _hash, drive_from_fine, measure_levels
from .ref3 import Ref3, Ref3Params

TARGET_LEVELS = {"white": 0.714, "sync": -0.286, "burst_pp": 0.4 * 0.714}
CLAMP_INPUTS = ("vxr", "vxg", "vxb")
FRONT = 16  # 区間をフロントポーチ (同期の前縁の 16 サンプル前、DAC は黒) から始める (`simulate` の初期状態を参照)


# ---- ワンショット ------------------------------------------------------------------------------------------------


class OneShot:
    """IC のワンショット (バーストゲート兼クランプ): 同期の後縁 (時刻 2cT + t_pd) から t_d 後に立ち上がり、幅 t_w。

    エッジは区間 2c + i_a の位置 τ_a と、区間 2c + i_b の位置 τ_b (c は後縁のカウント)。
    """

    def __init__(self, gen: TimingGenerator, T: float, t_delay: float, t_width: float):
        self.gen, self.T = gen, T
        da = (gen.cfg.t_pd + t_delay) / T
        db = (gen.cfg.t_pd + t_delay + t_width) / T
        self.i_a, self.i_b = int(np.floor(da)), int(np.floor(db))
        self.tau_a, self.tau_b = da - self.i_a, db - self.i_b
        cpf = gen.counts_per_frame
        s = gen.counts(np.arange(cpf), None)[gen.names.index("sync")].astype(bool)
        self.trailing = s[np.arange(cpf) - 1] & ~s  # カウント c で同期が終わる (c − 1 は同期)
        tc = np.nonzero(self.trailing)[0]
        gap = np.diff(np.concatenate([tc, tc[:1] + cpf])).min()
        if self.i_b + 1 >= 2 * gap or self.i_b <= self.i_a:
            raise ValueError("ワンショットのパルスが次の同期の後縁と重なるか、幅が 1 区間に満たない")

    def values(self, n0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """サンプル [n0, n0 + n) の bf の値 (エッジの後) と区間内のエッジの位置。"""
        cpf = self.gen.counts_per_frame
        c = np.arange((n0 - self.i_b) // 2 - 1, (n0 + n - self.i_a) // 2 + 2)
        c = c[self.trailing[c % cpf]]
        start, end = 2 * c + self.i_a, 2 * c + self.i_b
        vals = np.zeros(n, dtype=np.uint8)
        tau = np.zeros(n)
        for s, e in zip(start, end):
            lo, hi = max(s, n0), min(e, n0 + n)
            if lo < hi:
                vals[lo - n0 : hi - n0] = 1
            if n0 <= s < n0 + n:
                tau[s - n0] = self.tau_a
            if n0 <= e < n0 + n:
                tau[e - n0] = self.tau_b
        return vals, tau


# ---- クランプ (CL) --------------------------------------------------------------------------------------------


def affine_scan(a: np.ndarray, r: np.ndarray, x0: float, max_len: int = 1 << 16) -> np.ndarray:
    """x_{k+1} = a_k x_k + r_k (0 < a_k ≤ 1) を x_0 = x0 から解き、(x_0, …, x_N) を返す。

    区間の中では x_{j+1} = P_j (x + Σ_{i≤j} r_i / P_i) (P は a の累積積)。P が 1/2 を下回らない長さで区切る
    (割り算で誤差が大きくならないように)。
    """
    n = len(a)
    out = np.empty(n + 1)
    out[0] = x = float(x0)
    la = -np.log(a)
    pos = 0
    while pos < n:
        cs = np.cumsum(la[pos : pos + max_len])
        L = max(1, int(np.searchsorted(cs, np.log(2.0), side="right")))
        L = min(L, n - pos)
        P = np.cumprod(a[pos : pos + L])
        out[pos + 1 : pos + L + 1] = P * (x + np.cumsum(r[pos : pos + L] / P))
        x = out[pos + L]
        pos += L
    return out


def _nearest(x: np.ndarray, options: list[float]) -> np.ndarray:
    """区間内のエッジの位置 x → 想定の位置の列 options の番号 (どれとも合わなければ止める)。"""
    x = np.asarray(x, dtype=float)
    if not x.size:
        return np.zeros(0, dtype=np.int64)
    d = np.abs(x[:, None] - np.asarray(options)[None, :])
    i = np.argmin(d, axis=1)
    if d[np.arange(len(x)), i].max() > 1e-9:
        raise ValueError("区間内のエッジの位置が想定の類にない")
    return i


def bf_edge_phases(sig, P: int) -> tuple[np.ndarray, np.ndarray]:
    """bf の入り・出の区間内の位置を、信号の先頭からのサンプルの相 (mod P) ごとに (P,) (なければ 0)。
    同じ相・同じ向きで位置が違えば止める (`ClampModel.taps_phased` の引数)。"""
    v, t = sig.values[sig.index("bf")], sig.tau[sig.index("bf")]
    out = []
    for want in (1, 0):
        e = np.nonzero((t > 0) & (v == want))[0]
        ph = np.zeros(P)
        for q in range(P):
            ts = np.unique(t[e[e % P == q]])
            if len(ts) > 1:
                raise ValueError("bf のエッジの位置が相と向きで決まりません")
            if len(ts):
                ph[q] = ts[0]
        out.append(ph)
    return out[0], out[1]


class ClampModel:
    """RGB 入力の結合コンデンサとクランプ (CL)。チャンネルごとに状態 [ロジックの RC (DAC の状態)、V_x]。

    dV_x/dt = g(t)(v_d − V_x)/C_in、g = 1/R_b (+ 1/R_on はクランプの間)。v_d は DAC のバッファの出力 (画素のビットの LTI)。
    区間内のエッジ (画素のビットは τ_pd、クランプは τ_a・τ_b) で区切って、区間ごとの遷移を厳密に作る
    (パターン: 0 = クランプの外、1 = 中、2 = 入り (τ_a)、3 = 出 (τ_b))。

    エッジの位置は何通りあってもよい (fc85 は画素のエッジが 3 通り、クランプの入り・出が 2 通りずつ)。τ_pd・τ_a・τ_b に
    列を渡すと、パターンは 画素の類 c × [外、中、入り (τ_a の各値)、出 (τ_b の各値)] の並び (`pattern_ids`)。どれも 1 通りなら
    上の 0〜3 と同じ。画素のエッジのない区間は類 0 (前の値と今の値が同じなので、どの類でも同じ)。
    """

    def __init__(self, ref: Ref3, T: float, tau_pd, tau_a, tau_b):
        p = ref.p
        self.T = T
        self.tp = [float(t) for t in np.atleast_1d(tau_pd)]
        self.ta = [float(t) for t in np.atleast_1d(tau_a)]
        self.tb = [float(t) for t in np.atleast_1d(tau_b)]
        ss = compile_circuit(ref.dac_channel("r"))
        A, B, C, D = ss.A, ss.B, ss.C[0], ss.D[0]
        nx, m = B.shape
        self.nx, self.m = nx, m
        self.dac = (A, B, C, D)
        lam = np.linalg.eigvals(A)
        if np.any(np.abs(lam.imag) > 1e-9 * np.abs(lam).max()):
            raise NotImplementedError("DAC の前段に複素のモードがある")

        def system(g: float):
            k = g / p.c_in
            As = np.zeros((nx + 1, nx + 1))
            As[:nx, :nx] = A
            As[nx, :nx] = k * C
            As[nx, nx] = -k
            Bs = np.vstack([B, k * D[None, :]])
            return As, Bs

        g_off = 1.0 / p.r_in_bias
        sys_ = [system(g_off), system(g_off + 1.0 / p.r_clamp)]

        def pattern(s0: int, s1: int, ts: float | None, tau_pd: float):
            cuts = sorted({0.0, tau_pd, 1.0} | ({ts} if ts is not None else set()))
            Phi, Gp, Gc = np.eye(nx + 1), np.zeros((nx + 1, m)), np.zeros((nx + 1, m))
            for a, b in zip(cuts[:-1], cuts[1:]):
                if b <= a:
                    continue
                mid = 0.5 * (a + b)
                As, Bs = sys_[s0 if ts is None or mid < ts else s1]
                M = np.zeros((nx + 1 + m, nx + 1 + m))
                M[: nx + 1, : nx + 1] = As * (b - a) * T
                M[: nx + 1, nx + 1 :] = Bs * (b - a) * T
                E = scipy.linalg.expm(M)
                P, G = E[: nx + 1, : nx + 1], E[: nx + 1, nx + 1 :]
                Phi, Gp, Gc = P @ Phi, P @ Gp, P @ Gc
                if mid < tau_pd:
                    Gp = Gp + G
                else:
                    Gc = Gc + G
            return Phi, Gp, Gc

        self.npc = 2 + len(self.ta) + len(self.tb)  # 画素の類 1 つあたりのパターンの数
        self.pat = []
        for tp in self.tp:
            self.pat += [pattern(0, 0, None, tp), pattern(1, 1, None, tp)]
            self.pat += [pattern(0, 1, t, tp) for t in self.ta] + [pattern(1, 0, t, tp) for t in self.tb]
        for c in range(len(self.tp)):
            P0 = self.pat[c * self.npc]
            for P in self.pat[c * self.npc + 1 : (c + 1) * self.npc]:  # DAC の状態の遷移はクランプによらない
                if not (np.allclose(P[0][:nx], P0[0][:nx], rtol=1e-12, atol=1e-15) and np.allclose(P[1][:nx], P0[1][:nx], atol=1e-15)
                        and np.allclose(P[2][:nx], P0[2][:nx], atol=1e-15)):  # fmt: skip
                    raise AssertionError("DAC の状態の遷移がクランプで変わる")
            if not np.allclose(P0[0][:nx], self.pat[0][0][:nx], rtol=1e-12, atol=1e-15):
                raise AssertionError("DAC の状態の遷移 Φ が画素のエッジの位置で変わる")
        # DAC の状態への駆動 (画素の類、[前の値、今の値]、nx、m)
        self._gd = np.array([[P[1][:nx], P[2][:nx]] for P in self.pat[:: self.npc]])
        mu, V = np.linalg.eig(self.pat[0][0][:nx, :nx])
        if np.abs(mu.imag).max(initial=0) > 0 or np.linalg.cond(V) > 1e8:
            raise NotImplementedError("DAC の前段の遷移を対角にできない")
        self.mu, self.V, self.Vi = mu.real, V.real, np.linalg.inv(V.real)

    @staticmethod
    def patterns(s: np.ndarray, s_tau: np.ndarray) -> np.ndarray:
        """bf の値 (エッジの後) と区間内のエッジ → パターンの番号。"""
        return np.where(s_tau > 0, np.where(s == 1, 2, 3), np.where(s == 1, 1, 0))

    def pattern_ids(self, s: np.ndarray, s_tau: np.ndarray, pix_tau: np.ndarray | None = None) -> np.ndarray:
        """bf の値 (エッジの後)・区間内のエッジと、画素のエッジの位置 (0 ならなし) → パターンの番号 (エッジの位置が何通りでも)。
        どの位置も 1 通りなら `patterns` と同じ。"""
        s, st = np.asarray(s), np.asarray(s_tau)
        kind = np.where(s == 1, 1, 0)
        rise, fall = (st > 0) & (s == 1), (st > 0) & (s != 1)
        kind[rise] = 2 + _nearest(st[rise], self.ta)
        kind[fall] = 2 + len(self.ta) + _nearest(st[fall], self.tb)
        if pix_tau is None or len(self.tp) == 1:
            return kind
        pt = np.asarray(pix_tau)
        cls = np.zeros(len(kind), dtype=np.int64)
        e = pt > 0
        cls[e] = _nearest(pt[e], self.tp)
        return cls * self.npc + kind

    def steady(self, u: np.ndarray) -> np.ndarray:
        """一定の入力 u (m,) での状態 [x、V_x] (結合コンデンサに電流が流れないので V_x = v_d)。"""
        A, B, C, D = self.dac
        x = np.linalg.solve(A, -B @ u)
        return np.concatenate([x, [C @ x + D @ u]])

    def run(self, u: np.ndarray, u_prev: np.ndarray, pat: np.ndarray, X0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """1 色: 画素のビットの電圧 u (m, N)、直前の入力 u_prev、パターン (N,) → (V_x の格子点の値 (N + 1,)、終端の状態)。"""
        nx = self.nx
        N = u.shape[1]
        X0 = self.steady(u_prev) if X0 is None else X0
        prev = np.concatenate([u_prev[:, None], u[:, :-1]], axis=1)
        if len(self.tp) == 1:
            drive = self.Vi @ (self._gd[0, 0] @ prev + self._gd[0, 1] @ u)
        else:  # 画素のエッジの位置の類ごとに
            cls = np.asarray(pat) // self.npc
            drive = np.empty((nx, N))
            for c in range(len(self.tp)):
                sel = cls == c
                if sel.any():
                    drive[:, sel] = self.Vi @ (self._gd[c, 0] @ prev[:, sel] + self._gd[c, 1] @ u[:, sel])
        w0 = self.Vi @ X0[:nx]
        w = np.empty((nx, N + 1))
        w[:, 0] = w0
        for i in range(nx):
            w[i, 1:], _ = scipy.signal.lfilter([1.0], [1.0, -self.mu[i]], drive[i], zi=[self.mu[i] * w0[i]])
        x = self.V @ w  # (nx, N + 1) 格子点の DAC の状態
        rows = np.array([P[0][nx] for P in self.pat])  # (4, nx + 1)
        gp = np.array([P[1][nx] for P in self.pat])
        gc = np.array([P[2][nx] for P in self.pat])
        a = rows[pat, nx]
        r = np.einsum("nk,kn->n", rows[pat, :nx], x[:, :N]) + np.einsum("nm,mn->n", gp[pat], prev) + np.einsum("nm,mn->n", gc[pat], u)
        vx = affine_scan(a, r, X0[nx])
        return vx, np.concatenate([x[:, N], [vx[N]]])

    def taps(self, bits: int) -> tuple[np.ndarray, np.ndarray, float]:
        """V_{k+1} = (1 − E_p) V_k + Σ_lag Σ_bit C[p, lag, bit] · bit(コード_{k−lag}) の係数 (E (4,)、C (4, 3, bits) [V]) と、
        DAC のロジックの RC を遅れ 2 までのタップに畳んで落とした分の上限 [V / サンプル] (本番のランタイムの形)。"""
        if len(self.tp) > 1:
            raise NotImplementedError("タップの形は画素のエッジの位置が 1 通りの回路だけ")
        nx = self.nx
        Pd, Gpd, Gcd = self.pat[0][0][:nx, :nx], self.pat[0][1][:nx], self.pat[0][2][:nx]
        E = np.empty(len(self.pat))
        C = np.zeros((len(self.pat), 3, bits))
        tail = 0.0
        for p, (Phi, Gp, Gc) in enumerate(self.pat):
            rows = Phi[nx, :nx]
            E[p] = 1.0 - Phi[nx, nx]
            # x_k (DAC の状態) = Σ_j Pd^j (Gpd u_{k−2−j} + Gcd u_{k−1−j})。遅れ 2 までを持ち、残り (j ≥ 1 の Pd^j) を落とす
            C[p, 0] = Gc[nx]
            C[p, 1] = Gp[nx] + rows @ Gcd
            C[p, 2] = rows @ (Gpd + Pd @ Gcd)
            h, t = Pd @ (Gpd + Pd @ Gcd), 0.0
            for _ in range(64):
                t += np.abs(rows @ h).sum()
                h = Pd @ h
            tail = max(tail, t * V_LOGIC)
        return E, C * V_LOGIC, tail

    def taps_phased(self, bits: int, pix_tau: np.ndarray, rise_tau: np.ndarray, fall_tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """エッジの位置が相 q (処理の先頭からのサンプル番号 mod P) で決まる回路の `taps` (fc85)。

        pix_tau・rise_tau・fall_tau (P,): 相 q の区間の画素のエッジ・bf の立ち上がり・立ち下がりの位置 (0 ならその相にはない)。
        返り値: E (P, 4)・C (P, 4, 3, bits) (種類 0 外、1 中、2 入り、3 出) と、落とした分の上限。区間 k の R は、区間 k の
        パターン (bf の種類と位置、画素の類) と、遅れ 1・2 の区間の DAC の駆動 (画素の類) で決まるので、相ごとに作る。
        その相にない入り・出の種類は、使われないので最初の位置の値で埋める。
        """
        nx = self.nx
        P = len(pix_tau)
        cls = [int(_nearest(np.array([t]), self.tp)[0]) if t > 0 else 0 for t in pix_tau]  # 画素のエッジのない区間は類 0
        ka = [2 + (int(_nearest(np.array([t]), self.ta)[0]) if t > 0 else 0) for t in rise_tau]
        kb = [2 + len(self.ta) + (int(_nearest(np.array([t]), self.tb)[0]) if t > 0 else 0) for t in fall_tau]
        Pd = self.pat[0][0][:nx, :nx]
        Gpd = lambda c: self.pat[c * self.npc][1][:nx]  # noqa: E731
        Gcd = lambda c: self.pat[c * self.npc][2][:nx]  # noqa: E731
        E = np.empty((P, 4))
        C = np.zeros((P, 4, 3, bits))
        tail = 0.0
        for q in range(P):
            c0, c1, c2 = cls[q], cls[(q - 1) % P], cls[(q - 2) % P]
            for kind, kk in enumerate((0, 1, ka[q], kb[q])):
                Phi, Gp, Gc = self.pat[c0 * self.npc + kk]
                rows = Phi[nx, :nx]
                E[q, kind] = 1.0 - Phi[nx, nx]
                # x_k = Pd x_{k−1} + Gpd(c1) u_{k−2} + Gcd(c1) u_{k−1}、x_{k−1} = Pd x_{k−2} + Gpd(c2) u_{k−3} + Gcd(c2) u_{k−2}
                C[q, kind, 0] = Gc[nx]
                C[q, kind, 1] = Gp[nx] + rows @ Gcd(c1)
                C[q, kind, 2] = rows @ (Gpd(c1) + Pd @ Gcd(c2))
                # 落とす遅れ 3 以降 (`taps` と同じ数え方。前の区間の類は分からないので、すべての組の最大)
                for ca in range(len(self.tp)):
                    for cb in range(len(self.tp)):
                        h, t = Pd @ (Gpd(ca) + Pd @ Gcd(cb)), 0.0
                        for _ in range(64):
                            t += np.abs(rows @ h).sum()
                            h = Pd @ h
                        tail = max(tail, t * V_LOGIC)
        return E, C * V_LOGIC, tail


# ---- L1 (ZOH + FOH の入力) -------------------------------------------------------------------------------------


def simulate_mixed(dm: DiscreteModal, df: DiscreteFoh, u: np.ndarray, tau: np.ndarray, u_prev: np.ndarray, foh: list[int],
                   xf: np.ndarray) -> np.ndarray:  # fmt: skip
    """ZOH (+ 区間内のエッジ) の入力と、FOH の入力 (行 foh、格子点の値 xf (len(foh), N + 1)) の線形の系。

    dm と df は同じ `ModalSystem` の ZOH と FOH の離散化。初期状態は入力 u_prev (FOH の入力は xf[:, 0]) での定常状態。
    """
    u = np.array(u, dtype=float)
    N = u.shape[1]
    u[foh] = xf[:, :N]
    uz, tz, upz = u.copy(), np.array(tau, dtype=float), np.array(u_prev, dtype=float)
    uz[foh] = 0.0
    tz[foh] = 0.0
    up_full = upz.copy()
    up_full[foh] = xf[:, 0]
    upz[foh] = 0.0
    v = dm.input_drive(uz, tz, upz) + df.Gam0[:, foh] @ xf[:, :N] + df.Gam1[:, foh] @ xf[:, 1 : N + 1]
    z0 = dm.initial_state(up_full)
    w = advance(dm.Phi, dm.blocks, v, z0)
    z = np.concatenate([z0[:, None], w[:, :-1]], axis=1)
    prev = np.concatenate([up_full[:, None], u[:, :-1]], axis=1)
    u_at = np.where(tz > 0, prev, u)
    return (dm.c @ z).real + dm.D @ u_at


# ---- 変調器の軸 ----------------------------------------------------------------------------------------------


def carrier_drive(per: LogicSignals, s: np.ndarray, k: np.ndarray):
    """MOD ブロックの入力 [vcc, vsig, vcarp (qa), vcarn (nqa)] と τ。per はロジック出力の 1 周期 (サンプル 8〜15)。"""
    ip, inn = per.index("qa"), per.index("nqa")
    ph = np.asarray(k) % 8
    s = np.atleast_2d(s)
    B, L = s.shape
    u = np.empty((B, 4, L))
    u[:, 0] = 5.0
    u[:, 1] = s
    u[:, 2] = V_LOGIC * per.values[ip, ph][None, :]
    u[:, 3] = V_LOGIC * per.values[inn, ph][None, :]
    tau = np.zeros_like(u)
    tau[:, 2] = per.tau[ip, ph][None, :]
    tau[:, 3] = per.tau[inn, ph][None, :]
    return u, tau


def carrier_axes(ref: Ref3, T: float, gen: TimingGenerator, M: int = 16, delta: float = 0.01, warm: int = 96,
                 periods: int = 4) -> tuple[complex, complex]:  # fmt: skip
    """変調器 U・V の、信号の小さな偏差 (直流の動作点のまわり) に対する出力の fsc の成分 (複素、共通の時刻の基準)。

    変調器の DK 参照 (区間内 M 点) を周期定常まで回し、区間内の細かい点の列の基本波を取る。U と V の比が、
    受像機から見た V の軸の (U に対する) 向きと大きさ。
    """
    per = gen.signals(8, 8, T)
    s0 = ref.p.v_sig_bias
    L = warm + 8 * periods
    out = []
    for c in (ref.mod_u(), ref.mod_v()):
        dk = NonlinearCircuit(c).linearize().discretize(T, {"vsig": "foh"}, M)
        s = np.array([[s0 + delta] * L, [s0 - delta] * L])
        u, tau = carrier_drive(per, s, np.arange(L))
        yf, _ = dk.simulate(u, tau=tau, u_prev=u[:, :, 0], fine=True)
        y = yf[:, 0, warm * M :]  # 出力 0 (変調器の差動出力)
        th = 2 * np.pi * np.arange(y.shape[1]) / (8 * M)
        X = (y * np.exp(-1j * th)).sum(axis=1) * 2 / y.shape[1]
        out.append(complex((X[0] - X[1]) / (2 * delta)))
    return out[0], out[1]


def calibrate_quadrature(timing, T: float, params: Ref3Params | None = None, iterations: int = 4, log=None) -> Ref3Params:
    """V の移相器の C (`c_q_v`) と U の信号段の利得 (`trim_u`、バーストを含む) を、変調器の実際に効く V の軸が U と直交し、
    大きさがそろうように決める。目標の向きは移相器が基本波で ±45° のときの向き (V が U より 90° 進む)。始点は基本波で ±45° の C。
    """
    log = log or (lambda *_: None)
    p = params or Ref3Params()
    gen = TimingGenerator(timing, DigitalConfig(dac_bits=p.dac_bits))

    def err(c):
        q = dataclasses.replace(p, c_q_v=c)
        gu, gv = carrier_axes(Ref3(q), T, gen)
        r = gv / gu
        e = np.degrees(np.angle(r)) - 90.0
        log(f"  c_q_v {c * 1e12:.3f} pF: V の軸 {np.degrees(np.angle(r)):+.3f}°、大きさの比 {abs(r):.5f}")
        return e, abs(r)

    c0 = Ref3(dataclasses.replace(p, c_q_v=None)).carrier_caps()[1]
    e0, _ = err(c0)
    c1 = c0 * (0.9 if e0 < 0 else 1.1)  # 進みが足りない (e < 0) → C を小さく
    e1, m1 = err(c1)
    for _ in range(iterations):
        c2 = c1 - e1 * (c1 - c0) / (e1 - e0)
        c0, e0 = c1, e1
        c1 = c2
        e1, m1 = err(c1)
        if abs(e1) < 1e-4:
            break
    return dataclasses.replace(p, c_q_v=float(c1), trim_u=float(m1))


# ---- モデル --------------------------------------------------------------------------------------------------


@dataclass
class Ref3Result:
    y: np.ndarray  # (N,) コンポジット出力 [V] (75 Ω 終端)
    n0: int
    logic: LogicSignals
    vs: np.ndarray  # (2, N) 変調器の信号 (vsu, vsv)
    vx: np.ndarray  # (3, N) V_x (結合コンデンサの電圧 + V_ref) の格子点の値
    extra: dict = field(default_factory=dict)


class Ref3Model:
    """Ref-3 のコンパイル済みモデル。T は格子の間隔 (8fsc)。"""

    def __init__(self, timing, T: float, params: Ref3Params | None = None, digital: DigitalConfig | None = None, m_mod: int = 16,
                 n_s: int = 33, memory: int = 4, s_range: tuple[float, float] = (1.25, 1.95), cache: bool = True, log=None,
                 gen=None):  # fmt: skip
        """gen: デジタル部 (None なら `timing` の Ref-1 の `TimingGenerator`)。ほかのデジタル部 (fc85) は `signals`・`quantize`・
        `video_timing`・`cfg.dac_bits` を同じ形で持ち、ワンショットとクランプの位置は `_one_shot`・`_clamp_taus` で差し替える。"""
        if params is None and digital is not None:  # 回路の DAC のビット数はデジタル部に合わせる (広い DAC、PLAN §13)
            params = dataclasses.replace(Ref3Params(), dac_bits=digital.dac_bits)
        self.ref = Ref3(params)
        self.T = T
        self.gen = gen if gen is not None else TimingGenerator(timing, digital or DigitalConfig(dac_bits=self.ref.p.dac_bits))
        if self.gen.cfg.dac_bits != self.ref.p.dac_bits:
            raise ValueError("DAC のビット数がデジタル部と回路で違います")
        self.log = log or (lambda *_: None)
        self.cache = cache
        self.osh = self._one_shot()
        self.clamp = ClampModel(self.ref, T, *self._clamp_taus())
        # L1 (線形、V_x は FOH)
        c_l1 = self.ref.l1()
        ms = ModalSystem.from_state_space(compile_circuit(c_l1))
        self.l1, self.l1_foh = ms.discretize(T), ms.discretize_foh(T)
        self.l1_inputs = [n[1:] for n in c_l1.input_names]
        # OUT (DK、M = 1、V_x は FOH)
        c_out = self.ref.out()
        self.out_dk: DiscreteDK = NonlinearCircuit(c_out).linearize().discretize(T, {k: "foh" for k in CLAMP_INPUTS})
        self.out_inputs = [n[1:] for n in c_out.input_names]
        names = self.out_dk.nlc.input_names
        self.fd_u: FineDrive = self.out_dk.fine_drive_weights(names.index("vcu"), m_mod)
        self.fd_v: FineDrive = self.out_dk.fine_drive_weights(names.index("vcv"), m_mod)
        self.m_mod = m_mod
        self._out_table: PortTable | None = None
        # MOD_U・MOD_V (位相別の表。キャリアは qa、nqa の 1 周期)
        car = self.carrier()
        self.mod_u = self._mod_tables(self.ref.mod_u(), car, n_s, memory, s_range)
        self.mod_v = self._mod_tables(self.ref.mod_v(), car, n_s, memory, s_range)

    # ---- デジタル部ごとの差し替え ----
    def _one_shot(self):
        return OneShot(self.gen, self.T, self.ref.t_bf_delay, self.ref.t_bf_width)

    def _clamp_taus(self) -> tuple:
        """クランプのブロックの区間内のエッジの位置 (画素、bf の入り、bf の出)。"""
        _, tau_pd = self.gen.edge_offset(self.T)
        return tau_pd, self.osh.tau_a, self.osh.tau_b

    def carrier(self) -> LogicSignals:
        """キャリア (qa、nqa) の 1 周期を含むロジック出力 (サンプル 8〜15)。変調器の表のキーに入る。"""
        return self.gen.signals(8, 8, self.T)

    def _probe_section(self) -> tuple[int, int, np.ndarray]:
        """出力段の表の範囲を決める区間 (n0、n、コード): フロントポーチから、カラーバーのラインと白のライン。"""
        from ..patterns import color_bars

        tm = self.gen.timing
        codes = self.gen.quantize(color_bars(self.gen.cfg.width_px, tm.height, 1.0))
        codes[1::2] = (1 << self.gen.cfg.dac_bits) - 1
        line = tm.active_lines[tm.height // 2]
        spl = tm.samples_per_line
        return line * spl - FRONT, 2 * spl + 2 * FRONT, codes

    # ---- 論理信号 ----
    def signals(self, n0: int, n: int, codes: np.ndarray | None = None) -> LogicSignals:
        """映像チップのロジック出力と、IC のワンショット (bf)。"""
        sig = self.gen.signals(n0, n, self.T, codes)
        bv, bt = self.osh.values(n0, n)
        return LogicSignals(sig.names + ["bf"], np.vstack([sig.values, bv[None]]), np.vstack([sig.tau, bt[None]]), n0)

    # ---- 変調器 ----
    def mod_drive(self, s: np.ndarray, k: np.ndarray):
        """MOD ブロックの入力 [vcc, vsig, vcarp (qa), vcarn (nqa)] と τ (U と V で同じ)。"""
        return carrier_drive(self.carrier(), s, k)

    def _mod_tables(self, c_mod, car: LogicSignals, n_s: int, memory: int, s_range) -> ModTables:
        M = self.m_mod
        key = _hash(c_mod.to_spice(), self.T, M, n_s, memory, s_range, car.values.tobytes(), car.tau.tobytes(), "ref3-mod-v1")
        path = CACHE_DIR / f"ref3_mod_{key}.pkl"
        if self.cache and path.exists():
            return pickle.loads(path.read_bytes())
        nlc = NonlinearCircuit(c_mod)
        if nlc.input_names != ["vcc", "vsig", "vcarp", "vcarn"]:
            raise ValueError(f"MOD の入力の並びが想定と違います: {nlc.input_names}")
        dk = nlc.linearize().discretize(self.T, {"vsig": "foh"}, M)

        def observe(dk_, u, tau, u_prev, state):
            yf, st = dk_.simulate(u, tau=tau, u_prev=u_prev, state=state, fine=True)
            y = yf[:, 0, :]
            B, LM = y.shape
            L = LM // M
            Y = np.concatenate([np.repeat(y[:, :1], M - 1, axis=1), y], axis=1)[:, : L * M]
            return Y.reshape(B, L, M).transpose(0, 2, 1), st

        self.log(f"変調器の表を作成中 ({c_mod.title}、M = {M})…")
        tabs = ModTables(build_phase_tables(dk, self.mod_drive, *s_range, observe=observe, memory=memory, n_s=n_s), *s_range)
        if self.cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(tabs))
        return tabs

    # ---- 入力の並べ替え ----
    @staticmethod
    def _inputs(names: list[str], sig: LogicSignals, extra: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        u = np.zeros((len(names), sig.n))
        tau = np.zeros_like(u)
        for j, nm in enumerate(names):
            if nm in extra:
                u[j] = extra[nm]
            elif "v" + nm not in CLAMP_INPUTS:
                i = sig.index(nm)
                u[j] = V_LOGIC * sig.values[i]
                tau[j] = sig.tau[i]
        return u, tau

    def clamp_run(self, sig: LogicSignals) -> np.ndarray:
        """V_x (3, N + 1) の格子点の値 (初期状態は最初の入力での直流の定常状態)。"""
        b = self.gen.cfg.dac_bits
        pix = [sig.index(f"{ch}{i}") for ch in "rgb" for i in range(b)]
        pat = self.clamp.pattern_ids(sig.values[sig.index("bf")], sig.tau[sig.index("bf")], sig.tau[pix].max(axis=0))
        out = []
        for ch in "rgb":
            u = V_LOGIC * np.stack([sig.values[sig.index(f"{ch}{i}")] for i in range(b)]).astype(float)
            vx, _ = self.clamp.run(u, u[:, 0], pat)
            out.append(vx)
        return np.array(out)

    # ---- シミュレーション ----
    def out_table(self) -> PortTable:
        """OUT の非線形ポート (出力段のトランジスタ、2 次元) の解の表 (R3)。範囲は Ref-1 と同じ決め方。

        区間はフロントポーチ (DAC が黒) から始める。直流の定常状態から始めるので、画素の途中から始めると結合コンデンサが
        その画素の電圧で始まり (クランプは 1 ラインで 21 % しか戻さない)、出力が実際には起きない範囲に動く。
        """
        if self._out_table is None:
            key = _hash(self.ref.out().to_spice(), self.T, self.gen.cfg, "ref3-outtab-v1")
            path = CACHE_DIR / f"ref3_out_{key}.pkl"
            if self.cache and path.exists():
                self._out_table = pickle.loads(path.read_bytes())
            else:
                self.log("出力段の解の表を作成中…")
                r = self.simulate(*self._probe_section(), method="probe")
                self._out_table = build_table(self.out_dk, r.extra["ports"])
                if self.cache:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(pickle.dumps(self._out_table))
        return self._out_table

    def simulate(self, n0: int, n: int, codes: np.ndarray | None = None, vs_prefilter: bool = True,
                 method: str = "newton") -> Ref3Result:  # fmt: skip
        """絶対サンプル番号 n0 から n サンプル。初期状態は最初の入力での直流の定常状態 (ngspice の .tran と同じ)。

        結合コンデンサの電圧も最初の入力 (画素) での定常状態になる。実際の動作 (クランプが落ち着いた状態) に近いのは、
        DAC が黒の帰線期間から始めたとき (例えばライン l の `l * spl - FRONT`)。

        method: "newton" (DK 参照)、"table" (解の表 R3)、"probe" (表の範囲を決める予測値も返す)。
        """
        sig = self.signals(n0, n + 1, codes)
        vx = self.clamp_run(sig)  # (3, n + 2)
        # L1
        u1, t1 = self._inputs(self.l1_inputs, sig, {"cc": 5.0})
        foh = [self.l1_inputs.index(k[1:]) for k in CLAMP_INPUTS]
        vs = simulate_mixed(self.l1, self.l1_foh, u1, t1, u1[:, 0], foh, vx)
        s_u, s_v = vs[0], vs[1]
        if vs_prefilter:
            s_u, s_v = (_foh_prefilter(x) for x in (s_u, s_v))
        # MOD (U と V で別の表、どちらもキャリアの位相はサンプル番号 mod 8)
        Du, eu = drive_from_fine(self.fd_u, self.mod_u(s_u, n0))
        Dv, ev = drive_from_fine(self.fd_v, self.mod_v(s_v, n0))
        ext = self.fd_u.ext(Du, eu - self.fd_u.u_op) + self.fd_v.ext(Dv, ev - self.fd_v.u_op)
        # OUT
        op = self.out_dk.model.op.u
        names = self.out_dk.nlc.input_names
        fixed = {"cc": 5.0, "cu": op[names.index("vcu")], "cv": op[names.index("vcv")]}
        u2, t2 = self._inputs(self.out_inputs, sig, fixed)
        for i, k in enumerate(CLAMP_INPUTS):
            u2[self.out_inputs.index(k[1:])] = vx[i, : n + 1]
        u2, t2 = u2[:, :n], t2[:, :n]
        up = u2[:, 0].copy()
        st = self.out_dk.initial_state(up)
        extra = {"cu": eu[:n], "cv": ev[:n]}
        if method == "table":
            y, oor = simulate_table(self.out_dk, self.out_table(), u2, u_prev=up, state=st, tau=t2, ext=_cut(ext, n))
            extra["out_of_range"] = oor
        elif method == "probe":
            y, _, _, ps = self.out_dk.simulate(u2, tau=t2, u_prev=up, state=st, ext=_cut(ext, n), return_ports=True)
            extra["ports"] = ps.reshape(-1, ps.shape[-1])
        elif method == "newton":
            y, _ = self.out_dk.simulate(u2, tau=t2, u_prev=up, state=st, ext=_cut(ext, n))
        else:
            raise ValueError(f"未知の method: {method}")
        oi = self.out_dk.nlc.output_names.index("out")
        sig_n = LogicSignals(sig.names, sig.values[:, :n], sig.tau[:, :n], n0)
        extra["y_all"] = y
        return Ref3Result(y[oi], n0, sig_n, vs[:, :n], vx[:, :n], extra)

    # ---- ngspice ----
    def spice_deck(self, n0: int, n: int, codes: np.ndarray | None = None, tmax: float | None = None, ramp: float = 1e-10,
                   options: str = ".options reltol=1e-6 abstol=1e-12 vntol=1e-9 method=gear") -> tuple[str, np.ndarray]:  # fmt: skip
        """回路全体の ngspice デッキ (ロジック出力とワンショットは区分線形、エッジは幅 `ramp` の直線で中心が (k + τ)T)。

        積分は Gear 法。台形法は移相器の後の変調器が副搬送波のエッジで刻みが詰まって止まる (reltol を締めても、abstol・gmin を
        変えても止まり、エッジの幅を広げると刻みが細かくなりすぎる)。Gear 法 (reltol 1e-6) の出力とモデルの差は Ref-1 の台形法と
        同じ程度 (p-p の 4e-4)。
        """
        sig = self.signals(n0, n, codes)
        ckt = self.ref.full()
        T = self.T
        src = {}
        for name in ckt.input_names:
            s = name[1:]
            if s == "cc":
                continue
            i = sig.index(s)
            vals, tau = V_LOGIC * sig.values[i], sig.tau[i]
            t, v = [0.0], [vals[0]]
            for k in range(1, n):
                if vals[k] != vals[k - 1]:
                    te = (k + tau[k]) * T
                    t += [te - ramp / 2, te + ramp / 2]
                    v += [vals[k - 1], vals[k]]
            t.append(n * T)
            v.append(vals[-1])
            src[name] = spice.pwl_spec(np.array(t), np.array(v))
        tmax = T / 16 if tmax is None else tmax
        deck = ckt.to_spice(src, f".tran {float(tmax)!r} {float((n - 1) * T)!r} 0 {float(tmax)!r}", options=options)
        deck = deck.replace("\n.end\n", "\n" + "\n".join(self.ref.clamp_spice_lines()) + "\n.end\n")
        return deck, np.arange(n) * T

    def run_spice(self, n0: int, n: int, codes: np.ndarray | None = None, **kw) -> dict[str, np.ndarray]:
        """ngspice で回路全体を計算し、出力 (out など) を格子点の値にして返す。"""
        deck, tk = self.spice_deck(n0, n, codes, **kw)
        vec = spice.run_deck(deck, timeout=3600)[-1].vectors
        t = vec["time"].real
        ckt = self.ref.full()
        ys = spice._output_vectors(ckt, vec)
        return {name: np.interp(tk, t, ys[i]) for i, name in enumerate(ckt.output_names)}


def calibrate(timing, T: float, params: Ref3Params | None = None, iterations: int = 3, log=None, **model_kw) -> tuple[Ref3Params, LineLevels]:
    """加算器の利得の調整 (trim_y、trim_sync、trim_c) を、出力のレベルが規格に合うように決める (Ref-1 と同じ手順)。"""
    log = log or (lambda *_: None)
    p = params or Ref3Params()
    for it in range(iterations):
        lv = measure_levels(Ref3Model(timing, T, p, **model_kw))
        log(f"  {it}: 白 {lv.white * 1e3:.2f} mV、同期 {lv.sync * 1e3:.2f} mV、バースト {lv.burst_pp * 1e3:.2f} mV p-p"
            f" (trim_y {p.trim_y:.5f}、trim_sync {p.trim_sync:.5f}、trim_c {p.trim_c:.5f})")  # fmt: skip
        p = dataclasses.replace(p, trim_y=p.trim_y * TARGET_LEVELS["white"] / lv.white, trim_sync=p.trim_sync * TARGET_LEVELS["sync"] / lv.sync,
                                trim_c=p.trim_c * TARGET_LEVELS["burst_pp"] / lv.burst_pp)  # fmt: skip
    lv = measure_levels(Ref3Model(timing, T, p, **model_kw))
    log(f"  調整後: 白 {lv.white * 1e3:.2f} mV、同期 {lv.sync * 1e3:.2f} mV、バースト {lv.burst_pp * 1e3:.2f} mV p-p")
    return p, lv
