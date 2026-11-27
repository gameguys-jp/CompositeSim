"""線形回路の厳密離散化 (ZOH・行列指数) とブロック・モーダル形。

- 入力は区分一定とする。格子 t_k = kT の区間 [t_k, t_{k+1}) で u_k を保つ (ZOH)。
- デジタルのエッジが格子の途中 (t_k + τT, 0 < τ < 1) にあるときは、区間内を 2 つの一定区間に分けて
  厳密に積分する (サブサンプル精度、エイリアスなし)。
- 実行時の形はモーダル形: 状態を固有空間ごとに分け、ほとんどのブロックは 1 次の複素漸化式
      z_{k+1} = a z_k + Γ u_k (+ エッジ補正),   y_k = Re(c z_k) + D u(t_k)
  になる。同じ極が重なる (同じ段の縦続など) ときだけ、その固有空間を小さな上三角ブロックにまとめる。
- 共役な固有値の対は片方だけを持ち、c に重み 2 を含める。
- なめらかな (帯域制限された) 信号を通すフィルタ (受像機など) は FOH (サンプル間を直線) でも離散化できる
  (`ModalSystem.discretize_foh` → `DiscreteFoh`)。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.signal

from .mna import StateSpace


def phi1(x: np.ndarray) -> np.ndarray:
    """φ1(x) = (e^x − 1)/x (x → 0 で 1)。複素数可。"""
    x = np.asarray(x, dtype=complex)
    out = np.empty_like(x)
    nz = np.abs(x) > 1e-8
    out[nz] = np.expm1(x[nz]) / x[nz]
    s = x[~nz]
    out[~nz] = 1.0 + s / 2.0 + s * s / 6.0
    return out


def phi2(x: np.ndarray) -> np.ndarray:
    """φ2(x) = (e^x − 1 − x)/x² (x → 0 で 1/2)。複素数可。"""
    x = np.asarray(x, dtype=complex)
    out = np.empty_like(x)
    nz = np.abs(x) > 1e-4
    out[nz] = (np.expm1(x[nz]) - x[nz]) / (x[nz] * x[nz])
    s = x[~nz]
    out[~nz] = 0.5 + s / 6.0 + s * s / 24.0 + s**3 / 120.0
    return out


def expm_batch(M: np.ndarray) -> np.ndarray:
    """小さな行列の束 (n, k, k) の行列指数。スケーリング・二乗 + テイラー 18 次をベクトル化して計算する。"""
    M = np.asarray(M)
    if M.shape[0] == 0:
        return M.copy()
    nrm = np.abs(M).sum(axis=-2).max()  # 1 ノルムの最大
    s = max(0, int(np.ceil(np.log2(nrm))) + 1) if nrm > 0 else 0
    X = M / (2.0**s)
    E = np.broadcast_to(np.eye(M.shape[-1], dtype=M.dtype), M.shape).copy()
    term = E.copy()
    for i in range(1, 19):  # ||X|| ≤ 1/2 なので 18 次で丸め誤差以下
        term = term @ X / i
        E += term
    for _ in range(s):
        E = E @ E
    return E


def _flow_lin(Ab: np.ndarray, bb: np.ndarray, dt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一次関数の入力 u(σ) = u0 + s·σ に対するブロックの厳密な流れ。

    z(dt) = Φ z0 + G1 u0 + G2 s、Φ = e^{Ab dt}、G1 = dt φ1(Ab dt) bb、G2 = dt² φ2(Ab dt) bb。
    返り値の形: (n, k, k), (n, k, m), (n, k, m)。
    """
    dt = np.atleast_1d(np.asarray(dt, dtype=float))
    k, m = bb.shape
    if k == 1:
        lt = Ab[0, 0] * dt
        return np.exp(lt)[:, None, None], (dt * phi1(lt))[:, None, None] * bb[None], (dt * dt * phi2(lt))[:, None, None] * bb[None]
    n = k + 2 * m
    M = np.zeros((len(dt), n, n), dtype=complex)
    M[:, :k, :k] = Ab[None] * dt[:, None, None]
    M[:, :k, k : k + m] = bb[None] * dt[:, None, None]
    M[:, k : k + m, k + m :] = np.eye(m)[None] * dt[:, None, None]
    E = expm_batch(M)
    return E[:, :k, :k], E[:, :k, k : k + m], E[:, :k, k + m :]


def _flow(Ab: np.ndarray, bb: np.ndarray, dt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ブロックの遷移 e^{Ab dt} と入力積分 ∫_0^dt e^{Ab s} ds · bb を各 dt について求める。

    返り値の形: (len(dt), k, k), (len(dt), k, m)。
    """
    dt = np.atleast_1d(np.asarray(dt, dtype=float))
    k, m = bb.shape
    if k == 1:
        lt = Ab[0, 0] * dt
        return np.exp(lt)[:, None, None], (dt * phi1(lt))[:, None, None] * bb[None]
    M = np.zeros((len(dt), k + m, k + m), dtype=complex)
    M[:, :k, :k] = Ab[None] * dt[:, None, None]
    M[:, :k, k:] = bb[None] * dt[:, None, None]
    E = expm_batch(M)
    return E[:, :k, :k], E[:, :k, k:]


def advance(Phi: np.ndarray, blocks: list[tuple[int, int]], v: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """z_{k+1} = Φ z_k + v_k (k = 0..N−1) を z_0 = z0 から解き、(z_1, …, z_N) を返す。形 (d, N)。

    Φ はブロック対角 (各ブロックは上三角)。モードごとに 1 次の漸化式 (lfilter) を下の行から後退代入で解く。
    """
    d, N = v.shape
    w = np.empty((d, N), dtype=complex)
    for s, k in blocks:
        for r in range(s + k - 1, s - 1, -1):
            drive = v[r].astype(complex)
            for cc in range(r + 1, s + k):  # 上三角の結合 (z[cc] は既に求めた)
                drive = drive + Phi[r, cc] * np.concatenate([[z0[cc]], w[cc, :-1]])
            a = Phi[r, r]
            w[r], _ = scipy.signal.lfilter([1.0], [1.0, -a], drive, zi=[a * z0[r]])
    return w


def _cluster(lam: np.ndarray, rtol: float, atol: float) -> list[list[int]]:
    """近い固有値をまとめる (連結成分)。"""
    n = len(lam)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if abs(lam[i] - lam[j]) <= rtol * max(abs(lam[i]), abs(lam[j])) + atol:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


@dataclass
class ModalSystem:
    """連続時間のブロック・モーダル形。z' = Am z + b u、y = Re(c z) + D u。

    Am はブロック対角 (各ブロックは上三角)。ほとんどのブロックは 1×1。
    """

    Am: np.ndarray  # (d, d) complex
    blocks: list[tuple[int, int]]  # (先頭, 大きさ)
    b: np.ndarray  # (d, m) complex
    c: np.ndarray  # (p, d) complex (共役対の重み 2 を含む)
    D: np.ndarray  # (p, m)
    weight: np.ndarray  # (d,) 1 (実ブロック) または 2 (共役対の代表)
    input_names: list[str]
    output_names: list[str]
    u_dc: np.ndarray
    eig_cond: float  # 変換行列の条件数 (大きいとモーダル形の精度が落ちる)
    n_dropped: int = 0
    real_basis: dict[int, np.ndarray] = field(default_factory=dict)  # 実の重根ブロック: z = Zbᴴ r (r は実の座標)

    @property
    def lam(self) -> np.ndarray:
        return np.diag(self.Am).copy()

    @property
    def n_modes(self) -> int:
        return self.Am.shape[0]

    @property
    def n_real_states(self) -> int:
        """実数で数えた状態数 (共役対の代表 1 つ = 2)。"""
        return int(self.weight.sum())

    @property
    def is_diagonal(self) -> bool:
        return all(k == 1 for _, k in self.blocks)

    @classmethod
    def from_state_space(cls, ss: StateSpace, drop_tol: float = 1e-12, cluster_rtol: float = 1e-4, cond_limit: float = 1e9) -> ModalSystem:
        n, m, p = ss.n_states, ss.B.shape[1], ss.C.shape[0]
        names = (list(ss.input_names), list(ss.output_names))
        u_dc = ss.u_dc if ss.u_dc is not None else np.zeros(m)
        if n == 0:
            z = np.zeros((0, 0), complex)
            return cls(z, [], np.zeros((0, m), complex), np.zeros((p, 0), complex), ss.D.copy(), np.zeros(0), *names, u_dc, 1.0)
        A = ss.A
        nrm = max(np.linalg.norm(A, 2), 1e-300)
        lam, V = scipy.linalg.eig(A)
        groups = _cluster(lam, cluster_rtol, 1e-12 * nrm)
        # 各クラスタの不変部分空間の基底 (ブロック内は Schur 形 = 上三角)
        im_tol = 1e-9 * nrm
        upper, real = [], []
        for g in groups:
            center = lam[g].mean()
            (upper if center.imag > im_tol else real if center.imag >= -im_tol else []).append(g)
        order: list[tuple[np.ndarray, np.ndarray, float]] = []
        real_basis_list: list[tuple[int, np.ndarray]] = []
        for g in upper + real:
            is_real = g in real
            if len(g) == 1:
                W = V[:, g]
                Ab = np.array([[lam[g[0]]]])
                if is_real:
                    W, Ab = W.real.astype(complex), Ab.real.astype(complex)
            else:
                # 不変部分空間: クラスタの固有値を左上に並べ替えた Schur 分解の先頭の列 (正規直交)。
                # 同じ部品が並んだ回路 (同じ RC のロジック出力が多数など) では、重複度が大きくなる
                center = lam[g].mean()
                rad = np.abs(lam[g] - center).max()
                others = np.delete(lam, g)
                gap = np.abs(others - center).min() if len(others) else np.inf
                r = rad + 0.5 * (gap - rad) if np.isfinite(gap) else 2 * rad + nrm
                if is_real:
                    _, Zs, sdim = scipy.linalg.schur(A, output="real", sort=lambda x, y: abs(complex(x, y) - center) <= r)
                else:
                    _, Zs, sdim = scipy.linalg.schur(A.astype(complex), output="complex", sort=lambda z: abs(z - center) <= r)
                if sdim != len(g):
                    raise np.linalg.LinAlgError("重なった固有値の不変部分空間を求められません (Schur の並べ替え)")
                W = Zs[:, :sdim]
                Ab0 = W.conj().T @ A @ W
                if np.linalg.norm(A @ W - W @ Ab0) > 1e-7 * nrm:
                    raise np.linalg.LinAlgError("重なった固有値の不変部分空間を求められません")
                if is_real:
                    W, Ab0 = W.real, Ab0.real
                Tb, Zb = scipy.linalg.schur(Ab0.astype(complex), output="complex")  # 上三角にする
                if is_real:
                    real_basis_list.append((len(order), Zb))  # 実の基底へ戻す変換 (GPU 向けの実数表現で使う)
                W, Ab = W @ Zb, Tb
            order.append((W, Ab, 1.0 if is_real else 2.0))
        # 落とした共役側も、変換行列を正則にするために列として入れる (代表の複素共役)
        Wall = [w for w, _, _ in order] + [np.conj(w) for w, _, wt in order if wt == 2.0]
        Vfull = np.hstack(Wall)
        if Vfull.shape[1] != n:
            raise np.linalg.LinAlgError("固有空間の分解に失敗しました (共役対が揃いません)")
        cond = float(np.linalg.cond(Vfull))
        if cond > cond_limit:
            raise np.linalg.LinAlgError(f"モーダル変換の条件数が大きすぎます ({cond:.3g})")
        Vinv = np.linalg.inv(Vfull)
        d = sum(w.shape[1] for w, _, _ in order)
        b_all = Vinv[:d] @ ss.B
        c_all = ss.C @ Vfull[:, :d]
        # 可制御・可観測でないブロック (留数 ≈ 0) を落とす。尺度は共振での最大利得 |c||b|/|Re λ|
        gains, s = [], 0
        for W, Ab, _ in order:
            k = W.shape[1]
            dmp = max(np.abs(np.diag(Ab).real).min(), 1e-300)
            gains.append(np.linalg.norm(c_all[:, s : s + k]) * np.linalg.norm(b_all[s : s + k]) / dmp)
            s += k
        gains = np.array(gains)
        ref = gains.max() + np.abs(ss.D).max(initial=0.0)
        keep = gains > drop_tol * ref
        Am = np.zeros((0, 0), complex)
        b_list, c_list, w_list, blocks, s, pos, dropped = [], [], [], [], 0, 0, 0
        rb_of = dict(real_basis_list)
        real_basis: dict[int, np.ndarray] = {}
        for idx, ((W, Ab, wt), kp) in enumerate(zip(order, keep)):
            k = W.shape[1]
            if kp:
                if idx in rb_of:
                    real_basis[pos] = rb_of[idx]
                Am = scipy.linalg.block_diag(Am, Ab) if Am.size else Ab.copy()
                b_list.append(b_all[s : s + k])
                c_list.append(c_all[:, s : s + k] * wt)
                w_list += [wt] * k
                blocks.append((pos, k))
                pos += k
            else:
                dropped += k
            s += k
        if not blocks:
            z = np.zeros((0, 0), complex)
            return cls(z, [], np.zeros((0, m), complex), np.zeros((p, 0), complex), ss.D.copy(), np.zeros(0), *names, u_dc, cond, dropped)
        return cls(Am.astype(complex), blocks, np.vstack(b_list), np.hstack(c_list), ss.D.copy(), np.array(w_list), *names, u_dc, cond, dropped, real_basis)

    def freq_response(self, f: np.ndarray) -> np.ndarray:
        """周波数応答 (共役対の片割れも足し戻す)。形 (len(f), p, m)。"""
        s = 2j * np.pi * np.atleast_1d(np.asarray(f, dtype=float))
        d = self.n_modes
        out = np.empty((len(s), self.D.shape[0], self.D.shape[1]), dtype=complex)
        half = self.c / self.weight[None, :]
        pair = self.weight == 2.0
        for i, si in enumerate(s):
            X = np.linalg.solve(si * np.eye(d) - self.Am, self.b) if d else np.zeros((0, self.D.shape[1]))
            H = half @ X
            if pair.any():
                Xc = np.linalg.solve(si * np.eye(d) - np.conj(self.Am), np.conj(self.b))
                H = H + (np.conj(half) * pair[None, :]) @ Xc
            out[i] = H + self.D
        return out

    def steady_state(self, u: np.ndarray | None = None) -> np.ndarray:
        u = self.u_dc if u is None else np.asarray(u, dtype=float)
        if self.n_modes == 0:
            return np.zeros(0, complex)
        return np.linalg.lstsq(self.Am, -(self.b @ u), rcond=None)[0]

    def discretize(self, T: float) -> DiscreteModal:
        d, m = self.b.shape
        Phi = np.zeros((d, d), complex)
        Gam = np.zeros((d, m), complex)
        for s, k in self.blocks:
            P, G = _flow(self.Am[s : s + k, s : s + k], self.b[s : s + k], np.array([T]))
            Phi[s : s + k, s : s + k], Gam[s : s + k] = P[0], G[0]
        return DiscreteModal(T, Phi, Gam, self)

    def discretize_foh(self, T: float) -> DiscreteFoh:
        """FOH (入力をサンプル間で直線とみなす) の厳密離散化。"""
        d, m = self.b.shape
        Phi = np.zeros((d, d), complex)
        G0 = np.zeros((d, m), complex)
        G1 = np.zeros((d, m), complex)
        for s, k in self.blocks:
            P, Ga, Gb = _flow_lin(self.Am[s : s + k, s : s + k], self.b[s : s + k], np.array([T]))
            Phi[s : s + k, s : s + k] = P[0]
            G0[s : s + k] = Ga[0] - Gb[0] / T
            G1[s : s + k] = Gb[0] / T
        return DiscreteFoh(T, Phi, G0, G1, self)

    def eval_pwl(self, t_pts: np.ndarray, v_pts: np.ndarray, t_eval: np.ndarray, z0: np.ndarray | None = None) -> np.ndarray:
        """区分線形入力に対する連続時間の厳密解を任意の時刻で求める (ngspice との比較用)。

        入力は点 (t_pts[i], v_pts[:, i]) を直線で結んだ波形。同じ時刻が続く点は段差を表し、その時刻では後の値をとる。
        最後の点より後は最後の値を保つ。t_pts[0] の状態が z0 (既定は v_pts[:, 0] の平衡状態)。
        返り値は (出力数, len(t_eval))。
        """
        t_pts = np.asarray(t_pts, dtype=float)
        v_pts = np.asarray(v_pts, dtype=float).reshape(len(self.u_dc), -1)
        t_eval = np.asarray(t_eval, dtype=float)
        if np.any(np.diff(t_pts) < 0):
            raise ValueError("t_pts は昇順にしてください")
        z = self.steady_state(v_pts[:, 0]) if z0 is None else np.asarray(z0, dtype=complex).copy()
        y = np.empty((self.D.shape[0], len(t_eval)))
        seg = np.searchsorted(t_pts, t_eval, side="right") - 1
        if (seg < 0).any():
            raise ValueError("t_eval が開始時刻より前です")
        n = len(t_pts)
        for i in range(n):
            u0 = v_pts[:, i]
            h = t_pts[i + 1] - t_pts[i] if i + 1 < n else np.inf
            if h == 0.0:
                continue  # 段差 (状態は連続)
            slope = (v_pts[:, i + 1] - u0) / h if i + 1 < n else np.zeros_like(u0)
            sel = np.nonzero(seg == i)[0]
            if len(sel):
                dt = t_eval[sel] - t_pts[i]
                zt = np.empty((self.n_modes, len(sel)), complex)
                for s0, k in self.blocks:
                    P, G1, G2 = _flow_lin(self.Am[s0 : s0 + k, s0 : s0 + k], self.b[s0 : s0 + k], dt)
                    zt[s0 : s0 + k] = np.einsum("nij,j->in", P, z[s0 : s0 + k]) + np.einsum("nij,j->in", G1, u0) + np.einsum("nij,j->in", G2, slope)
                y[:, sel] = (self.c @ zt).real + self.D @ (u0[:, None] + slope[:, None] * dt[None, :])
            if i + 1 < n:
                for s0, k in self.blocks:
                    P, G1, G2 = _flow_lin(self.Am[s0 : s0 + k, s0 : s0 + k], self.b[s0 : s0 + k], np.array([h]))
                    z[s0 : s0 + k] = P[0] @ z[s0 : s0 + k] + G1[0] @ u0 + G2[0] @ slope
        return y

    def eval_pwc(self, t_break: np.ndarray, values: np.ndarray, t_eval: np.ndarray, z0: np.ndarray | None = None) -> np.ndarray:
        """区分一定入力に対する厳密解。values[:, j] は [t_break[j], t_break[j+1]) の入力。"""
        t_pts, v_pts = pwc_to_pwl(t_break, values)
        return self.eval_pwl(t_pts, v_pts, t_eval, z0)


def pwc_to_pwl(t_break: np.ndarray, values: np.ndarray, ramp: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """区分一定の波形を区分線形の点列にする。値が変わる各エッジを、中心が t_break で幅 `ramp` の直線にする (0 なら段差)。"""
    t_break = np.asarray(t_break, dtype=float)
    values = np.atleast_2d(np.asarray(values, dtype=float))
    change = np.nonzero(np.any(values[:, 1:] != values[:, :-1], axis=0))[0] + 1
    t = [t_break[0]]
    v = [values[:, 0]]
    for j in change:
        t += [t_break[j] - ramp / 2, t_break[j] + ramp / 2]
        v += [values[:, j - 1], values[:, j]]
    return np.array(t), np.array(v).T


@dataclass
class DiscreteModal:
    T: float
    Phi: np.ndarray  # (d, d) 1 サンプルの遷移 (ブロック対角)
    Gam: np.ndarray  # (d, m) ZOH の入力係数
    cont: ModalSystem

    @property
    def c(self) -> np.ndarray:
        return self.cont.c

    @property
    def D(self) -> np.ndarray:
        return self.cont.D

    @property
    def a(self) -> np.ndarray:
        return np.diag(self.Phi).copy()

    @property
    def blocks(self) -> list[tuple[int, int]]:
        return self.cont.blocks

    @property
    def n_modes(self) -> int:
        return self.Phi.shape[0]

    @property
    def u_dc(self) -> np.ndarray:
        return self.cont.u_dc

    def initial_state(self, u: np.ndarray | None = None) -> np.ndarray:
        """一定入力での定常状態 z = (I − Φ)^-1 Γ u。"""
        u = self.u_dc if u is None else np.asarray(u, dtype=float)
        if self.n_modes == 0:
            return np.zeros(0, complex)
        return np.linalg.lstsq(np.eye(self.n_modes) - self.Phi, self.Gam @ u, rcond=None)[0]

    def edge_weight(self, tau: np.ndarray, j: int) -> np.ndarray:
        """入力 j の区間内エッジ (位置 τ) の重み g(τ) = e^{Am(1−τ)T} ∫_0^{τT} e^{Am s} ds b_j。形 (d, len(tau))。"""
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        g = np.empty((self.n_modes, len(tau)), complex)
        for s, k in self.blocks:
            Ab, bb = self.cont.Am[s : s + k, s : s + k], self.cont.b[s : s + k, j : j + 1]
            _, G1 = _flow(Ab, bb, tau * self.T)  # 前半の積分
            P2, _ = _flow(Ab, bb, (1.0 - tau) * self.T)  # 残りの時間の遷移
            g[s : s + k] = np.einsum("nij,njo->in", P2, G1)
        return g

    def input_drive(self, u: np.ndarray, tau: np.ndarray | None = None, u_prev: np.ndarray | None = None,
                    tau2: np.ndarray | None = None, mid: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
        """各サンプルの状態への駆動 v_k (z_{k+1} = Φ z_k + v_k)。形 (d, N)。

        tau[j, k] > 0 のとき、入力 j は区間 [t_k, t_k + τT) で u[j, k−1]、残りで u[j, k] をとる。
        さらに tau2[j, k] > 0 なら、[t_k + τT, t_k + τ2 T) で mid[j, k]、残りで u[j, k] (区間内のエッジ 2 つ)。
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        v = self.Gam @ u
        if tau is not None:
            tau = np.atleast_2d(np.asarray(tau, dtype=float))
            up = self.u_dc if u_prev is None else np.asarray(u_prev, dtype=float)
            prev = np.concatenate([up[:, None], u[:, :-1]], axis=1)
            for j in range(u.shape[0]):
                k = np.nonzero(tau[j] > 0)[0]
                if len(k):
                    v[:, k] += self.edge_weight(tau[j, k], j) * (prev[j, k] - u[j, k])[None, :]
            if tau2 is not None:
                v += self.second_edge_drive(u, tau, tau2, mid)
        return v

    def second_edge_drive(self, u: np.ndarray, tau: np.ndarray, tau2: np.ndarray, mid: np.ndarray) -> np.ndarray:
        """区間内の 2 つ目のエッジの分の駆動 (d, N)。

        区間 k で入力 j が prev → mid (位置 τ) → u (位置 τ2) と変わるとき、駆動は g(τ)(prev − mid) + g(τ2)(mid − u)
        (+ Γ u)。1 つのエッジ (prev → u、位置 τ) として計算した分との差 (g(τ2) − g(τ))(mid − u) を返す。
        """
        u, tau, tau2, mid = (np.atleast_2d(np.asarray(a, dtype=float)) for a in (u, tau, tau2, mid))
        v = np.zeros((self.n_modes, u.shape[1]), complex)
        for j in range(u.shape[0]):
            k = np.nonzero(tau2[j] > 0)[0]
            if len(k):
                if np.any(tau2[j, k] <= tau[j, k]):
                    raise ValueError("tau2 は tau より後にしてください")
                dg = self.edge_weight(tau2[j, k], j) - self.edge_weight(tau[j, k], j)
                v[:, k] += dg * (mid[j, k] - u[j, k])[None, :]
        return v

    def simulate(self, u: np.ndarray, tau: np.ndarray | None = None, z0: np.ndarray | None = None, u_prev: np.ndarray | None = None,
                 tau2: np.ndarray | None = None, mid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """逐次の参照シミュレーション (float64)。返り値は (y (p, N), 終端の状態)。

        z0 の既定は u_prev (既定は u_dc) での定常状態。上三角ブロックは下の行から後退代入で解く。
        tau2、mid は区間内の 2 つ目のエッジ (`input_drive`)。格子点の値 (D 項) は区間の最初の値 (エッジの前) のまま。
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        up = self.u_dc if u_prev is None else np.asarray(u_prev, dtype=float)
        z0 = self.initial_state(up) if z0 is None else np.asarray(z0, dtype=complex)
        v = self.input_drive(u, tau, up, tau2, mid)
        w = advance(self.Phi, self.blocks, v, z0)
        z = np.concatenate([z0[:, None], w[:, :-1]], axis=1)
        z_end = w[:, -1].copy()
        u_at = u
        if tau is not None:
            tau = np.atleast_2d(tau)
            prev = np.concatenate([up[:, None], u[:, :-1]], axis=1)
            u_at = np.where(tau > 0, prev, u)
        y = (self.c @ z).real + self.D @ u_at
        return y, z_end

    def impulse_response(self, length: int) -> np.ndarray:
        """h[o, j, m] = Re(c Φ^m Γ)。サンプル k の出力への、サンプル k−1−m の入力の寄与 (D 項を除く)。"""
        p, m = self.D.shape
        h = np.empty((p, m, length))
        X = self.Gam.copy()
        for i in range(length):
            h[:, :, i] = (self.c @ X).real
            X = self.Phi @ X
        return h

    def to_real(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """実数の状態空間 (Ad, Bd, C, D) にする。共役対の代表は [Re z; Im z] の 2 状態に展開する。

        GPU やシェーダ向けの表現。ブロック対角の構造は保たれる。
        """
        rows_A, rows_B, cols_C = [], [], []
        for s, k in self.blocks:
            P, G, c = self._block_coeffs(s, k)
            if self._block_is_real(s, k):
                rows_A.append(P.real)
                rows_B.append(G.real)
                cols_C.append(c.real)
            else:
                rows_A.append(np.block([[P.real, -P.imag], [P.imag, P.real]]))
                rows_B.append(np.vstack([G.real, G.imag]))
                cols_C.append(np.hstack([c.real, -c.imag]))
        if not rows_A:
            p, m = self.D.shape
            return np.zeros((0, 0)), np.zeros((0, m)), np.zeros((p, 0)), self.D.copy()
        return scipy.linalg.block_diag(*rows_A), np.vstack(rows_B), np.hstack(cols_C), self.D.copy()

    def _block_coeffs(self, s: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ブロックの (Φ, Γ, c)。実の重根ブロックは実の座標 r = Zb z に戻した値を返す。"""
        P, G, c = self.Phi[s : s + k, s : s + k], self.Gam[s : s + k], self.c[:, s : s + k]
        Zb = self.cont.real_basis.get(s)
        if Zb is not None:
            P, G, c = Zb @ P @ Zb.conj().T, Zb @ G, c @ Zb.conj().T
        return P, G, c

    def _block_is_real(self, s: int, k: int) -> bool:
        """実ブロック (共役対でなく、係数が実数) なら True。そうでなければ [Re; Im] に展開する。"""
        if self.cont.weight[s] != 1.0:
            return False
        for M in self._block_coeffs(s, k):
            if M.size and np.abs(M.imag).max() > 1e-9 * max(np.abs(M).max(), 1e-300):
                return False
        return True

    def state_to_real(self, z: np.ndarray) -> np.ndarray:
        """複素モーダル状態を `to_real` の実状態に変換する。"""
        parts = []
        for s, k in self.blocks:
            zs = z[s : s + k]
            Zb = self.cont.real_basis.get(s)
            if Zb is not None:
                zs = Zb @ zs
            parts.append(zs.real if self._block_is_real(s, k) else np.concatenate([zs.real, zs.imag]))
        return np.concatenate(parts) if parts else np.zeros(0)


@dataclass
class DiscreteFoh:
    """FOH の離散モデル: z_{k+1} = Φ z_k + Γ0 u_k + Γ1 u_{k+1}、y_k = Re(c z_k) + D u_k。

    入力をサンプル間で直線とみなしたときの厳密解 (ZOH の半サンプルの遅れがない)。帯域制限された信号に対しては、
    直線補間の通過域の減衰 sinc²(f/fs) が残るので、必要なら入力に補償の FIR をかけてから渡す
    (状態を駆動する入力 `u` と、D 項に使う入力 `u_out` を分けて渡せる)。
    """

    T: float
    Phi: np.ndarray
    Gam0: np.ndarray
    Gam1: np.ndarray
    cont: ModalSystem

    @property
    def n_modes(self) -> int:
        return self.Phi.shape[0]

    @property
    def c(self) -> np.ndarray:
        return self.cont.c

    @property
    def D(self) -> np.ndarray:
        return self.cont.D

    def initial_state(self, u: np.ndarray | None = None) -> np.ndarray:
        """一定入力での定常状態。"""
        u = self.cont.u_dc if u is None else np.atleast_1d(np.asarray(u, dtype=float))
        if self.n_modes == 0:
            return np.zeros(0, complex)
        return np.linalg.lstsq(np.eye(self.n_modes) - self.Phi, (self.Gam0 + self.Gam1) @ u, rcond=None)[0]

    def run(self, u: np.ndarray, z_prev: np.ndarray | None = None, u_prev: np.ndarray | None = None,
            u_out: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """逐次の計算。u (m, N) は直前のサンプル (状態 z_prev、入力 u_prev) に続く入力。

        既定の z_prev は u_prev (既定は u の最初の値) での定常状態。返り値は (y (p, N), z_{N−1})。
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        up = u[:, 0] if u_prev is None else np.atleast_1d(np.asarray(u_prev, dtype=float))
        zp = self.initial_state(up) if z_prev is None else np.asarray(z_prev, dtype=complex)
        prev = np.concatenate([up[:, None], u[:, :-1]], axis=1)
        uo = u if u_out is None else np.atleast_2d(np.asarray(u_out, dtype=float))
        y = self.D @ uo
        z_end = np.empty(self.n_modes, dtype=complex)
        for s, k in self.cont.blocks:  # ブロックごとに (d × N の大きな配列を作らない)
            sl = slice(s, s + k)
            v = self.Gam0[sl] @ prev + self.Gam1[sl] @ u
            z = advance(self.Phi[sl, sl], [(0, k)], v, zp[sl])
            y += (self.c[:, sl] @ z).real
            z_end[sl] = z[:, -1]
        return y, z_end


def zoh_dense(ss: StateSpace, T: float) -> tuple[np.ndarray, np.ndarray]:
    """行列指数による ZOH 離散化 (Ad, Bd)。モーダル形の検算用。"""
    n, m = ss.n_states, ss.B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = ss.A * T
    M[:n, n:] = ss.B * T
    Phi = scipy.linalg.expm(M)
    return Phi[:n, :n], Phi[:n, n:]


def simulate_dense(ss: StateSpace, T: float, u: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
    """密な状態空間での逐次 ZOH シミュレーション (検算用。遅い)。"""
    Ad, Bd = zoh_dense(ss, T)
    u = np.atleast_2d(np.asarray(u, dtype=float))
    x = ss.steady_state(ss.u_dc) if x0 is None else np.asarray(x0, dtype=float)
    y = np.empty((ss.C.shape[0], u.shape[1]))
    for k in range(u.shape[1]):
        y[:, k] = ss.C @ x + ss.D @ u[:, k]
        x = Ad @ x + Bd @ u[:, k]
    return y


def compile_modal(ss: StateSpace, T: float, **kw) -> DiscreteModal:
    return ModalSystem.from_state_space(ss, **kw).discretize(T)
