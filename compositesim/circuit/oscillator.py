"""発振器の周期定常解 (PSS) と位相感度 (PPV)。

発振器は自律系なので周期 T も未知数になる。DK 法の離散化 (1 周期 = M ステップ、刻み h = T/M) の上で
シューティング法 (Newton 法) を解く:

    未知数: 周期の始点の状態 z0 = (x0, N0) と周期 T
    方程式: Φ_T(z0) − z0 = 0 (M ステップ後に元に戻る)、c·x0 = 0 (位相の条件。時間の原点を決める)

z = (x, N) は DK の離散系の状態 (線形部の状態と、直前の残差)。1 ステップのヤコビ行列 J_k は解析的に求め、
その積がモノドロミー行列になる。周期に対する微分 ∂Φ/∂T は、T をずらして離散化し直した中心差分で求める。

- 線形部は行列指数で厳密なので、水晶 (高 Q の共振) の周波数は離散化でずれない。誤差は非線形部 (インバータ) の
  電流を区間内で直線とみなすところだけで、O(h²)。
- 初期値: 動作点で線形化した系の不安定モード (発振の芽) を大きめの振幅で置き、数周期だけ普通に計算して速い状態を
  落ち着かせてから Newton 法に入る (水晶の振幅は 1 周期でほとんど変わらないので、振幅は Newton 法が決める)。
  振幅を大きめから始めるのは、小さい側から始めると Newton 法が自明な解 (発振しない動作点) へ向かうため。

位相感度 (PPV、Demir ら 2000) は、モノドロミー行列の固有値 1 の左固有ベクトルを 1 周期さかのぼって伝えたもの w_k。
状態の小さな乱れ δz (ステップ k) は、長い時間の後に時間のずれ δt = w_k·δz (進みが正) だけを残す。
離散化した写像では、左固有ベクトルの代わりに、縁取りした Newton 法の系の随伴を使う (離散系の周期の感度と厳密に
一致する。M → ∞ で PPV と同じもの)。
入力 (電源など) の乱れ δu に対しては、入力から状態への感度を掛けて「単位入力・単位時間あたりの進み」にする。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .netlist import Circuit, Output, format_value
from .nonlinear import DiscreteDK, DKModel, DKState, NonlinearCircuit
from . import spice


def augment_outputs(circuit: Circuit) -> Circuit:
    """全ノードの電圧、容量の電圧、インダクタの電流を出力に加えた回路 (動特性は同じ)。

    名前は "#v:ノード"、"#vc:素子"、"#il:素子"。状態の物理的な意味づけ (初期値、ngspice の .ic) に使う。
    """
    aug = Circuit(circuit.title)
    aug.elements = list(circuit.elements)
    aug._names = dict(circuit._names)
    aug.models = dict(circuit.models)
    aug.outputs = list(circuit.outputs)
    for n in circuit.nodes:
        aug.outputs.append(Output(f"#v:{n}", "v", (n, "0")))
    for el in circuit.elements:
        if el.kind == "c":
            aug.outputs.append(Output(f"#vc:{el.name}", "v", (el.nodes[0], el.nodes[1])))
        elif el.kind == "l":
            aug.outputs.append(Output(f"#il:{el.name}", "i", (el.name,)))
    return aug


@dataclass
class _Run:
    """1 周期の計算結果。"""

    x: np.ndarray  # (M+1, d)
    N: np.ndarray  # (M+1, n_N)
    v: np.ndarray  # (M+1, n_v)
    J: np.ndarray | None  # (M, n, n) ステップごとのヤコビ行列 (z = (x, N))
    S: np.ndarray | None  # (M, n_N, n_v) ステップごとの D (I − K D)^-1 (入力感度に使う)


@dataclass
class PSS:
    """発振器の周期定常解。時刻 t_k = k h (k = 0..M) の値を持つ (k = M は k = 0 と同じ点)。"""

    circuit: Circuit
    model: DKModel  # 拡張した回路 (augment_outputs) の DK モデル
    dd: DiscreteDK  # 刻み h = period / M の離散系
    u: np.ndarray  # 入力 (絶対値、一定)
    period: float
    M: int
    x: np.ndarray
    N: np.ndarray
    v: np.ndarray
    floquet: np.ndarray  # モノドロミー行列の固有値 (絶対値の大きい順)。1 に近いものが位相、次が振幅の減衰
    ppv: np.ndarray  # (M+1, n) 状態 z = (x, N) に対する位相感度 w_k [s / 状態の単位]
    newton_iterations: int
    _S: np.ndarray = field(repr=False)
    _J: np.ndarray = field(repr=False)

    # ---- 波形 ----
    @property
    def h(self) -> float:
        return self.period / self.M

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.M + 1) * self.h

    @property
    def frequency(self) -> float:
        return 1.0 / self.period

    def outputs(self) -> np.ndarray:
        """全出力の波形 (M+1, p)。拡張した出力 (#v: など) を含む。"""
        dd = self.dd
        ut = self.u - self.model.op.u
        Nprev = np.vstack([self.N[-2:-1], self.N[:-1]])  # N_{k−1} (周期的)
        y = self.x @ dd.Cy.T + (dd.Dyu @ ut)[None, :] + self.N @ dd.DyN1.T + Nprev @ dd.DyN0.T
        return y + self.model.op.y[None, :]

    def output(self, name: str) -> np.ndarray:
        return self.outputs()[:, self.model.nlc.output_names.index(name.lower())]

    def crossing(self, name: str, level: float, rising: bool = True) -> float:
        """出力 `name` が `level` を横切る時刻 (0 ≤ t < period)。3 次補間で求める。周期内に 1 回だけあることを仮定する。"""
        y = self.output(name)[:-1] - level
        yy = np.concatenate([y, y[:3]])
        s = np.sign(yy)
        idx = np.nonzero((s[:-1] < 0) & (s[1:] >= 0) if rising else (s[:-1] > 0) & (s[1:] <= 0))[0]
        idx = idx[idx < self.M]
        if len(idx) != 1:
            raise ValueError(f"{name} が {level} を横切る点が {len(idx)} 個ある")
        k = int(idx[0])
        pts = np.array([yy[(k - 1) % self.M], yy[k], yy[k + 1], yy[k + 2]])
        c = np.polyfit(np.arange(-1, 3), pts, 3)
        r = [z.real for z in np.roots(c) if abs(z.imag) < 1e-9 and 0.0 <= z.real <= 1.0]
        frac = r[0] if r else -yy[k] / (yy[k + 1] - yy[k])
        return ((k + frac) * self.h) % self.period

    # ---- 位相感度 ----
    def input_ppv(self, name: str) -> np.ndarray:
        """入力 `name` に対する位相感度 (M,)。区間 k の入力のずれ δu_k に対する時間の進みが Σ_k ppv[k] δu_k h。

        単位は 1/V (時間の進み [s] / (入力 [V] × 時間 [s]))。DC の入力変化 δu では、1 周期あたり Σ ppv h δu 進む。
        """
        dd, j = self.dd, self.model.nlc.input_names.index(name.lower())
        d = dd.d
        a_w = (dd.Bz + dd.Bf0)[:, j]  # 区間の始点の値 → 状態
        b_w = dd.Bf1[:, j]  # 区間の終点の値 → 状態 (FOH のときだけ)
        b_p = dd.Cv @ b_w + dd.Dvu[:, j]  # 区間の終点の値 → 端子電圧の予測値
        a_p = dd.Cv @ a_w
        out = np.empty(self.M)
        for k in range(self.M):
            S = self._S[k]
            A = np.concatenate([a_w + dd.BN1 @ (S @ a_p), S @ a_p])  # ∂z_{k+1}/∂u_k
            km = (k - 1) % self.M
            Sm = self._S[km]
            B = np.concatenate([b_w + dd.BN1 @ (Sm @ b_p), Sm @ b_p])  # ∂z_k/∂u_k (前のステップの終点として)
            out[k] = (self.ppv[k + 1] @ A + self.ppv[k] @ B) / self.h
        return out

    def pushing(self, name: str) -> float:
        """入力 `name` の DC 変化に対する周期の感度 dT/du [s/V] (PPV から)。周波数の感度は −(dT/du)/T²。"""
        return -float(self.input_ppv(name).sum() * self.h)

    # ---- ngspice との突き合わせ ----
    def initial_conditions(self, k: int = 0) -> tuple[dict[str, float], dict[str, float]]:
        """ステップ k の (ノード電圧, インダクタ電流)。ngspice の .ic と L の IC= に使う。"""
        y = self.outputs()[k]
        names = self.model.nlc.output_names
        nodes = {n[3:]: float(y[i]) for i, n in enumerate(names) if n.startswith("#v:")}
        ind = {n[4:]: float(y[i]) for i, n in enumerate(names) if n.startswith("#il:")}
        return nodes, ind

    def spice_deck(self, n_periods: float, tmax: float, options: str = ".options reltol=1e-9 abstol=1e-15 vntol=1e-12 chgtol=1e-20") -> str:
        """周期定常解 (t = 0 の状態) から始める ngspice の過渡解析のデッキ (uic)。"""
        nodes, ind = self.initial_conditions(0)
        src = {el.name: f"DC {format_value(self.u[j])}" for j, el in enumerate(self.circuit.inputs)}
        t_stop = n_periods * self.period
        deck = self.circuit.to_spice(src, f".tran {float(tmax)!r} {float(t_stop)!r} 0 {float(tmax)!r} uic", options=options)
        lines = []
        for ln in deck.splitlines():
            tok = ln.split()
            if tok and tok[0] in ind:
                ln = f"{ln} IC={ind[tok[0]]!r}"
            lines.append(ln)
        ic = ".ic " + " ".join(f"v({n})={v!r}" for n, v in nodes.items())
        lines.insert(len(lines) - 1, ic)
        return "\n".join(lines) + "\n"


# ---- シューティング法 -------------------------------------------------------------------------------------------


def _consistent(dd: DiscreteDK, x: np.ndarray, ut: np.ndarray, v0: np.ndarray) -> DKState:
    """状態 x と一定入力に整合する端子電圧と残差 (電荷の残差がない回路を仮定せず、直前の残差 = 今の残差とする)。"""
    p = dd.Cv @ x + dd.Dvu @ ut
    K = dd.DvN1 + dd.DvN0
    v, N = dd.solve_ports(p[None], v0[None], K=K)
    return DKState(x[None], N, v)


def _run_period(dd: DiscreteDK, M: int, x0, N0, v0, ut, jac: bool) -> _Run:
    nlc = dd.nlc
    d, nN = dd.d, nlc.n_i + nlc.n_q
    w = (dd.Bz + dd.Bf0 + dd.Bf1) @ ut
    pu = dd.Dvu @ ut
    xs, Ns, vs = [x0], [N0], [v0]
    Js = np.empty((M, d + nN, d + nN)) if jac else None
    Ss = np.empty((M, nN, nlc.n_v)) if jac else None
    x, N, v, v_old = x0, N0, v0, v0
    eye = np.eye(nlc.n_v)
    for k in range(M):
        xt = dd.Ad @ x + w + dd.BN0 @ N
        p = dd.Cv @ xt + pu + dd.DvN0 @ N
        vn, Nn = dd.solve_ports(p[None], (2.0 * v - v_old)[None], tol=1e-12)
        vn, Nn = vn[0], Nn[0]
        if jac:
            _, D = dd.model.residual_jac(vn[None])
            D = D[0]
            S = D @ np.linalg.inv(eye - dd.K @ D)  # dN'/dp
            dp_dx, dp_dN = dd.Cv @ dd.Ad, dd.Cv @ dd.BN0 + dd.DvN0
            dNx, dNN = S @ dp_dx, S @ dp_dN
            Js[k, :d, :d] = dd.Ad + dd.BN1 @ dNx
            Js[k, :d, d:] = dd.BN0 + dd.BN1 @ dNN
            Js[k, d:, :d] = dNx
            Js[k, d:, d:] = dNN
            Ss[k] = S
        v_old, v = v, vn
        x = xt + dd.BN1 @ Nn
        N = Nn
        xs.append(x)
        Ns.append(N)
        vs.append(v)
    return _Run(np.array(xs), np.array(Ns), np.array(vs), Js, Ss)


def find_pss(
    circuit: Circuit,
    M: int = 256,
    phase_output: str | None = None,
    u: np.ndarray | dict[str, float] | None = None,
    amp_output: str | None = None,
    amp_guess: float = 2.0,
    initial: dict[str, float] | None = None,
    settle_periods: int = 20,
    tol: float = 1e-11,
    max_iter: int = 40,
    dT_rel: float = 1e-7,
    model: DKModel | None = None,
    start: PSS | None = None,
    log=None,
) -> PSS:
    """発振器の周期定常解をシューティング法で求める。

    - `phase_output`: 位相の条件に使う出力 (その偏差が t = 0 で 0)。既定は最初のインダクタ電流。
    - `u`: 入力 (既定は電源の DC 値)。入力名 → 値の辞書でもよい。
    - `amp_output`, `amp_guess`: 初期値の振幅。不安定モードの出力 `amp_output` (既定はノード電圧の最大のもの) の
      片振幅を `amp_guess` にする。小さすぎると (インバータが飽和しない範囲) Newton 法が発振しない解へ向かい、
      大きすぎるとノードが電源の範囲を外れて接合が深く順方向になる。
    - `initial`: 初期値を物理量で与える (容量の電圧 "#vc:素子" とインダクタの電流 "#il:素子" の、動作点からのずれ)。
      与えない状態は動作点の値。高 Q の共振器 (水晶) は、線形モードの形では振幅を十分に大きくできないので、
      共振器の電流を直接与えるほうが確実 (例: {"#il:lx1": 8e-3})。
    - `model`: DK モデル (既定は `augment_outputs(circuit)` の動作点での線形化)。別の入力での解を同じ座標で比べるときに渡す。
    - `start`: 初期値に使う周期定常解 (入力を少し変えたときなど)。
    """
    if model is None:
        model = NonlinearCircuit(augment_outputs(circuit)).linearize()
    nlc = model.nlc
    uu = nlc.u_dc.copy() if u is None else u
    if isinstance(uu, dict):
        base = nlc.u_dc.copy()
        for k, val in uu.items():
            base[nlc.input_names.index(k.lower())] = val
        uu = base
    uu = np.asarray(uu, dtype=float)
    ut = uu - model.op.u
    if phase_output is None:
        phase_output = next(n for n in nlc.output_names if n.startswith("#il:"))
    jph = nlc.output_names.index(phase_output.lower())

    if start is not None:
        T = start.period
        dd = model.discretize(T / M)
        x0, N0, v0 = start.x[0], start.N[0], start.v[0]
    elif initial is not None:
        lam = np.linalg.eigvals(model.ss.A)
        cand = np.nonzero((lam.real > 0) & (np.abs(lam.imag) > 0))[0]
        T = 2 * math.pi / abs(lam[cand[np.argmax(lam[cand].real)]].imag) if len(cand) else 1.0
        dd = model.discretize(T / M)
        rows = [j for j, nm in enumerate(nlc.output_names) if nm.startswith(("#vc:", "#il:"))]
        target = np.zeros(len(rows))
        for key, val in initial.items():
            target[[nlc.output_names[j] for j in rows].index(key.lower())] = val
        x_lin, *_ = np.linalg.lstsq(dd.Cy[rows], target, rcond=None)
        st = _consistent(dd, x_lin, ut, np.zeros(nlc.n_v))
        x0, N0, v0 = _settle(dd, M, st, ut, settle_periods, jph)
    else:
        # 動作点の線形化の不安定モード (最も成長の速い複素共役対) を初期値にする
        lam, V = np.linalg.eig(model.ss.A)
        cand = np.nonzero((lam.real > 0) & (np.abs(lam.imag) > 0))[0]
        if not len(cand):
            raise ValueError("動作点に発振の芽 (不安定な複素共役の固有値) がない")
        i = cand[np.argmax(lam[cand].real)]
        T = 2 * math.pi / abs(lam[i].imag)
        dd = model.discretize(T / M)
        # 連続時間の状態 → DK の実数の状態。振れの大きさは、指定の出力 (既定はノード電圧のうち最大のもの) の片振幅が
        # amp_guess になるようにする。ノード電圧が電源の範囲を大きく外れると、接合が深く順方向になって計算が壊れる
        s = V[:, i]
        if amp_output is None:
            rows = [j for j, nm in enumerate(nlc.output_names) if nm.startswith("#v:")]
            ref = np.abs(model.ss.C[rows] @ s).max()
        else:
            ref = abs(model.ss.C[nlc.output_names.index(amp_output.lower())] @ s)
        s = s * (amp_guess / max(ref, 1e-30))
        x_lin = _state_from_ss(dd, s.real)
        st = _consistent(dd, x_lin, ut, np.zeros(nlc.n_v))
        x0, N0, v0 = _settle(dd, M, st, ut, settle_periods, jph)

    c_ph = dd.Cy[jph]
    d, nN = dd.d, nlc.n_i + nlc.n_q
    n = d + nN
    it = 0
    for it in range(1, max_iter + 1):
        dd = model.discretize(T / M)
        r = _run_period(dd, M, x0, N0, v0, ut, jac=True)
        z0 = np.concatenate([x0, N0])
        zT = np.concatenate([r.x[-1], r.N[-1]])
        F = np.concatenate([zT - z0, [c_ph @ x0]])
        Phi = np.eye(n)
        for J in r.J:
            Phi = J @ Phi
        # 周期の微分 (中心差分)
        dT = dT_rel * T
        zp = _end_state(model, T + dT, M, x0, N0, v0, ut)
        zm = _end_state(model, T - dT, M, x0, N0, v0, ut)
        dFdT = (zp - zm) / (2 * dT)
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = Phi - np.eye(n)
        A[:n, n] = dFdT
        A[n, :d] = c_ph
        step = np.linalg.solve(A, -F)
        # 減衰つきの Newton 法 (状態の大きな跳びを抑える)
        xn = np.abs(step[:d]).max() / max(np.abs(x0).max(), 1e-30)
        alpha = 1.0 if xn < 0.5 else 0.5 / xn
        x0 = x0 + alpha * step[:d]
        N0 = N0 + alpha * step[d:n]
        T = T + alpha * step[n]
        st = _consistent(model.discretize(T / M), x0, ut, r.v[0])
        v0 = st.v[0]
        err = np.abs(F[:n]).max() / max(np.abs(z0).max(), 1e-30)
        if log:
            log(f"  Newton {it}: |Φ(z)−z|/|z| = {err:.3e}, T = {T:.15e}, α = {alpha:.3f}")
        if alpha == 1.0 and np.abs(step[:n]).max() <= tol * max(np.abs(z0).max(), 1e-30) and abs(step[n]) <= tol * T:
            break
    else:
        raise RuntimeError("周期定常解の Newton 法が収束しない")

    dd = model.discretize(T / M)
    r = _run_period(dd, M, x0, N0, v0, ut, jac=True)
    Phi = np.eye(n)
    for J in r.J:
        Phi = J @ Phi
    lam = np.linalg.eigvals(Phi)
    lam = lam[np.argsort(-np.abs(lam))]
    # 位相感度: 縁取りした Newton 法の系 [[Φ − I, ∂Φ/∂T], [c, 0]] の随伴 (A^T ℓ = e_T) の状態部分 ℓ_z。
    # 1 周期ごとに状態へ δz (ステップ M の位置) が加わると、周期は −ℓ_z·δz だけ変わる (進みが ℓ_z·δz)。
    # 離散化した写像では位相の乗数が厳密には 1 でない (|λ − 1| ~ 1e-7) ので、左固有ベクトルで射影すると
    # 遅い振幅モードとの結合で 1e-3 程度ずれる。随伴なら離散系の周期の感度と厳密に一致し、M → ∞ で PPV に収束する。
    dT = dT_rel * T
    tangent = (_end_state(model, T + dT, M, x0, N0, v0, ut) - _end_state(model, T - dT, M, x0, N0, v0, ut)) / (2 * dT)
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = Phi - np.eye(n)
    A[:n, n] = tangent
    A[n, :d] = c_ph
    e_T = np.zeros(n + 1)
    e_T[n] = 1.0
    w = np.linalg.solve(A.T, e_T)[:n]
    ppv = np.empty((M + 1, n))
    ppv[M] = w
    for k in range(M - 1, -1, -1):
        ppv[k] = ppv[k + 1] @ r.J[k]
    return PSS(circuit, model, dd, uu, T, M, r.x, r.N, r.v, lam, ppv, it, r.S, r.J)


def _settle(dd: DiscreteDK, M: int, st: DKState, ut, periods: int, jph: int):
    """数周期まわして速い状態を落ち着かせ、位相の出力の偏差が負 → 正になる点で止める。"""
    x0, N0, v0 = st.x[0], st.N[0], st.v[0]
    for _ in range(periods):
        r = _run_period(dd, M, x0, N0, v0, ut, jac=False)
        x0, N0, v0 = r.x[-1], r.N[-1], r.v[-1]
    r = _run_period(dd, M, x0, N0, v0, ut, jac=False)
    yph = r.x @ dd.Cy[jph]
    ks = np.nonzero((yph[:-1] < 0) & (yph[1:] >= 0))[0]
    k0 = int(ks[0]) if len(ks) else 0
    return r.x[k0], r.N[k0], r.v[k0]


def _end_state(model: DKModel, T: float, M: int, x0, N0, v0, ut) -> np.ndarray:
    r = _run_period(model.discretize(T / M), M, x0, N0, v0, ut, jac=False)
    return np.concatenate([r.x[-1], r.N[-1]])


def _state_from_ss(dd: DiscreteDK, s: np.ndarray) -> np.ndarray:
    """連続時間の状態空間 (to_state_space の座標) の状態 → DK の実数の状態 (to_real の座標)。"""
    # 変換行列は持っていないので、出力 (augment_outputs で全状態が見える) を介して最小二乗で戻す
    y = dd.model.ss.C @ s
    x, *_ = np.linalg.lstsq(np.vstack([dd.Cy, dd.Cv]), y, rcond=None)
    return x


def crossings(t: np.ndarray, y: np.ndarray, level: float, rising: bool = True) -> np.ndarray:
    """波形 (t, y) が `level` を横切る時刻 (前後 4 点の 3 次補間)。"""
    s = y - level
    idx = np.nonzero((s[:-1] < 0) & (s[1:] >= 0) if rising else (s[:-1] > 0) & (s[1:] <= 0))[0]
    idx = idx[(idx >= 1) & (idx < len(t) - 2)]
    tc = []
    for k in idx:
        tt, yy = t[k - 1 : k + 3], s[k - 1 : k + 3]
        dt = t[k + 1] - t[k]
        c = np.polyfit(tt - t[k], yy, 3)
        roots = [z.real for z in np.roots(c) if abs(z.imag) < 1e-6 * dt and 0.0 <= z.real <= dt]
        tc.append(t[k] + (roots[0] if roots else -yy[1] * dt / (yy[2] - yy[1])))
    return np.array(tc)


def ngspice_periods(deck: str, output: str, level: float | None = None, rising: bool = True) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """ngspice を実行し、出力 `output` (ベクトル名、例 "i(lx1)") が `level` (既定は振れの中央) を横切る時刻と全ベクトルを返す。"""
    vec = spice.run_deck(deck)[-1].vectors
    y = vec[output].real
    lv = 0.5 * (y.max() + y.min()) if level is None else level
    return crossings(vec["time"].real, y, lv, rising), vec
