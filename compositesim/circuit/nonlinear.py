"""非線形回路のコンパイル: DK 法 (離散時間の K 法) と参照シミュレーション。

流れ:
1. `expand_devices`: デバイスの寄生抵抗を内部ノードに展開し、デバイスを「端子電圧 v → 電流 i・電荷 q」の
   非線形関数として切り出す。残りの線形部 (骨格) では、デバイスの電流と電荷電流を隠れた電流源 (入力) にし、
   端子電圧を出力にする。PNP は NPN 換算 (電圧・電流の符号を反転) で扱う。
2. `NonlinearCircuit.dc`: 直流動作点 (MNA の Newton 法。電圧制限、gmin ステップ、電源ステップつき)。
3. `NonlinearCircuit.linearize(op)`: 動作点での小信号コンダクタンス G0 と容量 C0 を線形部に入れ、偏差座標
   (動作点からのずれ) の線形系にする。非線形の残り (残差) だけが入力として残る:
       r(v)   = i(v0 + v) − i0 − G0 v
       q_r(v) = q(v0 + v) − q0 − C0 v
   小信号の振る舞い (AC 解析と同じ) は線形部だけで厳密に表される。
4. `DKModel.discretize(T)`: 線形部は行列指数で厳密に離散化する。入力は ZOH (デジタル、区間内のエッジつき) か
   FOH (アナログ、サンプル間を直線) を選ぶ。残差電流は FOH、残差電荷も FOH (= 区間で一定の電荷電流 Δq_r/T。
   電荷を保存する)。毎サンプル解く方程式は端子電圧の次元 (BJT 1 個なら 2) だけになる:
       v = p + K N(v),   N = [r; q_r]
   p は前の状態と入力から決まる既知の予測値。参照実装 (`DiscreteDK.simulate`) は Newton 法で解く。
   実行時の表現 (R3) では、解 N*(p) を事前に表にする (`dk_table.py`)。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .devices import GMIN, VT, BJTModel, DiodeModel, MOSModel, ParamArrays, bjt_eval, diode_eval, mos_eval, pn_vcrit, pnjlim
from .discretize import DiscreteModal, ModalSystem, _flow_lin
from .mna import CircuitError, Descriptor, StateSpace, build_mna, to_state_space
from .netlist import DEVICE_KINDS, Circuit, Element

FET_STEP_LIMIT = 1.0  # Newton 法で MOSFET の端子電圧を 1 回に動かす上限 [V] (ngspice の fetlim の簡略版)


# ---- デバイスの切り出し ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Port:
    device: str
    name: str  # "vd" / "vbe" / "vbc" / "vgs" / "vds" / "vbs"
    p: str
    n: str
    sign: float


@dataclass(frozen=True)
class Branch:
    device: str
    name: str  # 電流 "id" / "ic" / "ib" / "ids" / "ibd" / "ibs"、電荷 "qd" / "qbe" / "qbc"
    frm: str  # この向き (frm → 素子 → to) に流れる
    to: str
    sign: float


@dataclass
class _Group:
    """同じ種類のデバイスをまとめて評価するための添字。"""

    kind: str
    P: ParamArrays
    ports: np.ndarray  # (スロット数, デバイス数): v の添字
    curs: np.ndarray  # (電流スロット数, デバイス数): i の添字
    chgs: np.ndarray  # (電荷スロット数, デバイス数): q の添字 (無ければ −1)


def expand_devices(circuit: Circuit) -> tuple[Circuit, list[Element], list[Port], list[Branch], list[Branch]]:
    """骨格 (線形部) の回路と、デバイスの端子電圧・電流・電荷の定義を返す。

    骨格の入力は [元の独立電源, デバイス電流, 電荷電流] の順、出力は [元の出力, 端子電圧] の順。
    """
    skel = Circuit(circuit.title + "_skeleton")
    for el in circuit.elements:
        if el.kind not in DEVICE_KINDS:
            skel._add(el.kind, el.name, el.nodes, el.value, el.ref, el.params)
    for o in circuit.outputs:
        skel.outputs.append(o)
    ports: list[Port] = []
    curs: list[Branch] = []
    chgs: list[Branch] = []
    devices = circuit.devices
    for el in devices:
        m = circuit.models[el.ref[0]]
        nm = el.name

        def internal(node, term, r):
            if r == 0.0:
                return node
            ni = f"{nm}#{term}"
            skel.R(f"{nm}#r{term}", node, ni, r)
            return ni

        if isinstance(m, MOSModel):
            s = m.sign
            d, g, so, b = el.nodes
            ports += [Port(nm, "vgs", g, so, s), Port(nm, "vds", d, so, s), Port(nm, "vbs", b, so, s)]
            curs += [Branch(nm, "ids", d, so, s), Branch(nm, "ibd", b, d, s), Branch(nm, "ibs", b, so, s)]
        elif isinstance(m, DiodeModel):
            a = internal(el.nodes[0], "a", m.RS)
            k = el.nodes[1]
            ports.append(Port(nm, "vd", a, k, 1.0))
            curs.append(Branch(nm, "id", a, k, 1.0))
            if m.has_charge:
                chgs.append(Branch(nm, "qd", a, k, 1.0))
        else:
            s = m.sign
            c = internal(el.nodes[0], "c", m.RC)
            b = internal(el.nodes[1], "b", m.RB)
            e = internal(el.nodes[2], "e", m.RE)
            ports += [Port(nm, "vbe", b, e, s), Port(nm, "vbc", b, c, s)]
            curs += [Branch(nm, "ic", c, e, s), Branch(nm, "ib", b, e, s)]
            if m.has_qbe:
                chgs.append(Branch(nm, "qbe", b, e, s))
            if m.has_qbc:
                chgs.append(Branch(nm, "qbc", b, c, s))
    for br in curs + chgs:
        skel.I(f"#{br.device}_{br.name}", br.frm, br.to, 0.0)
    for pt in ports:
        skel.output(f"#{pt.device}_{pt.name}", pt.p, pt.n)
    return skel, devices, ports, curs, chgs


# ---- コンパイル済みの非線形回路 ---------------------------------------------------------------------------------


@dataclass
class OperatingPoint:
    u: np.ndarray  # 入力 (m,)
    x: np.ndarray  # MNA の変数 (骨格の節点電圧 + 枝電流)
    v: np.ndarray  # 端子電圧 (NPN 換算)
    i: np.ndarray
    q: np.ndarray
    y: np.ndarray  # 出力
    iterations: int = 0
    method: str = "newton"

    def node_voltages(self, nlc: NonlinearCircuit) -> dict[str, float]:
        return {name[2:-1]: float(self.x[k]) for k, name in enumerate(nlc.desc.var_names[: nlc.desc.n_nodes])}


class ConvergenceError(RuntimeError):
    pass


class NonlinearCircuit:
    def limit(self, vnew: np.ndarray, vold: np.ndarray) -> np.ndarray:
        """Newton 法の端子電圧の制限。接合は pnjlim、MOSFET は 1 回の変化を FET_STEP_LIMIT までにする。"""
        out = pnjlim(vnew, vold, self.port_vtn, self.port_vcrit)
        if self.port_fet.any():
            step = np.clip(vnew - vold, -FET_STEP_LIMIT, FET_STEP_LIMIT)
            out = np.where(self.port_fet, vold + step, out)
        return out

    def __init__(self, circuit: Circuit, gmin: float = GMIN):
        if not circuit.outputs:
            raise CircuitError("出力がありません (Circuit.output で指定してください)")
        self.circuit = circuit
        self.gmin = gmin
        skel, devices, ports, curs, chgs = expand_devices(circuit)
        self.skeleton, self.devices, self.ports, self.currents, self.charges = skel, devices, ports, curs, chgs
        desc = build_mna(skel)
        self.desc = desc
        m, ni, nq = len(circuit.inputs), len(curs), len(chgs)
        p, nv = len(circuit.outputs), len(ports)
        self.m, self.n_i, self.n_q, self.p, self.n_v = m, ni, nq, p, nv
        si = np.array([b.sign for b in curs])
        sq = np.array([b.sign for b in chgs])
        sv = np.array([pt.sign for pt in ports])
        self.Bu = desc.B[:, :m].copy()
        self.Bi = desc.B[:, m : m + ni] * si[None, :]
        self.Bq = desc.B[:, m + ni :] * sq[None, :]
        self.Cy = desc.Cy[:p].copy()
        self.Nv = desc.Cy[p:] * sv[:, None]
        self.u_dc = desc.u_dc[:m].copy()
        self.input_names = circuit.input_names
        self.output_names = circuit.output_names
        self._build_groups()

    # ---- デバイスの評価 ----
    def _build_groups(self):
        pidx = {(pt.device, pt.name): k for k, pt in enumerate(self.ports)}
        cidx = {(b.device, b.name): k for k, b in enumerate(self.currents)}
        qidx = {(b.device, b.name): k for k, b in enumerate(self.charges)}
        self.groups: list[_Group] = []
        vtn = np.ones(self.n_v)
        isat = np.zeros(self.n_v)
        fet = np.zeros(self.n_v, dtype=bool)
        for kind, cls, pn, cn, qn in (
            ("d", DiodeModel, ["vd"], ["id"], ["qd"]),
            ("q", BJTModel, ["vbe", "vbc"], ["ic", "ib"], ["qbe", "qbc"]),
            ("m", MOSModel, ["vgs", "vds", "vbs"], ["ids", "ibd", "ibs"], []),
        ):
            devs = [el for el in self.devices if isinstance(self.circuit.models[el.ref[0]], cls)]
            if not devs:
                continue
            models = [self.circuit.models[el.ref[0]] for el in devs]
            P = ParamArrays.of(models)
            if kind == "m":
                P.beta = np.array([md.beta(el.param("w"), el.param("l")) for el, md in zip(devs, models)])
            ports = np.array([[pidx[(el.name, n)] for el in devs] for n in pn])
            curs = np.array([[cidx[(el.name, n)] for el in devs] for n in cn])
            chgs = np.array([[qidx.get((el.name, n), -1) for el in devs] for n in qn], dtype=int).reshape(len(qn), len(devs))
            self.groups.append(_Group(kind, P, ports, curs, chgs))
            for el, md in zip(devs, models):
                if kind == "d":
                    k = pidx[(el.name, "vd")]
                    vtn[k], isat[k] = md.N * VT, md.IS
                elif kind == "m":
                    for n in pn:
                        fet[pidx[(el.name, n)]] = True
                else:
                    for n, ncoef in (("vbe", md.NF), ("vbc", md.NR)):
                        k = pidx[(el.name, n)]
                        vtn[k], isat[k] = ncoef * VT, md.IS
        self.port_vtn = vtn
        self.port_vcrit = np.where(fet, np.inf, pn_vcrit(isat, vtn))
        self.port_fet = fet
        self.n_slots = max((g.ports.shape[0] for g in self.groups), default=0)

    def eval(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """端子電圧 v (..., n_v) → (電流 i (..., n_i), 電荷 q (..., n_q))。複素数可 (complex-step 用)。"""
        lead = v.shape[:-1]
        i = np.zeros(lead + (self.n_i,), dtype=v.dtype)
        q = np.zeros(lead + (self.n_q,), dtype=v.dtype)
        for g in self.groups:
            if g.kind == "d":
                outs_i = diode_eval(v[..., g.ports[0]], g.P, self.gmin)
                i[..., g.curs[0]] = outs_i[0]
                outs_q = (outs_i[1],)
            elif g.kind == "m":
                outs = mos_eval(v[..., g.ports[0]], v[..., g.ports[1]], v[..., g.ports[2]], g.P, self.gmin)
                for slot, val in enumerate(outs):
                    i[..., g.curs[slot]] = val
                outs_q = ()
            else:
                ic, ib, qbe, qbc = bjt_eval(v[..., g.ports[0]], v[..., g.ports[1]], g.P, self.gmin)
                i[..., g.curs[0]] = ic
                i[..., g.curs[1]] = ib
                outs_q = (qbe, qbc)
            for slot, val in enumerate(outs_q):
                sel = g.chgs[slot] >= 0
                if sel.any():
                    q[..., g.chgs[slot][sel]] = val[..., sel]
        return i, q

    def eval_jac(self, v: np.ndarray, h: float = 1e-30) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(i, q, di/dv, dq/dv)。導関数は complex-step で機械精度。形 (..., n_i, n_v) など。"""
        v = np.asarray(v, dtype=float)
        lead = v.shape[:-1]
        di = np.zeros(lead + (self.n_i, self.n_v))
        dq = np.zeros(lead + (self.n_q, self.n_v))
        i = q = None
        for slot in range(max(self.n_slots, 1)):
            vc = v.astype(complex)
            for g in self.groups:
                if slot < g.ports.shape[0]:
                    vc[..., g.ports[slot]] += 1j * h
            ic, qc = self.eval(vc)
            if i is None:
                i, q = ic.real, qc.real
            for g in self.groups:
                if slot >= g.ports.shape[0]:
                    continue
                col = g.ports[slot]
                for row in g.curs:
                    di[..., row, col] = ic.imag[..., row] / h
                for row in g.chgs:
                    sel = row >= 0
                    if sel.any():
                        dq[..., row[sel], col[sel]] = qc.imag[..., row[sel]] / h
        if i is None:
            i, q = np.zeros(lead + (self.n_i,)), np.zeros(lead + (self.n_q,))
        return i, q, di, dq

    # ---- 直流動作点 ----
    def dc(self, u: np.ndarray | None = None, x0: np.ndarray | None = None) -> OperatingPoint:
        """直流動作点。まず Newton 法、失敗したら gmin ステップ、さらに電源ステップを試す。"""
        u = self.u_dc if u is None else np.asarray(u, dtype=float)
        n = self.desc.G.shape[0]
        x0 = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float)
        try:
            x, it = self._newton_dc(x0, u, 0.0)
            method = "newton"
        except ConvergenceError:
            try:
                x, it = x0, 0
                for gs in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 0.0]:
                    x, k = self._newton_dc(x, u, gs)
                    it += k
                method = "gmin-stepping"
            except ConvergenceError:
                x, it = np.zeros(n), 0
                for sc in np.linspace(0.05, 1.0, 20):
                    x, k = self._newton_dc(x, u * sc, 1e-12 if sc < 1.0 else 0.0)
                    it += k
                x, k = self._newton_dc(x, u, 0.0)
                method = "source-stepping"
        v = self.Nv @ x
        i, q = self.eval(v)
        return OperatingPoint(u.copy(), x, v, i, q, self.Cy @ x, it, method)

    def _newton_dc(self, x, u, gshunt, max_iter=200):
        G, nn = self.desc.G, self.desc.n_nodes
        shunt = np.zeros(G.shape[0])
        shunt[:nn] = gshunt
        rhs = self.Bu @ u
        x = x.copy()
        for it in range(1, max_iter + 1):
            v = self.Nv @ x
            i, _, di, _ = self.eval_jac(v)
            F = G @ x + shunt * x - rhs - self.Bi @ i
            J = G + np.diag(shunt) - self.Bi @ di @ self.Nv
            try:
                dx = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError as e:
                raise ConvergenceError(str(e)) from None
            if not np.all(np.isfinite(dx)):
                raise ConvergenceError("発散")
            vnew = v + self.Nv @ dx
            vlim = self.limit(vnew, v)
            alpha = 1.0
            moved = np.abs(vnew - v) > 0
            lim = moved & (vlim != vnew)
            if lim.any():
                alpha = float(np.clip(((vlim - v)[lim] / (vnew - v)[lim]).min(), 1e-3, 1.0))
            x = x + alpha * dx
            if alpha == 1.0 and np.abs(dx).max() <= 1e-12 * max(1.0, np.abs(x).max()):
                return x, it
        raise ConvergenceError("直流動作点が収束しません")

    # ---- 線形化 ----
    def linearize(self, op: OperatingPoint | None = None, c_min: float = 1e-18) -> DKModel:
        """動作点で線形化した線形部 (偏差座標) と、非線形の残差からなる DK モデル。"""
        op = op or self.dc()
        _, _, G0, C0 = self.eval_jac(op.v)
        # 電荷の線形部は、その電荷の枝と同じ端子電圧への微分だけにする (qbe ↔ vbe など)。
        # 交差項 (例: qbe の vbc 依存) は残差に回す。どう分けても全体は厳密で、こうすると容量の向きが電荷の枝に収まる。
        own = {"qd": "vd", "qbe": "vbe", "qbc": "vbc"}
        pidx = {(pt.device, pt.name): j for j, pt in enumerate(self.ports)}
        mask = np.zeros_like(C0)
        for k, b in enumerate(self.charges):
            mask[k, pidx[(b.device, own[b.name])]] = 1.0
        C0x = C0 * (1.0 - mask)
        C0 = C0 * mask
        d = self.desc
        E = d.E - self.Bq @ C0 @ self.Nv
        G = d.G - self.Bi @ G0 @ self.Nv
        # 線形化した電荷の向き (容量のある枝) を微分変数の部分空間に加える
        nn = d.n_nodes
        extra = [-self.Bq[:nn, k] for k in range(self.n_q) if np.abs(C0[k]).max() > c_min]
        Ac = np.hstack([d.cap_incidence] + [e[:, None] for e in extra]) if extra else d.cap_incidence
        B = np.hstack([self.Bu, self.Bi, self.Bq])
        Cy = np.vstack([self.Cy, self.Nv])
        names_in = self.input_names + [f"r:{b.device}.{b.name}" for b in self.currents] + [f"qdot:{b.device}.{b.name}" for b in self.charges]
        names_out = self.output_names + [f"v:{pt.device}.{pt.name}" for pt in self.ports]
        u_all = np.concatenate([op.u, np.zeros(self.n_i + self.n_q)])
        desc = Descriptor(E, G, B, Cy, nn, d.var_names, Ac, d.inductor_vars, names_in, names_out, u_all)
        ss = to_state_space(desc)
        return DKModel(self, op, G0, C0, ss, C0x)


# ---- 偏差座標の DK モデル (連続時間) ----------------------------------------------------------------------------


@dataclass
class DKModel:
    nlc: NonlinearCircuit
    op: OperatingPoint
    G0: np.ndarray  # (n_i, n_v)
    C0: np.ndarray  # (n_q, n_v)
    ss: StateSpace  # 入力 [u (m), r (n_i), q̇ (n_q)]、出力 [y (p), v (n_v)]。いずれも動作点からの偏差
    C0x: np.ndarray  # 電荷の交差項 (線形部に入れず残差に回した分)。小信号では q̇_r = jω C0x v

    @property
    def n_N(self) -> int:
        return self.nlc.n_i + self.nlc.n_q

    def residual(self, v: np.ndarray) -> np.ndarray:
        """偏差の端子電圧 v (..., n_v) → N = [r; q_r] (..., n_i + n_q)。"""
        i, q = self.nlc.eval(self.op.v + v)
        return np.concatenate([i - self.op.i - v @ self.G0.T, q - self.op.q - v @ self.C0.T], axis=-1)

    def residual_jac(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i, q, di, dq = self.nlc.eval_jac(self.op.v + v)
        N = np.concatenate([i - self.op.i - v @ self.G0.T, q - self.op.q - v @ self.C0.T], axis=-1)
        dN = np.concatenate([di - self.G0, dq - self.C0], axis=-2)
        return N, dN

    def freq_response(self, f: np.ndarray) -> np.ndarray:
        """動作点での小信号の周波数応答 (入力 u → 出力 y)。ngspice の .ac と同じもの。形 (len(f), p, m)。

        線形部の応答に、残差に回した電荷の交差項 (q̇_r = jω C0x v) の帰還を加える。
        """
        nlc = self.nlc
        m, p, ni, nv = nlc.m, nlc.p, nlc.n_i, nlc.n_v
        f = np.atleast_1d(np.asarray(f, dtype=float))
        H = self.ss.freq_response(f)
        out = np.empty((len(f), p, m), complex)
        for k, fk in enumerate(f):
            Hyu, Hyq = H[k, :p, :m], H[k, :p, m + ni :]
            Hvu, Hvq = H[k, p:, :m], H[k, p:, m + ni :]
            S = 2j * np.pi * fk * self.C0x
            v = np.linalg.solve(np.eye(nv) - Hvq @ S, Hvu)
            out[k] = Hyu + Hyq @ S @ v
        return out

    def discretize(self, T: float, hold: dict[str, str] | None = None, oversample: int = 1) -> DiscreteDK:
        return DiscreteDK.build(self, T, hold or {}, oversample)


@dataclass
class ExtDrive:
    """外から与える駆動。いずれも形 (B, ·, Nf) または (·, Nf) (Nf は内部の刻みの数)。

    - w: 状態への駆動 (区間 [t_k, t_{k+1}) の分、x_{k+1} に足す)
    - pu: 端子電圧への直達 (t_{k+1} の値)
    - yu: 出力への直達 (t_k の値)
    """

    w: np.ndarray
    pu: np.ndarray
    yu: np.ndarray

    def part(self, name: str, Nf: int, B: int) -> np.ndarray:
        a = np.asarray(getattr(self, name), dtype=float)
        if a.ndim == 2:
            a = a[None]
        if a.shape[-1] != Nf:
            raise ValueError(f"ExtDrive.{name} の長さ {a.shape[-1]} が内部の刻みの数 {Nf} と違います")
        return np.broadcast_to(a.transpose(2, 0, 1), (Nf, B, a.shape[1]))

    def __add__(self, other: ExtDrive) -> ExtDrive:
        return ExtDrive(self.w + other.w, self.pu + other.pu, self.yu + other.yu)


@dataclass
class FineDrive:
    """入力 1 つを細かい点で与えるときの駆動の重み (`DiscreteDK.fine_drive_weights`)。

    区間 [t_{k−1}, t_k] の駆動 Δ_k (区間の終わりの番号で呼ぶ) と、格子点の値 e_k (偏差) の 2 つで、
    その入力が DK の漸化式に与える影響がすべて決まる。非線形ブロックの表は、この 2 つを出力として持つ。
    """

    W: np.ndarray  # (M+1, d) 区間内の点 i の値 (偏差) → 状態への駆動
    dv: np.ndarray  # (n_v,) 端子電圧への直達
    dy: np.ndarray  # (p,) 出力への直達
    u_op: float  # 動作点での入力の値 (偏差の基準)

    @property
    def M(self) -> int:
        return self.W.shape[0] - 1

    def intervals(self, uf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """細かい点の値 uf (…, L·M) (絶対値、点 i の時刻は i·T/M) → (Δ (…, d, L), e (…, L))。

        Δ_k は区間 [t_{k−1}, t_k] の駆動 (Δ_0 は 0)。e_k は t_k の値の偏差。
        """
        uf = np.asarray(uf, dtype=float) - self.u_op
        M = self.M
        L = uf.shape[-1] // M
        if uf.shape[-1] != L * M:
            raise ValueError("uf の長さは L·M")
        idx = (np.arange(L - 1)[:, None] * M + np.arange(M + 1)[None, :]) if L > 1 else np.zeros((0, M + 1), int)
        D = np.einsum("...ni,id->...dn", uf[..., idx], self.W)
        D = np.concatenate([np.zeros(D.shape[:-1] + (1,)), D], axis=-1)
        return D, uf[..., ::M]

    def ext(self, delta: np.ndarray, e: np.ndarray) -> ExtDrive:
        """(Δ (…, d, N+1), e (…, N+1)) → N サンプル分の `ExtDrive` (ステップ k は区間 [t_k, t_{k+1}])。"""
        delta, e = np.asarray(delta, dtype=float), np.asarray(e, dtype=float)
        w = delta[..., 1:]
        pu = self.dv[:, None] * e[..., None, 1:]
        yu = self.dy[:, None] * e[..., None, :-1]
        return ExtDrive(w, pu, yu)


@dataclass
class DKState:
    x: np.ndarray  # (B, d) 実数の状態 (偏差)
    N: np.ndarray  # (B, n_N) 直前のサンプルの残差
    v: np.ndarray  # (B, n_v) 直前のサンプルの端子電圧 (偏差。Newton の初期値)


@dataclass
class DiscreteDK:
    """離散時間の DK 系 (実数の状態空間、偏差座標)。

    x_{k+1} = Ad x_k + Bz ũ_k + Bf0 ũ_k + Bf1 ũ_{k+1} + BN0 N_k + BN1 N_{k+1}
    v_{k+1} = Cv x_{k+1} + Dvu ũ(t_{k+1}) + DvN1 N_{k+1} + DvN0 N_k   → v = p + K N(v)
    y_k     = Cy x_k + Dyu ũ(t_k) + DyN1 N_k + DyN0 N_{k−1}
    """

    model: DKModel
    T: float  # 出力の格子 (オーバーサンプリング前)
    M: int  # オーバーサンプリング倍率 (内部の刻みは T/M)
    foh: np.ndarray  # (m,) bool: FOH の入力
    Ad: np.ndarray
    Bz: np.ndarray
    Bf0: np.ndarray
    Bf1: np.ndarray
    BN0: np.ndarray
    BN1: np.ndarray
    Cy: np.ndarray
    Dyu: np.ndarray
    DyN0: np.ndarray
    DyN1: np.ndarray
    Cv: np.ndarray
    Dvu: np.ndarray
    DvN0: np.ndarray
    DvN1: np.ndarray
    K: np.ndarray
    lam: np.ndarray  # 実数状態ごとの離散時間の固有値の絶対値 (遅いモードの判定に使う)
    _dm: DiscreteModal = field(repr=False)

    @classmethod
    def build(cls, model: DKModel, T: float, hold: dict[str, str], M: int) -> DiscreteDK:
        nlc = model.nlc
        m, ni, nq, p = nlc.m, nlc.n_i, nlc.n_q, nlc.p
        foh = np.array([hold.get(name, "zoh").lower() == "foh" for name in nlc.input_names], dtype=bool)
        bad = set(hold) - set(nlc.input_names)
        if bad:
            raise ValueError(f"入力がありません: {sorted(bad)}")
        ms = ModalSystem.from_state_space(model.ss, drop_tol=0.0)
        Ts = T / M
        d, mall = ms.b.shape
        Phi = np.zeros((d, d), complex)
        G1 = np.zeros((d, mall), complex)
        G2 = np.zeros((d, mall), complex)
        for s, k in ms.blocks:
            P, g1, g2 = _flow_lin(ms.Am[s : s + k, s : s + k], ms.b[s : s + k], np.array([Ts]))
            Phi[s : s + k, s : s + k], G1[s : s + k], G2[s : s + k] = P[0], g1[0], g2[0]
        F0, F1 = G1 - G2 / Ts, G2 / Ts  # 1 次ホールド: 区間の始点と終点の値への係数
        cu, cr, cq = slice(0, m), slice(m, m + ni), slice(m + ni, m + ni + nq)
        zu = np.where(foh[None, :], 0.0, G1[:, cu])
        f0u = np.where(foh[None, :], F0[:, cu], 0.0)
        f1u = np.where(foh[None, :], F1[:, cu], 0.0)
        stack = [zu, f0u, f1u, F0[:, cr], F1[:, cr], G1[:, cq]]
        widths = [m, m, m, ni, ni, nq]
        dm = DiscreteModal(Ts, Phi, np.hstack(stack), ms)
        Ad, Bs, C, D = dm.to_real()
        parts = np.split(Bs, np.cumsum(widths)[:-1], axis=1)
        Bz, Bf0, Bf1, Br0, Br1, Bq = parts
        Cy, Cv = C[:p], C[p:]
        Dyu, Dyr, Dyq = D[:p, cu], D[:p, cr], D[:p, cq]
        Dvu, Dvr, Dvq = D[p:, cu], D[p:, cr], D[p:, cq]
        z = lambda a, b: np.zeros((a, b))  # noqa: E731
        BN0 = np.hstack([Br0, -Bq / Ts])
        BN1 = np.hstack([Br1, Bq / Ts])
        DyN1 = np.hstack([Dyr, Dyq / Ts])
        DyN0 = np.hstack([z(p, ni), -Dyq / Ts])
        DvN1 = np.hstack([Dvr, Dvq / Ts])
        DvN0 = np.hstack([z(nlc.n_v, ni), -Dvq / Ts])
        K = Cv @ BN1 + DvN1
        lam = np.abs(np.linalg.eigvals(Ad)) if Ad.size else np.zeros(0)
        return cls(model, T, M, foh, Ad, Bz, Bf0, Bf1, BN0, BN1, Cy, Dyu, DyN0, DyN1, Cv, Dvu, DvN0, DvN1, K, lam, dm)

    # ---- 寸法 ----
    @property
    def d(self) -> int:
        return self.Ad.shape[0]

    @property
    def nlc(self) -> NonlinearCircuit:
        return self.model.nlc

    def state_rates(self) -> np.ndarray:
        """実数状態ごとの |a| (1 サンプルでの減衰率)。`to_real` と同じ並び。遅い状態と速い状態の分割に使う。"""
        dm, out = self._dm, []
        for s, k in dm.blocks:
            a = np.abs(np.diag(dm.Phi)[s : s + k])
            out += list(a) if dm._block_is_real(s, k) else list(a) * 2
        return np.array(out)

    def quasi_static(self, u: np.ndarray, fast: np.ndarray) -> np.ndarray:
        """遅い状態を動作点に止めたまま、速い状態だけが定常になったときの出力 (バッチ)。u: (B, m) → y: (B, p)。

        結合容量のような遅いモードを持つ回路の「中域での静特性」(R2 の静的非線形) を求めるのに使う。
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        ut = u - self.model.op.u[None, :]
        F = np.nonzero(fast)[0]
        Ainv = np.linalg.inv(np.eye(len(F)) - self.Ad[np.ix_(F, F)])
        Gu = (self.Bz + self.Bf0 + self.Bf1)[F]
        GN = (self.BN0 + self.BN1)[F]
        Hvu = self.Cv[:, F] @ Ainv @ Gu + self.Dvu
        HvN = self.Cv[:, F] @ Ainv @ GN + self.DvN0 + self.DvN1
        Hyu = self.Cy[:, F] @ Ainv @ Gu + self.Dyu
        HyN = self.Cy[:, F] @ Ainv @ GN + self.DyN0 + self.DyN1
        p = ut @ Hvu.T
        v = np.zeros_like(p)
        for a in np.linspace(0.0, 1.0, 9)[1:]:  # 動作点からの継続法
            v, N = self.solve_ports(a * p, v, K=HvN)
        return self.model.op.y[None, :] + ut @ Hyu.T + N @ HyN.T

    # ---- 初期状態 ----
    def initial_state(self, u: np.ndarray | None = None, batch: int = 1) -> DKState:
        """一定入力 u (既定は電源の DC 値) での定常状態。"""
        nlc, op = self.nlc, self.model.op
        u = nlc.u_dc if u is None else np.asarray(u, dtype=float)
        opu = op if np.array_equal(u, op.u) else nlc.dc(u, x0=op.x)
        v = opu.v - op.v
        N = self.model.residual(v)
        r = N[: nlc.n_i]
        u_all = np.concatenate([u - op.u, r, np.zeros(nlc.n_q)])
        z = self._dm.cont.steady_state(u_all)
        x = self._dm.state_to_real(z)
        rep = lambda a: np.repeat(a[None, :], batch, axis=0)  # noqa: E731
        return DKState(rep(x), rep(N), rep(v))

    # ---- 入力の前処理 ----
    def _fine_inputs(self, u: np.ndarray, tau: np.ndarray | None, u_prev: np.ndarray):
        """入力を内部の刻み (T/M) に直す。返り値: (ũ (B, m, Nf), tau (B, m, Nf) or None, ũ_prev (B, m))。"""
        B, m, N = u.shape
        M = self.M
        uop = self.model.op.u[None, :, None]
        prev = np.concatenate([u_prev[:, :, None], u[:, :, :-1]], axis=2)
        if M == 1:
            return u - uop, tau, u_prev - uop[:, :, 0]
        uf = np.repeat(u, M, axis=2)
        tf = None
        nxt = np.concatenate([u[:, :, 1:], u[:, :, -1:]], axis=2)
        frac = (np.arange(M) / M)[None, None, None, :]
        lin = (u[..., None] + (nxt - u)[..., None] * frac).reshape(B, m, N * M)
        uf = np.where(self.foh[None, :, None], lin, uf)
        if tau is not None:
            tf = np.zeros((B, m, N * M))
            for j in np.nonzero(~self.foh)[0]:
                for b, k in zip(*np.nonzero(tau[:, j] > 0)):
                    pos = tau[b, j, k] * M
                    js = int(np.floor(pos))
                    fr = pos - js
                    uf[b, j, k * M : k * M + js] = prev[b, j, k]
                    if fr > 0:
                        tf[b, j, k * M + js] = fr
        return uf - uop, tf, u_prev - uop[:, :, 0]

    def _drives(self, ut: np.ndarray, tau: np.ndarray | None, up: np.ndarray):
        """状態への駆動 w_k、端子電圧の入力項 (t_{k+1})、出力の入力項 (t_k)。形 (Nf, B, ·)。"""
        B, m, N = ut.shape
        nxt = np.concatenate([ut[:, :, 1:], ut[:, :, -1:]], axis=2)
        prev = np.concatenate([up[:, :, None], ut[:, :, :-1]], axis=2)
        at = ut.copy()
        if tau is not None:
            at = np.where((tau > 0) & ~self.foh[None, :, None], prev, ut)
        w = np.einsum("dm,bmk->kbd", self.Bz + self.Bf0, ut) + np.einsum("dm,bmk->kbd", self.Bf1, nxt)
        if tau is not None:
            for j in np.nonzero(~self.foh)[0]:
                bs, ks = np.nonzero(tau[:, j] > 0)
                if len(ks):
                    g = self._dm.state_to_real(self._dm.edge_weight(tau[bs, j, ks], j))  # (d, n)
                    w[ks, bs] += (g * (prev[bs, j, ks] - ut[bs, j, ks])[None, :]).T
        at_next = np.concatenate([at[:, :, 1:], at[:, :, -1:]], axis=2)
        pu = np.einsum("vm,bmk->kbv", self.Dvu, at_next)
        yu = np.einsum("pm,bmk->kbp", self.Dyu, at)
        return w, pu, yu

    def second_edge_ext(self, u: np.ndarray, tau: np.ndarray, tau2: np.ndarray, mid: np.ndarray) -> ExtDrive:
        """区間内の 2 つ目のエッジ (tau2 > 0 で prev → mid (位置 tau) → u (位置 tau2)) の分の駆動 (M = 1 のみ)。

        `simulate` (と `simulate_table`) は 1 つのエッジ (prev → u、位置 tau) として計算するので、その差を `ext` で足す。
        端子電圧と出力の直達 (格子点の値) は変わらない (区間の最初の値はエッジの前の値)。u などは (m, N) の絶対値。
        """
        if self.M != 1:
            raise NotImplementedError("区間内の 2 つ目のエッジは M = 1 だけ")
        u = np.atleast_2d(np.asarray(u, dtype=float))
        N = u.shape[1]
        w = self._dm.state_to_real(self._dm.second_edge_drive(u, tau, tau2, mid))
        return ExtDrive(np.asarray(w, dtype=float).reshape(self.d, N), np.zeros((self.nlc.n_v, N)), np.zeros((self.nlc.p, N)))

    def fine_drive_weights(self, j: int, M: int) -> FineDrive:
        """入力 j を、内部の刻みの区間ごとに M 等分した点の値 (その間は直線) で与えるときの、駆動の重み。

        別のブロック (非線形の変調器など) の出力が入力 j につながるとき、その波形を区間内の細かい点で渡すと、
        状態への駆動 w を (細かい点の間の直線近似を除いて) 厳密に計算できる。`FineDrive.ext` で `ExtDrive` にする。
        """
        cont = self._dm.cont
        h = self.T / self.M / M
        W = np.zeros((M + 1, cont.n_modes), complex)
        for s, k in cont.blocks:
            P, g1, g2 = _flow_lin(cont.Am[s : s + k, s : s + k], cont.b[s : s + k, j : j + 1], np.array([h]))
            P, F0, F1 = P[0], (g1[0] - g2[0] / h)[:, 0], (g2[0] / h)[:, 0]
            Pk = [np.eye(k)]
            for _ in range(M):
                Pk.append(P @ Pk[-1])
            for i in range(M + 1):
                acc = np.zeros(k, complex)
                if i < M:
                    acc += Pk[M - 1 - i] @ F0
                if i > 0:
                    acc += Pk[M - i] @ F1
                W[i, s : s + k] = acc
        Wr = np.array([self._dm.state_to_real(W[i]) for i in range(M + 1)])
        return FineDrive(Wr, self.Dvu[:, j].copy(), self.Dyu[:, j].copy(), float(self.model.op.u[j]))

    # ---- 毎サンプルの非線形方程式 ----
    def solve_ports(self, p: np.ndarray, v0: np.ndarray, tol: float = 1e-9, max_iter: int = 100, K: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """v = p + K N(v) を Newton 法で解く (バッチ)。p, v0: (B, n_v)。電圧は SPICE と同じく接合ごとに制限する。
        K の既定は self.K (1 サンプルの離散化の式)。

        返り値は (v, N(v))。N は最後の反復の値を 1 次で補正したもの (誤差は最後の更新量の 2 乗)。
        Newton 法は 2 次収束なので、更新量が tol を下回った時点の誤差は tol² 程度になる。
        """
        nlc, op = self.nlc, self.model.op
        K = self.K if K is None else K
        v = v0.copy()
        eye = np.eye(nlc.n_v)
        for _ in range(max_iter):
            N, dN = self.model.residual_jac(v)
            F = v - p - N @ K.T
            J = eye[None] - K[None] @ dN
            dv = -np.linalg.solve(J, F[..., None])[..., 0]
            va = op.v + v
            vn = nlc.limit(va + dv, va)
            dv = vn - va
            v = v + dv
            if np.abs(dv).max() <= tol * (1.0 + np.abs(v).max()):
                return v, N + np.einsum("bnv,bv->bn", dN, dv)
        raise ConvergenceError("DK の非線形方程式が収束しません")

    # ---- 参照シミュレーション ----
    def simulate(
        self,
        u: np.ndarray,
        tau: np.ndarray | None = None,
        u_prev: np.ndarray | None = None,
        state: DKState | None = None,
        return_ports: bool = False,
        fine: bool = False,
        ext: ExtDrive | None = None,
    ):
        """逐次の参照シミュレーション (float64、毎サンプル Newton 法)。

        u: (m, N) または (B, m, N) の入力の絶対値。返り値は (y (p, N) または (B, p, N)、終端の状態)。
        `return_ports=True` なら、各サンプルの端子電圧の偏差 v と予測値 p も返す (表の範囲を決めるのに使う)。
        `fine=True` なら、y を内部の刻み (T/M) ごとに返す (形 (…, p, N·M))。
        `ext`: 外から与える駆動 (`ExtDrive`)。内部の刻みごとの値を、入力から計算した駆動に足す。
        """
        u = np.asarray(u, dtype=float)
        single = u.ndim == 2
        if single:
            u = u[None]
            tau = None if tau is None else np.asarray(tau, dtype=float)[None]
        B, m, N = u.shape
        up = self.nlc.u_dc if u_prev is None else np.asarray(u_prev, dtype=float)
        up = np.broadcast_to(up, (B, m)).copy()
        if state is None:
            st0 = self.initial_state(up[0], batch=1)
            state = DKState(np.repeat(st0.x, B, 0), np.repeat(st0.N, B, 0), np.repeat(st0.v, B, 0))
        ut, tf, upt = self._fine_inputs(u, tau, up)
        w, pu, yu = self._drives(ut, tf, upt)
        Nf = ut.shape[2]
        if ext is not None:
            w, pu, yu = w + ext.part("w", Nf, B), pu + ext.part("pu", Nf, B), yu + ext.part("yu", Nf, B)
        x, Nk, v = state.x.copy(), state.N.copy(), state.v.copy()
        Nprev = Nk.copy()
        v_old = v.copy()
        every = 1 if fine else self.M
        y = np.empty((Nf // every, B, self.nlc.p))
        vs = np.empty((Nf, B, self.nlc.n_v)) if return_ports else None
        ps = np.empty((Nf, B, self.nlc.n_v)) if return_ports else None
        for k in range(Nf):
            if k % every == 0:
                y[k // every] = x @ self.Cy.T + yu[k] + Nk @ self.DyN1.T + Nprev @ self.DyN0.T
            xt = x @ self.Ad.T + w[k] + Nk @ self.BN0.T
            p = xt @ self.Cv.T + pu[k] + Nk @ self.DvN0.T
            v_new, Nn = self.solve_ports(p, 2.0 * v - v_old)  # 初期値は直線外挿
            v_old, v = v, v_new
            x = xt + Nn @ self.BN1.T
            Nprev, Nk = Nk, Nn
            if return_ports:
                vs[k], ps[k] = v, p
        y = y.transpose(1, 2, 0) + self.model.op.y[None, :, None]
        st = DKState(x, Nk, v)
        if single:
            y = y[0]
        if return_ports:
            return y, st, vs, ps
        return y, st
