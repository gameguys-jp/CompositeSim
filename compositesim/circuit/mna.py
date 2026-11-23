"""修正節点解析 (MNA) と、記述子形から状態空間への縮約。

MNA の記述子形:   E x' + G x = B u,   y = Cy x
  x = [接地以外のノード電圧, 枝電流 (V / L / E / H / オペアンプ出力)]
状態空間:          x_s' = A x_s + B u,  y = C x_s + D u

縮約は構造的に行う。容量の接続行列 A_C (ノード × 容量) の列空間を微分変数の向きに選ぶと、
E の値の大小 (pF〜数百 µF) に関係なく、ランクと部分空間が整数行列から正確に決まる。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .netlist import Circuit

BRANCH_KINDS = ("v", "l", "e", "h", "opamp")


class CircuitError(ValueError):
    pass


@dataclass
class Descriptor:
    E: np.ndarray
    G: np.ndarray
    B: np.ndarray
    Cy: np.ndarray
    n_nodes: int
    var_names: list[str]
    cap_incidence: np.ndarray  # (n_nodes, n_caps)
    inductor_vars: list[int]
    input_names: list[str]
    output_names: list[str]
    u_dc: np.ndarray

    def freq_response(self, f: np.ndarray) -> np.ndarray:
        """H(j2πf) = Cy (G + jωE)^-1 B。形は (len(f), 出力数, 入力数)。"""
        f = np.atleast_1d(np.asarray(f, dtype=float))
        out = np.empty((len(f), self.Cy.shape[0], self.B.shape[1]), dtype=complex)
        for i, fi in enumerate(f):
            out[i] = self.Cy @ np.linalg.solve(self.G + 2j * np.pi * fi * self.E, self.B)
        return out


@dataclass
class StateSpace:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    input_names: list[str] = field(default_factory=list)
    output_names: list[str] = field(default_factory=list)
    u_dc: np.ndarray | None = None

    @property
    def n_states(self) -> int:
        return self.A.shape[0]

    def freq_response(self, f: np.ndarray) -> np.ndarray:
        f = np.atleast_1d(np.asarray(f, dtype=float))
        n = self.n_states
        out = np.empty((len(f), self.C.shape[0], self.B.shape[1]), dtype=complex)
        for i, fi in enumerate(f):
            out[i] = self.C @ np.linalg.solve(2j * np.pi * fi * np.eye(n) - self.A, self.B) + self.D if n else self.D
        return out

    def steady_state(self, u: np.ndarray) -> np.ndarray:
        """一定入力 u での平衡状態 (A x + B u = 0)。A が特異なら最小ノルム解。"""
        if self.n_states == 0:
            return np.zeros(0)
        rhs = -self.B @ np.asarray(u, dtype=float)
        return np.linalg.lstsq(self.A, rhs, rcond=None)[0]

    def then(self, other: StateSpace) -> StateSpace:
        """直列接続 (self の出力 → other の入力、順番どおり)。連続時間のまま 1 つの系にまとめる。"""
        if self.C.shape[0] != other.B.shape[1]:
            raise ValueError("出力数と入力数が一致しません")
        n1, n2 = self.n_states, other.n_states
        A = np.block([[self.A, np.zeros((n1, n2))], [other.B @ self.C, other.A]])
        B = np.vstack([self.B, other.B @ self.D])
        C = np.hstack([other.D @ self.C, other.C])
        D = other.D @ self.D
        return StateSpace(A, B, C, D, list(self.input_names), list(other.output_names), self.u_dc)


def build_mna(circuit: Circuit) -> Descriptor:
    nodes = circuit.nodes
    node_idx = {n: i for i, n in enumerate(nodes)}
    nn = len(nodes)
    branch_elems = [el for el in circuit.elements if el.kind in BRANCH_KINDS]
    br_idx = {el.name: nn + k for k, el in enumerate(branch_elems)}
    n = nn + len(branch_elems)
    inputs = circuit.inputs
    in_idx = {el.name: k for k, el in enumerate(inputs)}

    E = np.zeros((n, n))
    G = np.zeros((n, n))
    B = np.zeros((n, len(inputs)))
    caps = [el for el in circuit.elements if el.kind == "c"]
    Ac = np.zeros((nn, len(caps)))

    def ix(node):
        return None if node == "0" else node_idx[node]

    def add(M, r, c, v):
        if r is not None and c is not None:
            M[r, c] += v

    def stamp2(M, a, b, v):  # 2 端子素子 (コンダクタンス・容量) の対称スタンプ
        add(M, a, a, v)
        add(M, b, b, v)
        add(M, a, b, -v)
        add(M, b, a, -v)

    def kcl_branch(a, b, j):  # 枝電流 j が a から素子を通って b へ流れる
        add(G, a, j, 1.0)
        add(G, b, j, -1.0)

    def branch_of(name, who):
        if name not in br_idx:
            raise CircuitError(f"{who}: 制御電流の素子 {name} に枝電流がありません (V / L / E / H / オペアンプ出力のみ)")
        return br_idx[name]

    ci = 0
    for el in circuit.elements:
        nd = [ix(x) for x in el.nodes]
        match el.kind:
            case "r":
                stamp2(G, nd[0], nd[1], 1.0 / el.value)
            case "c":
                stamp2(E, nd[0], nd[1], el.value)
                if nd[0] is not None:
                    Ac[nd[0], ci] = 1.0
                if nd[1] is not None:
                    Ac[nd[1], ci] = -1.0
                ci += 1
            case "l":
                j = br_idx[el.name]
                kcl_branch(nd[0], nd[1], j)
                E[j, j] += el.value  # L di/dt = v(a) - v(b)
                add(G, j, nd[0], -1.0)
                add(G, j, nd[1], 1.0)
            case "v":
                j = br_idx[el.name]
                kcl_branch(nd[0], nd[1], j)
                add(G, j, nd[0], 1.0)
                add(G, j, nd[1], -1.0)
                B[j, in_idx[el.name]] = 1.0
            case "i":
                k = in_idx[el.name]
                if nd[0] is not None:
                    B[nd[0], k] -= 1.0
                if nd[1] is not None:
                    B[nd[1], k] += 1.0
            case "e":
                j = br_idx[el.name]
                kcl_branch(nd[0], nd[1], j)
                add(G, j, nd[0], 1.0)
                add(G, j, nd[1], -1.0)
                add(G, j, nd[2], -el.value)
                add(G, j, nd[3], el.value)
            case "g":
                for r, s in ((nd[0], 1.0), (nd[1], -1.0)):
                    add(G, r, nd[2], s * el.value)
                    add(G, r, nd[3], -s * el.value)
            case "f":
                jc = branch_of(el.ref[0], el.name)
                add(G, nd[0], jc, el.value)
                add(G, nd[1], jc, -el.value)
            case "h":
                j = br_idx[el.name]
                jc = branch_of(el.ref[0], el.name)
                kcl_branch(nd[0], nd[1], j)
                add(G, j, nd[0], 1.0)
                add(G, j, nd[1], -1.0)
                G[j, jc] -= el.value
            case "k":
                l1, l2 = (circuit.element(r) for r in el.ref)
                if l1.kind != "l" or l2.kind != "l":
                    raise CircuitError(f"{el.name}: 結合の相手はインダクタにしてください")
                m = el.value * np.sqrt(l1.value * l2.value)
                j1, j2 = br_idx[l1.name], br_idx[l2.name]
                E[j1, j2] += m
                E[j2, j1] += m
            case "opamp":
                if nd[2] is None:
                    raise CircuitError(f"{el.name}: オペアンプの出力を接地にはできません")
                j = br_idx[el.name]
                G[nd[2], j] += 1.0  # 出力電流 (自由変数) が出力ノードから流れ出る
                add(G, j, nd[0], 1.0)  # v(+) - v(-) = 0
                add(G, j, nd[1], -1.0)
            case "d" | "q" | "m":
                raise CircuitError(f"{el.name}: 非線形デバイスを含む回路は nonlinear.compile_nonlinear でコンパイルしてください")
            case _:
                raise CircuitError(f"{el.name}: 未対応の素子です")

    Cy = np.zeros((len(circuit.outputs), n))
    for r, o in enumerate(circuit.outputs):
        if o.kind == "v":
            p, q = (ix(x) for x in o.targets)
            if p is not None:
                Cy[r, p] += 1.0
            if q is not None:
                Cy[r, q] -= 1.0
        else:
            el = circuit.element(o.targets[0])
            if el.kind in BRANCH_KINDS:
                Cy[r, br_idx[el.name]] = 1.0
            elif el.kind == "r":
                a, b = (ix(x) for x in el.nodes)
                if a is not None:
                    Cy[r, a] += 1.0 / el.value
                if b is not None:
                    Cy[r, b] -= 1.0 / el.value
            else:
                raise CircuitError(f"{o.name}: {el.name} の電流は出力にできません")

    var_names = [f"v({x})" for x in nodes] + [f"i({el.name})" for el in branch_elems]
    l_vars = [br_idx[el.name] for el in branch_elems if el.kind == "l"]
    u_dc = np.array([el.value for el in inputs], dtype=float)
    return Descriptor(E, G, B, Cy, nn, var_names, Ac, l_vars, circuit.input_names, circuit.output_names, u_dc)


def _range_basis(M: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """列空間の正規直交基底と、その直交補空間の基底。"""
    rows = M.shape[0]
    if M.size == 0:
        return np.zeros((rows, 0)), np.eye(rows)
    U, s, _ = np.linalg.svd(M, full_matrices=True)
    r = int(np.sum(s > tol * max(s.max(), 1.0)))
    return U[:, :r], U[:, r:]


def _is_singular(M: np.ndarray, tol: float = 1e-11) -> bool:
    if M.size == 0:
        return False
    a = np.abs(M)
    rs, cs = a.max(axis=1), a.max(axis=0)
    if (rs == 0).any() or (cs == 0).any():
        return True
    Ms = M / rs[:, None]
    Ms = Ms / np.abs(Ms).max(axis=0)[None, :]
    s = np.linalg.svd(Ms, compute_uv=False)
    return s[-1] < tol * s[0]


def to_state_space(desc: Descriptor) -> StateSpace:
    n, nn = desc.E.shape[0], desc.n_nodes
    Q1, Q2 = _range_basis(desc.cap_incidence)
    l_vars = desc.inductor_vars
    other = [j for j in range(nn, n) if j not in set(l_vars)]

    def embed_nodes(Q):
        M = np.zeros((n, Q.shape[1]))
        M[:nn] = Q
        return M

    def units(idx):
        M = np.zeros((n, len(idx)))
        for c, j in enumerate(idx):
            M[j, c] = 1.0
        return M

    T = np.hstack([embed_nodes(Q1), units(l_vars), embed_nodes(Q2), units(other)])
    d = Q1.shape[1] + len(l_vars)
    Et, Gt, Bt, Ct = T.T @ desc.E @ T, T.T @ desc.G @ T, T.T @ desc.B, desc.Cy @ T

    scale = max(np.abs(desc.E).max(), 1e-300)
    resid = np.abs(Et).copy()
    resid[:d, :d] = 0.0
    assert resid.max() <= 1e-9 * scale, "縮約の内部エラー: E が微分変数の外に値を持つ"

    E11 = Et[:d, :d]
    G11, G12, G21, G22 = Gt[:d, :d], Gt[:d, d:], Gt[d:, :d], Gt[d:, d:]
    B1, B2 = Bt[:d], Bt[d:]
    C1, C2 = Ct[:, :d], Ct[:, d:]
    if _is_singular(G22):
        raise CircuitError(
            "代数方程式が特異です (index > 1 または不定)。よくある原因: 電圧源と容量だけのループ、"
            "インダクタと電流源だけのカットセット、どこにも直流路も容量もない浮いたノード。"
            "小さな直列抵抗や並列容量を入れてください。"
        )
    X = np.linalg.solve(G22, G21) if G22.size else np.zeros((0, d))
    Y = np.linalg.solve(G22, B2) if G22.size else np.zeros((0, Bt.shape[1]))
    if d:
        A = -np.linalg.solve(E11, G11 - G12 @ X)
        Bs = np.linalg.solve(E11, B1 - G12 @ Y)
    else:
        A, Bs = np.zeros((0, 0)), np.zeros((0, Bt.shape[1]))
    C = C1 - C2 @ X
    D = C2 @ Y
    return StateSpace(A, Bs, C, D, list(desc.input_names), list(desc.output_names), desc.u_dc.copy())


def compile_circuit(circuit: Circuit) -> StateSpace:
    """回路 → 連続時間の状態空間。"""
    if not circuit.outputs:
        raise CircuitError("出力がありません (Circuit.output で指定してください)")
    return to_state_space(build_mna(circuit))
