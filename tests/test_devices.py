"""非線形デバイス (ダイオード、BJT) のモデル式と、ネットリストでの扱い。ngspice との比較は test_golden_nonlinear.py。"""

import numpy as np
import pytest

from compositesim.circuit.devices import VT, BJTModel, DiodeModel, ParamArrays, bjt_eval, diode_eval, make_model, model_to_spice
from compositesim.circuit.library import D1N4148, NONLINEAR_BLOCKS, Q2N3904, emitter_follower
from compositesim.circuit.netlist import Circuit
from compositesim.circuit.nonlinear import NonlinearCircuit


@pytest.mark.parametrize("name", list(NONLINEAR_BLOCKS))
def test_complex_step_jacobian_matches_finite_difference(name):
    nlc = NonlinearCircuit(NONLINEAR_BLOCKS[name]())
    op = nlc.dc()
    rng = np.random.default_rng(0)
    v = op.v + 0.02 * rng.standard_normal((3, nlc.n_v))
    _, _, di, dq = nlc.eval_jac(v)
    h = 1e-6
    for c in range(nlc.n_v):
        dv = np.zeros(nlc.n_v)
        dv[c] = h
        ip, qp = nlc.eval(v + dv)
        im, qm = nlc.eval(v - dv)
        fd_i, fd_q = (ip - im) / (2 * h), (qp - qm) / (2 * h)
        np.testing.assert_allclose(di[:, :, c], fd_i, rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(dq[:, :, c], fd_q, rtol=1e-5, atol=1e-22)


def test_diode_reverse_region_is_continuous():
    """深い逆バイアス (−3·N·Vt より下) の 3 次式は、境目で値がつながる。"""
    P = ParamArrays.of([DiodeModel(**D1N4148)])
    vb = -3 * D1N4148["N"] * VT
    i, _ = diode_eval(np.array([[vb - 1e-9], [vb + 1e-9]]), P)
    assert abs(i[0, 0] - i[1, 0]) < 1e-6 * abs(i[0, 0])


def test_bjt_forward_active_basics():
    P = ParamArrays.of([BJTModel(**Q2N3904)])
    ic, ib, qbe, qbc = bjt_eval(np.array([[0.65]]), np.array([[-2.0]]), P)
    beta = ic[0, 0] / ib[0, 0]
    assert 1e-4 < ic[0, 0] < 1e-2
    assert 100 < beta < Q2N3904["BF"]
    assert qbe[0, 0] > 0 and qbc[0, 0] < 0  # 順方向の拡散電荷 + 空乏、逆バイアスの空乏


def test_model_spice_round_trip():
    ckt = emitter_follower()
    text = ckt.to_spice()
    assert ".model q2n3904 npn(" in text.lower()
    back = Circuit.from_spice(text)
    assert set(back.models) == set(ckt.models)
    for k, m in ckt.models.items():
        assert back.models[k] == m
    assert [e.name for e in back.devices] == [e.name for e in ckt.devices]


def test_make_model_aliases_and_defaults():
    m = make_model("NPN", IS=1e-15, bf=200)
    assert isinstance(m, BJTModel) and m.sign == 1.0 and m.BF == 200 and m.IS == 1e-15
    assert make_model("pnp").sign == -1.0
    assert "BF" not in model_to_spice("q", make_model("npn"))  # 既定値は書かない


def test_pnp_mirrors_npn():
    """PNP の回路は、電圧の符号をすべて反転した NPN の回路と同じ動作点になる。"""

    def follower(kind, s):
        c = Circuit()
        c.model("qm", kind, **{k: v for k, v in Q2N3904.items()})
        c.V("in", "in", "0", s * 2.0).V("cc", "vcc", "0", s * 5.0)
        c.R("src", "in", "b", 470).Q("1", "vcc", "b", "e", "qm").R("e", "e", "0", 100).C("e", "e", "0", 10e-12)
        c.output("out", "e")
        return c

    n = NonlinearCircuit(follower("npn", 1.0))
    p = NonlinearCircuit(follower("pnp", -1.0))
    vn, vp = n.dc().node_voltages(n), p.dc().node_voltages(p)
    for node in ("b", "e"):
        assert vp[node] == pytest.approx(-vn[node], abs=1e-12)
