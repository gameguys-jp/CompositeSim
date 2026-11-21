"""MNA のスタンプと、記述子形 → 状態空間の縮約を解析解で確かめる。"""

import numpy as np
import pytest

from compositesim.circuit import Circuit, CircuitError, build_mna, compile_circuit
from compositesim.circuit.library import LINEAR_BLOCKS


def H(c: Circuit, f: float) -> np.ndarray:
    return compile_circuit(c).freq_response([f])[0]


def test_rc_state_space():
    r, cap = 1e3, 1e-9
    ss = compile_circuit(Circuit().V("in", "in", "0").R("1", "in", "out", r).C("1", "out", "0", cap).output("o", "out"))
    assert ss.n_states == 1
    assert ss.A[0, 0] == pytest.approx(-1 / (r * cap))
    assert (ss.B @ ss.C)[0, 0] == pytest.approx(1 / (r * cap))
    assert ss.D[0, 0] == pytest.approx(0.0, abs=1e-15)


def test_resistive_divider_is_pure_feedthrough():
    ss = compile_circuit(Circuit().V("in", "in", "0").R("1", "in", "o", 3e3).R("2", "o", "0", 1e3).output("o", "o"))
    assert ss.n_states == 0
    assert ss.D[0, 0] == pytest.approx(0.25)


def test_series_rlc_poles():
    r, l, cap = 50.0, 10e-6, 100e-12
    ss = compile_circuit(Circuit().V("in", "in", "0").R("1", "in", "a", r).L("1", "a", "b", l).C("1", "b", "0", cap).output("o", "b"))
    lam = np.sort_complex(np.linalg.eigvals(ss.A))
    expect = np.sort_complex(np.roots([l * cap, r * cap, 1.0]))
    np.testing.assert_allclose(lam, expect, rtol=1e-10)


def test_controlled_sources():
    f = 1e5
    # 反転増幅 (理想オペアンプ): −Rf/Ri
    c = Circuit().V("in", "in", "0").R("i", "in", "n", 1e3).R("f", "n", "o", 4.7e3).OpAmp("u1", "0", "n", "o").output("o", "o")
    assert H(c, f)[0, 0] == pytest.approx(-4.7)
    # VCVS: v(o) = 3 v(in)
    c = Circuit().V("in", "in", "0").E("1", "o", "0", "in", "0", 3).R("l", "o", "0", 1e3).output("o", "o")
    assert H(c, f)[0, 0] == pytest.approx(3.0)
    # VCCS: gm v(in) が o から素子を通って 0 へ流れる → v(o) = −gm R
    c = Circuit().V("in", "in", "0").G("1", "o", "0", "in", "0", 2e-3).R("l", "o", "0", 1e3).output("o", "o")
    assert H(c, f)[0, 0] == pytest.approx(-2.0)
    # CCCS / CCVS: 電流計 (0 V 電源) の電流 i = v(in)/1k
    base = lambda: Circuit().V("in", "in", "0").R("s", "in", "x", 1e3).V("am", "x", "0")  # noqa: E731
    c = base().F("1", "o", "0", "vam", 5).R("l", "o", "0", 100).output("o", "o")
    m = compile_circuit(c)  # 入力は vin と vam (0 V) の 2 つ
    assert m.freq_response([f])[0][0, 0] == pytest.approx(-0.5)
    c = base().H("1", "o", "0", "vam", 2e3).R("l", "o", "0", 100).output("o", "o")
    assert compile_circuit(c).freq_response([f])[0][0, 0] == pytest.approx(2.0)


def test_current_source_and_current_outputs():
    c = Circuit().I("1", "0", "o", 1e-3).R("1", "o", "0", 2e3).output("o", "o").output_current("ir", "r1")
    h = H(c, 1e3)[:, 0]
    assert h[0] == pytest.approx(2e3)  # 入力 1 A あたり: 電流は o へ流れ込む → +2 kΩ
    assert h[1] == pytest.approx(1.0)  # 抵抗電流 = 入力電流
    c = Circuit().V("in", "in", "0").R("1", "in", "0", 1e3).output_current("iv", "vin")
    assert H(c, 1e3)[0, 0] == pytest.approx(-1e-3)  # SPICE と同じ向き (+ 端子から電源へ流れ込む向き)


def test_transformer():
    """結合係数 k = 0.999 の変成器。2 次側を開放に近い高抵抗で受ける → 電圧比 ≈ k √(L2/L1)。"""
    c = Circuit().V("in", "in", "0").R("s", "in", "p", 1.0).L("1", "p", "0", 1e-3).L("2", "s", "0", 4e-3)
    c.K("1", "l1", "l2", 0.999).R("l", "s", "0", 1e9).output("o", "s")
    assert abs(H(c, 1e5)[0, 0]) == pytest.approx(0.999 * 2, rel=1e-4)


def test_index2_loop_is_rejected():
    c = Circuit().V("in", "in", "0").C("1", "in", "0", 1e-9).R("1", "in", "0", 1e3).output("o", "in")
    with pytest.raises(CircuitError):
        compile_circuit(c)


def test_floating_node_is_rejected():
    c = Circuit().I("1", "0", "a", 1.0).I("2", "a", "0", 1.0).output("o", "a")
    with pytest.raises(CircuitError):
        compile_circuit(c)


@pytest.mark.parametrize("name", list(LINEAR_BLOCKS))
def test_reduction_preserves_response(name):
    """記述子形のまま解いた周波数応答と、縮約した状態空間の応答が一致する。"""
    c = LINEAR_BLOCKS[name]()
    f = np.logspace(3, 8, 41)
    h0 = build_mna(c).freq_response(f)
    h1 = compile_circuit(c).freq_response(f)
    np.testing.assert_allclose(h1, h0, rtol=1e-8, atol=1e-8 * np.abs(h0).max())


def test_library_center_frequencies():
    from compositesim.timing import FSC_NTSC

    assert abs(H(LINEAR_BLOCKS["chroma_bpf"](), FSC_NTSC)[0, 0]) == pytest.approx(0.5, rel=1e-9)  # 両終端で 1/2
    assert abs(H(LINEAR_BLOCKS["luma_trap"](), FSC_NTSC)[0, 0]) < 0.011  # 3.58 MHz で約 −40 dB
    h = H(LINEAR_BLOCKS["rgb_matrix"](), 1e3).real  # 低域ではマトリクスの係数どおり
    np.testing.assert_allclose(h, [[0.299, 0.587, 0.114], [0.701, -0.587, -0.114], [-0.299, -0.587, 0.886]], atol=1e-6)
