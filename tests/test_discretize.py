"""厳密離散化 (ZOH)・ブロック・モーダル形・サブサンプルのエッジ。"""

import numpy as np
import pytest
import scipy.linalg

from compositesim.circuit import Circuit, ModalSystem, compile_circuit, simulate_dense
from compositesim.circuit.discretize import expm_batch, pwc_to_pwl
from compositesim.circuit.library import LINEAR_BLOCKS, rc_lowpass
from compositesim.timing import FSC_NTSC

T = 1 / (8 * FSC_NTSC)
NAMES = list(LINEAR_BLOCKS)


@pytest.fixture(scope="module", params=NAMES)
def block(request):
    ss = compile_circuit(LINEAR_BLOCKS[request.param]())
    ms = ModalSystem.from_state_space(ss)
    return request.param, ss, ms, ms.discretize(T)


def _inputs(m, n, seed=0):
    return np.random.default_rng(seed).standard_normal((m, n))


def _rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def test_rc_step_is_exact():
    ss = compile_circuit(rc_lowpass(1e3, 1e-9))
    dm = ModalSystem.from_state_space(ss).discretize(T)
    k = np.arange(200)
    y, _ = dm.simulate(np.ones((1, 200)), u_prev=[0.0])
    np.testing.assert_allclose(y[0], 1 - np.exp(-k * T / 1e-6), atol=1e-14)


def test_modal_matches_dense_expm(block):
    name, ss, ms, dm = block
    u = _inputs(len(ss.input_names), 300)
    y_modal, _ = dm.simulate(u)
    y_dense = simulate_dense(ss, T, u)
    assert _rel(y_modal, y_dense) < 1e-9, name


def test_grid_equals_continuous_solution(block):
    """離散モデルの格子値 = 区分一定入力に対する連続時間の厳密解の格子点での値。"""
    name, ss, ms, dm = block
    u = _inputs(len(ss.input_names), 200, seed=1)
    tb = np.arange(200) * T
    y, _ = dm.simulate(u, u_prev=u[:, 0])
    assert _rel(y, ms.eval_pwc(tb, u, tb)) < 1e-9, name


def test_subsample_edges_are_exact(block):
    """格子の途中 (0.3T) にエッジがある入力: 連続時間の厳密解と一致する。"""
    name, ss, ms, dm = block
    m, n = len(ss.input_names), 200
    u = _inputs(m, n, seed=2)
    tau = np.zeros((m, n))
    tau[:, 1:] = 0.3
    y, _ = dm.simulate(u, tau=tau, u_prev=u[:, 0])
    tb = np.arange(n) * T
    ref = ms.eval_pwc(np.r_[0.0, tb[1:] + 0.3 * T], u, tb)
    assert _rel(y, ref) < 1e-9, name


def test_two_subsample_edges_are_exact(block):
    """1 つの区間にエッジが 2 つ (0.2T で mid、0.7T で u) ある入力: 連続時間の厳密解と一致する。"""
    name, ss, ms, dm = block
    m, n = len(ss.input_names), 200
    u = _inputs(m, n, seed=3)
    mid = _inputs(m, n, seed=4)
    tau = np.zeros((m, n))
    tau2 = np.zeros((m, n))
    tau[:, 1:], tau2[:, 1:] = 0.2, 0.7
    y, _ = dm.simulate(u, tau=tau, u_prev=u[:, 0], tau2=tau2, mid=mid)
    tb = np.arange(n) * T
    tp = np.r_[0.0, np.stack([tb[1:] + 0.2 * T, tb[1:] + 0.7 * T], axis=1).ravel()]
    vp = np.concatenate([u[:, :1], np.stack([mid[:, 1:], u[:, 1:]], axis=2).reshape(m, -1)], axis=1)
    assert _rel(y, ms.eval_pwc(tp, vp, tb)) < 1e-9, name


def test_subsample_edge_matches_finer_grid():
    """エッジを含む格子の値は、エッジが格子点に乗る 4 倍細かい格子で計算した値と一致する (別経路の検算)。"""
    ss = compile_circuit(LINEAR_BLOCKS["chroma_bpf"]())
    ms = ModalSystem.from_state_space(ss)
    n = 100
    u = _inputs(1, n, seed=3)
    tau = np.full((1, n), 0.25)
    tau[0, 0] = 0.0
    y, _ = ms.discretize(T).simulate(u, tau=tau, u_prev=u[:, 0])
    fine = np.repeat(u, 4, axis=1)
    fine = np.concatenate([fine[:, :1], fine[:, :-1]], axis=1)  # 各区間の最初の 1/4 は前の値
    fine[:, :4] = u[:, :1]
    y4, _ = ms.discretize(T / 4).simulate(fine, u_prev=u[:, 0])
    assert _rel(y, y4[:, ::4]) < 1e-9


def test_pwl_limit_equals_pwc(block):
    name, ss, ms, dm = block
    m, n = len(ss.input_names), 100
    u = _inputs(m, n, seed=4)
    tb = np.arange(n) * T
    te = tb + 0.37 * T
    tp, vp = pwc_to_pwl(tb, u, ramp=1e-16)
    assert _rel(ms.eval_pwl(tp, vp, te), ms.eval_pwc(tb, u, te)) < 1e-9, name


def test_pwl_ramp_response():
    """RC にランプを入れたときの解析解 (傾き a: y = a(t − τ(1 − e^{−t/τ})))。"""
    ms = ModalSystem.from_state_space(compile_circuit(rc_lowpass(1e3, 1e-9)))
    tau, a = 1e-6, 2e5
    t = np.linspace(0, 5e-6, 50)
    y = ms.eval_pwl(np.array([0.0, 10e-6]), np.array([[0.0, a * 10e-6]]), t)[0]
    np.testing.assert_allclose(y, a * (t - tau * (1 - np.exp(-t / tau))), atol=1e-12)


def test_repeated_poles_become_one_real_block():
    """同じ段の縦続 (rgb_matrix の 6 つのオペアンプ段は同じ極) は 1 つのブロックにまとめ、実数 6 状態で持つ。"""
    ms = ModalSystem.from_state_space(compile_circuit(LINEAR_BLOCKS["rgb_matrix"]()))
    assert ms.blocks == [(0, 6)]
    Ad, _, _, _ = ms.discretize(T).to_real()
    assert Ad.shape == (6, 6)


def test_many_identical_sections_are_separated():
    """同じ RC が多数並ぶ回路 (重複度 13 の固有値) と、それに近い速さの別のモード。Schur の並べ替えで分ける。"""
    c = Circuit("many_rc")
    for k in range(13):
        c.V(f"i{k}", f"i{k}", "0").R(f"s{k}", f"i{k}", f"r{k}", 100.0).C(f"s{k}", f"r{k}", "0", 20e-12)
        c.R(f"o{k}", f"r{k}", "sum", 1e3 * (k + 1))
    c.R("l", "sum", "0", 500.0).C("l", "sum", "0", 4.1e-12)
    c.output("sum", "sum")
    ss = compile_circuit(c)
    ms = ModalSystem.from_state_space(ss)
    dm = ms.discretize(T)
    u = _inputs(13, 120, seed=3)
    y, _ = dm.simulate(u)
    y_ref = simulate_dense(ss, T, u)
    assert _rel(y, y_ref) < 1e-9


def test_to_real_matches_complex(block):
    name, ss, ms, dm = block
    u = _inputs(len(ss.input_names), 150, seed=5)
    y, z_end = dm.simulate(u)
    A, B, C, D = dm.to_real()
    x = dm.state_to_real(dm.initial_state())
    yr = np.empty_like(y)
    for k in range(u.shape[1]):
        yr[:, k] = C @ x + D @ u[:, k]
        x = A @ x + B @ u[:, k]
    assert _rel(yr, y) < 1e-9, name
    np.testing.assert_allclose(x, dm.state_to_real(z_end), atol=1e-9 * np.abs(x).max())


def test_steady_state_and_impulse_response(block):
    name, ss, ms, dm = block
    m = len(ss.input_names)
    u0 = np.linspace(0.2, 0.8, m)
    y, _ = dm.simulate(np.repeat(u0[:, None], 50, axis=1), u_prev=u0)
    dc = ss.freq_response([0.0])[0].real @ u0
    np.testing.assert_allclose(y, np.repeat(dc[:, None], 50, axis=1), atol=1e-9 * max(np.abs(dc).max(), 1.0))
    # インパルス応答 = 1 サンプルだけ 1 の入力への応答 (D 項の分を除く)
    h = dm.impulse_response(40)
    imp = np.zeros((m, 41))
    imp[0, 0] = 1.0
    yi, _ = dm.simulate(imp, u_prev=np.zeros(m))
    np.testing.assert_allclose(yi[:, 1:], h[:, 0, :], atol=1e-12 * max(np.abs(h).max(), 1e-30))


def test_series_composition():
    a = compile_circuit(LINEAR_BLOCKS["luma_trap"]())
    b = compile_circuit(LINEAR_BLOCKS["y_delay_line"]())
    f = np.logspace(4, 7.5, 30)
    np.testing.assert_allclose(a.then(b).freq_response(f), b.freq_response(f) * a.freq_response(f), rtol=1e-9)


def test_expm_batch():
    rng = np.random.default_rng(0)
    for scale in (1e-3, 0.7, 5.0, 60.0):
        M = rng.standard_normal((20, 7, 7)) * scale + 0.2j * scale * rng.standard_normal((20, 7, 7))
        ref = np.array([scipy.linalg.expm(x) for x in M])
        assert np.abs(expm_batch(M) - ref).max() <= 1e-12 * np.abs(ref).max()
