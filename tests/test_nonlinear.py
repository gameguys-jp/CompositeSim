"""DK 法 (非線形回路の離散化) と、実行時表現 (解の表 R3、ハマースタイン R2) の整合性。ngspice は使わない。"""

import numpy as np
import pytest

from compositesim.circuit.dk_table import build_table, probe_ports, simulate_table
from compositesim.circuit.library import diode_clipper, emitter_follower, gilbert_modulator
from compositesim.circuit.nonlinear import NonlinearCircuit
from compositesim.timing import FSC_NTSC

T = 1 / (8 * FSC_NTSC)


def follower_input(n=120, seed=1):
    """輝度の段差 + 副搬送波の正弦波 (DG/DP の測定に近い入力)。"""
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    luma = np.repeat(rng.integers(0, 5, n // 40 + 1), 40)[:n] * 0.3
    vin = 1.6 + luma + 0.2 * np.sin(2 * np.pi * k / 8 + 0.3)
    return np.vstack([vin, np.full(n, 5.0)])


@pytest.fixture(scope="module")
def follower():
    return NonlinearCircuit(emitter_follower()).linearize()


def test_residuals_vanish_at_operating_point(follower):
    dk = follower
    nlc = dk.nlc
    N, dN = dk.residual_jac(np.zeros((1, nlc.n_v)))
    assert np.abs(N).max() < 1e-15
    # 電流の残差は動作点で傾きも 0。電荷の残差の傾きは、自分の端子以外への微分 (C0x) だけが残る
    assert np.abs(dN[0, : nlc.n_i]).max() < 1e-12
    np.testing.assert_allclose(dN[0, nlc.n_i :], dk.C0x, atol=1e-25)


@pytest.mark.parametrize("make", [emitter_follower, gilbert_modulator, diode_clipper])
def test_constant_input_stays_at_operating_point(make):
    dk = NonlinearCircuit(make()).linearize()
    dd = dk.discretize(T, {}, 1)
    u = np.repeat(dk.op.u[:, None], 40, axis=1)
    y, _ = dd.simulate(u)
    assert np.abs(y - dk.op.y[:, None]).max() < 1e-9


def test_low_frequency_gain_matches_dc_sweep():
    nlc = NonlinearCircuit(diode_clipper())
    dk = nlc.linearize()
    h = 1e-4
    yp = nlc.dc(dk.op.u + h).y
    ym = nlc.dc(dk.op.u - h).y
    H = dk.freq_response(np.array([1.0]))
    assert H[0, 0, 0].real == pytest.approx(((yp - ym) / (2 * h))[0], rel=1e-6)


def test_small_signal_transient_matches_freq_response(follower):
    """微小な正弦波を DK の離散系に通した応答が、厳密な小信号の周波数応答と一致する。"""
    f = FSC_NTSC / 32
    n = 32 * 8 * 8
    k = np.arange(n)
    a = 1e-5
    u = np.vstack([follower.op.u[0] + a * np.sin(2 * np.pi * f * k * T), np.full(n, follower.op.u[1])])
    # 振幅が小さいので非線形の残差は無視でき、線形部の離散化 (FOH 入力に対して厳密) だけが効く。
    # 正弦波を FOH で近似する誤差は 1 − sinc²(fT) ≈ 5e-5
    y, _ = follower.discretize(T, {"vin": "foh"}, 1).simulate(u, u_prev=follower.op.u)
    sel = k >= n // 2
    basis = np.stack([np.sin(2 * np.pi * f * k * T), np.cos(2 * np.pi * f * k * T), np.ones(n)], axis=1)[sel]
    c, *_ = np.linalg.lstsq(basis, y[0, sel] - follower.op.y[0], rcond=None)
    H = follower.freq_response(np.array([f]))[0, 0, 0]
    assert complex(c[0], c[1]) / a == pytest.approx(H, rel=2e-4)


def test_oversampling_converges_second_order(follower):
    u = follower_input()
    ref, _ = follower.discretize(T, {"vin": "foh"}, 32).simulate(u, u_prev=u[:, 0])
    sc = np.abs(ref - ref.mean()).max()
    err = []
    for M in (1, 2, 4, 8):
        y, _ = follower.discretize(T, {"vin": "foh"}, M).simulate(u, u_prev=u[:, 0])
        err.append(np.abs(y - ref).max() / sc)
    assert err[0] < 1e-3
    # 段差 (1 区間の直線) の直後は M = 1 → 2 ではまだ漸近域に入っていない。M ≥ 2 で 2 次 (比 4 に近づく)
    assert err[1] < err[0] / 2 and err[2] < err[1] / 3 and err[3] < err[2] / 3.5


def test_quasi_static_gain_matches_midband(follower):
    dd = follower.discretize(T, {"vin": "foh"}, 1)
    fast = dd.state_rates() < 0.999
    h = 1e-4
    yq = dd.quasi_static(np.array([follower.op.u + [h, 0], follower.op.u - [h, 0]]), fast)
    g = (yq[0, 0] - yq[1, 0]) / (2 * h)
    H = follower.freq_response(np.array([20e3]))[0, 0, 0]
    assert g == pytest.approx(abs(H), rel=1e-3)


def test_solution_table_matches_newton(follower):
    dd = follower.discretize(T, {"vin": "foh"}, 1)
    u = follower_input(400)
    tab = build_table(dd, probe_ports(dd, u, u_prev=u[:, 0]))
    assert np.all(tab.max_error <= 1e-6 * tab.scale)
    y_ref, _ = dd.simulate(u, u_prev=u[:, 0])
    y_tab, oor = simulate_table(dd, tab, u, u_prev=u[:, 0])
    assert oor == 0
    assert np.abs(y_tab - y_ref).max() / np.abs(y_ref - y_ref.mean()).max() < 1e-6


@pytest.mark.parametrize("M", [1, 2])
def test_external_fine_drive_matches_direct_input(follower, M):
    """入力を細かい点で与えた駆動 (FineDrive → ExtDrive) が、その入力を直接与えた計算と一致する。

    入力が FOH (格子点の間を直線) なら、細かい点の直線も同じ波形なので、丸め誤差まで一致する。
    """
    dd = follower.discretize(T, {"vin": "foh"}, M)
    u = follower_input(160)
    n = u.shape[1]
    y_ref, _ = dd.simulate(u, u_prev=u[:, 0])
    sub = 4
    fd = dd.fine_drive_weights(0, sub)
    steps = n * M  # 内部の刻みの数
    tf = np.arange((steps + 1) * sub) / (sub * M)  # 格子の単位の時刻
    uf = np.interp(tf, np.arange(n + 1), np.concatenate([u[0], u[0, -1:]]))
    delta, e = fd.intervals(uf)
    um = u.copy()
    um[0] = follower.op.u[0]
    y_ext, _ = dd.simulate(um, u_prev=um[:, 0], state=dd.initial_state(u[:, 0]), ext=fd.ext(delta, e))
    assert np.abs(y_ext - y_ref).max() < 1e-12
    # 細かい刻みの出力
    yf, _ = dd.simulate(u, u_prev=u[:, 0], fine=True)
    assert yf.shape[1] == n * M
    np.testing.assert_array_equal(yf[:, ::M], y_ref)
