"""非線形ブロックの GPU 実行時表現 (R3 / R2 / 位相別の表) を、NumPy の参照と突き合わせる。CUDA がなければスキップする。"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA がない", allow_module_level=True)

from compositesim.backend.chunked import SegmentScan  # noqa: E402
from compositesim.backend.dk_runtime import PhaseTableGpu, R2Gpu, R2Model, R3Gpu  # noqa: E402
from compositesim.circuit.dk_table import build_table, probe_ports, simulate_table  # noqa: E402
from compositesim.circuit.library import emitter_follower, gilbert_modulator  # noqa: E402
from compositesim.circuit.nonlinear import NonlinearCircuit  # noqa: E402
from compositesim.circuit.phase_table import build_phase_table, validate_phase_table  # noqa: E402
from compositesim.measure import measure_dgdp, modulated_staircase  # noqa: E402
from compositesim.timing import FSC_NTSC, VOLTS_PER_IRE  # noqa: E402

T = 1 / (8 * FSC_NTSC)


@pytest.fixture(scope="module")
def follower_line():
    line = modulated_staircase(FSC_NTSC, lead=70)  # 1890 = 27 区間 × 70
    vin = 2.0 + line.ire * 2 * VOLTS_PER_IRE / 0.95
    u = np.vstack([vin, np.full(len(vin), 5.0)])
    dd = NonlinearCircuit(emitter_follower()).linearize().discretize(T, {"vin": "foh"}, 1)
    tab = build_table(dd, probe_ports(dd, u, u_prev=u[:, 0]))
    y_ref, _ = simulate_table(dd, tab, u, u_prev=u[:, 0])
    return line, u, dd, tab, y_ref


def test_segment_scan_matches_sequential():
    rng = np.random.default_rng(0)
    A = np.diag([0.999999, 0.5]) + 0.01 * rng.standard_normal((2, 2))
    g = rng.standard_normal((700, 2))
    x0 = rng.standard_normal(2)
    xs, x = [x0], x0
    for k in range(700):
        x = A @ x + g[k]
        xs.append(x)
    want = np.array(xs)[::70]
    got = SegmentScan(A, 70, 10, "cuda", torch.float64)(torch.as_tensor(g, device="cuda"), torch.as_tensor(x0, device="cuda"))
    np.testing.assert_allclose(got.cpu().numpy(), want, rtol=1e-9, atol=1e-9)


def test_r3_gpu_matches_table_reference(follower_line):
    line, u, dd, tab, y_ref = follower_line
    r3 = R3Gpu(dd, tab, u.shape[1], seg=70, warm=8)
    y, _ = r3(torch.as_tensor(u.T.copy(), dtype=torch.float32, device="cuda"), r3.initial_state(u[:, 0]))
    y = y.cpu().numpy().T
    assert np.abs(y - y_ref).max() / np.abs(y_ref - y_ref.mean()).max() < 3e-5
    d_ref, d_gpu = measure_dgdp(y_ref[0], line), measure_dgdp(y[0], line)
    assert d_gpu.dg_pp == pytest.approx(d_ref.dg_pp, abs=2e-3)
    assert d_gpu.dp_pp == pytest.approx(d_ref.dp_pp, abs=2e-3)


def test_r2_follower_gpu_matches_numpy_and_has_no_dp(follower_line):
    line, u, dd, _, y_ref = follower_line
    r2 = R2Model.build(dd, "vin", u[0].min() - 0.2, u[0].max() + 0.2)
    y_np = r2.simulate(u)
    y_gpu, _ = R2Gpu(r2, u.shape[1])(torch.as_tensor(u.T.copy(), dtype=torch.float32, device="cuda"))
    sc = np.abs(y_ref - y_ref.mean()).max()
    assert np.abs(y_gpu.cpu().numpy().T - y_np).max() / sc < 1e-5
    d = measure_dgdp(y_np[0], line)
    assert d.dg_pp > 0.5  # 静特性の曲がりで DG は出る
    assert d.dp_pp < 0.01  # 位相の非線形 (容量の電圧依存) は表せない
    assert np.abs(y_np - y_ref).max() / sc < 3e-3


def gilbert_drive(s, k):
    car = np.where((k % 8) < 4, 5.0, 0.0)
    u = np.empty((s.shape[0], 6, s.shape[1]))
    u[:, 0], u[:, 1], u[:, 2], u[:, 3], u[:, 4], u[:, 5] = s, car, 5.0 - car, 5.0, 1.6, 3.2
    return u


@pytest.fixture(scope="module")
def gilbert_table():
    # 表と DK 参照の整合だけを見るので、参照の刻みは粗くてよい (ngspice との比較は test_golden_nonlinear.py)
    dd = NonlinearCircuit(gilbert_modulator()).linearize().discretize(T, {"vsig": "foh"}, 2)
    return dd, build_phase_table(dd, gilbert_drive, 1.3, 1.9, memory=3, n_s=17)


def test_phase_table_matches_dk(gilbert_table):
    dd, tab = gilbert_table
    k = np.arange(320)
    rng = np.random.default_rng(1)
    smooth = 1.6 + 0.25 * np.sin(2 * np.pi * k / 160)
    steps = np.repeat(1.6 + 0.25 * (2 * rng.random(64) - 1), 5)
    assert validate_phase_table(tab, dd, gilbert_drive, smooth, 3)[0] < 2e-3
    assert validate_phase_table(tab, dd, gilbert_drive, steps, 0)[0] < 5e-3


def test_phase_table_gpu_matches_numpy(gilbert_table):
    _, tab = gilbert_table
    rng = np.random.default_rng(2)
    s = np.repeat(1.6 + 0.25 * (2 * rng.random(400) - 1), 5)
    for two_d in (True, False):
        t = tab if two_d else type(tab)(**{**tab.__dict__, "coef_f": None})
        want = t(s, phase0=5, s_prev=1.6)
        got = PhaseTableGpu(t)(torch.as_tensor(s, dtype=torch.float32, device="cuda"), phase0=5, s_prev=1.6)
        assert np.abs(got.cpu().numpy() - want).max() / np.abs(want).max() < 1e-5
