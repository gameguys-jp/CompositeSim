"""セグメント並列 (チャンク化スキャン) は、逐次計算と丸め誤差の範囲で一致する。"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from compositesim.backend.chunked import ChunkedLinear  # noqa: E402
from compositesim.circuit import compile_modal, compile_circuit  # noqa: E402
from compositesim.circuit.library import LINEAR_BLOCKS  # noqa: E402
from compositesim.timing import FSC_NTSC  # noqa: E402

T = 1 / (8 * FSC_NTSC)
N = 70 * 300  # 300 チャンク: Kogge–Stone の段が 9 段になる


@pytest.fixture(scope="module", params=list(LINEAR_BLOCKS))
def case(request):
    dm = compile_modal(compile_circuit(LINEAR_BLOCKS[request.param]()), T)
    u = np.random.default_rng(0).random((dm.D.shape[1], N))
    y_ref, z_end = dm.simulate(u)
    return request.param, dm, u, y_ref, z_end


def test_float64_cpu_is_exact(case):
    name, dm, u, y_ref, z_end = case
    op = ChunkedLinear(dm, N, 70, "cpu", torch.float64)
    y, x_end = op(torch.as_tensor(u.T.copy()), op.initial_state())
    assert np.abs(y.numpy().T - y_ref).max() < 1e-12 * np.abs(y_ref).max(), name
    np.testing.assert_allclose(x_end.numpy(), dm.state_to_real(z_end), atol=1e-12 * max(np.abs(z_end).max(), 1e-30))


def test_state_carries_across_calls(case):
    """2 回に分けて (前半の終端状態を引き継いで) 計算しても、1 回で計算したのと同じ。"""
    name, dm, u, y_ref, _ = case
    half = N // 2
    op = ChunkedLinear(dm, half, 70, "cpu", torch.float64)
    ut = torch.as_tensor(u.T.copy())
    y1, x1 = op(ut[:half], op.initial_state())
    y2, _ = op(ut[half:], x1)
    y = torch.cat([y1, y2]).numpy().T
    assert np.abs(y - y_ref).max() < 1e-12 * np.abs(y_ref).max(), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA がない")
def test_float32_gpu(case):
    name, dm, u, y_ref, _ = case
    op = ChunkedLinear(dm, N, 70, "cuda", torch.float32)
    y, _ = op(torch.as_tensor(u.T.copy(), dtype=torch.float32, device="cuda"), op.initial_state())
    assert np.abs(y.cpu().numpy().T - y_ref).max() < 2e-6 * np.abs(y_ref).max(), name


def test_chunk_must_divide():
    dm = compile_modal(compile_circuit(LINEAR_BLOCKS["rc_lowpass"]()), T)
    with pytest.raises(ValueError):
        ChunkedLinear(dm, 1000, 70, "cpu")
