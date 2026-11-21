"""線形ブロックの実行コストの計測 (1 フィールドあたり)。

- 参照: float64 の逐次計算 (`DiscreteModal.simulate`、SciPy の lfilter をモードごとに呼ぶ)
- CPU 1 スレッド: チャンク並列 (PyTorch、float32)
- GPU: チャンク並列 (PyTorch、float32)。通常の起動と、CUDA Graph で 1 回の起動にまとめた場合
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from ..circuit.discretize import DiscreteModal, ModalSystem
from ..circuit.library import LINEAR_BLOCKS
from ..circuit.mna import StateSpace, compile_circuit
from .chunked import ChunkedLinear, GraphRunner


@dataclass
class BenchResult:
    name: str
    n_inputs: int
    n_outputs: int
    n_states: int
    flops_per_sample: float
    ref_ms: float  # float64 逐次 (CPU)
    cpu1_ms: float  # float32 チャンク並列 (CPU 1 スレッド)
    gpu_ms: float  # float32 チャンク並列 (GPU、通常の起動)
    graph_ms: float  # 同 (CUDA Graph)
    max_rel_error: float  # GPU と float64 逐次の差 (出力の最大振幅で正規化)


def default_systems() -> dict[str, StateSpace]:
    """計測する線形ブロック。最後の 1 つは輝度路をまとめた例 (トラップ → 遅延線 → 出力段)。"""
    out = {name: compile_circuit(fn()) for name, fn in LINEAR_BLOCKS.items() if name != "rc_lowpass"}
    out["luma_chain"] = out["luma_trap"].then(out["y_delay_line"]).then(out["output_stage"])
    return out


def _cuda_time(fn, reps: int) -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    torch.cuda.synchronize()
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def bench_system(name: str, dm: DiscreteModal, n: int, chunk: int, seed: int = 0, reps: int = 50) -> BenchResult:
    m, p = dm.D.shape[1], dm.D.shape[0]
    rng = np.random.default_rng(seed)
    u = rng.random((m, n)) * 0.75

    t0 = time.perf_counter()
    y_ref, _ = dm.simulate(u)
    ref_ms = (time.perf_counter() - t0) * 1e3

    nthreads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        op_cpu = ChunkedLinear(dm, n, chunk, "cpu", torch.float32)
        u_cpu = torch.as_tensor(u.T.copy(), dtype=torch.float32)
        x0 = op_cpu.initial_state()
        op_cpu(u_cpu, x0)
        t0 = time.perf_counter()
        for _ in range(3):
            op_cpu(u_cpu, x0)
        cpu1_ms = (time.perf_counter() - t0) / 3 * 1e3
    finally:
        torch.set_num_threads(nthreads)

    gpu_ms = graph_ms = float("nan")
    err = float("nan")
    if torch.cuda.is_available():
        op = ChunkedLinear(dm, n, chunk, "cuda", torch.float32)
        u_gpu = torch.as_tensor(u.T.copy(), dtype=torch.float32, device="cuda")
        x0 = op.initial_state()
        y, _ = op(u_gpu, x0)
        err = float(np.abs(y.cpu().numpy().T - y_ref).max() / np.abs(y_ref).max())
        gpu_ms = _cuda_time(lambda: op(u_gpu, x0), reps)
        runner = GraphRunner(op)
        graph_ms = _cuda_time(lambda: runner(u_gpu, x0), reps * 4)
    return BenchResult(name, m, p, op_cpu.d, op_cpu.flops_per_sample, ref_ms, cpu1_ms, gpu_ms, graph_ms, err)


def bench_all_in_one_graph(dms: dict[str, DiscreteModal], n: int, chunk: int, reps: int = 200) -> float:
    """全ブロックを 1 つの CUDA Graph にまとめて実行したときの、1 フィールドあたりの GPU 時間 (ms)。"""
    ops = [ChunkedLinear(dm, n, chunk, "cuda", torch.float32) for dm in dms.values()]
    us = [torch.rand((n, op.m), device="cuda") for op in ops]
    xs = [op.initial_state() for op in ops]

    def step():
        return [op(u, x) for op, u, x in zip(ops, us, xs)]

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    return _cuda_time(g.replay, reps)


def run(n: int, chunk: int, T: float) -> tuple[list[BenchResult], float]:
    systems = default_systems()
    dms = {name: ModalSystem.from_state_space(ss).discretize(T) for name, ss in systems.items()}
    results = [bench_system(name, dm, n, chunk) for name, dm in dms.items()]
    total = float("nan")
    if torch.cuda.is_available():
        blocks = {k: v for k, v in dms.items() if k != "luma_chain"}  # まとめた例は二重に数えない
        total = bench_all_in_one_graph(blocks, n, chunk)
    return results, total
