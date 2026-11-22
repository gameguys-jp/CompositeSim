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


def _cuda_time(fn, reps: int, warm_s: float = 0.1) -> float:
    """fn 1 回あたりの GPU 時間 [ms]。GPU が省電力のクロックから上がるまで、先に warm_s 秒ほど回しておく。"""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    while True:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        if time.perf_counter() - t0 > warm_s:
            break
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


# ---- 非線形ブロック (Phase 3) ----------------------------------------------------------------------------------


@dataclass
class NonlinearBenchResult:
    name: str
    form: str  # 実行時表現
    table: str  # 表の大きさ
    gpu_ms: float  # 1 フィールドあたり (GPU、通常の起動)
    graph_ms: float  # 同 (CUDA Graph)
    max_rel_error: float  # 参照 (float64) との差 (出力の振れ幅で正規化)
    reference: str  # 何と比べたか


def capture_graph(fn, warmup: int = 3) -> torch.cuda.CUDAGraph:
    """引数なしの fn を CUDA Graph にまとめる (入出力のテンソルは fn が閉じ込めている前提)。"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def gilbert_drive(s: np.ndarray, k: np.ndarray) -> np.ndarray:
    """`gilbert_modulator` の入力: 信号 s と、格子に同期した方形波キャリア (周期 8 サンプル、相補の 0 / 5 V)。"""
    car = np.where((k % 8) < 4, 5.0, 0.0)
    u = np.empty((s.shape[0], 6, s.shape[1]))
    u[:, 0], u[:, 1], u[:, 2], u[:, 3], u[:, 4], u[:, 5] = s, car, 5.0 - car, 5.0, 1.6, 3.2
    return u


def run_nonlinear(n: int, T: float, fsc: float, seg: int = 70, table_oversample: int = 4, reps: int = 30, log=print):
    """出力段 (エミッタフォロワ) と平衡変調器 (ギルバートセル) の実行時表現のコストと誤差。

    返り値: (結果のリスト, DK 参照 (Newton 法、float64) の 1 ラインあたりの時間 [s], 測った DG / DP の辞書)。
    """
    from ..circuit.dk_table import build_table, probe_ports, simulate_table
    from ..circuit.library import emitter_follower, gilbert_modulator
    from ..circuit.nonlinear import NonlinearCircuit
    from ..circuit.phase_table import build_phase_table, validate_phase_table
    from ..measure import measure_dgdp, modulated_staircase
    from ..timing import VOLTS_PER_IRE
    from .dk_runtime import PhaseTableGpu, R2Gpu, R2Model, R3Gpu

    results = []
    dev = "cuda"
    f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)  # noqa: E731

    # ---- エミッタフォロワ: 1 フィールド = 変調階段波のラインの繰り返し ----
    line = modulated_staircase(fsc, lead=0)
    vin_line = 2.0 + line.ire * 2 * VOLTS_PER_IRE / 0.95
    u_line = np.vstack([vin_line, np.full(len(vin_line), 5.0)])
    u = np.vstack([np.resize(vin_line, n), np.full(n, 5.0)])
    dd = NonlinearCircuit(emitter_follower()).linearize().discretize(T, {"vin": "foh"}, 1)
    # どの表現も、ブランキング (= 動作点) の一定入力での定常状態から始める (結合容量の初期値をそろえる)
    u0 = dd.model.op.u
    log("エミッタフォロワ: DK 参照 (Newton 法) で 1 ライン …")
    t0 = time.perf_counter()
    y_newton, _ = dd.simulate(u_line, u_prev=u0)
    line_s = time.perf_counter() - t0
    tab = build_table(dd, probe_ports(dd, u_line, u_prev=u0))
    y_tab, _ = simulate_table(dd, tab, u_line, u_prev=u0)
    sc = np.abs(y_newton - y_newton.mean()).max()
    dgdp = {"DK (Newton, float64)": measure_dgdp(y_newton[0], line), "R3 表 (float64)": measure_dgdp(y_tab[0], line)}
    ut = f32(u.T)
    nl = len(vin_line)

    r3 = R3Gpu(dd, tab, n, seg=seg, warm=8)
    st = r3.initial_state(u0)
    y3, _ = r3(ut, st)
    y3_line = y3[:nl].cpu().numpy().T
    dgdp["R3 GPU (float32)"] = measure_dgdp(y3_line[0], line)
    g = capture_graph(lambda: r3(ut, st))
    results.append(NonlinearBenchResult(
        "emitter_follower", f"R3 (DK + 表、区間 {seg} + ウォームアップ 8、2 回)", f"{tab.shape[0]}×{tab.shape[1]}×{tab.coef.shape[-1]}",
        _cuda_time(lambda: r3(ut, st), reps), _cuda_time(g.replay, reps * 4),
        float(np.abs(y3_line - y_newton).max() / sc), "DK (Newton)",
    ))  # fmt: skip

    r2 = R2Model.build(dd, "vin", vin_line.min() - 0.2, vin_line.max() + 0.2)
    g2 = R2Gpu(r2, n, chunk=seg)
    y2, _ = g2(ut)
    y2_line = y2[:nl].cpu().numpy().T
    dgdp["R2 GPU (float32)"] = measure_dgdp(y2_line[0], line)
    gg2 = capture_graph(lambda: g2(ut))
    results.append(NonlinearBenchResult(
        "emitter_follower", "R2 (静特性の表 + 線形)", f"{len(r2.coef)}",
        _cuda_time(lambda: g2(ut), reps), _cuda_time(gg2.replay, reps * 4),
        float(np.abs(y2_line - y_newton).max() / sc), "DK (Newton)",
    ))  # fmt: skip

    # ---- 平衡変調器: 画素のような段差の信号 ----
    log(f"平衡変調器: 位相別の表を作成 (DK、M = {table_oversample}) …")
    dg = NonlinearCircuit(gilbert_modulator()).linearize().discretize(T, {"vsig": "foh"}, table_oversample)
    pt = build_phase_table(dg, gilbert_drive, 1.3, 1.9, memory=3, n_s=33)
    rng = np.random.default_rng(1)
    s_test = np.repeat(1.6 + 0.25 * (2 * rng.random(97) - 1), 5)[:480]
    err, _, _ = validate_phase_table(pt, dg, gilbert_drive, s_test, 0)
    s_field = f32(np.resize(s_test, n))
    pg = PhaseTableGpu(pt)
    gp = capture_graph(lambda: pg(s_field, 0, 1.6))
    results.append(NonlinearBenchResult(
        "gilbert_modulator", "R2 (位相別の表、2 次元 + 記憶 3)", f"8×{pt.memory}×{pt.n_s}×{pt.n_s}",
        _cuda_time(lambda: pg(s_field, 0, 1.6), reps), _cuda_time(gp.replay, reps * 4),
        float(err), f"DK (Newton, M = {table_oversample})",
    ))  # fmt: skip
    return results, line_s, dgdp
