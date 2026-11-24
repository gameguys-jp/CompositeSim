"""実時間ランタイム (Phase 6) を参照実装と突き合わせる。CUDA がなければスキップする。

- モーダルのスキャン (Triton) と、それを使う `ChunkedLinear` (速いモードの射影、窓のタップ)
- 同期分離・伝送路・受像機 (GPU + Rust の遅いパス) を NumPy の参照と
- Ref-1 の生成側 (GPU) を表の参照 (`Ref1Model.simulate(method="table")`) と

Ref-1 のテストは参照の 1 フィールドを out/cache に保存して使い回す (初回は変調器の表の作成を含めて数分かかる)。
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA がない", allow_module_level=True)

from compositesim.backend.chunked import ChunkedLinear  # noqa: E402
from compositesim.backend.scan_triton import DiagScan  # noqa: E402
from compositesim.channel import Channel, ChannelConfig  # noqa: E402
from compositesim.encoder_ideal import IdealEncoder  # noqa: E402
from compositesim.patterns import color_bars  # noqa: E402
from compositesim.receiver import Receiver, ReceiverConfig  # noqa: E402
from compositesim.receiver.sync import SyncSeparator  # noqa: E402
from compositesim.runtime import slowpath  # noqa: E402
from compositesim.runtime.channel_gpu import ChannelGpu  # noqa: E402
from compositesim.runtime.lti import StreamLti, TapSystem, fold_fir  # noqa: E402
from compositesim.runtime.sync_gpu import SyncSeparatorTriton  # noqa: E402
from compositesim.timing import ntsc_240p, ntsc_480i  # noqa: E402

CACHE = Path("out/cache")


def _need_rust():
    lib = slowpath.CRATE / "target" / "release" / slowpath.LIB_NAME
    if shutil.which("cargo") is None and not lib.exists():
        pytest.skip("Rust の遅いパスがビルドできない (cargo がない)")


# ---- スキャンと線形ブロック ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("shift", [0, 1])
def test_diag_scan_matches_float64(shift):
    """w[r] = μ w[r−1] + q[r] を、タイルをまたいで (3000 行 > 32 × 32) float64 の逐次と比べる。

    shift = 0: q = b。shift = 1: q[0] = z0、q[r] = b[r − 1]。写す列 (ずらし h) は w[r] = b[r − h]、w[h − 1] = z0。
    """
    rng = np.random.default_rng(1)
    mu = np.array([0.9999, 0.99 * np.exp(0.3j), 0.5 * np.exp(2.0j), -0.8, 1.0])
    n_rows, M = 3000, len(mu)
    shifts = [1, 2, 2, 3]
    nc = len(shifts)
    b = rng.standard_normal((n_rows - shift, 2 * M + nc + 3))
    z0 = rng.standard_normal(2 * M + nc + 3)
    bq = b.astype(np.float32).astype(float)
    zq = z0.astype(np.float32).astype(float)
    q = np.vstack([zq[None], bq]) if shift else bq
    qc = q[:, :M] + 1j * q[:, M : 2 * M]
    w = np.empty_like(qc)
    w[0] = qc[0]
    for r in range(1, n_rows):
        w[r] = mu * w[r - 1] + qc[r]
    sc = DiagScan(mu, n_rows, "cuda", copy_shifts=shifts, shift=shift)
    out = torch.full((n_rows, b.shape[1]), 7.0, device="cuda")
    sc(torch.tensor(b, dtype=torch.float32, device="cuda"), out, torch.tensor(z0, dtype=torch.float32, device="cuda"))
    out = out.double().cpu().numpy()
    got = out[:, :M] + 1j * out[:, M : 2 * M]
    assert np.abs(got - w).max() / np.abs(w).max() < 2e-6
    for k, h in enumerate(shifts):
        col = 2 * M + k
        exp = np.zeros(n_rows)
        exp[h - 1] = zq[col]
        exp[h:] = bq[: n_rows - h, col]
        np.testing.assert_array_equal(out[:, col], exp)
    assert np.all(out[:, 2 * M + nc :] == 7.0)  # 残りの列は変えない


def _sequential(A, B, C, D, u, x0):
    x, ys = x0.copy(), []
    for k in range(u.shape[0]):
        ys.append(C @ x + D @ u[k])
        x = A @ x + B @ u[k]
    return np.array(ys), x


def _test_system(rng):
    """遅いモード (0.999、振動)、速いモード、縮退に近い組 (0.6 の 3 重のジョルダン鎖)、0 (遅延) を混ぜた系。"""
    blocks = [np.array([[0.999]]), 0.97 * np.array([[np.cos(0.2), -np.sin(0.2)], [np.sin(0.2), np.cos(0.2)]]),
              np.array([[0.6, 1.0, 0.0], [0.0, 0.6, 1.0], [0.0, 0.0, 0.6]]), np.array([[0.05]]), np.zeros((2, 2))]  # fmt: skip
    d = sum(len(b) for b in blocks)
    A = np.zeros((d, d))
    o = 0
    for b in blocks:
        A[o : o + len(b), o : o + len(b)] = b
        o += len(b)
    A[7, 8] = 1.0  # 遅延の鎖
    m, p = 3, 2
    return A, rng.standard_normal((d, m)), rng.standard_normal((p, d)), rng.standard_normal((p, m))


@pytest.mark.parametrize("scan,L,terms", [("auto", 140, 1), ("kogge", 140, None), ("auto", 35, 2)])
def test_chunked_modal_with_fast_projector(scan, L, terms):
    """モーダルのスキャン (遅いモードだけ。速いモードは射影で数チャンク分) が、逐次の float64 と一致する。

    L = 35 では 0.6 のジョルダン鎖が 1 チャンクで減衰しきらない (0.6^35 = 2e-8) ので、2 チャンク分を持つ。
    """
    rng = np.random.default_rng(2)
    A, B, C, D = _test_system(rng)
    n = L * (5600 // L)
    op = ChunkedLinear.from_matrices(A, B, C, D, n, L, scan=scan)
    if scan == "auto":
        assert op.modal is not None and op.modal["fast"] and op.modal["terms"] == terms
    u = rng.standard_normal((n, B.shape[1]))
    x0 = rng.standard_normal(len(A))
    y_ref, x_ref = _sequential(A, B, C, D, u, x0)
    y, x = op(torch.tensor(u, dtype=torch.float32, device="cuda"), torch.tensor(x0, dtype=torch.float32, device="cuda"))
    scale = np.abs(y_ref).max()
    assert np.abs(y.double().cpu().numpy() - y_ref).max() / scale < 5e-6
    assert np.abs(x.double().cpu().numpy() - x_ref).max() / np.abs(x_ref).max() < 5e-6


@pytest.mark.parametrize("fold", [False, True], ids=["lag1", "fir-lag7"])
def test_stream_lti_windowed_taps(fold):
    """遅れたタップを持つ系を、窓の入力で 2 回に分けて流し、逐次と比べる。

    fold: 信号 1 を信号 0 の 7 タップの FIR とみなして畳み込む (`fold_fir`、遅れ 7 まで)。信号は `inbuf` に書いて流す。
    """
    rng = np.random.default_rng(3)
    A, B, C, D = _test_system(rng)
    taps = [(0, 0), (1, 1), (0, 1)]  # 入力 j = 信号 s_j の lag_j サンプル前
    sys = TapSystem(A, B, C, D, taps)
    n = 70 * 20
    u0 = np.array([0.3, -0.2])
    h = rng.standard_normal(7)
    if fold:
        sys = fold_fir(sys, {0: (0, np.ones(1)), 1: (0, h)})
        assert max(lag for _, lag in sys.taps) == 7
        u0 = u0[:1]
    lt = StreamLti(sys, n, x0_signals=u0)
    assert not lt.identity
    sig = rng.standard_normal((2 * n, len(u0)))
    if fold:  # 逐次の参照は、FIR をかけた信号 (起動の前は u0 が続く) で
        ext = np.concatenate([np.full(6, u0[0]), sig[:, 0]])
        s1 = np.convolve(ext, h, mode="valid")
        sig2 = np.stack([sig[:, 0], s1], axis=1)
        u2 = np.array([u0[0], u0[0] * h.sum()])
    else:
        sig2, u2 = sig, u0
    prev = np.vstack([u2, sig2[:-1]])
    v = np.stack([sig2[:, 0], prev[:, 1], prev[:, 0]], axis=1)
    y_ref, _ = _sequential(A, B, C, D, v, TapSystem(A, B, C, D, taps).steady_state(np.array([u2[0], u2[1], u2[0]])))
    ys = []
    for i in range(2):
        s = torch.tensor(sig[i * n : (i + 1) * n], dtype=torch.float32, device="cuda")
        if fold:
            lt.inbuf.copy_(s)
            ys.append(lt.step().double().cpu().numpy())
        else:
            ys.append(lt.step(s).double().cpu().numpy())
    assert np.abs(np.concatenate(ys) - y_ref).max() / np.abs(y_ref).max() < 5e-6


# ---- 同期分離・伝送路 -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def l0_240p():
    tm = ntsc_240p()
    enc = IdealEncoder(tm)
    img = color_bars(640, tm.height)
    return tm, [enc.encode(img, frame_index=f) for f in range(4)]


def test_sync_triton_matches_numpy(l0_240p):
    tm, xs = l0_240p
    tau, sl, hy = 2e-3 * tm.fs, 0.10, 0.02
    ref = SyncSeparator(tau, sl, hy)
    gpu = SyncSeparatorTriton(tau, sl, hy)
    ts, ls = [], []
    for x in xs[:2]:
        ref.process(x)
        t, lv = gpu.process(torch.tensor(x, dtype=torch.float32, device="cuda"))
        ts.append(t)
        ls.append(lv)
    t, lv = np.concatenate(ts), np.concatenate(ls)
    assert len(t) == len(ref.edge_times) > 2 * 262
    assert np.array_equal(lv, ref.edge_levels)
    assert np.abs(t - ref.edge_times).max() < 1e-3  # サンプル


@pytest.mark.parametrize(
    "kw",
    [dict(length=150.0, r_source=37.5, r_load=150.0), dict(hum_v=0.03, hum_freq=50.0, hum_harmonics=(0.3,)), dict(crosstalk=0.5)],
    ids=["ghost", "hum", "crosstalk"],
)
def test_channel_gpu_matches_numpy(l0_240p, kw):
    tm, xs = l0_240p
    cfg = ChannelConfig(**kw)
    n = len(xs[0])
    ref = Channel(tm.fs, cfg)
    gpu = ChannelGpu(tm.fs, cfg, n)
    assert gpu.latency == ref.latency
    for i, x in enumerate(xs[:2]):
        y_ref = ref.process(x)
        y = gpu.process(torch.tensor(x, dtype=torch.float32, device="cuda")).double().cpu().numpy()
        # 起動の直後は比べない: NumPy 版は時刻 0 の前のドットクロックを 0 とし、最初の変化を区間の先頭で起こす
        # (GPU 版は τ の位置)。どちらも人工的な起動の状態で、定常では一致する
        s = 2000 if i == 0 else 0
        assert np.abs(y[s:] - y_ref[s:]).max() < 2e-6  # V (信号は 1 V 程度)


# ---- 受像機 (GPU + Rust の遅いパス) ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,yc,graph,fs_scale",
    [("240p", "trap", True, 1.0), ("240p", "comb", False, 1.0), ("480i", "comb", True, 1.0), ("240p", "comb", False, 1 + 3e-5)],
    ids=["240p-trap-graph", "240p-comb", "480i-comb-graph", "240p-comb-frac1H"],
)
def test_receiver_runtime_matches_numpy(mode, yc, graph, fs_scale):
    """fs_scale ≠ 1: 受像機の格子を生成側の格子と少しずらす (Ref-1 の水晶の格子と同じく、1H が小数サンプルになる)。"""
    _need_rust()
    from compositesim.runtime.receiver_rt import ReceiverRuntime

    tm = ntsc_240p() if mode == "240p" else ntsc_480i()
    enc = IdealEncoder(tm)
    img = color_bars(640, tm.height)
    xs = [enc.encode(img, frame_index=f) for f in range(3 if mode == "240p" else 2)]
    cfg = ReceiverConfig.for_timing(tm, width=640, yc=yc)
    fs = tm.fs * fs_scale
    ref = Receiver(fs, cfg)
    fr = [f for x in xs for f in ref.feed(x)]
    rt = ReceiverRuntime(fs, cfg, len(xs[0]), collect=True)
    fg = []
    for i, x in enumerate(xs):
        fg += rt.step(torch.tensor(x, dtype=torch.float32, device="cuda"))
        if graph and i == 0:
            rt.capture()
    assert rt.late == 0
    assert [f.index for f in fg] == [f.index for f in fr][: len(fg)] and len(fg) >= 2
    for a, b in zip(fr, fg):
        assert np.array_equal(a.rows, b.rows)
        if a.yuv.size:
            e = np.abs(a.yuv - b.yuv).max(axis=(1, 2))  # IRE
            assert e[0] < 1e-3 and e[1] < 2e-4 and e[2] < 2e-4, (a.index, e)


def test_chain_runtime_smoke(l0_240p):
    _need_rust()
    from compositesim.runtime.chain import ChainRuntime, HostSource, summarize

    tm, xs = l0_240p
    n = len(xs[0])
    cfg = ReceiverConfig.for_timing(tm, width=320)
    rt = ChainRuntime(HostSource(xs, n), tm.fs, n, ChannelConfig(length=50.0), cfg)
    for i in range(len(xs)):
        rt.step()
        if i == 0:
            rt.capture()
    s = summarize(rt.timings, skip=1)
    assert rt.rx.late == 0 and s["wall_ms"] > 0
    rgb = rt.rgb().cpu().numpy()
    assert rgb.shape == (2 * tm.height, 320, 3) and np.isfinite(rgb).all()
    # カラーバーの 8 本が描かれている (表示の中央のラインで、輝度の段の数)
    row = rgb[tm.height].mean(axis=1)
    assert np.ptp(row) > 0.3


# ---- Ref-1 の生成側 (GPU) -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ref1():
    from compositesim.circuit.ref1_sim import Ref1Model, oscillator_grid

    tm = ntsc_240p()
    T, _ = oscillator_grid()
    model = Ref1Model(tm, T)
    codes = model.gen.quantize(color_bars(model.gen.cfg.width_px, tm.height, 0.75))
    n = tm.samples_per_line * tm.lines_per_frame
    start = 40 * tm.samples_per_line
    path = CACHE / f"cmp_ref1_{start}_{n}.npy"
    if path.exists():
        y_ref = np.load(path)
    else:
        y_ref = model.simulate(start, n, codes, method="table").y
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, y_ref)
    return model, codes, n, start, y_ref


def test_ref1_gpu_matches_table(ref1):
    from compositesim.runtime.ref1_gpu import LATENCY, Ref1Gpu

    model, codes, n, start, y_ref = ref1
    g = Ref1Gpu(model, n, codes, start=start, passes=2)
    y = g.step().double().cpu().numpy()  # 絶対 [start − 2, start + n − 2)
    k = np.arange(start, start + n - LATENCY)
    err = np.abs(y[k - start + LATENCY] - y_ref[k - start])[2000:]  # 最初の数百 ns は初期状態の違い
    assert err.max() / np.ptp(y_ref) < 2e-6


def test_ref1_gpu_choose_passes(ref1):
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, codes, n, start, _ = ref1
    passes, est = Ref1Gpu.choose_passes(model, n, codes, budget=1e-5, max_passes=3, start=start)
    assert passes == 2
    assert est[0] > 1e-5 > est[1] and est[2] <= est[1]
