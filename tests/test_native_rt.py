"""本番のランタイム (Rust + wgpu、`native/runtime`) を、参照 (float64 の逐次、PyTorch 版) と比べる。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from compositesim.runtime import native_rt
from compositesim.runtime.export import BundleWriter, linear_block
from compositesim.runtime.lti import TapSystem, fold_fir

pytestmark = pytest.mark.skipif(not native_rt.available(), reason="cargo も DLL もない")
CACHE = Path(__file__).resolve().parents[1] / "out" / "cache"


def torch_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _sequential(A, B, C, D, u, x0):
    x, ys = x0.copy(), []
    for k in range(u.shape[0]):
        ys.append(C @ x + D @ u[k])
        x = A @ x + B @ u[k]
    return np.array(ys), x


def _test_system(rng, m=3, p=2):
    """遅いモード (0.999、振動)、速いモード、縮退に近い組 (0.6 の 3 重のジョルダン鎖)、0 (遅延) を混ぜた系。"""
    blocks = [np.array([[0.999]]), 0.97 * np.array([[np.cos(0.2), -np.sin(0.2)], [np.sin(0.2), np.cos(0.2)]]),
              np.array([[0.6, 1.0, 0.0], [0.0, 0.6, 1.0], [0.0, 0.0, 0.6]]), np.array([[0.05]]), np.zeros((2, 2))]  # fmt: skip
    d = sum(len(b) for b in blocks)
    A = np.zeros((d, d))
    o = 0
    for b in blocks:
        A[o : o + len(b), o : o + len(b)] = b
        o += len(b)
    A[7, 8] = 1.0
    return (
        A,
        rng.standard_normal((d, m)),
        rng.standard_normal((p, d)),
        rng.standard_normal((p, m)),
    )


def _taps_values(sys: TapSystem, sig: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """信号の列 (前に履歴) から、各サンプルのタップの値 (N, m)。"""
    H = hist.shape[0]
    ext = np.concatenate([hist, sig])
    return np.stack([ext[H - lag : H - lag + len(sig), s] for s, lag in sys.taps], axis=1)


@pytest.mark.parametrize(
    "kind,L",
    [("identity", 35), ("lag1", 35), ("fir7", 35), ("lag1", 70), ("identity", 16)],
)
def test_linear_block_matches_sequential(tmp_path, kind, L):
    """チャンク行列積 + モードのスキャン (WGSL) を、float64 の逐次と 3 フレーム比べる (状態の持ち越しを含む)。"""
    rng = np.random.default_rng(5)
    A, B, C, D = _test_system(rng)
    if kind == "identity":
        sys = TapSystem(A, B, C, D, [(0, 0), (1, 0), (2, 0)])
    elif kind == "lag1":
        sys = TapSystem(A, B, C, D, [(0, 0), (1, 1), (0, 1)])
    else:
        sys = fold_fir(
            TapSystem(A, B, C, D, [(0, 0), (1, 1), (0, 1)]),
            {0: (0, np.ones(1)), 1: (0, rng.standard_normal(7))},
        )
    n_sig = 1 + max(s for s, _ in sys.taps)
    H = max(lag for _, lag in sys.taps)
    n = L * 400
    x0 = rng.standard_normal(A.shape[0])
    hist = rng.standard_normal((H, n_sig))
    bw = BundleWriter()
    dims = linear_block(bw, "blk", sys, n, L, x0, hist)
    path = bw.save(tmp_path / "b")
    frames = 3
    sig = rng.standard_normal((frames * n, n_sig))
    y, info = native_rt.linear_run(
        path,
        "blk",
        sig.reshape(frames, n, n_sig).astype(np.float32),
        dims["p"],
        checked=True,
    )
    y_ref, _ = _sequential(A, sys.B, C, sys.D, _taps_values(sys, sig, hist), x0)
    err = np.abs(y.reshape(-1, dims["p"]) - y_ref).max() / np.abs(y_ref).max()
    assert err < 5e-6, (err, dims, info.get("gpu"))


def test_linear_block_bits(tmp_path):
    """入力が u32 のビット (信号 i = ビット i、値は scale 倍) の窓。"""
    rng = np.random.default_rng(6)
    A, B, C, D = _test_system(rng, m=6)
    sys = TapSystem(A, B, C, D, [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)])
    L, n, scale = 35, 35 * 300, 5.0
    x0 = rng.standard_normal(A.shape[0])
    bw = BundleWriter()
    h0 = np.array([5], dtype=np.uint32)
    dims = linear_block(bw, "blk", sys, n, L, x0, h0, bits=True, scale=scale, R=64)
    path = bw.save(tmp_path / "b")
    frames = 2
    words = rng.integers(0, 8, size=frames * n).astype(np.uint32)
    y, _ = native_rt.linear_run(path, "blk", words.reshape(frames, n), dims["p"], checked=True)
    bits = ((np.concatenate([h0, words])[:, None] >> np.arange(3)) & 1).astype(float) * scale
    y_ref, _ = _sequential(A, B, C, D, _taps_values(sys, bits[1:], bits[:1]), x0)
    err = np.abs(y.reshape(-1, dims["p"]) - y_ref).max() / np.abs(y_ref).max()
    assert err < 5e-6, err


# ---- Ref-1 の生成側 ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ref1_bundle(tmp_path_factory):
    from compositesim.circuit.ref1_sim import Ref1Model, oscillator_grid
    from compositesim.patterns import color_bars
    from compositesim.runtime.export import export_ref1
    from compositesim.runtime.ref1_gpu import Ref1Gpu
    from compositesim.timing import ntsc_240p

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
    g = Ref1Gpu(model, n, codes, start=start, passes=2, device="cpu")
    bundle = tmp_path_factory.mktemp("ref1")
    export_ref1(g, bundle)
    return model, codes, n, start, y_ref, bundle


def test_ref1_native_matches_table(ref1_bundle):
    """本番のランタイムの Ref-1 (WGSL、論理出力のビット → 出力段) を、表の参照と比べる (`Ref1Gpu` と同じ基準)。"""
    from compositesim.runtime.ref1_gpu import LATENCY

    _, _, n, start, y_ref, bundle = ref1_bundle
    y, _ = native_rt.ref1_run(bundle, 1, n, checked=True)
    k = np.arange(start, start + n - LATENCY)
    err = np.abs(y[0][k - start + LATENCY] - y_ref[k - start])[2000:]
    assert err.max() / np.ptp(y_ref) < 2e-6


@pytest.mark.skipif(not torch_cuda(), reason="CUDA がない")
def test_ref1_native_matches_cuda(ref1_bundle):
    """3 フレーム (状態と履歴の持ち越し、最初のフレームの扱い) を PyTorch 版 (`Ref1Gpu`) と比べる。"""
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, codes, n, start, y_ref, bundle = ref1_bundle
    y, _ = native_rt.ref1_run(bundle, 3, n)
    g = Ref1Gpu(model, n, codes, start=start, passes=2)
    yc = np.stack([g.step().double().cpu().numpy() for _ in range(3)])
    assert np.abs(y - yc).max() / np.ptp(y_ref) < 3e-6


# ---- 受像機・伝送路・鎖 ----


def _bars_l0(frames: int):
    from compositesim.encoder_ideal import IdealEncoder
    from compositesim.patterns import color_bars
    from compositesim.timing import ntsc_240p

    tm = ntsc_240p()
    enc = IdealEncoder(tm)
    img = color_bars(640, tm.height)
    return tm, np.stack([enc.encode(img, frame_index=f) for f in range(frames)]).astype(np.float32)


def _fields_rows(fields):
    return np.concatenate([f.rows for f in fields]), np.concatenate([f.yuv.transpose(1, 2, 0) for f in fields])


def _check_rows(rows, idx, r_rows, r_yuv, tol=(1e-3, 2e-4, 2e-4), slope_px: float = 0.0):
    """描いた順の行 (本番) と、参照のフィールドの行を、共通の長さで比べる (IRE)。

    slope_px: 横の傾き (IRE/画素) に比例して許す量 (画素)。float32 の時刻・フィルタの誤差は急な段差で傾き倍に見える。
    """
    k = min(len(r_rows), len(idx))
    assert k >= 400
    assert np.array_equal(r_rows[:k], idx[:k])
    ref = r_yuv[:k]
    lim = np.asarray(tol)[None, None, :] + slope_px * np.abs(np.gradient(ref, axis=1))
    over = np.abs(rows[:k] - ref) / lim
    assert over.max() < 1.0, (np.abs(rows[:k] - ref).max(axis=(0, 1)), over.max(axis=(0, 1)))


@pytest.mark.parametrize("yc", ["comb", "trap"])
def test_receiver_native_matches_numpy(tmp_path, yc):
    """受像機 (段 1、Rust の遅いパス、段 2、表示) を NumPy 版の Receiver と描いた行で比べる。"""
    from compositesim.receiver import Receiver, ReceiverConfig
    from compositesim.runtime.export import export_receiver

    tm, xs = _bars_l0(3)
    cfg = ReceiverConfig.for_timing(tm, width=640, yc=yc)
    d = export_receiver(tmp_path, tm.fs, cfg, xs.shape[1])
    _, info, rows, idx = native_rt.chain_run(tmp_path, len(xs), (d["H2"], d["W"]), xs, max_rows=2000)
    assert info["late"] == 0
    ref = Receiver(tm.fs, cfg)
    _check_rows(rows, idx, *_fields_rows([f for x in xs for f in ref.feed(x.astype(np.float64))]))


def test_channel_native_matches_numpy(tmp_path):
    """伝送路 (ケーブルの反射、クロストーク、ハム) → 受像機を、NumPy 版の Channel + Receiver と比べる。"""
    from compositesim.channel import Channel, ChannelConfig
    from compositesim.receiver import Receiver, ReceiverConfig
    from compositesim.runtime.export import export_chain

    tm, xs = _bars_l0(3)
    ccfg = ChannelConfig(length=150, r_source=37.5, r_load=150, crosstalk=0.5, hum_v=0.03, hum_freq=50, hum_harmonics=(0.3,), hum_phase=0.7)
    rcfg = ReceiverConfig.for_timing(tm, width=640, yc="comb")
    d = export_chain(tmp_path, tm.fs, xs.shape[1], channel=ccfg, receiver=rcfg)
    _, info, rows, idx = native_rt.chain_run(tmp_path, len(xs), (d["rx"]["H2"], d["rx"]["W"]), xs, max_rows=2000)
    assert info["late"] == 0
    ch, ref = Channel(tm.fs, ccfg), Receiver(tm.fs, rcfg)
    # 反射で段差が急になる (画面の右端で 70 IRE/画素)。CUDA 版も NumPy 版から同じ程度ずれる
    _check_rows(rows, idx, *_fields_rows([f for x in xs for f in ref.feed(ch.process(x.astype(np.float64)))]), slope_px=2e-5)


@pytest.mark.skipif(not torch_cuda(), reason="CUDA がない")
def test_channel_noise_matches_cuda(tmp_path):
    """雑音は Triton の tl.randn と同じ Philox の列にしてあるので、CUDA 版の鎖とそのまま一致する。"""
    from compositesim.channel import ChannelConfig
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.chain import ChainRuntime, HostSource
    from compositesim.runtime.export import export_chain

    tm, xs = _bars_l0(3)
    ccfg = ChannelConfig(noise_rms=0.01, seed=3)
    rcfg = ReceiverConfig.for_timing(tm, width=640, yc="comb")
    n = xs.shape[1]
    d = export_chain(tmp_path, tm.fs, n, channel=ccfg, receiver=rcfg)
    _, info, rows, idx = native_rt.chain_run(tmp_path, len(xs), (d["rx"]["H2"], d["rx"]["W"]), xs, max_rows=2000)
    rt = ChainRuntime(HostSource(list(xs), n), tm.fs, n, channel=ccfg, receiver=rcfg, collect=True)
    _check_rows(rows, idx, *_fields_rows([f for _ in xs for f in rt.step()]))


@pytest.mark.skipif(not torch_cuda(), reason="CUDA がない")
def test_ref1_chain_native_matches_cuda(ref1_bundle, tmp_path):
    """Ref-1 の回路 → 伝送路 → 受像機の鎖全体を、CUDA 版の ChainRuntime (Ref1Source) と比べる。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.chain import ChainRuntime, Ref1Source
    from compositesim.runtime.export import export_chain
    from compositesim.runtime.ref1_gpu import LATENCY, Ref1Gpu

    model, codes = ref1_bundle[:2]
    fsc = 1.0 / (8 * model.T)
    vt = model.gen.video_timing(fsc)
    n, start, fs = vt.samples_per_frame, vt.frame_offset(0) + LATENCY, 1.0 / model.T
    rcfg = ReceiverConfig.for_timing(vt, width=640, picture=model.gen.picture_window(fsc), yc="comb")
    d = export_chain(tmp_path, fs, n, receiver=rcfg, ref1=Ref1Gpu(model, n, codes, start=start, passes=2, device="cpu"))
    _, info, rows, idx = native_rt.chain_run(tmp_path, 3, (d["rx"]["H2"], d["rx"]["W"]), max_rows=2000)
    assert info["late"] == 0
    rt = ChainRuntime(Ref1Source(Ref1Gpu(model, n, codes, start=start, passes=2)), fs, n, receiver=rcfg, collect=True)
    _check_rows(rows, idx, *_fields_rows([f for _ in range(3) for f in rt.step()]))


def test_native_chain_api(tmp_path):
    """エミュレータ向けの C ABI: パイプライン (submit + flush) の表示が、同期 (step) と同じになる。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_receiver

    tm, xs = _bars_l0(3)
    export_receiver(tmp_path, tm.fs, ReceiverConfig.for_timing(tm, width=640, yc="comb"), xs.shape[1])
    a, b = native_rt.NativeChain(tmp_path), native_rt.NativeChain(tmp_path)
    assert (a.n, a.H2, a.W, a.host_source) == (xs.shape[1], 2 * tm.height, 640, True)
    for x in xs:
        a.step(x)
        b.submit(x)
    b.flush()
    ya, yb = a.yuv(), b.yuv()
    assert np.abs(ya).max() > 50 and np.array_equal(ya, yb)
    rgba = a.rgba()
    assert rgba.shape == (2 * tm.height, 640, 4) and (rgba[..., 3] == 255).all()
    assert a.info()["late"] == 0
    a.close()
    b.close()
