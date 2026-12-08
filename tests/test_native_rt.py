"""本番のランタイム (Rust + wgpu、`native/runtime`) を、参照 (float64 の逐次、PyTorch 版) と比べる。"""

from __future__ import annotations

import json
import shutil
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
    dims = linear_block(bw, "blk", sys, n, L, x0, hist, rec=False)  # 行列積 (系の状態 9 は REC_MAX_D 以下)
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


@pytest.mark.parametrize("n_sig,H,L", [(3, 4, 16), (7, 4, 20), (2, 2, 18), (4, 1, 35), (3, 1, 35)])
def test_linear_block_rec(tmp_path, n_sig, H, L):
    """漸化式のブロック (rec): 入力の行がチャンクの先頭で 16 B にそろうとき (履歴 × 語数と L × 語数が 4 の倍数) は
    入力を vec4 で gv 行 (gv · 語数が 4 の倍数) ずつ読む。そろわない形 (最後) も含めて float64 の逐次と 3 フレーム比べる。"""
    rng = np.random.default_rng(11)
    blocks = [np.array([[0.999]]), 0.97 * np.array([[np.cos(0.2), -np.sin(0.2)], [np.sin(0.2), np.cos(0.2)]]),
              np.array([[0.6, 1.0, 0.0], [0.0, 0.6, 1.0], [0.0, 0.0, 0.6]]), np.array([[0.05]])]  # fmt: skip
    d = sum(len(b) for b in blocks)
    A = np.zeros((d, d))
    o = 0
    for b in blocks:
        A[o : o + len(b), o : o + len(b)] = b
        o += len(b)
    taps = [(i % n_sig, (i * 3) % (H + 1)) for i in range(n_sig + 2)] + [(0, H)]
    sys = TapSystem(A, rng.standard_normal((d, len(taps))), rng.standard_normal((2, d)), rng.standard_normal((2, len(taps))), taps)
    n = L * 300
    x0 = rng.standard_normal(d)
    hist = rng.standard_normal((H, n_sig))
    bw = BundleWriter()
    dims = linear_block(bw, "blk", sys, n, L, x0, hist, rec=True)
    assert dims["rec"]
    path = bw.save(tmp_path / "b")
    frames = 3
    sig = rng.standard_normal((frames * n, n_sig))
    y, _ = native_rt.linear_run(path, "blk", sig.reshape(frames, n, n_sig).astype(np.float32), dims["p"], checked=True)
    y_ref, _ = _sequential(A, sys.B, sys.C, sys.D, _taps_values(sys, sig, hist), x0)
    err = np.abs(y.reshape(-1, dims["p"]) - y_ref).max() / np.abs(y_ref).max()
    assert err < 5e-6, err


@pytest.mark.parametrize("hold,L,H", [(None, 35, 1), ((2, 0), 20, 1), ((2, 1), 20, 1), ((3, 2), 30, 2)])
def test_linear_block_bits(tmp_path, hold, L, H):
    """入力が u32 のビット (信号 i = ビット i、値は scale 倍) の窓。

    hold = (P, φ): 入力がサンプル [P·c + φ, P·c + φ + P) の中で一定 (論理出力がクロックで変わる) とし、窓の行をスロットにまとめる。
    """
    rng = np.random.default_rng(6)
    taps = [(s, lag) for lag in range(H + 1) for s in range(3)]
    A, B, C, D = _test_system(rng, m=len(taps))
    sys = TapSystem(A, B, C, D, taps)
    n, scale, frames = L * 300, 5.0, 2
    x0 = rng.standard_normal(A.shape[0])
    ext = rng.integers(0, 8, size=H + frames * n).astype(np.uint32)  # 行 −H から (履歴 + フレーム)
    if hold is not None:
        grp = (np.arange(-H, frames * n) - hold[1]) // hold[0]
        ext = ext[grp - grp[0]]  # 組の中は同じ語
    bw = BundleWriter()
    dims = linear_block(bw, "blk", sys, n, L, x0, ext[:H], bits=True, scale=scale, R=64, hold=hold, rec=False)
    assert dims["slots"] == (L + H if hold is None else len(np.unique(grp[: L + H])))
    path = bw.save(tmp_path / "b")
    y, _ = native_rt.linear_run(path, "blk", ext[H:].reshape(frames, n), dims["p"], checked=True)
    bits = ((ext[:, None] >> np.arange(3)) & 1).astype(float) * scale
    y_ref, _ = _sequential(A, B, C, D, _taps_values(sys, bits[H:], bits[:H]), x0)
    err = np.abs(y.reshape(-1, dims["p"]) - y_ref).max() / np.abs(y_ref).max()
    assert err < 5e-6, err


@pytest.mark.parametrize("H", [1, 2])
def test_linear_block_typed(tmp_path, H):
    """窓を画素の種類ごとのスロットにし、論理信号を窓の模様の表にする (`window_plan`、`linear_block(typed=…)`)。

    画素は 6 サンプル幅で、ラインの長さ (182) は 6 の倍数でない (チャンクの種類が 3 つ)。画素の値はフレームごとに変える。
    最初のフレームの前の履歴は、論理信号が周期の値 (フレームの終わり) と違う (チャンク 0 の履歴の行は語から足す)。
    """
    from compositesim.runtime.export import TYPED_R

    rng = np.random.default_rng(7)
    sh, nw, n_sig = 2, 3, 6
    taps = [(s, lag) for lag in range(H + 1) for s in range(n_sig)]
    A, B, C, D = _test_system(rng, m=len(taps))
    sys = TapSystem(A, B, C, D, taps)
    line, L, frames, scale = 182, 20, 2, 5.0
    n = line * 30
    i, ln = np.arange(n) % line, np.arange(n) // line
    act = (i >= 60) & (i < 60 + 6 * 16)
    pix = np.where(act, ln * 16 + (i - 60) // 6, -1)
    tb = (1 * (i < 8) | 2 * ((i >= 10) & (i < 20)) | (1 << 5)).astype(np.int64)
    codes = rng.integers(0, 1 << nw, size=(frames, pix.max() + 1))
    words = np.stack([tb | (np.where(pix >= 0, codes[f][np.maximum(pix, 0)], 0) << sh) for f in range(frames)])
    hist = np.full(H, 1 | 2, dtype=np.int64)  # 周期の終わり (1 << 5) と違う論理信号、画素なし
    x0 = rng.standard_normal(A.shape[0])
    bw = BundleWriter()
    dims = linear_block(bw, "blk", sys, n, L, x0, hist.astype(np.uint32), bits=True, scale=scale, typed=(pix, tb, sh, nw), rec=False)
    assert dims["types"] == 3 and dims["R"] == TYPED_R, dims
    path = bw.save(tmp_path / "b")
    y, _ = native_rt.linear_run(path, "blk", words.astype(np.uint32), dims["p"], checked=True)
    ext = np.concatenate([hist, words.reshape(-1)])
    bits = ((ext[:, None] >> np.arange(n_sig)) & 1).astype(float) * scale
    y_ref, _ = _sequential(A, B, C, D, _taps_values(sys, bits[H:], bits[:H]), x0)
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


@pytest.fixture(scope="module", params=[1e-7, 3e-6], ids=["tol1e-7", "tol3e-6"])
def ref1_reduced(ref1_bundle, tmp_path_factory, request):
    """モード C: 線形ブロック a・b・n を平衡化で縮め (b と n は漸化式のカーネル)、変調器の表の弱い記憶の項を落としたバンドル。"""
    from compositesim.runtime.export import export_ref1
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, codes, n, start = ref1_bundle[:4]
    path = tmp_path_factory.mktemp("ref1_red")
    d = export_ref1(Ref1Gpu(model, n, codes, start=start, passes=2, device="cpu"), path, reduce=request.param)
    return path, d, request.param


def test_ref1_reduced_matches_table(ref1_bundle, ref1_reduced):
    """縮めた Ref-1 も、表の参照との差は縮めないものと同じ基準 (float32 の丸めの程度) に入る。"""
    from compositesim.runtime.ref1_gpu import LATENCY

    _, _, n, start, y_ref, _ = ref1_bundle
    path, d, tol = ref1_reduced
    dims = d["dims"]
    assert dims["a"]["d"] < 0.6 * dims["a"]["d_full"] and dims["b"]["d"] <= 8 and dims["n"]["d"] <= 8
    assert dims["b"]["rec"] and dims["n"]["rec"] and not dims["a"]["rec"]
    m = dims["mod"]
    assert m["nv"] < m["nv_full"] and m["bound"] <= tol and m["nv"] % 4
    y, _ = native_rt.ref1_run(path, 1, n, checked=True)
    k = np.arange(start, start + n - LATENCY)
    err = np.abs(y[0][k - start + LATENCY] - y_ref[k - start])[2000:]
    assert err.max() / np.ptp(y_ref) < 2e-6


def test_mod_fac_bound_covers_stress(ref1_bundle):
    """変調器の記憶の差 s'[k−1−j] − s'[k−1] の上限 (`_fac_bound`) が、画素ごとに補色を交互にした縞で破れない。"""
    from compositesim.circuit.ref1 import V_LOGIC
    from compositesim.runtime.export import _fac_bound
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, _, n, start = ref1_bundle[:4]
    H, W = model.gen.timing.height, model.gen.cfg.width_px
    cols = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1], [1, 1, 0], [0, 1, 0], [1, 0, 1]], float)
    x = np.arange(W)
    img = np.broadcast_to(cols[2 * ((x // 16) % 3) + (x % 2)], (H, W, 3))
    g = Ref1Gpu(model, n, model.gen.quantize(img), start=start, passes=2, device="cpu")
    fmax = _fac_bound(g)
    m = 40 * 910  # 40 ライン
    tb, pix, cb = (np.asarray(v.numpy(), dtype=np.int64) for v in (g.tbits[:m], g.pix[:m], g.cbits))
    bits = tb | np.where(pix >= 0, cb[np.clip(pix, 0, None)], 0)
    S = ((bits[:, None] >> np.arange(len(g.sig_names))) & 1).astype(float)
    Sp = np.vstack([S[:1], S[:-1]])
    sa = g.sys_a
    V = np.stack([(S if lag == 0 else Sp)[:, sg] for sg, lag in sa.taps], axis=1) * V_LOGIC
    xs = sa.steady_state(V[0])
    BV = V @ sa.B.T
    s = np.empty((m, 2))
    for k in range(m):
        s[k] = sa.C[:2] @ xs
        xs = sa.A @ xs + BV[k]
    s += V @ sa.D[:2].T
    sp = s[1:-1] - (s[2:] - 2 * s[1:-1] + s[:-2]) / 12
    for jj in range(1, len(fmax) + 1):
        f = np.abs(sp[:-jj] - sp[jj:]).max()
        assert 0.3 * fmax[jj - 1] < f <= fmax[jj - 1], (jj, f, fmax)


def test_mod_q16_pack(ref1_bundle):
    """変調器の表の詰め方 (モード C): 16 ビットの項をシェーダと同じ式で戻した係数は刻みの半分 (2^{e−1}) に入り、
    f32 の項はビットが同じ。F は落とさず、上限は tol 以下で、1 セルの vec4 の数は全部を f32 で持つより少ない。"""
    from compositesim.runtime.export import mod_pack, mod_terms, mod_unpack
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, codes, n, start = ref1_bundle[:4]
    g = Ref1Gpu(model, n, codes, start=start, passes=2, device="cpu")
    coef = g.mod_coef.double().cpu().numpy()
    NT, J = coef.shape[-2:]
    _, df = mod_terms(g, None)
    assert df["q16"] == 0 and df["nv"] == df["nv_full"] and df["terms"] == df["terms_full"]
    for tol in (1e-7, 3e-6):
        slots, d = mod_terms(g, tol)
        assert d["bound"] <= tol and d["nv"] < d["nv_full"] and d["q16"] > 0 and d["nv"] % 4 and len(slots) == 4 * d["nv"]
        dec = mod_unpack(mod_pack(coef, slots), slots, NT, J)
        seen = set()
        for kind, t0, j0, e0, t1, j1, e1 in slots:
            if kind == 0:
                assert np.array_equal(dec[..., t0, j0], coef[..., t0, j0].astype(np.float32))
                seen.add((t0, j0))
            elif kind == 1:
                for t, j, e in ((t0, j0, e0), (t1, j1, e1)):
                    if t >= 0:
                        assert np.abs(dec[..., t, j] - coef[..., t, j]).max() <= 2.0 ** (e - 1)
                        seen.add((t, j))
        assert len(seen) == d["terms"] and all((t, 0) in seen for t in range(g.r_ext + 1))


def _f_group_run(g, kw, kp, ky, NL, seg_ids, seg, warm):
    """出力段の F 群 (`Ref1Gpu._out_kernel` と同じ漸化式) を float64 で、区間ごとに warm 行のウォームアップから流す。
    kw・kp・ky は `Ref1Gpu._kernel` への入力 (行 = サンプル + g.warm)。返り値は区間の行の出力 (区間, seg)。"""
    Ad, BN0, BN1, Cv, DvN0, Cy, DyN0, DyN1 = (m.double().cpu().numpy() for m in g.kmats)
    D, NN = Ad.shape[0], BN0.shape[1]
    lo0, inv0, n0s, lo1, inv1, n1s = g.tab_par
    c3 = g.tab_coef.double().cpu().numpy().reshape(n0s, n1s, -1)

    def bw(t):
        u = 1.0 - t
        return np.stack([u**3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6], axis=-1)

    m = len(seg_ids)
    x = np.broadcast_to(g.xF0.double().cpu().numpy()[:D], (m, D)).copy()
    Nk = np.broadcast_to(np.pad(NL, (0, NN - len(NL))), (m, NN)).copy()
    Np = Nk.copy()
    ys = []
    for i in range(warm + seg):
        r = seg_ids * seg - warm + i + g.warm
        if i >= warm:
            ys.append((x @ Cy.T + ky[r, : Cy.shape[0]] + Nk @ DyN1.T + Np @ DyN0.T)[:, 0])
        xt = x @ Ad.T + kw[r, :D] + Nk @ BN0.T
        p = xt @ Cv.T + kp[r, : Cv.shape[0]] + Nk @ DvN0.T
        acc = np.zeros((m, c3.shape[2]))
        u0, u1 = (p[:, 0] - lo0) * inv0, (p[:, 1] - lo1) * inv1
        i0, i1 = np.clip(np.floor(u0).astype(int), 1, n0s - 3), np.clip(np.floor(u1).astype(int), 1, n1s - 3)
        wa, wb = bw(np.clip(u0 - i0, 0, 1)), bw(np.clip(u1 - i1, 0, 1))
        for a in range(4):
            for b in range(4):
                acc += (wa[:, a] * wb[:, b])[:, None] * c3[i0 - 1 + a, i1 - 1 + b]
        x = xt + np.pad(acc, ((0, 0), (0, NN - acc.shape[1]))) @ BN1.T
        Np, Nk = Nk, np.pad(acc, ((0, 0), (0, NN - acc.shape[1])))
    return np.stack(ys, 1)


@pytest.mark.skipif(not torch_cuda(), reason="CUDA がない")
def test_out_warmup_converges(ref1_bundle):
    """本番の出力段の F 群のウォームアップ (`export.NATIVE_OUT_WARM` 行) の誤差を float64 で押さえる。

    CUDA 版の 2 フレーム目・固定点 2 回目の F 群への入力で、全区間を実装と同じ初期値 (xF0、前のフレームの最後の N) から
    流した出力と、ウォームアップ 64 行の出力の差が 1e-9 V 以下 (100 % のカラーバー (出力段の振れが最大) と画素ごとの乱数)。
    """
    from compositesim.patterns import color_bars
    from compositesim.runtime.export import NATIVE_OUT_SEG, NATIVE_OUT_WARM
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, _, n, start = ref1_bundle[:4]
    H, W = model.gen.timing.height, model.gen.cfg.width_px
    rng = np.random.default_rng(3)
    for img in (color_bars(W, H, 1.0), rng.random((H, W, 3))):
        g = Ref1Gpu(model, n, model.gen.quantize(img), start=start, passes=2, seg=NATIVE_OUT_SEG)
        cap = []
        kern = g._kernel

        def k2(kw, kp, ky, g=g, cap=cap, kern=kern):
            cap.append([v.double().cpu().numpy().copy() for v in (kw, kp, ky, g.N_last)])
            return kern(kw, kp, ky)

        g._kernel = k2
        for _ in range(2):
            g.step()
        seg_ids = np.arange(1, n // NATIVE_OUT_SEG)  # 区間 0 は前のフレームの履歴 (g.warm 行) までしか戻れない
        y = _f_group_run(g, *cap[-1], seg_ids, NATIVE_OUT_SEG, NATIVE_OUT_WARM)
        y_ref = _f_group_run(g, *cap[-1], seg_ids, NATIVE_OUT_SEG, 64)
        assert np.abs(y - y_ref).max() < 1e-9


@pytest.mark.skipif(not torch_cuda(), reason="CUDA がない")
def test_ref1_reduced_matches_cuda(ref1_bundle, ref1_reduced):
    """縮めた Ref-1 の 3 フレームを、縮めない PyTorch 版 (`Ref1Gpu`) と比べる (状態の持ち越しと固定点の 2 回目を含む)。"""
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, codes, n, start, y_ref, _ = ref1_bundle
    y, _ = native_rt.ref1_run(ref1_reduced[0], 3, n)
    g = Ref1Gpu(model, n, codes, start=start, passes=2)
    yc = np.stack([g.step().double().cpu().numpy() for _ in range(3)])
    assert np.abs(y - yc).max() / np.ptp(y_ref) < 3e-6


def test_ref1_out_batch_rows_identical(ref1_bundle, ref1_reduced, monkeypatch):
    """出力段の F 群 (n を融合) の、まとめて読み書きする行数 B (Adreno で表が大きいと既定 4、ほかは 2) と
    ワークグループの大きさ W を変えても、生成側の出力がビット単位で同じ (足す順は変わらない)。"""
    n = ref1_bundle[2]
    out = {}
    for wg, b in (("32", "2"), ("32", "4"), ("32", "3"), ("16", "4")):
        monkeypatch.setenv("CSRT_OUT_WG", wg)
        monkeypatch.setenv("CSRT_OUT_B", b)
        y, info = native_rt.ref1_run(ref1_reduced[0], 2, n)
        assert info["fused"]
        out[wg, b] = y
    base = out["32", "2"]
    for key, y in out.items():
        assert np.array_equal(y, base), key


def test_ref1_fused_scene_cut(ref1_bundle, ref1_reduced, tmp_path):
    """縮めた Ref-1 (線形ブロック n を出力段の F 群のカーネルに融合、固定点 2 回) を、場面の切り替わり
    (カラーバー → 白 → 黒 → カラーバー。固定点の 1 回目の誤差が最も大きい) で、融合しない固定点 4 回と比べる。
    画素はフレームごとに渡す (`set_pixels`)。"""
    from compositesim.patterns import color_bars
    from compositesim.runtime.export import export_ref1
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, codes, n, start = ref1_bundle[:4]
    path, _, tol = ref1_reduced
    ref = tmp_path / "ref"
    export_ref1(Ref1Gpu(model, n, codes, start=start, passes=4, device="cpu"), ref, reduce=tol, chunks={"n": 70})
    H, W = model.gen.timing.height, model.gen.cfg.width_px
    frames = [color_bars(W, H, 0.75)] * 2 + [np.ones((H, W, 3)), np.zeros((H, W, 3)), color_bars(W, H, 0.75)]
    pix = np.zeros((len(frames), H, W, 4), np.uint8)
    pix[..., :3] = np.round(np.stack(frames) * 255)
    pix[..., 3] = 255
    y, info = native_rt.ref1_run(path, len(frames), n, pixels=pix)
    yr, info_r = native_rt.ref1_run(ref, len(frames), n, pixels=pix)
    assert info["fused"] and not info_r["fused"]
    assert np.ptp(yr[2]) > 0.9 and np.abs(yr[2] - yr[3]).max() > 0.5  # 絵が本当に切り替わっている
    assert np.abs(y - yr).max() / np.ptp(yr) < 2e-6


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


@pytest.mark.parametrize("yc", ["comb", "trap"])
def test_receiver_light_native_matches_numpy(tmp_path, yc):
    """軽い受像機 (段 2 を 4fsc) を NumPy 版の LightReceiver と描いた行で比べる。くし形は輝度が奇数の相 (r2 の出力 3 つ)。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.receiver.light import LightReceiver
    from compositesim.runtime.export import export_receiver

    tm, xs = _bars_l0(3)
    cfg = ReceiverConfig.for_timing(tm, width=640, yc=yc)
    d = export_receiver(tmp_path, tm.fs, cfg, xs.shape[1], light_rx=True)
    assert d["dec"] == 2
    _, info, rows, idx = native_rt.chain_run(tmp_path, len(xs), (d["H2"], d["W"]), xs, max_rows=2000)
    assert info["late"] == 0
    ref = LightReceiver(tm.fs, cfg)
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


def _ref1_chain(model, codes, path, reduce=None, light_rx=False):
    """Ref-1 の回路 → 受像機 (くし形) の鎖のバンドルを書く。返り値: (n, start, fs, 受像機の設定, export_chain の返り値)。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain
    from compositesim.runtime.ref1_gpu import LATENCY, Ref1Gpu

    fsc = 1.0 / (8 * model.T)
    vt = model.gen.video_timing(fsc)
    n, start, fs = vt.samples_per_frame, vt.frame_offset(0) + LATENCY, 1.0 / model.T
    rcfg = ReceiverConfig.for_timing(vt, width=640, picture=model.gen.picture_window(fsc), yc="comb")
    d = export_chain(path, fs, n, receiver=rcfg, ref1=Ref1Gpu(model, n, codes, start=start, passes=2, device="cpu"), reduce=reduce,
                     light_rx=light_rx)  # fmt: skip
    return n, start, fs, rcfg, d


@pytest.mark.skipif(not torch_cuda(), reason="CUDA がない")
def test_ref1_chain_light_rx_matches_numpy(ref1_bundle, tmp_path):
    """Ref-1 の鎖 + 軽い受像機を、CUDA 版の Ref-1 の出力を NumPy 版の LightReceiver に通したものと比べる
    (Ref-1 の格子では 4fsc の 1H が整数でなく、段 2 のくし形が小数の遅延になる)。"""
    import torch

    from compositesim.receiver.light import LightReceiver
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, codes = ref1_bundle[:2]
    n, start, fs, rcfg, d = _ref1_chain(model, codes, tmp_path, light_rx=True)
    assert d["rx"]["nf2"] > 1
    _, info, rows, idx = native_rt.chain_run(tmp_path, 3, (d["rx"]["H2"], d["rx"]["W"]), max_rows=2000)
    assert info["late"] == 0
    g = Ref1Gpu(model, n, codes, start=start, passes=2)
    ref = LightReceiver(fs, rcfg)
    fields = [f for _ in range(3) for f in ref.feed(g.step().detach().to("cpu", torch.float64).numpy())]
    _check_rows(rows, idx, *_fields_rows(fields))


@pytest.mark.skipif(not torch_cuda(), reason="CUDA がない")
@pytest.mark.parametrize("reduce", [None, 1e-7], ids=["full", "reduced"])
def test_ref1_chain_native_matches_cuda(ref1_bundle, tmp_path, reduce):
    """Ref-1 の回路 → 伝送路 → 受像機の鎖全体を、CUDA 版の ChainRuntime (Ref1Source、縮めない) と比べる。

    縮めたときは、縮約の誤差 (線形ブロック a・b・n でそれぞれ上限 reduce [V]) が受像機 (色の BPF・検波・ACC) で数倍になる分を
    許容に足す (5 倍とする。TOL 1e-7 での実測は、縮めない本番との差が U 1.0e-4 IRE、float32 の差と合わせて CUDA 版と 2.1e-4 IRE)。
    """
    from compositesim.runtime.chain import ChainRuntime, Ref1Source
    from compositesim.runtime.ref1_gpu import Ref1Gpu
    from compositesim.timing import VOLTS_PER_IRE

    model, codes = ref1_bundle[:2]
    n, start, fs, rcfg, d = _ref1_chain(model, codes, tmp_path, reduce=reduce)
    _, info, rows, idx = native_rt.chain_run(tmp_path, 3, (d["rx"]["H2"], d["rx"]["W"]), max_rows=2000)
    assert info["late"] == 0
    rt = ChainRuntime(Ref1Source(Ref1Gpu(model, n, codes, start=start, passes=2)), fs, n, receiver=rcfg, collect=True)
    extra = 0.0 if reduce is None else 5 * 3 * reduce / VOLTS_PER_IRE
    _check_rows(rows, idx, *_fields_rows([f for _ in range(3) for f in rt.step()]), tol=tuple(t + extra for t in (1e-3, 2e-4, 2e-4)))


def _moving_box(codes, f):
    """カラーバーの上を横に動く白い四角 (フレーム f)。"""
    c = codes.copy()
    top = c.max()
    c[100:140, 20 + 30 * f : 60 + 30 * f] = top
    return c


def _code16(codes, bits):
    return (codes[..., 0] | (codes[..., 1] << bits) | (codes[..., 2] << 2 * bits)).astype(np.uint16)


def test_ref1_out_of_range_counts(ref1_bundle, tmp_path):
    """生成側の表の範囲外の数 (`oor`、変調器と出力段)。ふつうの絵では 0。表の原点をずらして全部を外すと 1 フレームちょうど n
    (重なりの行やウォームアップの行を二重に数えない)。一部が外れるときは、鎖 (G1 → 読み戻し → 遅いパス → 情報) の
    フレームごとの数が、生成側だけの実行 (`ref1_run`) と同じ。"""
    import json
    import shutil

    model, codes = ref1_bundle[:2]
    base = tmp_path / "base"
    _ref1_chain(model, codes, base)
    m0 = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    sc = m0["scalars"]
    width = {"ref1.lo": (sc["ref1.NS"] - 1) / sc["ref1.inv"], "ref1.lo0": (sc["ref1.n0"] - 1) / sc["ref1.inv0"],
             "ref1.lo1": (sc["ref1.n1"] - 1) / sc["ref1.inv1"]}  # fmt: skip

    def shifted(key, frac):
        d = tmp_path / f"{key}_{frac}"
        shutil.copytree(base, d)
        m = json.loads(json.dumps(m0))
        m["scalars"][key] += frac * width[key]
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        return d

    c = native_rt.NativeChain(base)
    n = c.n
    for _ in range(3):
        c.submit()
    c.flush()
    i = c.info()
    assert (i["oor_mod"], i["oor_out"], i["oor_mod_total"], i["oor_out_total"]) == (0, 0, 0, 0)
    c.close()
    assert native_rt.ref1_run(base, 2, n)[1]["oor"] == [[0, 0]] * 2
    assert all(f[0] == n for f in native_rt.ref1_run(shifted("ref1.lo", 2.0), 2, n)[1]["oor"])
    assert native_rt.ref1_run(shifted("ref1.lo0", 2.0), 2, n)[1]["oor"] == [[0, n]] * 2
    # 出力段の 2 本目のポートの範囲の下 40 % を外す (受像機は同期を保つ)
    d = shifted("ref1.lo1", -0.4)
    ref = native_rt.ref1_run(d, 4, n)[1]["oor"]
    assert all(f[0] == 0 and 0 < f[1] < n for f in ref), ref
    c = native_rt.NativeChain(d)
    got = []
    for f in range(4):
        if f < 2:
            c.step()
        else:
            c.submit()
            c.flush()
        i = c.info()
        got.append([i["oor_mod"], i["oor_out"]])
    assert got == ref
    assert i["oor_out_total"] == sum(f[1] for f in ref)
    c.close()


def test_native_pixels_formats(ref1_bundle, tmp_path):
    """画素の入力 (エミュレータ組み込み): バンドルに焼いた画素と、実行時に 3 つの形式で渡した画素で、表示がビット単位で同じになる。"""
    model, codes = ref1_bundle[:2]
    _ref1_chain(model, codes, tmp_path / "baked")
    _ref1_chain(model, np.zeros_like(codes), tmp_path / "blank")
    a = native_rt.NativeChain(tmp_path / "baked")
    pw, ph, bits = a.pixel_size()
    assert (ph, pw) == codes.shape[:2]
    top = (1 << bits) - 1
    # RGBA8: コード c を v = rint(255 c / top) にすると、量子化で c に戻る
    v = np.rint(codes * 255.0 / top).astype(np.uint8)
    rgba = np.concatenate([v, np.full(codes.shape[:2] + (1,), 255, np.uint8)], axis=2)
    # パレット: 使っている色に番号をつける
    pal, index = np.unique(rgba.reshape(-1, 4).view(np.uint32)[:, 0], return_inverse=True)
    inputs = {"code16": (_code16(codes, bits), None), "rgba8": (rgba, None), "index8": (index.reshape(ph, pw).astype(np.uint8), pal)}
    for _ in range(3):
        a.step()
    ref = a.yuv()
    assert np.abs(ref).max() > 50
    a.close()
    for name, (pix, palette) in inputs.items():
        b = native_rt.NativeChain(tmp_path / "blank")
        if palette is not None:
            b.set_palette(palette)
        b.set_pixels(pix)
        for _ in range(3):
            b.step()
        assert np.array_equal(b.yuv(), ref), name
        b.close()
    # 行の間隔のある配列 (エミュレータのフレームバッファ) も同じ
    wide = np.zeros((ph, pw + 7), np.uint16)
    wide[:, :pw] = _code16(codes, bits)
    b = native_rt.NativeChain(tmp_path / "blank")
    b.set_pixels(wide[:, :pw])
    for _ in range(3):
        b.step()
    assert np.array_equal(b.yuv(), ref)
    with pytest.raises(RuntimeError):
        b.set_pixels(np.zeros((ph, pw - 1), np.uint16))
    b.close()


@pytest.mark.skipif(not torch_cuda(), reason="CUDA がない")
def test_native_pixels_dynamic_matches_cuda(ref1_bundle, tmp_path):
    """フレームごとに変わる画素 (動く四角) を、同期 (step) とパイプライン (submit) で流し、CUDA 版 (set_codes) と比べる。"""
    from compositesim.runtime.chain import ChainRuntime, Ref1Source
    from compositesim.runtime.ref1_gpu import Ref1Gpu

    model, codes = ref1_bundle[:2]
    n, start, fs, rcfg, _ = _ref1_chain(model, codes, tmp_path)
    frames = [_moving_box(codes, f) for f in range(4)]
    a, b = native_rt.NativeChain(tmp_path), native_rt.NativeChain(tmp_path)
    bits = a.pixel_size()[2]
    for c in frames:
        a.set_pixels(_code16(c, bits))
        a.step()
        b.set_pixels(_code16(c, bits))
        b.submit()
    b.flush()
    ya = a.yuv()
    assert np.array_equal(ya, b.yuv())
    assert np.array_equal(a.rgba(0, 2), a.rgba()[0::2])
    a.close()
    b.close()
    g = Ref1Gpu(model, n, codes, start=start, passes=2)
    rt = ChainRuntime(Ref1Source(g), fs, n, receiver=rcfg)
    for c in frames:
        g.set_codes(c)
        rt.step()
    yc = rt.rx.frame().cpu().numpy()
    lim = np.array([1e-3, 2e-4, 2e-4]) + 2e-5 * np.abs(np.gradient(yc, axis=1))
    assert (np.abs(ya - yc) / lim).max() < 1.0, np.abs(ya - yc).max(axis=(0, 1))
    # 表示が空でない
    assert np.abs(ya).max() > 50



@pytest.fixture(scope="module")
def light_model(ref1_bundle):
    from compositesim.circuit.ref1_light import build_light

    return build_light(ref1_bundle[0], ds=10)


def test_light_native_matches_float64(light_model, tmp_path):
    """軽い版 (モード L) の本番のランタイム (WGSL) を、同じ式の float64 (`simulate_light`) と比べる。

    RGBA8 で渡すフレームごとに変わる画素、遅いモードのフレームをまたぐ持ち越しを含む。差は float32 の丸めだけ。
    """
    from compositesim.circuit.ref1_light import simulate_light
    from compositesim.runtime.export import export_ref1_light

    lm = light_model
    rng = np.random.default_rng(1)
    H, W = lm.height, lm.width
    frames = [rng.integers(0, 16, (H, W, 3)), np.full((H, W, 3), 15), rng.integers(0, 16, (H, W, 3))]
    export_ref1_light(lm, tmp_path, codes=frames[0])
    top = (1 << lm.dac_bits) - 1
    pix = np.stack([np.concatenate([np.rint(f * 255.0 / top), np.full((H, W, 1), 255)], axis=-1) for f in frames]).astype(np.uint8)
    y, _ = native_rt.ref1_run(tmp_path, len(frames), lm.n, checked=True, pixels=pix)
    yr, _ = simulate_light(lm, frames)
    assert np.abs(y - yr).max() < 2e-6


def test_light_chain_close_to_full(ref1_bundle, light_model, tmp_path):
    """軽い版の鎖 (受像機の表示まで) を本番の Ref-1 の鎖と比べる。

    灰色 (基準の絵) はほぼ同じ。カラーバー (75 %) は線形化の誤差の分だけ違う (実測 PSNR 46 dB、最大 4/255)。
    """
    from compositesim.runtime.export import export_chain

    model, codes = ref1_bundle[:2]
    lm = light_model
    n, _, fs, rcfg, _ = _ref1_chain(model, codes, tmp_path / "full")
    export_chain(tmp_path / "light", fs, n, receiver=rcfg, ref1=lm, ref1_codes=codes)
    res = {}
    for nm, c in (("bars", codes), ("gray", np.full_like(codes, lm.ref))):
        out = {}
        for mode in ("full", "light"):
            nc = native_rt.NativeChain(tmp_path / mode)
            nc.set_pixels(_code16(c, lm.dac_bits))
            for _ in range(40):  # 結合コンデンサ (2 フレームほど) と受像機の AGC・ACC が落ち着くまで
                nc.step()
            assert nc.info()["late"] == 0
            out[mode] = nc.rgba(0, 2)[..., :3].astype(np.float64)
            nc.close()
        h, w = out["full"].shape[:2]
        d = (out["light"] - out["full"])[h // 20 : h - h // 20, w // 20 : w - w // 20]
        res[nm] = (10 * np.log10(255.0**2 / max(float(np.mean(d**2)), 1e-30)), np.abs(d).max())
    assert res["gray"][1] <= 2, res
    assert res["bars"][0] > 43 and res["bars"][1] <= 8, res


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


# ---- 実行中に変えるパラメータ (PLAN §13) ----

RX_SET = dict(hue_deg=20.0, saturation=1.3, contrast=0.8, brightness=5.0, h_hold=0.01, v_free=58.0, xtal_ppm=50.0, afc_fn=600.0,
              afc_zeta=0.9, apc_fn=300.0, apc_zeta=0.6, acc=False, killer=False)  # fmt: skip
CH_SET = dict(noise_rms=0.01, hum_v=0.02, hum_freq=50.0, crosstalk=0.5, length=30.0, r_source=37.5, r_load=150.0)


def _param_chain(path, frames=6, rx=None, ch=None, adjustable=False):
    """カラーバーの L0 → 伝送路 → 受像機 (くし形) の鎖のバンドル。返り値は入力のフレーム。"""
    from compositesim.channel import ChannelConfig
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain

    tm, xs = _bars_l0(frames)
    cfg = ReceiverConfig.for_timing(tm, width=640, yc="comb", **(rx or {}))
    export_chain(path, tm.fs, xs.shape[1], channel=ChannelConfig(**(ch or {})), receiver=cfg, adjustable=adjustable)
    return xs


def _param_run(path, xs, sets=(), submit=False):
    """xs を流す (sets: (フレーム, 名前, 値) をそのフレームの前に set_param)。返り値 (最後の表示の YUV, 情報)。"""
    nc = native_rt.NativeChain(path)
    for i, x in enumerate(xs):
        for f, nm, v in sets:
            if f == i:
                nc.set_param(nm, v)
        (nc.submit if submit else nc.step)(x)
    if submit:
        nc.flush()
    y, info = nc.yuv(), nc.info()
    nc.close()
    return y, info


def test_params_list_and_errors(tmp_path):
    """使えるパラメータの列 (受像機 14、伝送路は調整できる形だけ 7)、範囲の外・使えない項目・ない名前はエラー。"""
    _param_chain(tmp_path / "a", frames=1)
    _param_chain(tmp_path / "b", frames=1, adjustable=True)
    a, b = native_rt.NativeChain(tmp_path / "a"), native_rt.NativeChain(tmp_path / "b")
    pa, pb = a.params(), b.params()
    assert len(pa) == 14 and len(pb) == 21 and all(nm.startswith("rx.") for nm in pa)
    assert pa["rx.contrast"] == (0.0, 4.0, 1.0) and pa["rx.killer"][2] == 1.0
    assert 100 < pb["ch.length"][1] < 200 and pb["ch.r_load"][2] == 75.0
    assert a.get_param("ch.noise_rms") is None and a.get_param("rx.nothing") is None
    for nm, v in (("ch.noise_rms", 0.01), ("rx.nothing", 0.0), ("rx.hue_deg", 200.0), ("rx.v_free", float("nan"))):
        with pytest.raises(RuntimeError):
            a.set_param(nm, v)
    with pytest.raises(RuntimeError):
        b.set_param("ch.length", pb["ch.length"][1] + 1.0)
    b.set_param("rx.acc", 0.5)  # 真偽の項目は 0 でなければ 1
    assert b.get_param("rx.acc") == 1.0
    a.close()
    b.close()


def test_params_identity(tmp_path):
    """全部のパラメータを一度変えて元の値に戻すと (当てる経路を通る)、表示はビット単位で変えないときと同じ。"""
    xs = _param_chain(tmp_path, frames=3, adjustable=True)
    nc = native_rt.NativeChain(tmp_path)
    p = nc.params()
    nc.close()
    y0, _ = _param_run(tmp_path, xs)
    sets = [(0, nm, lo if v != lo else hi) for nm, (lo, hi, v) in p.items()] + [(0, nm, v) for nm, (_, _, v) in p.items()]
    y1, _ = _param_run(tmp_path, xs, sets)
    assert np.abs(y0).max() > 50 and np.array_equal(y0, y1)


def test_params_match_export(tmp_path):
    """受像機のパラメータを最初のフレームの前に変えると、その設定で書き出したバンドルと同じ表示 (遅いパスの定数は同じ式。
    ピクチャはバンドルでは段 2 に焼き込み、変えたときは表示の YUV に掛けるので f32 の丸めの分だけ違う)。"""
    xs = _param_chain(tmp_path / "a")
    _param_chain(tmp_path / "b", rx=RX_SET)
    ya, ia = _param_run(tmp_path / "a", xs, [(0, f"rx.{k}", float(v)) for k, v in RX_SET.items()])
    yb, ib = _param_run(tmp_path / "b", xs)
    y0, _ = _param_run(tmp_path / "a", xs)
    assert ia["late"] == ib["late"] == 0
    assert np.abs(ya - y0).max() > 10  # 変わっている
    assert np.abs(ya - yb).max() < 1e-3


def test_params_channel(tmp_path):
    """調整できる伝送路: ケーブルの FIR を Rust で作った形が、Python の FIR を焼き込んだ形と同じ表示 (雑音・ハム・クロストークも)。
    既定のバンドルで最初のフレームの前に変えると、その設定で書き出したのとビット単位で同じ。"""
    xs = _param_chain(tmp_path / "fixed", ch=CH_SET)
    _param_chain(tmp_path / "rt", ch=CH_SET, adjustable=True)
    _param_chain(tmp_path / "set", adjustable=True)
    yf, _ = _param_run(tmp_path / "fixed", xs)
    yr, ir = _param_run(tmp_path / "rt", xs)
    ys, _ = _param_run(tmp_path / "set", xs, [(0, f"ch.{k}", v) for k, v in CH_SET.items()])
    assert ir["late"] == 0 and ir["bundle_format"] == 2  # 版 1 のランタイムは調整できる伝送路を読み違える
    assert np.array_equal(yr, ys)
    assert np.abs(yr - yf).max() < 1e-3


def test_params_pipeline_matches_step(tmp_path):
    """途中で変えたパラメータは、パイプライン (submit、G1 を先に送る) でも同期 (step) と同じブロックから効く。"""
    xs = _param_chain(tmp_path, frames=6, adjustable=True)
    sets = [(2, "rx.hue_deg", 30.0), (2, "rx.xtal_ppm", 40.0), (3, "ch.noise_rms", 0.02), (3, "ch.length", 20.0),
            (4, "rx.v_free", 50.0), (4, "rx.brightness", -10.0)]  # fmt: skip
    ya, _ = _param_run(tmp_path, xs, sets)
    yb, _ = _param_run(tmp_path, xs, sets, submit=True)
    assert np.array_equal(ya, yb)


def test_versions(tmp_path):
    """C ABI の版 (DLL と Python・ヘッダ) と、バンドルの版 (manifest.json の format)。バンドルの版は使った項目が要る版
    (受像機だけなら 1) で、ランタイムは自分の版以下を読み、新しい版は鎖を作るときに止める。版のないバンドル (版を付ける
    前に書いたもの) は 1 として読む。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import BUNDLE_FORMAT, export_receiver

    lib = native_rt.load()
    assert lib.csrt_abi_version() == native_rt.ABI_VERSION
    hdr = (native_rt.CRATE / "include" / "compositesim_rt.h").read_text(encoding="utf-8")
    assert f"#define CSRT_ABI_VERSION {native_rt.ABI_VERSION}u" in hdr
    tm, xs = _bars_l0(1)
    base = tmp_path / "base"
    export_receiver(base, tm.fs, ReceiverConfig.for_timing(tm, width=640, yc="comb"), xs.shape[1])
    m0 = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    assert m0["format"] == 1 < BUNDLE_FORMAT
    for nm, fmt, ok in (("base", 1, 1), ("newest", BUNDLE_FORMAT, BUNDLE_FORMAT), ("newer", BUNDLE_FORMAT + 1, None),
                        ("zero", 0, None), ("none", None, 1)):  # fmt: skip
        d = tmp_path / nm
        if nm != "base":
            shutil.copytree(base, d)
            m = dict(m0)
            if fmt is None:
                del m["format"]
            else:
                m["format"] = fmt
            (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        if ok is None:
            with pytest.raises(RuntimeError, match="バンドルの版"):
                native_rt.NativeChain(d)
        else:
            c = native_rt.NativeChain(d)
            assert (c.info()["abi"], c.info()["bundle_format"]) == (native_rt.ABI_VERSION, ok)
            c.close()


def test_native_chain_worker(tmp_path, monkeypatch):
    """パイプラインの作業のスレッド: 作業が済んだ後 (次の submit の前) に読む表示は、渡したブロックの表示 (同期と同じ)。
    写さずに見る表示 (map_rgba) も同じ。スレッドを使わない形 (CSRT_WORKER=0) も、flush の後の表示が同期と同じ。"""
    import time

    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_receiver

    tm, xs = _bars_l0(3)
    xs = xs * np.linspace(0.6, 1.0, len(xs))[:, None]  # ブロックごとに表示を変える
    export_receiver(tmp_path, tm.fs, ReceiverConfig.for_timing(tm, width=640, yc="comb"), xs.shape[1])
    a, b = native_rt.NativeChain(tmp_path), native_rt.NativeChain(tmp_path)
    ref = []
    for x in xs:
        a.step(x)
        ref.append(a.rgba())
        assert np.array_equal(a.rgba_mapped(), ref[-1])
    got, mapped = [], []
    for x in xs:
        b.submit(x)
        time.sleep(0.1)  # 作業のスレッドが済ませる (1 ms ほど)
        got.append(b.rgba())
        mapped.append(b.rgba_mapped().copy())
    assert b.info()["worker"] == 1
    for f in range(len(xs)):
        assert np.array_equal(got[f], ref[f]) and np.array_equal(mapped[f], ref[f]), f
    assert not np.array_equal(ref[-1], ref[-2])
    b.flush()
    assert np.array_equal(b.rgba(), ref[-1])
    monkeypatch.setenv("CSRT_WORKER", "0")
    c = native_rt.NativeChain(tmp_path)
    for x in xs:
        c.submit(x)
    assert c.info()["worker"] == 0
    c.flush()
    assert np.array_equal(c.rgba_mapped(), ref[-1]) and np.array_equal(c.rgba(), ref[-1]) and np.array_equal(c.yuv(), a.yuv())
    for o in (a, b, c):
        o.close()


def test_native_chain_vk_matches_wgpu(ref1_bundle, tmp_path, monkeypatch):
    """Vulkan を直接使う経路 (既定。記録しておいたコマンドバッファを送る) と wgpu の経路 (CSRT_VK=0) で、鎖の表示が
    ビット単位で同じ (同じ SPIR-V と起動の順。画素の書き込み、パイプライン、同期、読み戻し、YUV の読み出し)。"""
    model, codes = ref1_bundle[:2]
    _ref1_chain(model, codes, tmp_path)
    frames = [_moving_box(codes, f) for f in range(4)]
    out = {}
    for vk in ("1", "0"):
        monkeypatch.setenv("CSRT_VK", vk)
        c = native_rt.NativeChain(tmp_path)
        bits = c.pixel_size()[2]
        got = []
        for f in frames:
            c.set_pixels(_code16(f, bits))
            c.submit()
            got.append(c.rgba().copy())
        c.flush()
        got.append(c.rgba_mapped().copy())
        for f in frames[:2]:
            c.set_pixels(_code16(f, bits))
            c.step()
            got.append(c.rgba(0, 2))
        got.append(c.yuv())
        out[vk] = (c.info()["vk"], got)
        c.close()
    if out["1"][0] == 0:
        pytest.skip("Vulkan を直接使う経路が使えない (Vulkan でない)")
    assert out["0"][0] == 0
    for i, (x, y) in enumerate(zip(out["1"][1], out["0"][1])):
        assert np.array_equal(x, y), i
    assert not np.array_equal(out["1"][1][0], out["1"][1][3])


def _demo_frame(w: int, h: int, f: int) -> np.ndarray:
    """`examples/emu_demo.c` の make_frame と同じ画素 (RGBA8、(h, w) の uint32)。"""
    x, y = np.meshgrid(np.arange(w, dtype=np.uint32), np.arange(h, dtype=np.uint32))
    r, g, b = x * 255 // (w - 1), y * 255 // (h - 1), np.full_like(x, 128)
    bx, by = (3 * f) % (w - 32), h // 2 - 16
    box = (x >= bx) & (x < bx + 32) & (y >= by) & (y < by + 32)
    r, g, b = np.where(box, 255, r), np.where(box, 255, g), np.where(box, 255, b)
    return (r | (g << 8) | (b << 16) | np.uint32(0xFF000000)).astype(np.uint32)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc がない")
def test_c_header_demo(ref1_bundle, tmp_path):
    """C ヘッダ (`include/compositesim_rt.h`) と例 (`examples/emu_demo.c`) を gcc でビルドして流し、ctypes と同じ表示になる。"""
    import os
    import subprocess

    model, codes = ref1_bundle[:2]
    _ref1_chain(model, codes, tmp_path / "b")
    native_rt.load()  # DLL が古ければビルドする
    crate = native_rt.CRATE
    dll = crate / "target" / "release" / native_rt.LIB_NAME
    exe = tmp_path / "emu_demo.exe"
    subprocess.run(["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(crate / "include"), str(crate / "examples" / "emu_demo.c"),
                    str(dll), "-o", str(exe)], check=True)  # fmt: skip
    env = dict(os.environ)
    for key in ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        env[key] = str(dll.parent) + os.pathsep + env.get(key, "")
    frames = 5
    subprocess.run([str(exe), str(tmp_path / "b"), str(frames), str(tmp_path / "c.ppm")], check=True, env=env, capture_output=True)
    img = _read_ppm(tmp_path / "c.ppm")
    nc = native_rt.NativeChain(tmp_path / "b")
    pw, ph, _ = nc.pixel_size()
    for f in range(frames):
        nc.set_pixels(_demo_frame(pw, ph, f))
        nc.submit()
    nc.flush()
    ref = nc.rgba(0, 2)[..., :3]
    nc.close()
    assert img.shape == ref.shape and np.array_equal(img, ref)


def _read_ppm(path: Path) -> np.ndarray:
    magic, size, _, data = path.read_bytes().split(b"\n", 3)
    assert magic == b"P6"
    w, h = map(int, size.split())
    return np.frombuffer(data, np.uint8).reshape(h, w, 3)


def _index_frame(w: int, h: int, f: int) -> np.ndarray:
    """`native/link/emu_send.c` の make_index と同じ画素 (INDEX8)。"""
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    return (((x >> 4) + 3 * (y >> 4) + f) & 15).astype(np.uint8)


def _link_palette(reversed_: bool) -> np.ndarray:
    """`native/link/emu_send.c` の make_palette と同じ 16 色。"""
    k = np.arange(16, dtype=np.uint32)
    k = 15 - k if reversed_ else k
    return (k * 17) | ((255 - k * 17) << 8) | (((k * 53) & 255) << 16) | np.uint32(0xFF000000)


@pytest.mark.skipif(shutil.which("gcc") is None or shutil.which("cargo") is None, reason="gcc か cargo がない")
@pytest.mark.parametrize("fmt", ["rgba", "index8"])
def test_link_tv_matches_local(ref1_bundle, tmp_path, fmt):
    """「送信だけ」のモード: C の送り手 (`native/link`) から受像側のアプリ (`csrt_tv`、窓なし) に TCP で画素を送り、
    ローカルで同じ画素を渡した鎖とビット単位で同じ表示になる (RGBA8 → DAC のコード、行の差分、パレットの切り替え)。"""
    import subprocess
    import sys

    model, codes = ref1_bundle[:2]
    _ref1_chain(model, codes, tmp_path / "b")
    tv = native_rt.tv_exe()
    link, exe = native_rt.LINK_DIR, tmp_path / "emu_send.exe"
    libs = ["-lws2_32"] if sys.platform == "win32" else []
    subprocess.run(["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(link / "emu_send.c"), str(link / "csrt_link.c"), *libs,
                    "-o", str(exe)], check=True)  # fmt: skip
    frames = 8
    cmd = [str(tv), str(tmp_path / "b"), "--listen", "127.0.0.1:0", "--headless", str(frames), str(tmp_path / "tv.ppm")]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        line = p.stdout.readline().strip()
        assert line.startswith("listening "), (line, p.stderr.read())
        port = line.rsplit(":", 1)[1]
        subprocess.run([str(exe), "127.0.0.1", port, str(frames), fmt], check=True, capture_output=True, timeout=120)
        _, err = p.communicate(timeout=120)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0, err
    img = _read_ppm(tmp_path / "tv.ppm")
    nc = native_rt.NativeChain(tmp_path / "b")
    pw, ph, _ = nc.pixel_size()
    for f in range(frames):
        if fmt == "index8":
            if f in (0, frames // 2):
                nc.set_palette(_link_palette(f != 0))
            nc.set_pixels(_index_frame(pw, ph, f))
        else:
            nc.set_pixels(_demo_frame(pw, ph, f))
        nc.step()
    ref = nc.rgba(0, 2)[..., :3]
    nc.close()
    assert img.shape == ref.shape and np.array_equal(img, ref)


# ---- Ref-2 (デジタル位相選択型) ----


@pytest.fixture(scope="module")
def ref2_setup(tmp_path_factory):
    """Ref-2 のモデル、ランダムな画素 (パレットの番号)、本番の形に分けたもの、生成側だけのバンドル。"""
    from compositesim.circuit.ref2_sim import Ref2Model
    from compositesim.runtime.export import export_ref2
    from compositesim.runtime.ref2_rt import Ref2Split
    from compositesim.timing import FSC_NTSC, ntsc_240p

    tm = ntsc_240p()
    model = Ref2Model(tm, 1 / (8 * FSC_NTSC))
    pix = np.random.default_rng(1).integers(0, 64, size=(tm.height, 256))
    sp = Ref2Split(model, pix=pix)
    path = tmp_path_factory.mktemp("ref2")
    export_ref2(sp, path, pix=pix)
    return model, pix, sp, path


def test_ref2_split_matches_model(ref2_setup):
    """本番の形に分けたもの (ビットの語のタップの線形ブロック a・n と F 群、ロジックの RC はタップに畳む) を float64 で逐次に
    解くと、Ref2Model (表) と一致する。区間内の 2 つ目のエッジは、偶奇で位置が決まったタップ (M) で厳密に入る。"""
    model, pix, sp = ref2_setup[:3]
    tm = model.gen.timing
    n = tm.active_lines[2] * tm.samples_per_line + 1200  # 映像のラインの途中まで (同期・バースト・画素)
    assert sp.sys_a.d <= 8 and sp.sys_n.d <= 8 and sp.fold_err < 1e-9
    w = sp.words(0, n, pix)
    assert ((w >> (2 * sp.B)) & ((1 << sp.B) - 1)).any()  # 間の値 M が実際に使われる
    y = sp.simulate(pix, n)
    r = model.simulate(0, n, pix, method="table").y
    assert np.abs(y - r).max() < 1e-9


def test_ref2_native_matches_model(ref2_setup):
    """本番のランタイム (WGSL、固定点 2 回、float32) の最初の 2 フレームが、Ref2Model (float64、表) と一致する
    (最初のフレームと、履歴を持ち越した 2 フレーム目)。1 回目の Ref2Model は 2 フレームで 1 分ほど (out/cache に保存)。"""
    from compositesim.scenario import ref2_run

    model, pix, sp, path = ref2_setup
    yr = ref2_run(model, pix, 2)
    y, info = native_rt.ref1_run(path, 2, sp.n, pixels=np.repeat(pix[None].astype(np.uint8), 2, axis=0))
    assert info["fused"] and info["oor"] == [[0, 0], [0, 0]]
    pp = np.ptp(yr)
    for f in range(2):
        assert np.abs(y[f] - yr[f]).max() < 1.5e-5 * pp, f  # 実測 3.4e-6 (固定点 3 回で 1.3e-6)


def test_ref2_chain_matches_host_source(ref2_setup, tmp_path):
    """Ref-2 の鎖 (生成側 → 受像機) の表示が、同じ生成側の出力をホストから渡した鎖とビット単位で同じ。
    画素はパレットの番号で、u8 と u16 (下位 6 ビット) のどちらでもよい。RGBA8 とパレットの設定は使えない。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain

    model, pix, sp = ref2_setup[:3]
    fsc = 1.0 / (8 * model.T)
    vt = model.gen.video_timing(fsc)
    rcfg = ReceiverConfig.for_timing(vt, width=640, picture=model.gen.picture_window(fsc), yc="comb")
    n, fs = sp.n, 1.0 / model.T
    d = export_chain(tmp_path / "gen", fs, n, receiver=rcfg, ref1=sp, ref1_codes=pix)
    assert d["source"] == "ref2"
    export_chain(tmp_path / "host", fs, n, receiver=rcfg)
    frames = [_moving_box(pix, f).astype(np.uint8) for f in range(3)]
    y, _ = native_rt.ref1_run(tmp_path / "gen", 3, n, pixels=np.stack(frames))
    a, b = native_rt.NativeChain(tmp_path / "gen"), native_rt.NativeChain(tmp_path / "host")
    assert a.pixel_size() == (256, vt.height, 0) and not a.host_source
    with pytest.raises(RuntimeError, match="パレットの番号"):
        a.set_pixels(np.zeros((vt.height, 256, 4), dtype=np.uint8))
    with pytest.raises(RuntimeError, match="パレット"):
        a.set_palette(np.zeros((4, 4), dtype=np.uint8))
    for f, p in enumerate(frames):
        a.set_pixels(p if f % 2 else p.astype(np.uint16))
        a.step()
        b.step(y[f])
    ya, yb = a.yuv(), b.yuv()
    assert np.abs(ya).max() > 50 and np.array_equal(ya, yb)
    assert a.info()["oor_out_total"] == 0
    a.close()
    b.close()


def test_ref2_480i_frame_phase(tmp_path):
    """480i はフレームの半クロックの数が 12 の倍数でなく、副搬送波の相がフレームごとに 6 (180°) 進む。1 フレームずつ回す
    (処理の先頭の相を `FramePhase` が毎回書く) と、2 フレームずつ回す (相は常に 0) のと同じ出力になる (float32 の範囲)。"""
    from compositesim.circuit.ref2_sim import Ref2Model
    from compositesim.runtime.export import export_ref2
    from compositesim.runtime.ref2_rt import Ref2Split
    from compositesim.timing import FSC_NTSC, ntsc_480i

    tm = ntsc_480i()
    model = Ref2Model(tm, 1 / (8 * FSC_NTSC))
    pix = np.random.default_rng(2).integers(0, 64, size=(tm.height, 256))
    n = model.gen.video_timing(FSC_NTSC).samples_per_frame
    assert (3 * n // 2) % 12 == 6
    export_ref2(Ref2Split(model, n, pix=pix), tmp_path / "f1", pix=pix)
    export_ref2(Ref2Split(model, 2 * n, pix=pix), tmp_path / "f2", pix=pix)
    frames = 4
    p = np.repeat(pix[None].astype(np.uint8), frames, axis=0)
    y1, _ = native_rt.ref1_run(tmp_path / "f1", frames, n, pixels=p)
    y2, _ = native_rt.ref1_run(tmp_path / "f2", frames // 2, 2 * n, pixels=p[: frames // 2])
    assert np.abs(y1 - y2.reshape(frames, n)).max() < 1e-5


@pytest.mark.parametrize("reduce", [None, 1e-7])
def test_ref1_480i_frame_phase(tmp_path, reduce):
    """480i はフレームのサンプル数が 8 の倍数でなく、Ref-1 の副搬送波 (ジョンソンカウンタ) と変調器の表の相がフレームごとに
    4 サンプル (180°) 進む。1 フレームずつ回す (処理の先頭の相を `FramePhase` が毎回書く) と、2 フレームずつ回す (相は常に同じ) のと
    同じ出力になる (float32 の範囲。直す前は奇数のフレームで 0.8 V 違った)。"""
    from compositesim.circuit.ref1_sim import Ref1Model, oscillator_grid
    from compositesim.runtime.export import export_ref1
    from compositesim.runtime.ref1_gpu import LATENCY, Ref1Gpu
    from compositesim.timing import ntsc_480i

    tm = ntsc_480i()
    T, _ = oscillator_grid()
    model = Ref1Model(tm, T)
    vt = model.gen.video_timing(1.0 / (8 * T))
    codes = np.random.default_rng(3).integers(0, 1 << model.gen.cfg.dac_bits, size=(tm.height, model.gen.cfg.width_px, 3))
    n = vt.samples_per_frame
    assert n % 8 == 4
    start = vt.frame_offset(0) + LATENCY
    for m in (1, 2):
        export_ref1(Ref1Gpu(model, m * n, codes, start=start, passes=2, device="cpu"), tmp_path / f"f{m}", reduce=reduce)
    frames = 4
    y1, _ = native_rt.ref1_run(tmp_path / "f1", frames, n)
    y2, _ = native_rt.ref1_run(tmp_path / "f2", frames // 2, 2 * n)
    assert np.abs(np.asarray(y1) - np.asarray(y2).reshape(frames, n)).max() < 1e-5


# ---- Ref-3 (エンコーダ IC 型) ----


def _ref3_picture(model) -> np.ndarray:
    """明るさの違う帯の絵 (カラーバー・白・黒と雑音の帯)。結合コンデンサの電圧 (クランプの V_x) が 0〜5 mV で大きく動く。"""
    from compositesim.patterns import color_bars

    H, W = model.gen.timing.height, model.gen.cfg.width_px
    img = color_bars(W, H, 0.75)
    img[H // 3 : 2 * H // 3] = 1.0
    img[2 * H // 3 :] = 0.0
    img[2 * H // 3 + 20 : 2 * H // 3 + 40] = np.random.default_rng(5).random((20, W, 3))
    return model.gen.quantize(img)


@pytest.fixture(scope="module")
def ref3_setup(tmp_path_factory):
    """Ref-3 のモデル、画素のコード、本番の形に分けたもの (`Ref3Split`、鎖と同じ先頭)、生成側だけのバンドル。"""
    from compositesim.circuit.ref1_sim import oscillator_grid
    from compositesim.circuit.ref3_sim import Ref3Model
    from compositesim.runtime.export import export_ref3
    from compositesim.runtime.ref1_gpu import LATENCY
    from compositesim.runtime.ref3_rt import Ref3Split
    from compositesim.timing import ntsc_240p

    T, _ = oscillator_grid()
    model = Ref3Model(ntsc_240p(), T)
    codes = _ref3_picture(model)
    vt = model.gen.video_timing(1.0 / (8 * T))
    sp = Ref3Split(model, vt.samples_per_frame, codes, start=vt.frame_offset(0) + LATENCY)
    path = tmp_path_factory.mktemp("ref3")
    export_ref3(sp, path)
    return model, codes, sp, path


def test_ref3_split_matches_model(ref3_setup):
    """本番の形に分けたもの (bf を値・立ち上がり・立ち下がりの 3 ビットにした線形ブロック a、クランプの漸化式 (DAC の RC はタップに
    畳む)、V_x → 線形ブロック x、U と V で別の変調器の表、F 群) を float64 で逐次に解くと、Ref3Model (表) と一致する。"""
    model, codes, sp = ref3_setup[:3]
    tm = model.gen.timing
    n = (tm.active_lines[0] + 8) * tm.samples_per_line  # 同期・バースト (bf)・クランプと、映像の最初のライン
    assert sp.clamp_tail < 1e-15 and sp.sys_x.d < sp.sys_x_full.d
    y, det = sp.simulate(codes, n, detail=True)
    r = model.simulate(sp.start, n, codes, method="table")
    assert np.abs(r.vx).max() > 1e-4  # V_x が実際に動く
    assert np.abs(det["vx"].T - r.vx).max() < 1e-15
    assert np.abs(det["s"].T - r.vs).max() < 1e-12
    assert np.abs(y - r.y).max() < 1e-9  # 実測 1.5e-11


def test_ref3_native_matches_model(ref3_setup):
    """本番のランタイム (WGSL、クランプは 2 段の走査、固定点 2 回、float32) の最初の 2 フレームが、Ref3Model (float64、表) と
    一致する。1 回目の Ref3Model は 2 フレームで 2 分ほど (out/cache に保存)。"""
    from compositesim.runtime.ref1_gpu import LATENCY
    from compositesim.scenario import ref3_run

    model, codes, sp, path = ref3_setup
    yr = ref3_run(model, codes, 2, start=sp.start).reshape(-1)
    y, info = native_rt.ref1_run(path, 2, sp.n, checked=True)
    assert info["oor"] == [[0, 0], [0, 0]]
    e = np.abs(y.reshape(-1)[LATENCY:] - yr[:-LATENCY])  # 出力は LATENCY サンプル遅れ
    assert e.max() / np.ptp(yr) < 2e-6  # 実測 4.9e-7 (6.8e-7 V。クランプを止めると 3.5e-3 V 違う)


@pytest.mark.parametrize("tol", [1e-7, 3e-6])
def test_ref3_reduced_matches_model(ref3_setup, tmp_path, tol):
    """モード C の Ref-3 (a・b・n の縮約、変調器の表の弱い項、x は直流の利得 + 差分 ΔV で駆動される系を縮めたもの) の
    最初の 2 フレームが Ref3Model と、縮約の上限 (各ブロック tol) と float32 の分の中で一致する。"""
    from compositesim.runtime.export import export_ref3
    from compositesim.runtime.ref1_gpu import LATENCY
    from compositesim.scenario import ref3_run

    model, codes, sp = ref3_setup[:3]
    vmax, dv = sp.vx_bounds()
    assert 0 < vmax < 0.02 and 0 < dv < 1e-4  # 実測 5.3e-3 V、1.8e-5 V (白の絵)
    dims = export_ref3(sp, tmp_path, reduce=tol)["dims"]
    assert dims["a"]["d"] < 0.6 * dims["a"]["d_full"] and dims["n"]["d"] <= 8
    assert dims["x"]["d"] < 0.75 * dims["x"]["d_full"] and dims["x"]["bound"] <= tol  # 実測 30 → 21 (1e-7)、19 (3e-6)
    assert dims["mod"]["bound"] <= tol
    yr = ref3_run(model, codes, 2, start=sp.start).reshape(-1)
    y, info = native_rt.ref1_run(tmp_path, 2, sp.n, checked=True)
    assert info["oor"] == [[0, 0], [0, 0]]
    e = np.abs(y.reshape(-1)[LATENCY:] - yr[:-LATENCY])
    assert e.max() < 4 * tol + 2e-6  # 実測 8.9e-7 V、8.7e-7 V (V_x の差分の形にする前は 7.2e-6 V。float32 の丸めが遅いモードに溜まった)


def test_ref3_chain_matches_host_source(ref3_setup, tmp_path):
    """Ref-3 の鎖 (生成側 → 受像機) の表示が、同じ生成側の出力をホストから渡した鎖とビット単位で同じ。画素は毎フレーム渡す
    (DAC のコード u16 と RGBA8 のどちらでもよい)。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain

    model, codes, sp = ref3_setup[:3]
    fsc = 1.0 / (8 * model.T)
    vt = model.gen.video_timing(fsc)
    rcfg = ReceiverConfig.for_timing(vt, width=640, picture=model.gen.picture_window(fsc), yc="comb")
    n, fs = sp.n, 1.0 / model.T
    d = export_chain(tmp_path / "gen", fs, n, receiver=rcfg, ref1=sp)
    assert d["source"] == "ref3"
    export_chain(tmp_path / "host", fs, n, receiver=rcfg)
    bits = model.gen.cfg.dac_bits
    top = (1 << bits) - 1
    frames = [_moving_box(codes, f) for f in range(3)]
    rgba = np.full((3, *codes.shape[:2], 4), 255, np.uint8)
    rgba[..., :3] = np.round(np.stack(frames) * 255 / top)
    y, _ = native_rt.ref1_run(tmp_path / "gen", 3, n, pixels=rgba)
    a, b = native_rt.NativeChain(tmp_path / "gen"), native_rt.NativeChain(tmp_path / "host")
    assert a.pixel_size() == (codes.shape[1], vt.height, bits) and not a.host_source
    for f in range(3):
        a.set_pixels(rgba[f] if f % 2 else _code16(frames[f], bits))
        a.step()
        b.step(y[f])
    ya, yb = a.yuv(), b.yuv()
    assert np.abs(ya).max() > 50 and np.array_equal(ya, yb)
    inf = a.info()
    assert inf["oor_mod_total"] == 0 and inf["oor_out_total"] == 0
    a.close()
    b.close()


def test_ref3_480i_frame_phase(tmp_path):
    """480i の Ref-3: U と V の別の表でも、処理の先頭の相 (`FramePhase`) で、1 フレームずつ回すと 2 フレームずつ回すのと同じ出力
    (float32 の範囲)。"""
    from compositesim.circuit.ref1_sim import oscillator_grid
    from compositesim.circuit.ref3_sim import Ref3Model
    from compositesim.runtime.export import export_ref3
    from compositesim.runtime.ref1_gpu import LATENCY
    from compositesim.runtime.ref3_rt import Ref3Split
    from compositesim.timing import ntsc_480i

    T, _ = oscillator_grid()
    model = Ref3Model(ntsc_480i(), T)
    codes = _ref3_picture(model)
    vt = model.gen.video_timing(1.0 / (8 * T))
    n = vt.samples_per_frame
    assert n % 8 == 4
    start = vt.frame_offset(0) + LATENCY
    for m in (1, 2):
        export_ref3(Ref3Split(model, m * n, codes, start=start), tmp_path / f"f{m}")
    frames = 4
    y1, _ = native_rt.ref1_run(tmp_path / "f1", frames, n)
    y2, _ = native_rt.ref1_run(tmp_path / "f2", frames // 2, 2 * n)
    assert np.abs(y1 - y2.reshape(frames, n)).max() < 1e-5


# ---- 広い DAC (768 ドット・各色 8 ビット。任意の映像向け、PLAN §13) ----


@pytest.fixture(scope="module")
def wide_ref1():
    """広い DAC の Ref-1 (240p)、帯の絵 (1 ドットごとに変わる 8 ビットの雑音の帯を含む)、表の参照の 1 フレーム (out/cache)。"""
    from compositesim.circuit.ref1_sim import Ref1Model, oscillator_grid, wide_digital
    from compositesim.timing import ntsc_240p

    tm = ntsc_240p()
    T, _ = oscillator_grid()
    model = Ref1Model(tm, T, digital=wide_digital())
    codes = _ref3_picture(model)
    n = tm.samples_per_line * tm.lines_per_frame
    start = 40 * tm.samples_per_line
    path = CACHE / f"cmp_wide_ref1_{start}_{n}.npy"
    if path.exists():
        y_ref = np.load(path)
    else:
        y_ref = model.simulate(start, n, codes, method="table").y
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, y_ref)
    return model, codes, n, start, y_ref


@pytest.mark.parametrize("reduce", [None, 1e-7], ids=["A", "C"])
def test_wide_ref1_matches_table(wide_ref1, tmp_path, reduce):
    """広い DAC の Ref-1 (モード A・C) を表の参照と比べる。ドットは 2 サンプルなので画素の種類は 1 つ、画素の語は 24 ビット
    (gemm_y の行のタイルを半分にしてワークグループのメモリに収める)、最初の画素は u32 (PIX_CODE32)。"""
    from compositesim.runtime.export import export_ref1
    from compositesim.runtime.ref1_gpu import LATENCY, Ref1Gpu

    model, codes, n, start, y_ref = wide_ref1
    assert codes.shape[1] == 768 and codes.max() > 200
    d = export_ref1(Ref1Gpu(model, n, codes, start=start, passes=2, device="cpu"), tmp_path, reduce=reduce)
    assert d["dims"]["a"]["types"] == 1 and d["dac_bits"] == 8
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["format"] == 2  # u32 の画素 (版 1 は u16 で読む)
    if reduce:
        assert d["dims"]["mod"]["bound"] <= reduce and d["dims"]["a"]["d"] < 0.6 * d["dims"]["a"]["d_full"]
    y, info = native_rt.ref1_run(tmp_path, 1, n, checked=True)
    assert info["oor"] == [[0, 0]]
    k = np.arange(start, start + n - LATENCY)
    err = np.abs(y[0][k - start + LATENCY] - y_ref[k - start])[2000:]
    assert err.max() / np.ptp(y_ref) < 2e-6  # 実測 4.7e-7 (A)、4.5e-7 (C)


@pytest.fixture(scope="module")
def wide_light(wide_ref1):
    """広い DAC の Ref-1 のモード L (遅いモードは実 1 個 + 複素の組なので ds = 11。係数は out/cache)。"""
    from compositesim.circuit.ref1_light import build_light

    return build_light(wide_ref1[0], ds=11)


def test_wide_light_native_matches_float64(wide_light, tmp_path):
    """広い DAC のモード L の本番 (WGSL) を同じ式の float64 (`simulate_light`) と比べる (8 ビットの乱数の画素、最初の画素は
    u32、RGBA8 はそのまま DAC のコード。実測 4.1e-7 V)。"""
    from compositesim.circuit.ref1_light import simulate_light
    from compositesim.runtime.export import export_ref1_light

    lm = wide_light
    assert (lm.dac_bits, lm.dot, lm.width) == (8, 2, 768)
    rng = np.random.default_rng(2)
    H, W = lm.height, lm.width
    frames = [rng.integers(0, 256, (H, W, 3)), np.full((H, W, 3), 255), rng.integers(0, 256, (H, W, 3))]
    export_ref1_light(lm, tmp_path, codes=frames[0])
    pix = np.stack([np.concatenate([f, np.full((H, W, 1), 255)], axis=-1) for f in frames]).astype(np.uint8)
    y, _ = native_rt.ref1_run(tmp_path, len(frames), lm.n, checked=True, pixels=pix)
    yr, _ = simulate_light(lm, frames)
    assert np.abs(y - yr).max() < 2e-6


def test_wide_light_chain_close_to_full(wide_ref1, wide_light, tmp_path):
    """広い DAC のモード L の鎖 (受像機の表示まで) をモード A の鎖と比べる (4 ビットの `test_light_chain_close_to_full` と同じ形。
    実測: 帯の絵 (8 ビットの雑音の帯を含む) は PSNR 49.7 dB・最大 4/255、灰色は最大 1/255)。"""
    from compositesim.runtime.export import export_chain

    model, codes = wide_ref1[:2]
    lm = wide_light
    n, _, fs, rcfg, _ = _ref1_chain(model, codes, tmp_path / "full")
    export_chain(tmp_path / "light", fs, n, receiver=rcfg, ref1=lm, ref1_codes=codes)
    res = {}
    for nm, c in (("bars", codes), ("gray", np.full_like(codes, lm.ref))):
        rgba = np.concatenate([c, np.full(c.shape[:2] + (1,), 255)], axis=-1).astype(np.uint8)
        out = {}
        for mode in ("full", "light"):
            nc = native_rt.NativeChain(tmp_path / mode)
            nc.set_pixels(rgba)
            for _ in range(40):
                nc.step()
            assert nc.info()["late"] == 0
            out[mode] = nc.rgba(0, 2)[..., :3].astype(np.float64)
            nc.close()
        h, w = out["full"].shape[:2]
        d = (out["light"] - out["full"])[h // 20 : h - h // 20, w // 20 : w - w // 20]
        res[nm] = (10 * np.log10(255.0**2 / max(float(np.mean(d**2)), 1e-30)), np.abs(d).max())
    assert res["gray"][1] <= 2, res
    assert res["bars"][0] > 46 and res["bars"][1] <= 8, res


@pytest.fixture(scope="module")
def wide_ref3():
    """広い DAC の Ref-3 (240p)、帯の絵、本番の形に分けたもの。"""
    from compositesim.circuit.ref1_sim import oscillator_grid, wide_digital
    from compositesim.circuit.ref3_sim import Ref3Model
    from compositesim.runtime.ref1_gpu import LATENCY
    from compositesim.runtime.ref3_rt import Ref3Split
    from compositesim.timing import ntsc_240p

    T, _ = oscillator_grid()
    model = Ref3Model(ntsc_240p(), T, digital=wide_digital())
    codes = _ref3_picture(model)
    vt = model.gen.video_timing(1.0 / (8 * T))
    return model, codes, Ref3Split(model, vt.samples_per_frame, codes, start=vt.frame_offset(0) + LATENCY)


def test_wide_ref3_split_matches_model(wide_ref3):
    """広い DAC の Ref-3 を本番の形に分けたもの (クランプの R は 24 ビットのタップ) を float64 で逐次に解くと Ref3Model と一致する。"""
    model, codes, sp = wide_ref3
    tm = model.gen.timing
    n = (tm.active_lines[0] + 8) * tm.samples_per_line
    y, det = sp.simulate(codes, n, detail=True)
    r = model.simulate(sp.start, n, codes, method="table")
    assert np.abs(det["vx"].T - r.vx).max() < 1e-15
    assert np.abs(y - r.y).max() < 1e-9


@pytest.mark.parametrize("reduce", [None, 1e-7], ids=["A", "C"])
def test_wide_ref3_native_matches_model(wide_ref3, tmp_path, reduce):
    """広い DAC の Ref-3 (モード A・C) の最初の 2 フレームが Ref3Model (float64、表) と一致する (基準は Ref-3 の試験と同じ)。"""
    from compositesim.runtime.export import export_ref3
    from compositesim.runtime.ref1_gpu import LATENCY
    from compositesim.scenario import ref3_run

    model, codes, sp = wide_ref3
    export_ref3(sp, tmp_path, reduce=reduce)
    yr = ref3_run(model, codes, 2, start=sp.start).reshape(-1)
    y, info = native_rt.ref1_run(tmp_path, 2, sp.n, checked=True)
    assert info["oor"] == [[0, 0], [0, 0]]
    e = np.abs(y.reshape(-1)[LATENCY:] - yr[:-LATENCY])
    if reduce:
        assert e.max() < 4 * reduce + 2e-6
    else:
        assert e.max() / np.ptp(yr) < 2e-6


@pytest.mark.parametrize("src", ["ref1", "ref3"])
def test_wide_480i_frame_phase(tmp_path, src):
    """広い DAC の 480i (768 × 480 の画素): 1 フレームずつ回すと 2 フレームずつ回すのと同じ出力 (`FramePhase`、float32 の範囲)。"""
    from compositesim.circuit.ref1_sim import Ref1Model, oscillator_grid, wide_digital
    from compositesim.circuit.ref3_sim import Ref3Model
    from compositesim.runtime.export import export_ref1, export_ref3
    from compositesim.runtime.ref1_gpu import LATENCY, Ref1Gpu
    from compositesim.runtime.ref3_rt import Ref3Split
    from compositesim.timing import ntsc_480i

    T, _ = oscillator_grid()
    model = (Ref1Model if src == "ref1" else Ref3Model)(ntsc_480i(), T, digital=wide_digital())
    codes = _ref3_picture(model)
    assert codes.shape[:2] == (480, 768)
    vt = model.gen.video_timing(1.0 / (8 * T))
    n = vt.samples_per_frame
    start = vt.frame_offset(0) + LATENCY
    for m in (1, 2):
        if src == "ref1":
            export_ref1(Ref1Gpu(model, m * n, codes, start=start, passes=2, device="cpu"), tmp_path / f"f{m}", reduce=1e-7)
        else:
            export_ref3(Ref3Split(model, m * n, codes, start=start), tmp_path / f"f{m}", reduce=1e-7)
    frames = 4
    y1, _ = native_rt.ref1_run(tmp_path / "f1", frames, n)
    y2, _ = native_rt.ref1_run(tmp_path / "f2", frames // 2, 2 * n)
    assert np.abs(np.asarray(y1) - np.asarray(y2).reshape(frames, n)).max() < 1e-5


FC85_LINES = 14  # 生成側の比較のライン数 (処理の先頭 (ライン 1 の中ほど) から: 垂直同期、同期・バースト・クランプ、雑音の帯)


@pytest.fixture(scope="module")
def fc85_setup():
    """fc85 のタイミングの Ref-3 (dot_phase 3)、絵 (カラーバーと、最初のラインの近くに雑音の帯)、本番の形に分けたもの。"""
    from compositesim.circuit.fc85 import Fc85Config, Fc85Model
    from compositesim.circuit.ref1_sim import oscillator_grid
    from compositesim.patterns import color_bars
    from compositesim.runtime.fc85_rt import fc85_split

    T, _ = oscillator_grid()
    model = Fc85Model(T, Fc85Config(dot_phase=3))
    c = model.gen.cfg
    codes = model.gen.quantize(color_bars(c.width_px, c.height, 0.75))
    codes[4:12, c.pic_x[0] : c.pic_x[1]] = np.random.default_rng(7).integers(0, 16, (8, c.width_px, 3))
    return model, codes, fc85_split(model, codes)


def test_fc85_split_matches_model(fc85_setup):
    """fc85 の本番の形 (区間内のエッジの位置がサンプルの相 mod 16 で変わる分を、線形ブロック a の相ごとの入力の行列、クランプの
    相ごとの係数、F 群への相ごとの重みにしたもの) を float64 で逐次に解くと、Fc85Model (表) と一致する。"""
    model, codes, sp = fc85_setup
    n = FC85_LINES * model.gen.samples_per_line
    assert sp.edge_P == 16 and sp.sys_a.period == 16 and sp.clamp_tail < 1e-13  # 実測 1.9e-14
    y, det = sp.simulate(codes, n, detail=True)
    r = model.simulate(sp.start, n, codes, method="table")
    assert np.abs(r.vx).max() > 1e-4
    assert np.abs(det["vx"].T - r.vx).max() < 1e-12  # 実測 1e-13 (雑音の絵)
    assert np.abs(det["s"].T - r.vs).max() < 1e-12
    assert np.abs(y - r.y).max() < 1e-9  # 実測 1.7e-11


@pytest.mark.parametrize("tol", [None, 1e-7])
def test_fc85_native_matches_split(fc85_setup, tmp_path, tol):
    """fc85 の本番のランタイム (モード A と C) の最初のフレームが、分けた形の float64 の逐次と一致する (相ごとの行列を畳んだ
    行列積、相の表を引くクランプ、相ごとの重みの F 群への駆動)。モード C は縮約と変調器の表の弱い項の上限 (各 tol) の分を足す。"""
    from compositesim.runtime.export import export_ref3
    from compositesim.runtime.ref1_gpu import LATENCY

    model, codes, sp = fc85_setup
    d = export_ref3(sp, tmp_path, reduce=tol)["dims"]
    assert d["a"]["L"] % 16 == 0
    if tol is not None:
        assert d["a"]["d"] < 0.7 * d["a"]["d_full"] and d["x"]["bound"] <= tol and d["mod"]["bound"] <= tol  # a: 実測 62 → 37
    y, info = native_rt.ref1_run(tmp_path, 1, sp.n, checked=True)
    assert info["oor"] == [[0, 0]]
    n = FC85_LINES * model.gen.samples_per_line
    yr = sp.simulate(codes, n)
    e = np.abs(y.reshape(-1)[LATENCY:n] - yr[: n - LATENCY])
    assert e.max() < (1e-6 if tol is None else 4 * tol + 2e-6)  # 実測 2.2e-7 V (A)、5.5e-7 V (C)


def test_fc85_chain_display(fc85_setup, tmp_path):
    """fc85 の鎖 (生成側 → 受像機、トラップ) の表示: ドット x・ライン y は列 2 (x − 22)・行 2 (y − 19) (fc85 の窓。輝度の縁は
    エンコーダの回路の遅れで 1.56 ドット右に出る)。240p なので毎フィールド偶数の行だけに描く (受像機の表示のライン周期を fc85 の
    228 fsc に合わせないと、フィールドの途中で奇数の行に移る)。画素はラスタ全体 (342 × 262) の DAC のコード (u16)。"""
    from compositesim.runtime.export import export_chain

    model, codes, sp = fc85_setup
    gen = model.gen
    fsc = 1.0 / (8 * model.T)
    rcfg = gen.receiver_config(fsc, width=640)
    d = export_chain(tmp_path, 1.0 / model.T, sp.n, receiver=rcfg, ref1=sp)
    assert d["source"] == "ref3" and (d["rx"]["H2"], d["rx"]["W"]) == (480, 640)
    box = np.zeros_like(codes)
    box[60:200, 100:200] = 15  # ライン 60〜199、ドット 100〜199 の白
    nc = native_rt.NativeChain(tmp_path)
    try:
        assert nc.pixel_size() == (342, 262, 4)
        nc.set_pixels(_code16(box, 4))
        for _ in range(4):
            nc.step()
        Y = nc.yuv()[..., 0]
    finally:
        nc.close()
    assert np.all(Y[1::2] == 0)  # 奇数の行は描かない
    row = lambda line: 2 * (line - 19)  # noqa: E731
    col = lambda dot: 2 * (dot - 22)  # noqa: E731
    inner = Y[row(64) : row(196) : 2, col(104) : col(196)]
    assert inner.min() > 90  # 実測 94.9 (白 100 IRE)
    for r in (row(56), row(203)):
        assert np.abs(Y[r, col(104) : col(196)]).max() < 5  # 実測 0.7
    for cc in (col(96), col(204)):
        assert np.abs(Y[row(64) : row(196) : 2, cc]).max() < 5  # 実測 0.5・0.6


@pytest.fixture(scope="module")
def fc85_light(fc85_setup):
    """fc85 (dot_phase 3) のモード L (係数は out/cache。`test_fc85.py` と同じ)。"""
    from compositesim.circuit.ref3_light import build_light3

    return build_light3(fc85_setup[0])


def test_fc85_light_native_matches_float64(fc85_light, tmp_path):
    """fc85 のモード L の本番のランタイム (3 ドットの組の画素の注入、基準が黒の画素 (既定の表示の外)、相の表を引くクランプの
    偏差) を、同じ式の float64 (`simulate_light3(row=True)`) と比べる。RGBA8 で渡すフレームごとに変わる画素はラスタ全体
    (表示の中と外、クランプの期間、DAC が 0 の所)。差は float32 の丸め (δV の分が 0.56 V と大きい) と xl の縮約の上限。"""
    from compositesim.circuit.ref3_light import simulate_light3
    from compositesim.runtime.export import export_ref3_light

    lm = fc85_light
    Hr, Wr = lm.base.layout.raster
    top = (1 << lm.base.dac_bits) - 1
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, top + 1, (Hr, Wr, 3)), np.full((Hr, Wr, 3), top), rng.integers(0, top + 1, (Hr, Wr, 3))]
    d = export_ref3_light(lm, tmp_path, codes=frames[0])
    xl = d["dims"]["xl"]
    assert xl["bound"] < 2e-6  # 実測 7.8e-7 V
    pix = np.stack([np.concatenate([np.rint(f * 255.0 / top), np.full((Hr, Wr, 1), 255)], axis=-1) for f in frames]).astype(np.uint8)
    y, _ = native_rt.ref1_run(tmp_path, len(frames), lm.n, checked=True, pixels=pix)
    yr, _ = simulate_light3(lm, frames, row=True)
    assert np.abs(y - yr).max() < 4e-6 + xl["bound"]  # 実測 3.3e-6 V


def test_fc85_light_chain_close_to_full(fc85_setup, fc85_light, tmp_path):
    """fc85 のモード L の鎖 (受像機の表示まで) を、本番の fc85 の鎖 (モード A) と比べる。基準の絵 (表示の中が灰色、外は黒) は
    ほぼ同じ。ほかの絵は線形化の誤差の分だけ違う (Ref-3 の軽い版と同じ程度)。縁の色がクランプの期間に出る絵 (行の中で δV を
    直線とみなす誤差が 0.6 IRE ほど出る) も同じ程度。"""
    from compositesim.patterns import color_bars
    from compositesim.runtime.export import export_chain

    model, codes, sp = fc85_setup
    gen, c = model.gen, model.gen.cfg
    rcfg = gen.receiver_config(1.0 / (8 * model.T), width=640)
    fs = 1.0 / model.T
    export_chain(tmp_path / "full", fs, sp.n, receiver=rcfg, ref1=sp)
    assert export_chain(tmp_path / "light", fs, sp.n, receiver=rcfg, ref1=fc85_light, ref1_codes=codes)["source"] == "light3"
    bars = gen.quantize(color_bars(c.width_px, c.height, 0.75))
    noise = np.zeros_like(bars)
    noise[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]] = np.random.default_rng(3).integers(0, 16, (c.height, c.width_px, 3))
    border = np.full_like(bars, 4)
    border[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]] = bars[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]]
    res = {}
    for nm, cc in (("bars", bars), ("gray", gen.light_reference()), ("noise", noise), ("border", border)):
        out = {}
        for mode in ("full", "light"):
            nc = native_rt.NativeChain(tmp_path / mode)
            nc.set_pixels(_code16(cc, 4))
            for _ in range(40):  # 結合コンデンサと受像機の AGC・ACC が落ち着くまで
                nc.step()
            assert nc.info()["late"] == 0
            out[mode] = nc.rgba(0, 2)[..., :3].astype(np.float64)
            nc.close()
        h, w = out["full"].shape[:2]
        d = (out["light"] - out["full"])[h // 20 : h - h // 20, w // 20 : w - w // 20]
        res[nm] = (10 * np.log10(255.0**2 / max(float(np.mean(d**2)), 1e-30)), np.abs(d).max())
    assert res["gray"][1] <= 2, res
    for nm in ("bars", "noise", "border"):  # 実測 48.4・56.2・47.6 dB、最大 4・4・6
        assert res[nm][0] > 44 and res[nm][1] <= 10, res


@pytest.fixture(scope="module")
def light3_model(ref3_setup):
    from compositesim.circuit.ref3_light import build_light3

    return build_light3(ref3_setup[0])


def test_light3_native_matches_float64(light3_model, tmp_path):
    """Ref-3 の軽い版 (モード L) の本番のランタイム (WGSL: Ref-1 の軽い版 + δV の走査 cl1〜cl3 + 縮めた線形ブロック xl) を、
    同じ式の float64 (`simulate_light3(row=True)`: 行の中で δV を直線とみなす、xl は縮める前) と比べる。RGBA8 で渡す
    フレームごとに変わる画素、δV と遅いモードのフレームをまたぐ持ち越しを含む。差は float32 の丸めと xl の縮約の上限。
    直線とみなさない式との差は、書き出しの上限 bound_row 以下。"""
    from compositesim.circuit.ref1_light import simulate_light
    from compositesim.circuit.ref3_light import simulate_light3
    from compositesim.runtime.export import export_ref3_light

    lm = light3_model
    H, W, B = lm.base.height, lm.base.width, lm.base.dac_bits
    top = (1 << B) - 1
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, top + 1, (H, W, 3)), np.full((H, W, 3), top), rng.integers(0, top + 1, (H, W, 3))]
    d = export_ref3_light(lm, tmp_path, codes=frames[0])
    xl = d["dims"]["xl"]
    assert xl["d"] < 0.2 * xl["d_full"]  # 実測 144 → 19
    assert xl["bound_row"] < 1e-4  # 実測 5.3e-5 V (0.0074 IRE)
    pix = np.stack([np.concatenate([np.rint(f * 255.0 / top), np.full((H, W, 1), 255)], axis=-1) for f in frames]).astype(np.uint8)
    y, _ = native_rt.ref1_run(tmp_path, len(frames), lm.n, checked=True, pixels=pix)
    yr, _ = simulate_light3(lm, frames, row=True)
    ye, _ = simulate_light3(lm, frames)
    assert np.abs(ye - simulate_light(lm.base, frames)[0]).max() > 1e-3  # δV の分が実際に効く (実測 2.6 mV)
    assert np.abs(yr - ye).max() <= xl["bound_row"]  # 実測 9e-6 V
    assert np.abs(y - yr).max() < 2e-6 + xl["bound"]  # 実測 3.5e-7 V


def test_light3_chain_close_to_full(ref3_setup, light3_model, tmp_path):
    """Ref-3 の軽い版の鎖 (受像機の表示まで) を、本番の Ref-3 の鎖 (モード A) と比べる。
    灰色 (基準の絵) はほぼ同じ (実測 最大 1/255)。ほかの絵は線形化の誤差の分だけ違う (実測 PSNR 49.9 dB、最大 4/255。
    カラーバー 75 % は 47.0 dB・4/255、乱数の絵は 54.8 dB・3/255)。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain

    model, codes, sp = ref3_setup[:3]
    lm = light3_model
    fsc = 1.0 / (8 * model.T)
    vt = model.gen.video_timing(fsc)
    rcfg = ReceiverConfig.for_timing(vt, width=640, picture=model.gen.picture_window(fsc), yc="comb")
    n, fs = sp.n, 1.0 / model.T
    export_chain(tmp_path / "full", fs, n, receiver=rcfg, ref1=sp)
    assert export_chain(tmp_path / "light", fs, n, receiver=rcfg, ref1=lm, ref1_codes=codes)["source"] == "light3"
    bits = lm.base.dac_bits
    res = {}
    for nm, c in (("picture", codes), ("gray", np.full_like(codes, lm.base.ref))):
        out = {}
        for mode in ("full", "light"):
            nc = native_rt.NativeChain(tmp_path / mode)
            nc.set_pixels(_code16(c, bits))
            for _ in range(40):  # 結合コンデンサ (出力は 2 フレームほど) と受像機の AGC・ACC が落ち着くまで
                nc.step()
            assert nc.info()["late"] == 0
            out[mode] = nc.rgba(0, 2)[..., :3].astype(np.float64)
            nc.close()
        h, w = out["full"].shape[:2]
        d = (out["light"] - out["full"])[h // 20 : h - h // 20, w // 20 : w - w // 20]
        res[nm] = (10 * np.log10(255.0**2 / max(float(np.mean(d**2)), 1e-30)), np.abs(d).max())
    assert res["gray"][1] <= 2, res
    assert res["picture"][0] > 40 and res["picture"][1] <= 10, res


# ---- G1 を 1 ブロック先に送るパイプライン ----


def test_chain_lookahead_matches_step(ref2_setup, tmp_path, monkeypatch):
    """間を空けずに submit を続け、前のブロックの後半 (遅いパスと G2) の前に次のブロックの G1 を送っても
    (GPU の並び G1(N − 1) → G1(N) → G2(N − 1))、表示が同期 (step) とビット単位で同じ。
    作業のスレッドは最後のブロックで、スレッドを使わない形 (CSRT_WORKER=0、いつも先に送る) はブロックごとに比べる。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain

    model, pix, sp = ref2_setup[:3]
    fsc = 1.0 / (8 * model.T)
    vt = model.gen.video_timing(fsc)
    rcfg = ReceiverConfig.for_timing(vt, width=640, picture=model.gen.picture_window(fsc), yc="comb")
    export_chain(tmp_path, 1.0 / model.T, sp.n, receiver=rcfg, ref1=sp, ref1_codes=pix)
    frames = [_moving_box(pix, f).astype(np.uint8) for f in range(8)]
    a = native_rt.NativeChain(tmp_path)
    ref = []
    for p in frames:
        a.set_pixels(p)
        a.step()
        ref.append(a.rgba())
    assert not np.array_equal(ref[-1], ref[-2])
    b = native_rt.NativeChain(tmp_path)
    for p in frames:
        b.set_pixels(p)
        b.submit()
    b.flush()
    ib = b.info()
    assert ib["worker"] == 1 and ib["ahead"] >= 1, ib  # 先に送った経路を通った
    assert np.array_equal(b.rgba(), ref[-1]) and np.array_equal(b.yuv(), a.yuv())
    assert ib["lines"] == a.info()["lines"] and ib["late"] == 0
    monkeypatch.setenv("CSRT_WORKER", "0")
    c = native_rt.NativeChain(tmp_path)
    for f, p in enumerate(frames):
        c.set_pixels(p)
        c.submit()
        if f:
            assert np.array_equal(c.rgba(), ref[f - 1]), f
    c.flush()
    assert c.info()["ahead"] == len(frames) - 1 and np.array_equal(c.rgba(), ref[-1])
    for o in (a, b, c):
        o.close()


def test_chain_depth2(ref2_setup, tmp_path, monkeypatch):
    """パイプラインの深さ 2 (`set_depth`): submit の後の表示 (rgba・map_rgba) はちょうど 1 つ前に渡したフレーム
    (作業のスレッドが済ませていなければ待つ。遅れがそろい、同じフレームを 2 回見せない) で、同期 (step) のそのフレームの
    表示とビット単位で同じ。間を空けずに submit を続けても同じ。flush の後は最後のフレーム。
    深さは 1〜2 だけ。作業のスレッドを使わないとき (CSRT_WORKER=0) は深さ 1 と同じ。"""
    import time

    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain

    model, pix, sp = ref2_setup[:3]
    fsc = 1.0 / (8 * model.T)
    vt = model.gen.video_timing(fsc)
    rcfg = ReceiverConfig.for_timing(vt, width=640, picture=model.gen.picture_window(fsc), yc="comb")
    export_chain(tmp_path, 1.0 / model.T, sp.n, receiver=rcfg, ref1=sp, ref1_codes=pix)
    frames = [_moving_box(pix, f).astype(np.uint8) for f in range(7)]
    a = native_rt.NativeChain(tmp_path)
    ref = []
    for p in frames:
        a.set_pixels(p)
        a.step()
        ref.append(a.rgba())
    assert all(not np.array_equal(ref[f], ref[f + 1]) for f in range(len(ref) - 1))
    b = native_rt.NativeChain(tmp_path)
    for d in (0, 3):
        with pytest.raises(RuntimeError):
            b.set_depth(d)
    b.set_depth(2)
    assert b.info()["depth"] == 2
    for f, p in enumerate(frames):
        b.set_pixels(p)
        b.submit()
        time.sleep(0.1)  # 作業のスレッドが済ませる
        got, mapped = b.rgba(), b.rgba_mapped().copy()
        if f:
            assert b.info()["shown"] == f - 1, f
            assert np.array_equal(got, ref[f - 1]) and np.array_equal(mapped, ref[f - 1]), f
        else:
            assert b.info()["shown"] == -1
    b.flush()
    assert np.array_equal(b.rgba(), ref[-1]) and b.info()["shown"] == len(frames) - 1
    # 間を空けずに (読むときに作業のスレッドを待つ): 表示はちょうど 1 つ前のフレーム
    c = native_rt.NativeChain(tmp_path)
    c.set_depth(2)
    for f, p in enumerate(frames):
        c.set_pixels(p)
        c.submit()
        got = c.rgba()
        assert c.info()["shown"] == f - 1, f
        if f:
            assert np.array_equal(got, ref[f - 1]), f
    c.flush()
    ic = c.info()
    assert ic["late"] == 0 and np.array_equal(c.rgba(), ref[-1]) and np.array_equal(c.yuv(), a.yuv())
    monkeypatch.setenv("CSRT_WORKER", "0")
    e = native_rt.NativeChain(tmp_path)
    e.set_depth(2)
    for f, p in enumerate(frames):
        e.set_pixels(p)
        e.submit()
        if f:
            assert np.array_equal(e.rgba(), ref[f - 1]), f
    e.flush()
    assert np.array_equal(e.rgba(), ref[-1])
    for o in (a, b, c, e):
        o.close()


def test_chain_lookahead_host_source(tmp_path):
    """ホストの信号源 (入力は仕事に写して渡し、前半で GPU に書く) でも、間を空けずに submit を続けた表示が同期と同じ。"""
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_receiver

    tm, xs = _bars_l0(3)
    xs = np.concatenate([xs * s for s in (0.6, 0.8, 1.0)])  # ブロックごとに表示を変える
    export_receiver(tmp_path, tm.fs, ReceiverConfig.for_timing(tm, width=640, yc="comb"), xs.shape[1])
    a, b = native_rt.NativeChain(tmp_path), native_rt.NativeChain(tmp_path)
    for x in xs:
        a.step(x)
        b.submit(x)
    b.flush()
    assert np.array_equal(b.yuv(), a.yuv()) and np.array_equal(b.rgba(), a.rgba())
    assert b.info()["lines"] == a.info()["lines"]
    a.close()
    b.close()


# ---- 出力段の表をテクスチャから読む (Adreno の既定。CSRT_TEX=1 で強制) ----


def test_tex_tables_match_buffer(ref1_bundle, ref2_setup, tmp_path, monkeypatch):
    """出力段の F 群の表をテクスチャから読んでも (CSRT_TEX=1)、バッファから読むのと表示がビット単位で同じ
    (Ref-1 (n を融合しない、入力 KW・YA・YB) と Ref-2 (融合、入力 YA)。Vulkan を直接使う経路 (記述子のテクスチャ) と wgpu の経路)。
    変調器の表はバッファのまま (CSRT_TEX_MOD=0。テクスチャ版は `test_mod_tex_matches_buffer`)。"""
    monkeypatch.setenv("CSRT_TEX_MOD", "0")
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain

    model1, codes = ref1_bundle[:2]
    p1 = tmp_path / "ref1"
    _ref1_chain(model1, codes, p1)
    model2, pix, sp = ref2_setup[:3]
    p2 = tmp_path / "ref2"
    fsc = 1.0 / (8 * model2.T)
    vt = model2.gen.video_timing(fsc)
    rcfg = ReceiverConfig.for_timing(vt, width=640, picture=model2.gen.picture_window(fsc), yc="comb")
    export_chain(p2, 1.0 / model2.T, sp.n, receiver=rcfg, ref1=sp, ref1_codes=pix)
    cases = {
        "ref1": (p1, lambda c, f: c.set_pixels(_code16(_moving_box(codes, f), c.pixel_size()[2]))),
        "ref2": (p2, lambda c, f: c.set_pixels(_moving_box(pix, f).astype(np.uint8))),
    }
    for name, (path, put) in cases.items():
        for vk in ("1", "0"):
            monkeypatch.setenv("CSRT_VK", vk)
            out = {}
            for tex in ("0", "1"):
                monkeypatch.setenv("CSRT_TEX", tex)
                c = native_rt.NativeChain(path)
                got = []
                for f in range(3):
                    put(c, f)
                    c.step()
                    got.append(c.rgba())
                got.append(c.yuv())
                info = c.info()
                assert info["tex"] == int(tex) and info["late"] == 0, (name, vk, info)
                out[tex] = got
                c.close()
            for i, (x, y) in enumerate(zip(out["0"], out["1"])):
                assert np.array_equal(x, y), (name, vk, i)


def test_mod_tex_matches_buffer(ref1_bundle, tmp_path, monkeypatch):
    """Ref-1 の変調器の表をテクスチャから読んでも (CSRT_TEX_MOD=1、Adreno の既定)、バッファから読むのと表示が f32 の丸めの分
    しか違わない。読む値と足す順は同じだが、シェーダが違うとドライバの式の縮約 (a·b + c を fma にするか) の選び方が変わり、
    ビット単位では一致しない (3090 Ti で Y 1.5e-5 IRE)。Vulkan を直接使う経路と wgpu の経路。"""
    model1, codes = ref1_bundle[:2]
    p1 = tmp_path / "ref1"
    _ref1_chain(model1, codes, p1)
    monkeypatch.setenv("CSRT_TEX", "0")
    for vk in ("1", "0"):
        monkeypatch.setenv("CSRT_VK", vk)
        out = {}
        for tex in ("0", "1"):
            monkeypatch.setenv("CSRT_TEX_MOD", tex)
            c = native_rt.NativeChain(p1)
            for f in range(3):
                c.set_pixels(_code16(_moving_box(codes, f), c.pixel_size()[2]))
                c.step()
            info = c.info()
            assert info["late"] == 0 and info["oor_mod_total"] == 0, (vk, info)
            out[tex] = (c.rgba().astype(np.int16), c.yuv())
            c.close()
        assert np.abs(out["0"][0] - out["1"][0]).max() <= 1, vk
        d = np.abs(out["0"][1] - out["1"][1]).reshape(-1, 3).max(axis=0)
        assert (d <= [1e-3, 2e-4, 2e-4]).all(), (vk, d)
