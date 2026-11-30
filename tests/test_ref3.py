"""参照回路 Ref-3 (エンコーダ IC 型) のワンショット、クランプ、モデル。ngspice との一致と、受像機を通した色を含む。

変調器の表 (U・V の 2 組) と出力段の解の表は out/cache に保存して使い回す (初回は 10 分ほど)。
"""

import numpy as np
import pytest

from compositesim.circuit import spice
from compositesim.circuit.digital import TimingGenerator
from compositesim.circuit.ref1 import V_LOGIC
from compositesim.circuit.ref1_sim import oscillator_grid
from compositesim.circuit.ref3 import Ref3
from compositesim.circuit.ref3_sim import FRONT, TARGET_LEVELS, ClampModel, OneShot, Ref3Model, affine_scan, measure_levels
from compositesim.patterns import color_bars
from compositesim.timing import ntsc_240p


@pytest.fixture(scope="module")
def grid():
    T, _ = oscillator_grid()
    return T


@pytest.fixture(scope="module")
def parts(grid):
    tm = ntsc_240p()
    ref = Ref3()
    gen = TimingGenerator(tm)
    osh = OneShot(gen, grid, ref.t_bf_delay, ref.t_bf_width)
    return ref, gen, osh


def test_affine_scan_matches_loop():
    """係数が時間で変わる 1 次の漸化式 (クランプの外・中で係数が違う) を、区切った累積積と累積和で解いても逐次と同じ。"""
    rng = np.random.default_rng(0)
    a = np.where(rng.random(20000) < 0.1, 0.9965, 1 - 7e-7)
    r = rng.normal(size=20000) * 1e-3
    x = affine_scan(a, r, 0.3, max_len=4096)
    ref = np.empty(20001)
    ref[0] = 0.3
    for k in range(20000):
        ref[k + 1] = a[k] * ref[k] + r[k]
    assert np.abs(x - ref).max() < 1e-13


def test_one_shot_follows_sync_trailing_edges(parts, grid):
    """bf は同期の後縁から t_d 後に立ち上がり、幅 t_w。通常のラインは 1 回、垂直帰線期間は半ラインごと (等化パルス・切り込み)。"""
    ref, gen, osh = parts
    tm = gen.timing
    spl = tm.samples_per_line
    n = tm.samples_per_frame
    vals, tau = osh.values(0, n)
    rise = np.nonzero(np.diff(np.concatenate([[vals[-1]], vals]).astype(int)) > 0)[0]
    # 通常のライン: 同期の後縁 (カウント hsync) の時刻 2·hsync·T + t_pd から t_d
    line = tm.active_lines[10]
    k = rise[(rise >= line * spl) & (rise < (line + 1) * spl)]
    assert len(k) == 1
    t_rise = (k[0] - line * spl + tau[k[0]]) * grid
    assert t_rise == pytest.approx(2 * gen.cfg.hsync * grid + gen.cfg.t_pd + ref.t_bf_delay, abs=1e-15)
    fall = np.nonzero(np.diff(vals.astype(int)) < 0)[0] + 1
    f = fall[fall > k[0]][0]
    assert (f + tau[f] - k[0] - tau[k[0]]) * grid == pytest.approx(ref.t_bf_width, abs=1e-15)
    # 垂直帰線期間 (最初の 9 ライン) は半ラインごと
    assert np.sum(rise < 9 * spl) == 18
    # 範囲の切り出しは 1 フレームの値と同じ (前のフレームのパルスの続きを含む)
    for n0, m in ((spl * 3 + 160, 500), (n - 100, 400), (-200, 700)):
        v2, t2 = osh.values(n0, m)
        idx = np.arange(n0, n0 + m) % n
        assert np.array_equal(v2, vals[idx]) and np.array_equal(t2, tau[idx])


def _clamp_circuit(ref: Ref3, ch: str = "r"):
    """クランプの前段 (DAC) + 結合コンデンサ + バイアス + 入力の基準 (ngspice との比較用)。クランプは B 電源で足す。"""
    from compositesim.circuit.netlist import Circuit

    p = ref.p
    ckt = Circuit("clamp")
    for i in range(p.dac_bits):
        ref._logic(ckt, f"{ch}{i}")
    ref._dac_ch(ckt, ch, f"vd_{ch}")
    ckt.V("bf", "bf_i", "0", 0.0)
    ckt.V("ref", "vref_in", "0", p.v_ref_in)
    ckt.C(f"in_{ch}", f"vd_{ch}", f"in_{ch}", p.c_in)
    ckt.R(f"inb_{ch}", f"in_{ch}", "vref_in", p.r_in_bias)
    ckt.output("vx", f"vd_{ch}", f"in_{ch}")
    return ckt


@pytest.mark.ngspice
@pytest.mark.skipif(spice.find_ngspice() is None, reason="ngspice がない")
def test_clamp_matches_ngspice(parts, grid):
    """クランプ (CL) の V_x を、DAC + 結合コンデンサ + B 電源のスイッチの ngspice (最大刻み T/64) と比べる。

    映像期間の途中 (白っぽい画素) から始めると、直流の定常状態の V_x は v_d で、次のクランプで黒へ大きく引かれる。
    """
    ref, gen, osh = parts
    tm = gen.timing
    spl = tm.samples_per_line
    rng = np.random.default_rng(5)
    codes = rng.integers(8, 16, size=(tm.height, gen.cfg.width_px, 3))
    n0 = tm.active_lines[60] * spl + 700
    n = 2 * spl
    sig = gen.signals(n0, n, grid, codes)
    bv, bt = osh.values(n0, n)
    _, tau_pd = gen.edge_offset(grid)
    cm = ClampModel(ref, grid, tau_pd, osh.tau_a, osh.tau_b)
    u = V_LOGIC * np.stack([sig.values[sig.index(f"r{i}")] for i in range(ref.p.dac_bits)]).astype(float)
    vx, _ = cm.run(u, u[:, 0], ClampModel.patterns(bv, bt))
    ckt = _clamp_circuit(ref)
    ramp = 1e-10
    src = {}
    for name in ckt.input_names:
        s = name[1:]
        if s == "ref":
            continue
        if s == "bf":
            vals, tau = V_LOGIC * bv.astype(float), bt
        else:
            vals, tau = V_LOGIC * sig.values[sig.index(s)].astype(float), sig.tau[sig.index(s)]
        t, v = [0.0], [vals[0]]
        for k in range(1, n):
            if vals[k] != vals[k - 1]:
                te = (k + tau[k]) * grid
                t += [te - ramp / 2, te + ramp / 2]
                v += [vals[k - 1], vals[k]]
        t.append(n * grid)
        v.append(vals[-1])
        src[name] = spice.pwl_spec(np.array(t), np.array(v))
    tmax = float(grid / 64)
    deck = ckt.to_spice(src, f".tran {tmax!r} {float((n - 1) * grid)!r} 0 {tmax!r}", options=".options reltol=1e-7 abstol=1e-12 vntol=1e-9")
    deck = deck.replace("\n.end\n", "\n" + ref.clamp_spice_lines()[0] + "\n.end\n")
    vec = spice.run_deck(deck, timeout=600)[-1].vectors
    t = vec["time"].real
    sp = np.interp(np.arange(n) * grid, t, spice._output_vectors(ckt, vec)[0]) + ref.p.v_ref_in
    assert np.ptp(vx[:n]) > 0.1  # クランプが大きく効いている
    assert np.abs(vx[:n] - sp).max() < 2e-6


@pytest.fixture(scope="module")
def model(grid):
    return Ref3Model(ntsc_240p(), grid)


def test_blocks_share_the_operating_point():
    """ブロック (L1、OUT、MOD) の動作点が回路全体の動作点と一致する (V_x = 0 は黒にクランプした状態)。"""
    from compositesim.circuit.nonlinear import NonlinearCircuit

    ref = Ref3()
    full = NonlinearCircuit(ref.full())
    nv = full.dc().node_voltages(full)
    out = NonlinearCircuit(ref.out())
    u = out.u_dc.copy()
    u[out.input_names.index("vcu")] = nv["cu"]
    u[out.input_names.index("vcv")] = nv["cv"]
    nv_out = out.dc(u).node_voltages(out)
    for node in ("emit", "base", "yb", "o_out", "r", "g", "b"):
        assert nv_out[node] == pytest.approx(nv[node], abs=1e-9), node
    for nm, tag in (("mod_u", "cu"), ("mod_v", "cv")):
        mod = NonlinearCircuit(getattr(ref, nm)())
        assert mod.dc().node_voltages(mod)["mout"] == pytest.approx(nv[tag], abs=1e-9), nm


def test_mod_tables_match_dk(model, grid):
    """変調器の表 (U・V で別) が、変調器の DK 参照 (区間内 M 点) の細かい点の値と一致する (滑らかな乱数の信号、周期定常の後)。"""
    from compositesim.circuit.nonlinear import NonlinearCircuit
    from compositesim.circuit.ref3_sim import carrier_drive

    rng = np.random.default_rng(2)
    L, sk, phase0 = 320, 64, 5
    x = np.convolve(rng.normal(size=L + 31), np.hanning(32) / np.hanning(32).sum(), mode="valid")
    s = model.ref.p.v_sig_bias + 0.25 * x / np.abs(x).max()
    per = model.gen.signals(8, 8, grid)
    for name, tabs, ckt in (("u", model.mod_u, model.ref.mod_u()), ("v", model.mod_v, model.ref.mod_v())):
        M = tabs.M
        dk = NonlinearCircuit(ckt).linearize().discretize(grid, {"vsig": "foh"}, M)
        u, tau = carrier_drive(per, s[None, :], np.arange(L) + phase0)
        yf, _ = dk.simulate(u[0], tau=tau[0], u_prev=u[0, :, 0], fine=True)
        y = yf[0]
        ref = np.stack([y[(np.arange(sk, L) - 1) * M + i] for i in range(1, M + 1)])  # 区間 [t_{k−1}, t_k] の点 i
        got = tabs(s, phase0)[:, sk:]
        err = np.abs(got - ref).max() / np.abs(ref).max()
        assert err < 2e-3, (name, err)


def test_output_levels(model):
    """加算器の調整 (trim) の既定値で、出力のレベルが規格に合う (75 Ω 終端、ブランキング基準)。"""
    lv = measure_levels(model)
    assert lv.white == pytest.approx(TARGET_LEVELS["white"], abs=1.5e-3)
    assert lv.sync == pytest.approx(TARGET_LEVELS["sync"], abs=1.5e-3)
    assert lv.burst_pp == pytest.approx(TARGET_LEVELS["burst_pp"], abs=2e-3)


def test_table_path_matches_newton(model):
    """出力段の解の表 (R3) で計算しても、Newton 法 (DK 参照) と一致する。"""
    tm = model.gen.timing
    codes = model.gen.quantize(color_bars(256, tm.height, 1.0))
    n0 = 40 * tm.samples_per_line - FRONT
    a = model.simulate(n0, 600, codes, method="newton")
    b = model.simulate(n0, 600, codes, method="table")
    assert b.extra["out_of_range"] == 0
    assert np.abs(a.y - b.y).max() < 1e-6 * np.ptp(a.y)


@pytest.mark.ngspice
@pytest.mark.skipif(spice.find_ngspice() is None, reason="ngspice がない")
def test_chain_matches_ngspice(model, grid):
    """ブロック分割のモデル (クランプ、変調器の 2 組の表、出力段の解の表) が、回路全体の ngspice と一致する。

    区間はフロントポーチから、同期・クランプ・バースト・カラーバーの 1 ラインを通って次のラインのバーストまで。
    (映像期間の途中から始めると結合コンデンサが画素の電圧で始まり、出力段が遮断して ngspice も止まる。クランプの大きな
    過渡は `test_clamp_matches_ngspice` で確かめる。)
    """
    tm = model.gen.timing
    codes = model.gen.quantize(color_bars(256, tm.height, 0.75))
    spl = tm.samples_per_line
    n0 = 40 * spl - FRONT
    n = spl + 340
    r = model.simulate(n0, n, codes, method="table")
    sp = model.run_spice(n0, n, codes, tmax=grid / 64)
    sk = 40
    pp = np.ptp(sp["out"][sk:])
    e = r.y[sk:] - sp["out"][sk:]
    assert pp > 0.9
    assert np.abs(e).max() / pp < 1e-3
    assert np.sqrt(np.mean(e**2)) / pp < 3e-4
    for name, a in (("cu", r.extra["cu"]), ("cv", r.extra["cv"])):
        b = sp[name][sk:]
        assert np.sqrt(np.mean((a[sk:] - b) ** 2)) / np.ptp(b) < 1e-3, name


def test_ref3_through_receiver(model, grid):
    """Ref-3 の出力 (1 フレームを繰り返す) を受像機に通すと同期・色がかかり、カラーバーが L0 (同じ量子化の画像) と近い値になる。

    差は回路の特性 (変調器、移相器、フィルタ) による: 輝度 0.51 IRE、色の振幅 2.2 %、色相 0.62° (受像機は共通)。
    移相器を基本波の ±45° のままにすると (`calibrate_quadrature` の前)、色相が最大 18°、振幅が最大 18 % ずれる。
    """
    from compositesim.encoder_ideal import EncoderConfig
    from compositesim.receiver import ReceiverConfig
    from compositesim.scenario import l0_frames, ref3_frames, run_chain

    tm = ntsc_240p()
    img = color_bars(256, tm.height)
    fsc = 1 / (8 * grid)
    vt = model.gen.video_timing(fsc)
    pic = model.gen.picture_window(fsc)
    cfg = ReceiverConfig.for_timing(vt, width=256, picture=pic)
    r3 = run_chain(ref3_frames(model, img, 3), 1 / grid, None, cfg)
    img_q = model.gen.code_image(model.gen.quantize(img))
    enc = EncoderConfig(picture_start=pic[0], picture_width=pic[1])
    r0 = run_chain(l0_frames(vt, img_q, 3, config=enc), 1 / grid, None, cfg)
    assert [f.synced for f in r3.fields[:3]] == [False, True, True]

    def bars(fl):
        Y, U, V = (np.nanmean(fl.plane(i, tm.height)[60:180], axis=0) for i in range(3))
        out = []
        for b in range(8):
            c0, c1 = int(32 * b + 11), int(32 * b + 21)
            out.append((Y[c0:c1].mean(), np.hypot(U[c0:c1].mean(), V[c0:c1].mean()), np.degrees(np.arctan2(V[c0:c1].mean(), U[c0:c1].mean()))))
        return np.array(out)

    a, b = bars(r3.fields[-1]), bars(r0.fields[-1])
    assert np.abs(a[:, 0] - b[:, 0]).max() < 1.0
    chroma = b[:, 1] > 1
    assert np.abs(a[chroma, 1] / b[chroma, 1] - 1).max() < 0.03
    assert np.abs((a[chroma, 2] - b[chroma, 2] + 180) % 360 - 180).max() < 1.0
