"""fc85 の映像回路 (6fsc の主クロックのデジタル部 + Ref-3 のアナログ部、PLAN §6.3) の論理信号、ワンショット、クランプ、模型。

変調器の表は Ref-3 と共用する (out/cache)。出力段の表と 1 フレームも out/cache に保存して使い回す (初回は数分)。
"""

import numpy as np
import pytest

from compositesim.circuit import spice
from compositesim.circuit.digital import DigitalConfig, TimingGenerator
from compositesim.circuit.fc85 import Fc85Config, Fc85Generator, Fc85Model, Fc85OneShot, measure_levels
from compositesim.circuit.ref1 import V_LOGIC
from compositesim.circuit.ref1_sim import oscillator_grid
from compositesim.circuit.ref3 import Ref3
from compositesim.circuit.ref3_sim import FRONT, TARGET_LEVELS, ClampModel
from compositesim.patterns import color_bars
from compositesim.timing import ntsc_240p


@pytest.fixture(scope="module")
def grid():
    T, _ = oscillator_grid()
    return T


def _edges(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(np.concatenate([[v[-1]], v]).astype(int))
    return np.nonzero(d > 0)[0], np.nonzero(d < 0)[0]


def test_sync_is_hsync_xor_vsync(grid):
    """1 ライン 1824 サンプル (228 fsc)、1 フレーム 477,888。複合同期の前縁はライン 0〜2 がドット 26、ライン 4〜261 がドット 0
    (ライン 3 は前のラインから続く) で、時刻は (6 + 4K + 16d)/3 + t_pd/T サンプル。K と K + 6 は同じ設定。"""
    for K in range(6):
        g = Fc85Generator(Fc85Config(dot_phase=K))
        assert Fc85Config(dot_phase=K + 6) == g.cfg
        assert g.samples_per_line == 1824 and g.samples_per_frame == 477888
        sig = g.signals(0, g.samples_per_frame, grid)
        up, dn = _edges(sig["sync"])
        assert len(up) == len(dn) == 261
        d = np.array([26, 342 + 26, 684 + 26] + [ln * 342 for ln in range(4, 262)])
        exact = (6 + 4 * K + 16 * d) / 3 + g.cfg.t_pd / grid
        assert np.abs(up + sig.tau[0][up] - exact).max() < 1e-9
        # 後縁: ライン 1、2 はドット 0、ほかはドット 26
        d = np.array([342, 684, 3 * 342 + 26] + [ln * 342 + 26 for ln in range(4, 262)])
        exact = (6 + 4 * K + 16 * d) / 3 + g.cfg.t_pd / grid
        assert np.abs(dn + sig.tau[0][dn] - exact).max() < 1e-9
        # エッジの位置は 3 通り (ドットの類)
        assert len({round(float(t), 12) for t in sig.tau[0][np.concatenate([up, dn])]}) == 2  # 前縁・後縁はそれぞれ 1 通り


def test_carrier_matches_ref1(grid):
    """副搬送波 (÷3 → ÷2) は Ref-1 のジョンソンカウンタの qa・nqa と値も区間内の位置も同じ (変調器の表を共用する)。どの K でも。"""
    r1 = TimingGenerator(ntsc_240p(), DigitalConfig()).signals(12345, 400, grid)
    for K in (0, 1, 5):
        s = Fc85Generator(Fc85Config(dot_phase=K)).signals(12345, 400, grid)
        for nm in ("qa", "nqa"):
            assert np.array_equal(s[nm], r1[nm]) and np.array_equal(s.tau[s.index(nm)], r1.tau[r1.index(nm)])


def test_dot_phase_shifts_dots_only(grid):
    """K を 3 増やすと、ドットの出力 (同期・画素) はちょうど 4 サンプル遅れ、副搬送波は変わらない。"""
    rng = np.random.default_rng(3)
    codes = rng.integers(0, 16, size=(262, 342, 3))
    a = Fc85Generator(Fc85Config(dot_phase=1)).signals(5000, 3000, grid, codes)
    b = Fc85Generator(Fc85Config(dot_phase=4)).signals(5004, 3000, grid, codes)
    dots = [i for i, nm in enumerate(a.names) if nm not in ("qa", "nqa")]
    assert np.array_equal(a.values[dots], b.values[dots]) and np.array_equal(a.tau[dots], b.tau[dots])
    c = Fc85Generator(Fc85Config(dot_phase=4)).signals(5000, 3000, grid, codes)
    assert np.array_equal(a["qa"], c["qa"])


def test_pixels_follow_the_dot_clock(grid):
    """画素のビットの格子の値と区間内の位置から求めた面積が、ドットのエッジの厳密な時刻 (16/3 サンプルごと) の面積と一致する。"""
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 16, size=(262, 342, 3))
    for K in (0, 1, 2):
        g = Fc85Generator(Fc85Config(dot_phase=K))
        n0 = 100 * g.samples_per_line - 20
        n = g.samples_per_line + 40
        sig = g.signals(n0, n, grid, codes)
        d = np.arange(100 * 342 - 10, 101 * 342 + 10)
        e = (6 + 4 * K + 16 * d) / 3 + g.cfg.t_pd / grid
        assert len({round(float(t), 12) for t in sig.tau[sig.index("g1")] if t > 0}) == 3
        on = d % 342 >= 26  # DAC は HSYNC (と VSYNC) の間だけ 0
        for ch, nm in ((0, "r0"), (1, "g2"), (2, "b3")):
            i = sig.index(nm)
            v, tau = sig.values[i].astype(float), sig.tau[i]
            prev = np.concatenate([[v[0]], v[:-1]])
            area = np.where(tau > 0, (1 - tau) * v + tau * prev, v).sum()
            bit = int(nm[1])
            bits = np.where(on, (codes[d // 342 % 262, d % 342, ch] >> bit) & 1, 0).astype(float)
            exact = sum(b * max(0.0, min(e1, n0 + n) - max(e0, n0)) for b, e0, e1 in zip(bits[:-1], e[:-1], e[1:]))
            assert area == pytest.approx(exact, abs=1e-9)


def test_one_shot_follows_csync_trailing_edges(grid):
    """bf は複合同期の後縁から t_d 後に立ち上がり、幅 t_w。1 フレームに 261 本 (ライン 0 にはない)。入り・出の位置は 2 通りずつ。"""
    ref = Ref3()
    g = Fc85Generator(Fc85Config(dot_phase=2))
    osh = Fc85OneShot(g, grid, ref.t_bf_delay, ref.t_bf_width)
    n = g.samples_per_frame
    vals, tau = osh.values(0, n)
    sync = g.signals(0, n, grid)
    _, dn = _edges(sync["sync"])
    rise, fall = _edges(vals)
    assert len(rise) == len(fall) == 261 and len(osh.taus_a) == len(osh.taus_b) == 2
    t_dn = dn + sync.tau[0][dn]
    assert np.abs((rise + tau[rise] - t_dn) * grid - ref.t_bf_delay).max() < 1e-15
    assert np.abs((fall + tau[fall] - rise - tau[rise]) * grid - ref.t_bf_width).max() < 1e-15
    assert not vals[: g.samples_per_line - 100].any()  # ライン 0 (前のフレームのライン 261 のパルスは早く終わる)
    for n0, m in ((g.samples_per_line * 3 + 160, 500), (n - 100, 400), (-200, 700)):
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


def _pwl(vals: np.ndarray, tau: np.ndarray, T: float, ramp: float = 1e-10) -> str:
    n = len(vals)
    t, v = [0.0], [vals[0]]
    for k in range(1, n):
        if vals[k] != vals[k - 1]:
            te = (k + tau[k]) * T
            t += [te - ramp / 2, te + ramp / 2]
            v += [vals[k - 1], vals[k]]
    t.append(n * T)
    v.append(vals[-1])
    return spice.pwl_spec(np.array(t), np.array(v))


@pytest.mark.ngspice
@pytest.mark.skipif(spice.find_ngspice() is None, reason="ngspice がない")
def test_clamp_matches_ngspice(grid):
    """画素のエッジが 3 通り・クランプの入り/出が 2 通りずつの位置でも、クランプ (CL) の V_x が ngspice (最大刻み T/64) と一致する。
    区間は VSYNC のライン 1 の途中から、ライン 2 (後縁がドット 0、DAC は 0) を経て、乱数の画素のライン 3・4 (後縁がドット 26、
    DAC はドット 26 から読むのでクランプの間にも画素のエッジがある) まで。"""
    ref = Ref3()
    g = Fc85Generator(Fc85Config(dot_phase=1))
    osh = Fc85OneShot(g, grid, ref.t_bf_delay, ref.t_bf_width)
    rng = np.random.default_rng(5)
    codes = rng.integers(8, 16, size=(262, 342, 3))
    spl = g.samples_per_line
    n0, n = 2 * spl - 900, 3 * spl
    sig = g.signals(n0, n, grid, codes)
    bv, bt = osh.values(n0, n)
    cm = ClampModel(ref, grid, g.pixel_taus(grid), osh.taus_a, osh.taus_b)
    pix = [sig.index(f"r{i}") for i in range(ref.p.dac_bits)]
    pat = cm.pattern_ids(bv, bt, sig.tau[pix].max(axis=0))
    assert len(np.unique(pat)) >= 10  # 画素の類 × クランプのパターン
    u = V_LOGIC * sig.values[pix].astype(float)
    vx, _ = cm.run(u, u[:, 0], pat)
    ckt = _clamp_circuit(ref)
    src = {}
    for name in ckt.input_names:
        s = name[1:]
        if s == "ref":
            continue
        if s == "bf":
            src[name] = _pwl(V_LOGIC * bv.astype(float), bt, grid)
        else:
            src[name] = _pwl(V_LOGIC * sig.values[sig.index(s)].astype(float), sig.tau[sig.index(s)], grid)
    tmax = float(grid / 64)
    deck = ckt.to_spice(src, f".tran {tmax!r} {float((n - 1) * grid)!r} 0 {tmax!r}", options=".options reltol=1e-7 abstol=1e-12 vntol=1e-9")
    deck = deck.replace("\n.end\n", "\n" + ref.clamp_spice_lines()[0] + "\n.end\n")
    vec = spice.run_deck(deck, timeout=600)[-1].vectors
    sp = np.interp(np.arange(n) * grid, vec["time"].real, spice._output_vectors(ckt, vec)[0]) + ref.p.v_ref_in
    assert np.ptp(vx[:n]) > 0.05  # クランプが大きく効いている
    assert np.abs(vx[:n] - sp).max() < 2e-6


@pytest.fixture(scope="module")
def model(grid):
    return Fc85Model(grid, Fc85Config(dot_phase=1))


def test_output_levels(model):
    """Ref-3 の加算器の調整 (trim) のままで、出力のレベルが規格に合う (回路は Ref-3 と同じ)。"""
    lv = measure_levels(model)
    assert lv.white == pytest.approx(TARGET_LEVELS["white"], abs=1.5e-3)
    assert lv.sync == pytest.approx(TARGET_LEVELS["sync"], abs=1.5e-3)
    assert lv.burst_pp == pytest.approx(TARGET_LEVELS["burst_pp"], abs=2e-3)


def test_table_path_matches_newton(model):
    """出力段の解の表 (R3) で計算しても Newton 法 (DK 参照) と一致する (VSYNC のライン 2 と、カラーバーの最初のライン)。"""
    codes = model.gen.quantize(color_bars(256, 192, 1.0))
    spl = model.gen.samples_per_line
    for n0 in (2 * spl - FRONT, 43 * spl - FRONT):
        a = model.simulate(n0, 600, codes, method="newton")
        b = model.simulate(n0, 600, codes, method="table")
        assert b.extra["out_of_range"] == 0
        assert np.abs(a.y - b.y).max() < 1e-6 * np.ptp(a.y)


@pytest.mark.ngspice
@pytest.mark.skipif(spice.find_ngspice() is None, reason="ngspice がない")
def test_chain_matches_ngspice(model, grid):
    """ブロック分割のモデルが回路全体の ngspice と一致する。区間は 2 つ: VSYNC のライン 2 のフロントポーチから (後縁がドット 0 の
    ワンショット、XOR の同期) ライン 3 のワンショット (もう 1 つの位置) の後まで、と最初の表示のラインのカラーバー (画素の
    エッジ 3 通り) の途中まで。出力の誤差は全振幅 (同期の先端から白まで 1 V) に対して見る (映像のない区間は p-p が小さい。
    最大の誤差はバーストの急な所で 0.7 mV ほど)。色の段は振幅のあるものだけ (映像のない区間の V はほぼ 0)。"""
    codes = model.gen.quantize(color_bars(256, 192, 0.75))
    spl = model.gen.samples_per_line
    full = 1.0
    for n0, n, pp_min, chroma in ((2 * spl - FRONT, spl + 260, 0.4, ("cu",)), (43 * spl - FRONT, 1000, 0.6, ("cu", "cv"))):
        r = model.simulate(n0, n, codes, method="table")
        sp = model.run_spice(n0, n, codes, tmax=grid / 64)
        sk = 40
        e = r.y[sk:] - sp["out"][sk:]
        assert np.ptp(sp["out"][sk:]) > pp_min
        assert np.abs(e).max() / full < 1e-3, n0
        assert np.sqrt(np.mean(e**2)) / full < 3e-4, n0
        for name in chroma:
            a, b = r.extra[name][sk:], sp[name][sk:]
            assert np.sqrt(np.mean((a - b) ** 2)) / np.ptp(b) < 1e-3, (n0, name)


def test_fc85_through_receiver(model, grid):
    """fc85 の出力 (1 フレームを繰り返す) を受像機 (トラップ、表示の窓はドット 22〜341・ライン 19〜258) に通すと同期・色がかかり、
    カラーバーが L0 (同じ量子化の画像) と近い値になる。表示の列 i はドット 22 + i/2 (640 列)、行 r はライン 19 + r。"""
    from compositesim.encoder_ideal import EncoderConfig
    from compositesim.scenario import l0_frames, ref3_frames, run_chain

    gen = model.gen
    c = gen.cfg
    img = color_bars(c.width_px, c.height)
    fsc = 1 / (8 * grid)
    vt = gen.video_timing(fsc)
    pic = gen.picture_window(fsc)
    cfg = gen.receiver_config(fsc)
    r3 = run_chain(ref3_frames(model, img, 4), 1 / grid, None, cfg)
    img_q = gen.code_image(gen.quantize(img))
    r0 = run_chain(l0_frames(vt, img_q, 4, config=EncoderConfig(picture_start=pic[0], picture_width=pic[1])), 1 / grid, None, cfg)
    assert all(f.synced for f in r3.fields[2:4])

    def planes(fl):
        return [fl.plane(i, 240) for i in range(3)]

    def bars(fl):
        Y, U, V = (np.nanmean(p[60:180], axis=0) for p in planes(fl))
        out = []
        for b in range(8):
            c0 = 2 * (c.pic_x[0] + 32 * b - 22)  # バー b の左端の列
            s = slice(c0 + 20, c0 + 44)
            out.append((Y[s].mean(), np.hypot(U[s].mean(), V[s].mean()), np.degrees(np.arctan2(V[s].mean(), U[s].mean()))))
        return np.array(out)

    a, b = bars(r3.fields[3]), bars(r0.fields[3])
    assert np.abs(a[:, 0] - b[:, 0]).max() < 1.0
    chroma = b[:, 1] > 1
    assert np.abs(a[chroma, 1] / b[chroma, 1] - 1).max() < 0.03
    assert np.abs((a[chroma, 2] - b[chroma, 2] + 180) % 360 - 180).max() < 1.0
    # 表示の位置: 表示の範囲の左端 (ドット 64) と青と黒のバーの境 (ドット 288) が列 84、532 の近く (回路と受像機のフィルタの遅れで
    # 右に 2〜5 列。L0 も 1〜3 列)、上下の端 (ライン 43、235) が行 24、216 の近く
    Y = planes(r3.fields[3])[0]
    col = np.nanmean(Y[60:180], axis=0)
    assert abs(np.nonzero(col > 30)[0][0] - 84) <= 6 and abs(np.nonzero(col > 4)[0][-1] - 532) <= 8
    row = np.nanmean(Y[:, 100:500], axis=1)
    lit = np.nonzero(row > 30)[0]
    assert abs(lit[0] - 24) <= 2 and abs(lit[-1] - 215) <= 2


# ---- モード L (`ref3_light.build_light3`、PLAN §4.3・§6.3) ----


def test_light_layout_matches_digital(grid):
    """モード L の画素の並び (3 ドット = 16 サンプルの組、`PixelLayout`) の式が、デジタル部の答え (サンプルで出ている画素と、
    その基準が灰色か) とすべての dot_phase で一致する。基準の絵は既定の表示が灰色で外が黒。フレームの先頭は VSYNC の中で、
    画素はフレームの境目から離れている (画素の応答 100 サンプルほどがまたがない)。"""
    for K in range(6):
        gen = Fc85Generator(Fc85Config(dot_phase=K))
        n, a0 = gen.samples_per_frame, gen.light_start
        lay = gen.light_layout(grid, a0, n)
        assert (lay.grp, lay.nph, lay.dot, lay.raster) == (3, 1, 16, (262, 342))
        pix, pin = gen.light_sample_pixels(grid, a0, n)
        fp, fi = lay.sample_pixels(n)
        assert np.array_equal(fp, pix) and np.array_equal(fi, pin)
        assert np.array_equal(lay.ref_codes(4), gen.light_reference())
        on = np.nonzero(pix >= 0)[0]
        assert on[0] > 2000 and n - on[-1] > 2000  # 実測 2877〜2883、2728〜2735


@pytest.fixture(scope="module")
def light(grid):
    """dot_phase 3 のモード L (`test_native_rt.py` の fc85 と同じ。係数は out/cache、なければ 2 分ほど)。"""
    from compositesim.circuit.ref3_light import build_light3

    model = Fc85Model(grid, Fc85Config(dot_phase=3))
    return model, build_light3(model)


def _light_codes(gen):
    """カラーバー (表示の中) と、ラスタ全体の行の乱数の帯 (表示の外、クランプの期間 (ドット 29〜42)、DAC が 0 の所を含む)。"""
    c = gen.cfg
    codes = gen.quantize(color_bars(c.width_px, c.height, 0.75))
    codes[100:110] = np.random.default_rng(3).integers(0, 16, codes[100:110].shape)
    return codes


def test_light_clamp_dev_exact(light):
    """δV (パターンは 4 · (サンプル mod 16) + bf の種類、基準が黒の画素は基準の分 rref を戻す) が、クランプ (ClampModel) の V_x と
    基準の絵の V_x の差と一致する (フレームの先頭は直流の定常状態)。差は DAC の RC をタップに畳んで落とした分。"""
    from compositesim.circuit.ref3_light import clamp_dev, clamp_periodic

    model, lm = light
    assert lm.E.shape == (64,) and lm.pin is not None and lm.base.kinds == 3
    assert lm.info["clamp_tail"] < 1e-13  # 実測 1.9e-14
    vxg, _ = clamp_periodic(model, lm.a0, lm.n, model.gen.light_reference())
    codes = _light_codes(model.gen)
    dv = clamp_dev(lm, codes, lm.dv0)
    vx = model.clamp_run(model.signals(lm.a0, lm.n + 1, codes))
    assert np.abs(dv).max() > 0.1  # 縁の帯でクランプが画素を拾う
    assert np.abs(dv[: lm.n].T - (vx[:, : lm.n] - vxg)).max() < 1e-12


def test_light_row_linear_error(light):
    """行の中で δV を直線とみなす誤差 (本番の xl)。絵が既定の表示の中だけなら小さい (クランプの期間は基準と同じ黒で、δV は
    滑らかに動く)。縁の色がクランプの期間 (ドット 29〜42) に出ると、δV が画素のエッジで折れて大きくなる (0.6 IRE ほど)。"""
    from compositesim.circuit.ref3_light import clamp_dev, dv_response, row_linear

    model, lm = light
    gen = model.gen
    c = gen.cfg
    uh = np.tile(lm.dv0, (lm.lv - 1, 1))
    inner = np.zeros((c.lines, c.dots_per_line, 3), dtype=np.int64)
    inner[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]] = np.random.default_rng(1).integers(0, 16, (c.height, c.width_px, 3))
    border = np.full_like(inner, 15)
    border[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]] = 0
    err = {}
    for nm, codes in (("inner", inner), ("border", border)):
        dv = clamp_dev(lm, codes, lm.dv0)
        y, _, _ = dv_response(lm, dv[1:], uh, lm.z0)
        yl, _, _ = dv_response(lm, row_linear(dv)[1:], uh, lm.z0)
        err[nm] = np.abs(yl - y).max()
    assert err["inner"] < 1e-5  # 実測 8.3e-7 V
    assert 1e-3 < err["border"] < 1e-2  # 実測 4.1e-3 V (0.57 IRE)


def test_light_close_to_full(light):
    """基準の絵の周期定常から始めた非線形の鎖 (表の参照、V_x はクランプの厳密な値) と、軽い版 (状態 0 から) を比べる。
    絵が表示の中だけ (カラーバーと乱数の帯) なら線形化の誤差の分だけ違う (Ref-3 の軽い版と同じ程度)。縁の色 (コード 4) が
    クランプの期間に出ると、V_x が 0.27 V 動いて動作点が基準から離れ、誤差が大きくなる (鎖の表示ではモード A と PSNR 47.6 dB)。"""
    from compositesim.circuit.ref3_light import _Lin3, _reference3, clamp_dev, clamp_periodic, simulate_light3
    from compositesim.timing import VOLTS_PER_IRE

    model, lm = light
    gen, c = model.gen, model.gen.cfg
    n, a0 = lm.n, lm.a0
    gray = gen.light_reference()
    vxg, vdc = clamp_periodic(model, a0, n, gray)
    lin = _Lin3(model, vxg, a0, vdc)
    rf = _reference3(model, lin, a0, n, lin.gray_segment(a0, n), gray, 2, True, None)
    zero = {"x": np.zeros(lm.base.ds), "dv": np.zeros(3), "uh": np.zeros((lm.lv - 1, 3)), "z": np.zeros(lm.A.shape[0])}
    inner = gen.quantize(color_bars(c.width_px, c.height, 0.75))
    inner[100:110, c.pic_x[0] : c.pic_x[1]] = np.random.default_rng(3).integers(0, 16, (10, c.width_px, 3))
    border = np.full_like(inner, 4)
    border[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]] = inner[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]]
    m0 = 512
    for codes, emax, erms in ((inner, 2.0, 0.5), (border, 8.0, 1.5)):  # 実測 1.53・0.28 IRE、5.95・0.99 IRE
        u1, t1, u2, t2 = lin.inputs(a0 - m0, m0 + n, codes)
        dv = clamp_dev(lm, codes, np.zeros(3))
        dvx = np.zeros((3, m0 + n + 2))
        dvx[:, m0 : m0 + n + 1] = dv.T
        dvx[:, m0 + n + 1] = dv[-1]
        u1[lin.foh1] += dvx
        u2[lin.foh2] += dvx[:, : m0 + n]
        su, sv = lin.front(u1, t1)
        w, pu, yu = lin.drives(u2, t2, lin.mod_ext(a0 - m0, m0 + n, su, sv))
        yn, _, _ = lin.out_nl(w[m0:], pu[m0:], yu[m0:], rf["X0"])
        yl, _ = simulate_light3(lm, [codes], state=zero)
        e = (yl[0] - yn) / VOLTS_PER_IRE
        assert np.abs(e).max() < emax
        assert np.sqrt(np.mean(e**2)) < erms
