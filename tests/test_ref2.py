"""参照回路 Ref-2 (デジタル位相選択型) のデジタル部とモデル。ngspice との一致と、受像機を通した色を含む。

出力段の解の表と 1 フレームの出力は out/cache に保存して使い回す (初回は 1 分ほど)。
"""

import numpy as np
import pytest

from compositesim.circuit import spice
from compositesim.circuit.digital_ps import N_PHASE, PhaseSelectGenerator, palette_chart
from compositesim.circuit.ref2_sim import TARGET_LEVELS, Ref2Model, measure_levels
from compositesim.timing import FSC_NTSC, ntsc_240p

T = 1 / (8 * FSC_NTSC)


@pytest.fixture(scope="module")
def model():
    return Ref2Model(ntsc_240p(), T)


@pytest.fixture(scope="module")
def random_pix():
    tm = ntsc_240p()
    return np.random.default_rng(1).integers(0, 64, size=(tm.height, 256))


def _fundamental(gen, h0, pix):
    """半クロック h0 から 1 周期 (12 半クロック) のコードの段差の波形の基本波 (U、V) [コード]。"""
    h = np.arange(h0, h0 + N_PHASE)
    c = gen.codes(h, pix).astype(float)
    th = 2 * np.pi * (h + 0.5) / N_PHASE  # 段差の区間の中央 (区間の幅による係数は全色で共通)
    X = (c * np.exp(-1j * th)).sum()
    return -X.imag, X.real  # x = U sinθ + V cosθ → Σ x e^{−jθ} ∝ V − jU


def test_palette_hues_and_burst():
    """方形波の基本波の位相: バーストを 180° にそろえると、色相 i は 30°·i。振幅は (2/π)(高 − 低) に比例 (全色相で同じ)。"""
    tm = ntsc_240p()
    gen = PhaseSelectGenerator(tm)
    cfg = gen.cfg
    line = tm.active_lines[50]
    bu, bv = _fundamental(gen, line * 2730 + cfg.burst_start + 24, None)
    b_ang = np.degrees(np.arctan2(bv, bu))
    for idx in (5, 16 + 11, 32 + 2, 48 + 7):
        pix = np.full((tm.height, cfg.width_px), idx)
        u, v = _fundamental(gen, line * 2730 + cfg.pic_start + 96, pix)
        ang = (np.degrees(np.arctan2(v, u)) - b_ang + 180) % 360
        assert ang == pytest.approx(30.0 * (idx % 16), abs=1e-6)
        lo, hi = gen.palette_codes()[idx]
        bl, bh = cfg.burst_codes
        assert np.hypot(u, v) / np.hypot(bu, bv) == pytest.approx((hi - lo) / (bh - bl), rel=1e-8)


def test_signals_reproduce_the_lattice(random_pix):
    """ロジック出力の波形 (区間内のエッジ 2 つまで) を細かい時刻で読み戻すと、半クロックの段差の列と一致する。"""
    tm = ntsc_240p()
    gen = PhaseSelectGenerator(tm)
    n0 = tm.active_lines[30] * tm.samples_per_line
    n = 3 * tm.samples_per_line
    sig = gen.signals(n0, n, T, random_pix)
    assert (sig.tau2 > 0).sum() > 10  # 区間内の 2 つ目のエッジが実際に出る
    tw, cw = gen.code_waveform(n0, n, T, random_pix)
    nb = gen.cfg.dac_bits
    t = n0 + 1 + np.arange(n - 1)[:, None] + np.array([0.003, 0.2, 0.4, 0.6, 0.8, 0.997])[None, :]  # 区間 1 以降
    want = cw[np.searchsorted(tw, t, side="right") - 1]
    k = (np.floor(t) - n0).astype(int)
    x = t - np.floor(t)
    got = np.zeros_like(want)
    for i in range(nb):
        v, tau, tau2, mid = sig.values[i, k], sig.tau[i, k], sig.tau2[i, k], sig.mid[i, k]
        prev = sig.values[i, k - 1]
        b = np.where((tau > 0) & (x < tau), prev, np.where((tau2 > 0) & (x < tau2), mid, v))
        got += (1 - b.astype(int)) << i  # 出力は補数
    np.testing.assert_array_equal(got, want)


def test_output_levels(model):
    """利得の調整 (trim) の既定値で、白が 714 mV。同期の深さは DAC のコードの比 (8 / 20) で決まり、出力段の曲がりの分だけ浅い。"""
    lv = measure_levels(model)
    assert lv.white == pytest.approx(TARGET_LEVELS["white"], abs=1e-3)
    assert lv.sync == pytest.approx(TARGET_LEVELS["sync"], abs=5e-3)
    # バースト: 理想の方形波で (4/π) × 30 IRE、出力の低域通過 (6 MHz、2 次) と加算器の極で 8 % ほど下がる
    assert 0.30 * 0.714 < lv.burst_pp < 0.36 * 0.714


def test_table_path_matches_newton(model, random_pix):
    """出力段の解の表 (R3) で計算しても、Newton 法 (DK 参照) と一致する。"""
    tm = model.gen.timing
    n0 = tm.active_lines[100] * tm.samples_per_line + 300
    a = model.simulate(n0, 600, random_pix, method="newton")
    b = model.simulate(n0, 600, random_pix, method="table")
    assert b.extra["out_of_range"] == 0
    assert np.abs(a.y - b.y).max() < 1e-6 * np.ptp(a.y)


@pytest.mark.ngspice
@pytest.mark.skipif(spice.find_ngspice() is None, reason="ngspice がない")
def test_matches_ngspice(model, random_pix):
    """回路全体の ngspice (最大刻み T/64) と一致する。区間はランダムな画素の映像期間 (区間内に 2 つのエッジを含む)。

    2 つ目のエッジの駆動を落とすと誤差が 2 桁以上大きくなる (この区間で実際に効いている)。
    """
    tm = model.gen.timing
    n0 = tm.active_lines[100] * tm.samples_per_line + 300
    n = 400
    r = model.simulate(n0, n, random_pix, method="table")
    sp = model.run_spice(n0, n, random_pix, tmax=T / 64)
    sk = 20
    pp = np.ptp(sp["out"][sk:])
    e = r.y[sk:] - sp["out"][sk:]
    assert pp > 0.5
    assert np.abs(e).max() / pp < 5e-4
    assert np.sqrt(np.mean(e**2)) / pp < 1e-4
    u, tau, tau2, mid = model.inputs_from(r.signals)
    tau[:, 0] = 0.0
    up = u[:, 0].copy()
    y1, _ = model.dk.simulate(u, tau=tau, u_prev=up, state=model.dk.initial_state(up))
    e1 = y1[model.dk.nlc.output_names.index("out")][sk:] - sp["out"][sk:]
    assert np.abs(e1).max() > 100 * np.abs(e).max()


def test_ref2_through_receiver(model):
    """Ref-2 の出力 (1 フレームを繰り返す) を受像機に通すと同期・色がかかり、パレットの色が L0 (理想の色) と近い値になる。

    - 色相は L0 (30°·i) との差が 0.8° 以内 (8fsc の格子に写るときの方形波の高調波の折り返しなどで 0.6° 程度)。
    - 色の振幅は ACC でバーストに合わせるので、L0 の (40 IRE) / ((4/π) × 30 IRE) = π/3 倍 (出力の低域通過は色とバーストで共通)。
    - 輝度の差 0.5 IRE 以内。
    """
    from compositesim.encoder_ideal import EncoderConfig
    from compositesim.receiver import ReceiverConfig
    from compositesim.scenario import l0_frames, ref2_frames, run_chain

    tm = model.gen.timing
    pix = palette_chart(model.gen)
    fsc = 1 / (8 * T)
    vt = model.gen.video_timing(fsc)
    pic = model.gen.picture_window(fsc)
    cfg = ReceiverConfig.for_timing(vt, width=256, picture=pic)
    r2 = run_chain(ref2_frames(model, pix, 3), 1 / T, None, cfg)
    enc = EncoderConfig(picture_start=pic[0], picture_width=pic[1])
    r0 = run_chain(l0_frames(vt, model.gen.index_image(pix), 3, config=enc), 1 / T, None, cfg)
    assert [f.synced for f in r2.fields[:3]] == [False, True, True]

    def cells(fl):
        Y, U, V = (fl.plane(i, tm.height) for i in range(3))
        out = np.zeros((4, 14, 3))
        for lum in range(4):
            rs = slice(lum * 60 + 10, lum * 60 + 50)
            for hue in range(14):
                cs = slice(hue * 16 + 4, hue * 16 + 12)
                y, u, v = (np.nanmean(p[rs, cs]) for p in (Y, U, V))
                out[lum, hue] = (y, np.hypot(u, v), np.degrees(np.arctan2(v, u)))
        return out

    a, b = cells(r2.fields[-1]), cells(r0.fields[-1])
    assert np.abs(a[..., 0] - b[..., 0]).max() < 0.5
    ratio = a[:, :12, 1] / b[:, :12, 1]
    assert np.abs(ratio / (np.pi / 3) - 1).max() < 0.02
    assert np.abs((b[:, :12, 2] - 30.0 * np.arange(12)[None, :] + 180) % 360 - 180).max() < 0.5
    assert np.abs((a[:, :12, 2] - b[:, :12, 2] + 180) % 360 - 180).max() < 0.8
