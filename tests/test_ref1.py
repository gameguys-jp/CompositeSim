"""参照回路 Ref-1 (生成側の回路全体) のブロック分割モデル。Phase 4 の完了条件 (ngspice との一致) を含む。

変調器の表を使うテストは、表を out/cache に保存して使い回す (初回は作成に 5 分ほどかかる)。
"""

import numpy as np
import pytest

from compositesim.circuit import spice
from compositesim.circuit.nonlinear import NonlinearCircuit
from compositesim.circuit.ref1 import Ref1
from compositesim.circuit.ref1_sim import TARGET_LEVELS, Ref1Model, measure_levels, path_delays
from compositesim.patterns import color_bars
from compositesim.timing import FSC_NTSC, ntsc_240p

T = 1 / (8 * FSC_NTSC)


@pytest.fixture(scope="module")
def model():
    return Ref1Model(ntsc_240p(), T)


def test_blocks_share_the_operating_point():
    """理想オペアンプの出力で切ったブロックの動作点が、回路全体の動作点と一致する (切り口で負荷が変わらない)。"""
    ref = Ref1()
    full = NonlinearCircuit(ref.full())
    nv = full.dc().node_voltages(full)
    out = NonlinearCircuit(ref.out())
    u = out.u_dc.copy()
    u[out.input_names.index("vcu")] = nv["cu"]
    u[out.input_names.index("vcv")] = nv["cv"]
    nv_out = out.dc(u).node_voltages(out)
    for node in ("emit", "base", "yb", "o_out"):
        assert nv_out[node] == pytest.approx(nv[node], abs=1e-9), node
    mod = NonlinearCircuit(ref.mod())
    nv_mod = mod.dc().node_voltages(mod)  # キャリアの既定 (carp = 0、carn = 0) は回路全体の qb = 0、nqb = 0 と同じ
    assert nv["vsu"] == pytest.approx(1.6, abs=1e-9)
    assert nv["vsv"] == pytest.approx(1.6, abs=1e-9)
    assert nv_mod["mout"] == pytest.approx(nv["cu"], abs=1e-9)


def test_luma_and_chroma_delays_match():
    """輝度遅延線で、輝度の路と色の路 (信号段の低域通過 + BPF) の遅延がそろう (Y/C の差 ±20 ns 以内)。"""
    d = path_delays(Ref1())
    assert abs(d["chroma"] - d["luma"]) < 20e-9
    assert 300e-9 < d["luma"] - d["sync"] < 400e-9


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
    n0 = 40 * tm.samples_per_line - 40
    a = model.simulate(n0, 600, codes, method="newton")
    b = model.simulate(n0, 600, codes, method="table")
    assert b.extra["out_of_range"] == 0
    assert np.abs(a.y - b.y).max() < 1e-6 * np.ptp(a.y)


@pytest.mark.ngspice
@pytest.mark.skipif(spice.find_ngspice() is None, reason="ngspice がない")
def test_chain_matches_ngspice(model):
    """Phase 4 の完了条件: ブロック分割のモデル (変調器は位相別の表、出力段は解の表) が、回路全体の ngspice と一致する。

    区間は同期・バースト・最初の 3 本のバー (75 %)。変調器が直流の動作点から周期定常になるまでの最初の 40 サンプルは比べない。
    誤差の内訳 (1 ライン全体、ngspice T/64 で): 変調器の信号を格子点の間で直線とみなす分 (前置の補正の後) と、
    変調器の DK 参照 (M = 16) の離散化の分がそれぞれ 4e-4 程度。ngspice 自身の誤差も 1e-4 V 程度ある (線形の部分でも)。
    """
    tm = model.gen.timing
    codes = model.gen.quantize(color_bars(256, tm.height, 0.75))
    n0 = 40 * tm.samples_per_line - 40
    n = 800
    r = model.simulate(n0, n, codes, method="table")
    sp = model.run_spice(n0, n, codes, tmax=T / 64)
    sk = 40
    pp = np.ptp(sp["out"][sk:])
    e = r.y[sk:] - sp["out"][sk:]
    assert pp > 0.9
    assert np.abs(e).max() / pp < 1e-3
    assert np.sqrt(np.mean(e**2)) / pp < 3e-4
    for name, a in (("cu", r.extra["cu"]), ("cv", r.extra["cv"])):
        b = sp[name][sk:]
        assert np.sqrt(np.mean((a[sk:] - b) ** 2)) / np.ptp(b) < 1e-3, name


def test_ref1_through_receiver(model):
    """Ref-1 の出力 (1 フレームを繰り返す) を受像機に通すと同期・色がかかり、カラーバーが L0 (同じ量子化の画像) と近い値になる。

    差は Ref-1 の回路の特性 (変調器の非対称、フィルタ) による: 輝度 0.6 IRE、色の振幅 2 %、色相 0.7° 以内 (受像機は共通)。
    """
    from compositesim.encoder_ideal import EncoderConfig
    from compositesim.receiver import ReceiverConfig
    from compositesim.scenario import l0_frames, ref1_frames, run_chain

    tm = ntsc_240p()
    img = color_bars(256, tm.height)
    fsc = 1 / (8 * T)
    vt = model.gen.video_timing(fsc)
    pic = model.gen.picture_window(fsc)
    cfg = ReceiverConfig.for_timing(vt, width=256, picture=pic)
    r1 = run_chain(ref1_frames(model, img, 3), 1 / T, None, cfg)
    img_q = model.gen.code_image(model.gen.quantize(img))
    enc = EncoderConfig(picture_start=pic[0], picture_width=pic[1])
    r0 = run_chain(l0_frames(vt, img_q, 3, config=enc), 1 / T, None, cfg)
    assert [f.synced for f in r1.fields[:3]] == [False, True, True]

    def bars(fl):
        Y, U, V = (np.nanmean(fl.plane(i, tm.height)[60:180], axis=0) for i in range(3))
        out = []
        for b in range(8):
            c0, c1 = int(32 * b + 11), int(32 * b + 21)
            out.append((Y[c0:c1].mean(), np.hypot(U[c0:c1].mean(), V[c0:c1].mean()), np.degrees(np.arctan2(V[c0:c1].mean(), U[c0:c1].mean()))))
        return np.array(out)

    a, b = bars(r1.fields[-1]), bars(r0.fields[-1])
    assert np.abs(a[:, 0] - b[:, 0]).max() < 1.0
    chroma = b[:, 1] > 1
    assert np.abs(a[chroma, 1] / b[chroma, 1] - 1).max() < 0.03
    assert np.abs((a[chroma, 2] - b[chroma, 2] + 180) % 360 - 180).max() < 1.0
