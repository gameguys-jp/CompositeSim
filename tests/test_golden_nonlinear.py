"""非線形デバイスと DK 法を ngspice (ゴールデン) と突き合わせる。ngspice がなければスキップする。"""

import numpy as np
import pytest

from compositesim.circuit import spice
from compositesim.circuit.devices import BJTModel, DiodeModel, ParamArrays, bjt_eval, diode_eval, model_to_spice
from compositesim.circuit.golden import compare_transient_sampled
from compositesim.circuit.library import D1N4148, NONLINEAR_BLOCKS, Q2N3904, diode_clipper, emitter_follower, gilbert_modulator
from compositesim.circuit.nonlinear import NonlinearCircuit
from compositesim.measure import measure_dgdp, modulated_staircase
from compositesim.timing import FSC_NTSC, VOLTS_PER_IRE

pytestmark = [pytest.mark.ngspice, pytest.mark.skipif(spice.find_ngspice() is None, reason="ngspice がない")]

T = 1 / (8 * FSC_NTSC)
TIGHT = ".options reltol=1e-10 abstol=1e-20 vntol=1e-12"  # デバイス単体の比較 (ngspice の打ち切り誤差を消す)


def test_diode_dc_matches_ngspice():
    m = DiodeModel(**{**D1N4148, "RS": 0.0})  # 直列抵抗はネットリスト側の内部節点になるので、ここでは除く
    deck = f"* diode\nv1 a 0 DC 0\nd1 a 0 dm\n{model_to_spice('dm', m)}\n{TIGHT}\n.dc v1 -3 0.9 0.01\n.end\n"
    vec = spice.run_deck(deck)[-1].vectors
    va, i_sp = vec["v(a)"].real, -vec["i(v1)"].real
    i_m, _ = diode_eval(va[:, None], ParamArrays.of([m]))
    assert (np.abs(i_m[:, 0] - i_sp) / np.abs(i_sp)).max() < 1e-8


@pytest.mark.parametrize("vc", [3.0, 0.2, -0.5])
def test_bjt_dc_matches_ngspice(vc):
    """順方向・飽和・逆方向の各領域で、コレクタ電流とベース電流が一致する (寄生抵抗と電荷は除く)。"""
    p = {k: v for k, v in Q2N3904.items() if k not in ("RB", "RC", "RE")}
    m = BJTModel(**p)
    deck = f"* bjt\nvb b 0 DC 0\nvc c 0 DC {vc}\nq1 c b 0 qm\n{model_to_spice('qm', m)}\n{TIGHT}\n.dc vb -2 0.95 0.01\n.end\n"
    vec = spice.run_deck(deck)[-1].vectors
    vb = vec["v(b)"].real
    ic, ib, _, _ = bjt_eval(vb[:, None], (vb - vc)[:, None], ParamArrays.of([m]))
    for a, b in ((ic[:, 0], -vec["i(vc)"].real), (ib[:, 0], -vec["i(vb)"].real)):
        assert np.all(np.abs(a - b) <= 1e-6 * np.abs(b) + 1e-16)


@pytest.mark.parametrize("name", list(NONLINEAR_BLOCKS))
def test_operating_point_matches_ngspice(name):
    ckt = NONLINEAR_BLOCKS[name]()
    nlc = NonlinearCircuit(ckt)
    nv = nlc.dc().node_voltages(nlc)
    vec = spice.run_deck(ckt.to_spice(options=TIGHT, analysis=".op"))[-1].vectors
    assert max(abs(nv[n] - vec[f"v({n})"].real[0]) for n in ckt.nodes) < 1e-7


@pytest.mark.parametrize("name", list(NONLINEAR_BLOCKS))
def test_small_signal_ac_matches_ngspice(name):
    ckt = NONLINEAR_BLOCKS[name]()
    dk = NonlinearCircuit(ckt).linearize()
    for j, inp in enumerate(ckt.input_names):
        src = {el.name: f"DC {el.value!r} AC {1 if el.name == inp else 0}" for el in ckt.inputs}
        vec = spice.run_deck(ckt.to_spice(src, ".ac dec 10 1e4 1e9", options=TIGHT))[-1].vectors
        f = vec["frequency"].real
        Hs = spice._output_vectors(ckt, vec)  # (出力, 周波数)
        Hm = dk.freq_response(f)[:, :, j].T
        scale = np.abs(Hs).max()
        if scale < 1e-12:  # その入力から出力へ信号が通らない (平衡で打ち消される) 場合
            assert np.abs(Hm).max() < 1e-9
            continue
        assert np.abs(Hm - Hs).max() / scale < 1e-7


def test_follower_transient_matches_ngspice():
    rng = np.random.default_rng(1)
    n = 400
    k = np.arange(n)
    vin = 1.6 + np.repeat(rng.integers(0, 5, n // 40 + 1), 40)[:n] * 0.3 + 0.2 * np.sin(2 * np.pi * k / 8 + 0.3)
    u = np.vstack([vin, np.full(n, 5.0)])
    # 1.2 V の段差の直後が最大。M を上げると ngspice の誤差 (約 1.3e-5) まで縮む (M = 32 で確認)
    r = compare_transient_sampled(emitter_follower(), u, T, {"vin": "foh"}, 4)
    assert r.max_rel_error < 5e-4
    assert r.rms_rel_error < 4e-5


def test_gilbert_transient_matches_ngspice():
    """キャリア (方形波、格子に同期) で切り替わる平衡変調器。切り替わり直後の 1 サンプルが最も難しい。"""
    n = 240
    k = np.arange(n)
    car = np.where((k % 8) < 4, 5.0, 0.0)
    sig = 1.6 + 0.25 * np.sin(2 * np.pi * k / 240)
    u = np.vstack([sig, car, 5.0 - car, np.full(n, 5.0), np.full(n, 1.6), np.full(n, 3.2)])
    r = compare_transient_sampled(gilbert_modulator(), u, T, {"vsig": "foh"}, 16)
    assert r.max_rel_error < 1e-3
    assert r.rms_rel_error < 2e-4


def test_diode_clipper_transient_matches_ngspice():
    n = 320
    k = np.arange(n)
    u = 2.0 * np.sin(2 * np.pi * k / 64)[None, :]
    r = compare_transient_sampled(diode_clipper(), u, T, {"vin": "foh"}, 4)
    assert r.max_rel_error < 1e-3


def test_follower_dgdp_matches_ngspice():
    """Phase 3 の完了条件: 出力段 (エミッタフォロワ) の DG / DP が ngspice と一致する。"""
    line = modulated_staircase(FSC_NTSC)
    vin = 2.0 + line.ire * 2 * VOLTS_PER_IRE / 0.95
    u = np.vstack([vin, np.full(len(vin), 5.0)])
    r = compare_transient_sampled(emitter_follower(), u, T, {"vin": "foh"}, 2, tmax=T / 32)
    ds, dm = measure_dgdp(r.y_spice[0], line), measure_dgdp(r.y_model[0], line)
    assert ds.dg_pp > 0.5 and ds.dp_pp > 0.2  # 測れる大きさの DG / DP が出ている
    assert dm.dg_pp == pytest.approx(ds.dg_pp, abs=0.003)  # [%]
    assert dm.dp_pp == pytest.approx(ds.dp_pp, abs=0.003)  # [deg]
    np.testing.assert_allclose(dm.dp_deg, ds.dp_deg, atol=0.003)
