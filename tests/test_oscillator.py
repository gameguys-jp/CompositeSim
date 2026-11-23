"""水晶のピアス発振回路の周期定常解 (PSS) と位相感度 (PPV)。ngspice との比較を含む。"""

import numpy as np
import pytest
import scipy.interpolate

from compositesim.circuit import spice
from compositesim.circuit.library import Crystal, pierce_oscillator
from compositesim.circuit.oscillator import crossings, find_pss, ngspice_periods

M = 64  # 1 周期のステップ数 (テストの時間を抑える。誤差は O(1/M²))


@pytest.fixture(scope="module")
def pss():
    return find_pss(pierce_oscillator(), M=M, initial={"#il:lx1": 8e-3})


def test_crystal_parameters():
    x = Crystal()
    assert x.f_series < x.f_load
    assert x.f_load / x.f_series - 1 == pytest.approx(x.c1 / (2 * (x.c0 + x.c_load)), rel=1e-3)
    assert 2e4 < x.q < 3e4


def test_pss_converges_to_stable_oscillation(pss):
    assert pss.newton_iterations <= 10
    # 位相の乗数は 1 (離散化の誤差で 1e-6 程度ずれる)、他は単位円の内側 (振幅が安定)
    assert abs(pss.floquet[0] - 1) < 1e-5
    assert np.all(np.abs(pss.floquet[1:]) < 1)
    # 発振周波数は水晶の負荷時の周波数の近く (負荷容量の実効値の差の分だけずれる)
    assert abs(pss.frequency / Crystal().f_load - 1) < 50e-6
    # 水晶の電流は正弦波に近く、クロック出力はレール・ツー・レールの方形波
    lx = pss.output("#il:lx1")
    assert 5e-3 < np.abs(lx).max() < 20e-3
    clk = pss.output("clk")
    assert clk.min() < 0.05 and clk.max() > 4.95


def test_ppv_is_normalized(pss):
    """縁取り系の随伴: 状態を接線方向 (時間をずらす方向) に動かすと、その分だけ時間が進む。"""
    tangent = np.concatenate([pss.x[1] - pss.x[0], pss.N[1] - pss.N[0]]) / pss.h
    # 1 ステップ分の差分は接線の O(h) 近似
    assert pss.ppv[0] @ tangent == pytest.approx(1.0, rel=0.05)


def test_supply_pushing_matches_resolved_pss(pss):
    """PPV から求めた電源電圧に対する周期の感度が、電源電圧を変えて解き直した周期の差分と一致する。"""
    dv = 0.02
    pp = find_pss(pss.circuit, M=M, u={"vdd": 5.0 + dv}, model=pss.model, start=pss)
    pm = find_pss(pss.circuit, M=M, u={"vdd": 5.0 - dv}, model=pss.model, start=pss)
    resolved = (pp.period - pm.period) / (2 * dv)
    assert pss.pushing("vdd") == pytest.approx(resolved, rel=1e-4)
    # 典型値: 数 ppm/V
    assert 1 < -resolved / pss.period * 1e6 < 20


@pytest.mark.ngspice
@pytest.mark.skipif(spice.find_ngspice() is None, reason="ngspice がない")
def test_pss_matches_ngspice(pss):
    """PSS の状態から始めた ngspice の過渡解析が、同じ周期・同じ波形で発振を続ける。"""
    T = pss.period
    tc, vec = ngspice_periods(pss.spice_deck(8, T / 16000), "i(lx1)", level=0.0)
    per = np.diff(tc)
    assert abs(per.mean() / T - 1) < 2e-7
    assert per.std() / T < 1e-9  # 周期定常 (振幅が動いていない)
    t = vec["time"].real
    tk = np.arange(2 * M) * pss.h
    # 誤差の上限は M = 64 での値の 1.5 倍 (M = 128 で約 1/4 になる 2 次収束)
    limits = {"x1": 1.5e-4, "#il:lx1": 2e-6, "x2": 5e-3, "clk": 1.3e-2}
    vname = {"x1": "v(x1)", "#il:lx1": "i(lx1)", "x2": "v(x2)", "clk": "v(clk)"}
    for name, lim in limits.items():
        y = np.tile(pss.output(name)[:-1], 2)
        ys = scipy.interpolate.CubicSpline(t, vec[vname[name]].real)(tk)
        assert np.abs(y - ys).max() / np.ptp(y) < lim, name
    # クロックの立ち上がり (2.5 V) の時刻: M = 64 で 2.5e-4 周期 (17 ps)
    off = (crossings(t, vec["v(clk)"].real, 2.5) - pss.crossing("clk", 2.5)) / T
    off = off - np.round(off)
    assert np.abs(off).max() < 5e-4
