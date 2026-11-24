"""伝送路 (ケーブルの反射、ハム、雑音、ジェイルバーの結合) の検証。"""

import numpy as np
import pytest

from compositesim.channel import Channel, ChannelConfig, cable_response
from compositesim.circuit.digital import TimingGenerator
from compositesim.circuit.spice import find_ngspice, pwl_spec, run_deck
from compositesim.timing import FSC_NTSC, ntsc_240p

FS = 8 * FSC_NTSC


def _bumps(t):
    """帯域の狭い (ガウス形の) パルスと、副搬送波のパケット。"""
    out = 0.3 * np.exp(-(((t - 2e-6) / 0.15e-6) ** 2)) - 0.2 * np.exp(-(((t - 5e-6) / 0.08e-6) ** 2))
    return out + 0.1 * np.sin(2 * np.pi * FSC_NTSC * t) * np.exp(-(((t - 9e-6) / 1e-6) ** 2))


def test_echo_series():
    cfg = ChannelConfig(length=30.0, r_source=37.5, r_load=150.0)
    d, g = cfg.echoes()
    assert cfg.gamma_source == pytest.approx(-1 / 3) and cfg.gamma_load == pytest.approx(1 / 3)
    assert np.allclose(np.diff(d), 2 * cfg.delay)
    assert np.allclose(g[1:] / g[:-1], -1 / 9)
    # 直流の利得: 開放電圧 2 v を R_s と R_L で分けた値
    assert g.sum() == pytest.approx(2 * 150 / (37.5 + 150), rel=1e-6)
    # 整合していれば反射はなく、利得 1
    d1, g1 = ChannelConfig(length=30.0).echoes()
    assert len(g1) == 1 and g1[0] == pytest.approx(1.0)


def test_cable_fir_matches_exact_echo_sum():
    """格子上の FIR (小数遅延の補間) が、連続時間の厳密な反射の和と一致する (帯域の狭い信号で)。"""
    cfg = ChannelConfig(length=30.0, r_source=25.0, r_load=1e4)
    ch = Channel(FS, cfg)
    t = np.arange(600) / FS
    x = _bumps(t)
    y = np.concatenate([ch.process(x[:250]), ch.process(x[250:])])  # 分割して流しても同じ
    y_ex = cable_response(cfg, t - ch.latency / FS, _bumps)
    assert np.abs(y - y_ex)[60:].max() < 5e-5 * np.ptp(y_ex)


@pytest.mark.ngspice
@pytest.mark.skipif(find_ngspice() is None, reason="ngspice がない")
def test_cable_matches_ngspice_tline():
    """反射の和 (特性曲線の厳密解) が ngspice の無損失線路 (T 素子) と一致する。"""
    cfg = ChannelConfig(length=30.0, r_source=37.5, r_load=150.0)
    t_pts = np.linspace(0, 12e-6, 1201)
    v_pts = 2.0 * _bumps(t_pts)  # 開放電圧 = 2 v_term
    deck = "\n".join([
        "cable",
        f"vs src 0 {pwl_spec(t_pts, v_pts)}",
        f"rs src a {cfg.r_source!r}",
        f"t1 a 0 b 0 z0={cfg.z0!r} td={cfg.delay!r}",
        f"rl b 0 {cfg.r_load!r}",
        ".options reltol=1e-7 abstol=1e-15 vntol=1e-11",
        ".tran 1e-9 12e-6 0 1e-9",
        ".end",
    ])  # fmt: skip
    vec = run_deck(deck)[-1].vectors
    t = vec["time"].real
    v = vec["b"].real if "b" in vec else vec["v(b)"].real
    y_ex = cable_response(cfg, t, lambda s: np.interp(s, t_pts, v_pts / 2.0, left=0.0))
    # 差は ngspice の時間積分の誤差 (刻み 2 / 1 / 0.25 ns で 2.7e-5 / 1.7e-5 / 4.9e-6 と縮む)
    assert np.abs(v - y_ex).max() < 3e-5 * np.ptp(y_ex)


def test_hum_is_continuous_across_chunks():
    cfg = ChannelConfig(hum_v=0.05, hum_freq=50.0, hum_harmonics=(0.3,))
    a = Channel(FS, cfg)
    b = Channel(FS, cfg)
    x = np.zeros(30000)
    ya = a.process(x)
    yb = np.concatenate([b.process(x[:12345]), b.process(x[12345:])])
    assert np.array_equal(ya, yb)
    t = np.arange(30000) / FS
    w = 2 * np.pi * 50.0 * t
    assert np.allclose(ya, 0.05 * (np.sin(w) + 0.3 * np.sin(2 * w)))


def test_noise_level():
    ch = Channel(FS, ChannelConfig(noise_rms=0.01, seed=3))
    y = np.concatenate([ch.process(np.zeros(50000)) for _ in range(4)])
    assert np.std(y) == pytest.approx(0.01, rel=0.02)
    assert abs(np.mean(y)) < 1e-4


def test_dot_clock_matches_counter():
    """ジェイルバーの源のドットクロック: ラインに同期し、主クロック (4fsc) の dot_div 分周。エッジは t_pd 遅れる。"""
    tm = ntsc_240p()
    ch = Channel(FS, ChannelConfig(crosstalk=1.0))
    tg = TimingGenerator(tm)
    off, tau = tg.edge_offset(1 / FS)
    vals, ta = ch.dot_clock(1000, 4000)
    # 同じ番号のサンプルで、主クロックの位置 c = ⌊(n − off)/2⌋ から作った値と比べる
    n = np.arange(1000, 5000) - off
    c = np.floor_divide(n, 2) % 910
    expect = ((c - tg.cfg.pic_start) % tg.cfg.dot_div) < 2
    assert np.array_equal(vals.astype(bool), expect)
    assert np.allclose(ta[ta > 0], tau)
    # ラインごとに同じ (1820 サンプル周期)
    v2, _ = ch.dot_clock(1000 + 1820, 4000)
    assert np.array_equal(vals, v2)


def test_crosstalk_is_line_periodic_and_linear():
    a = Channel(FS, ChannelConfig(crosstalk=0.5))
    b = Channel(FS, ChannelConfig(crosstalk=1.0))
    x = np.zeros(1820 * 12)
    ya, yb = a.process(x), b.process(x)
    assert np.allclose(yb, 2 * ya)
    # 電源網の過渡が消えた後は、ラインごとに同じ波形 (縦縞)
    assert np.abs(ya[-1820:] - ya[-2 * 1820 : -1820]).max() < 1e-6 * np.ptp(ya)
    assert np.ptp(yb[-1820:]) > 0.02  # 既定の電源網で 27 mV p-p 程度
