"""デジタル部 (Ref-1 のタイミング発生) の RTL モデル。"""

import numpy as np
import pytest

from compositesim.circuit.digital import COUNTS_PER_LINE, DigitalConfig, TimingGenerator
from compositesim.timing import FSC_NTSC, ntsc_240p, ntsc_480i

T = 1 / (8 * FSC_NTSC)


def edges(x):
    x = np.concatenate([[0], x.astype(int), [0]])
    d = np.diff(x)
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


@pytest.mark.parametrize("make", [ntsc_240p, ntsc_480i])
def test_sync_matches_counter_timing(make):
    """同期パルスの位置と幅が、カウンタから作った VideoTiming の同期パルスと一致する (サンプル単位)。"""
    tm = make()
    g = TimingGenerator(tm)
    s = g.signals(0, tm.samples_per_frame, T)
    rise, fall = edges(s["sync"])
    vt = g.video_timing()
    ref = np.rint(np.array(vt.sync_pulses()) * vt.fs).astype(int)
    np.testing.assert_array_equal(rise, ref[:, 0])
    np.testing.assert_array_equal(fall, ref[:, 1])
    # 通常の水平同期は 67 カウント = 134 サンプル (4.68 µs)
    assert np.median(fall - rise) == 2 * g.cfg.hsync


@pytest.mark.parametrize("make", [ntsc_240p, ntsc_480i])
def test_burst_gate(make):
    tm = make()
    g = TimingGenerator(tm)
    s = g.signals(0, tm.samples_per_frame, T)
    rise, fall = edges(s["bgate"])
    assert len(rise) == len(tm.burst_lines())
    spl = tm.samples_per_line
    np.testing.assert_array_equal(rise // spl, tm.burst_lines())
    np.testing.assert_array_equal(rise % spl, 2 * g.cfg.burst_start)
    np.testing.assert_array_equal(fall - rise, 2 * g.cfg.burst_len)


def test_johnson_counter_quadrature():
    g = TimingGenerator(ntsc_240p())
    s = g.signals(0, 4 * COUNTS_PER_LINE, T)
    qa, qb = s["qa"].astype(int), s["qb"].astype(int)
    assert np.all(qa + s["nqa"] == 1) and np.all(qb + s["nqb"] == 1)
    np.testing.assert_array_equal(qa[:-2], qb[2:])  # qa が 2 サンプル (90°) 進む
    np.testing.assert_array_equal(qa[:-8], qa[8:])  # 周期 8 サンプル (fsc)
    assert qa.mean() == pytest.approx(0.5)
    # ライン先頭での位相は 1 ラインごとに反転する (227.5 周期/ライン)
    spl = 2 * COUNTS_PER_LINE
    np.testing.assert_array_equal(qa[:8], 1 - qa[spl : spl + 8])


def test_edges_have_propagation_delay():
    cfg = DigitalConfig(t_pd=12e-9)
    g = TimingGenerator(ntsc_240p(), cfg)
    s = g.signals(0, 2000, T)
    off, tau = g.edge_offset(T)
    assert off == 0 and tau == pytest.approx(12e-9 / T)
    ch = np.nonzero(np.diff(s.values, axis=1))
    k = ch[1] + 1
    assert np.all(k % 2 == 0)  # 主クロックの立ち上がり (偶数サンプル) の区間で変わる
    assert np.all(s.tau[ch[0], k] == pytest.approx(tau))
    assert np.count_nonzero(s.tau[:, 1:]) == len(k)  # サンプル 0 のエッジ (前のサンプルとの差) は diff に出ない
    # 遅延が 1 サンプルを超えると、エッジは奇数番の区間に入る
    g2 = TimingGenerator(ntsc_240p(), DigitalConfig(t_pd=1.5 * T))
    s2 = g2.signals(0, 2000, T)
    k2 = np.nonzero(np.diff(s2.values, axis=1))[1] + 1
    assert np.all(k2 % 2 == 1)


def test_pixels_follow_dot_clock():
    tm = ntsc_240p()
    cfg = DigitalConfig()
    g = TimingGenerator(tm, cfg)
    rng = np.random.default_rng(0)
    img = rng.random((tm.height, cfg.width_px, 3))
    codes = g.quantize(img)
    line = tm.active_lines[10]
    s = g.signals(line * tm.samples_per_line, tm.samples_per_line, T, codes)
    bits = cfg.dac_bits
    r = sum(s[f"r{i}"].astype(int) << i for i in range(bits))
    b = sum(s[f"b{i}"].astype(int) << i for i in range(bits))
    # 画素 j はカウント pic_start + 3j から 3 カウント (6 サンプル)
    for j in (0, 1, 100, 255):
        k = 2 * (cfg.pic_start + cfg.dot_div * j)
        assert np.all(r[k : k + 6] == codes[10, j, 0])
        assert np.all(b[k : k + 6] == codes[10, j, 2])
    assert np.all(r[: 2 * cfg.pic_start] == 0) and np.all(r[2 * cfg.pic_end :] == 0)  # 帰線期間は 0
    # 映像のないライン
    s0 = g.signals(5 * tm.samples_per_line, tm.samples_per_line, T, codes)
    assert not any(s0[n].any() for n in g.pixel_names)


def test_video_timing_window():
    tm = ntsc_240p()
    g = TimingGenerator(tm)
    vt = g.video_timing()
    ps, pw = g.picture_window()
    assert vt.active_start == pytest.approx(ps)
    assert vt.active_end == pytest.approx(ps + pw)
    assert vt.samples_per_line == tm.samples_per_line
    assert vt.burst_start * vt.fs == pytest.approx(2 * g.cfg.burst_start)
