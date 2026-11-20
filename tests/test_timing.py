from fractions import Fraction

import numpy as np
import pytest

from compositesim.timing import FSC_NTSC, HalfLine, VideoTiming, ntsc_240p, ntsc_480i


def test_basic_rates():
    tm = ntsc_240p()
    assert tm.fs == pytest.approx(8 * 315e6 / 88)
    assert tm.samples_per_line == 1820
    assert 1.0 / tm.line_period == pytest.approx(2 * FSC_NTSC / 455)  # fH = 15734.26 Hz
    assert tm.line_period == pytest.approx(63.5556e-6, abs=1e-10)


def test_samples_per_line_must_be_integer():
    with pytest.raises(ValueError):
        ntsc_240p(samples_per_cycle=3)  # 227.5 * 3 = 682.5
    assert ntsc_240p(samples_per_cycle=4).samples_per_line == 910


def test_subcarrier_frame_phase():
    # 240p: 262 × 227.5 = 59605 周期 (整数) → 毎フィールド同じ位相
    assert ntsc_240p().cycles_per_frame == 59605
    # 480i: 525 × 227.5 = 119437.5 周期 → フレームごとに 180° 反転 (4 フィールドシーケンス)
    assert ntsc_480i().cycles_per_frame == Fraction(238875, 2)


@pytest.mark.parametrize("factory, n_eq, n_broad, n_normal", [(ntsc_240p, 12, 6, 253), (ntsc_480i, 24, 12, 507)])
def test_vertical_interval_counts(factory, n_eq, n_broad, n_normal):
    hl = np.array(factory().half_lines)
    assert (hl == HalfLine.EQ).sum() == n_eq
    assert (hl == HalfLine.BROAD).sum() == n_broad
    assert (hl == HalfLine.NORMAL).sum() == n_normal


def test_480i_field2_starts_mid_line():
    hl = ntsc_480i().half_lines
    assert hl[524] == HalfLine.NORMAL  # 263 ライン目の前半は通常の水平同期
    assert hl[525] == HalfLine.EQ  # 263.5 から第 2 フィールドの前等化
    assert hl[543] == HalfLine.PLAIN  # 272 ライン目の後半
    assert hl[544] == HalfLine.NORMAL  # 273 ライン目から通常


def test_active_lines():
    assert ntsc_240p().height == 240
    tm = ntsc_480i()
    assert tm.height == 480
    assert tm.active_lines[:4] == (22, 285, 23, 286)
    assert all(tm.line_has_burst(ln) for ln in tm.active_lines)


def test_horizontal_layout():
    tm = ntsc_240p()
    assert tm.burst_start == pytest.approx(5.308e-6, abs=1e-9)
    assert tm.burst_end < tm.active_start
    assert tm.active_end - tm.active_start == pytest.approx(52.656e-6, abs=1e-9)


def test_custom_timing_validation():
    with pytest.raises(ValueError):
        VideoTiming(name="bad", lines_per_frame=10, half_lines=(HalfLine.NORMAL,) * 19, active_lines=())
