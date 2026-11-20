import numpy as np
import pytest

from compositesim.decoder_ideal import IdealDecoder
from compositesim.encoder_ideal import IdealEncoder
from compositesim.measure import sync_pulses_measured
from compositesim.patterns import color_bars
from compositesim.timing import VOLTS_PER_IRE, ntsc_240p, ntsc_480i


@pytest.fixture(scope="module")
def tm():
    return ntsc_240p()


@pytest.fixture(scope="module")
def bars100(tm):
    return IdealEncoder(tm).encode_ire(color_bars(256, tm.height, 1.0))


def _at(tm, sig, line, t):
    return sig[line * tm.samples_per_line + int(round(t * tm.fs))]


def test_levels(tm, bars100):
    line = tm.active_lines[100]
    assert _at(tm, bars100, line, 2.0e-6) == pytest.approx(-40.0, abs=1e-9)  # 同期先端
    assert _at(tm, bars100, line, tm.line_period - 0.75e-6) == pytest.approx(0.0, abs=1e-9)  # フロントポーチ
    assert _at(tm, bars100, line, 8.6e-6) == pytest.approx(0.0, abs=1e-9)  # バックポーチ (バースト後)
    # 白バー中央 = 100 IRE (色信号なし)
    bw = (tm.active_end - tm.active_start) / 8
    assert _at(tm, bars100, line, tm.active_start + 0.5 * bw) == pytest.approx(100.0, abs=1e-6)


def test_volts(tm):
    sig = IdealEncoder(tm).encode(color_bars(256, tm.height, 1.0))
    assert sig.min() == pytest.approx(-0.2856, abs=1e-6)  # 同期先端 -40 IRE (100% 赤の谷 -33 IRE より低い)
    line = tm.active_lines[0]
    assert sig[line * tm.samples_per_line + 60] == pytest.approx(-40 * VOLTS_PER_IRE)


def test_100_percent_yellow_peak(tm, bars100):
    # 100% 黄: Y = 88.6、色振幅 44.7 → ピーク 133.3 IRE (よく知られた値)
    # 8 サンプル/周期では標本点が頂点に乗るとは限らないので、連続波形のピーク = 平均 + √2·標準偏差 で求める
    line = tm.active_lines[100]
    bw = (tm.active_end - tm.active_start) / 8
    k0 = line * tm.samples_per_line + int((tm.active_start + 1.25 * bw) * tm.fs)
    seg = bars100[k0 : k0 + 8 * 10]  # 副搬送波 10 周期分 (2.8 µs、黄バーの内側)
    assert seg.mean() + np.sqrt(2) * seg.std() == pytest.approx(133.3, abs=0.1)


def test_sync_pulse_widths(tm):
    sig = IdealEncoder(tm).encode(color_bars(256, tm.height, 0.75))
    p = sync_pulses_measured(sig, tm)
    widths = p[:, 1]
    assert np.sum(np.isclose(widths, 4.7e-6, atol=5e-9)) == 253
    assert np.sum(np.isclose(widths, 2.3e-6, atol=5e-9)) == 12
    assert np.sum(np.isclose(widths, tm.line_period / 2 - 4.7e-6, atol=5e-9)) == 6
    assert len(widths) == 253 + 12 + 6


def test_burst(tm):
    sig = IdealEncoder(tm).encode(color_bars(256, tm.height, 0.75))
    d = IdealDecoder(tm).demodulate(sig)
    lines = tm.burst_lines()
    assert lines.min() == 9  # 1〜9 ライン目 (0 始まりで 0〜8) はバーストなし
    np.testing.assert_allclose(d.burst_amplitude_pp[lines], 40.0, atol=1e-6)
    np.testing.assert_allclose(d.burst_phase_deg[lines], 180.0, atol=1e-6)
    assert np.isnan(d.burst_u[:9]).all()


def test_frame_phase_sequence():
    """480i はフレームごとに副搬送波が反転、240p は毎フィールド同じ。"""
    for factory, flips in ((ntsc_480i, True), (ntsc_240p, False)):
        tm = factory()
        enc = IdealEncoder(tm)
        img = np.zeros((tm.height, 64, 3)) + (0.75, 0.0, 0.0)  # 一様な赤
        a = enc.encode_ire(img, frame_index=0)
        b = enc.encode_ire(img, frame_index=1)
        if not flips:
            np.testing.assert_allclose(a, b)
            continue
        line = tm.active_lines[50]
        k0 = line * tm.samples_per_line + int(30e-6 * tm.fs)
        sl = slice(k0, k0 + 8 * 50)
        y_red = 100 * 0.299 * 0.75
        np.testing.assert_allclose((a[sl] + b[sl]) / 2, y_red, atol=1e-9)  # 和では色信号が消える
        assert np.std((a[sl] - b[sl]) / 2) > 20.0  # 差には色信号が残る (反転している)
