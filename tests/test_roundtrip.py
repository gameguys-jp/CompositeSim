"""Phase 1 の完了条件: カラーバーがベクトルスコープ上で正しい位置に来て、画像が往復できる。"""

import numpy as np
import pytest

from compositesim.decoder_ideal import DecoderConfig, IdealDecoder
from compositesim.encoder_ideal import IdealEncoder
from compositesim.measure import bar_targets, measure_bars
from compositesim.patterns import color_bars, smooth_test_image
from compositesim.timing import ntsc_240p, ntsc_480i

# 標準的なベクトルスコープ上のカラーバーの角度 (度)。式からではなく、よく知られた値で照合する
STANDARD_ANGLES = {"yellow": 167.1, "cyan": 283.5, "green": 240.7, "magenta": 60.7, "red": 103.5, "blue": 347.1}


@pytest.mark.parametrize("yc, tol_deg, tol_amp", [("comb", 0.05, 0.002), ("notch", 0.2, 0.01)])
@pytest.mark.parametrize("amplitude", [0.75, 1.0])
def test_bar_vectors(yc, tol_deg, tol_amp, amplitude):
    tm = ntsc_240p()
    sig = IdealEncoder(tm).encode(color_bars(256, tm.height, amplitude))
    dec = IdealDecoder(tm, DecoderConfig(yc_separation=yc))
    measured = measure_bars(dec.demodulate(sig), dec)
    for m, t in zip(measured, bar_targets(amplitude)):
        assert m.y == pytest.approx(t.y, abs=0.1)
        assert m.amplitude == pytest.approx(t.amplitude, rel=tol_amp, abs=0.05)
        if t.name in STANDARD_ANGLES:
            assert abs(m.angle_deg - t.angle_deg) < tol_deg
            assert abs(m.angle_deg - STANDARD_ANGLES[t.name]) < 0.1


def test_75_percent_yellow_chroma_level():
    # NTSC-J (セットアップ 0) の 75% 黄: 色振幅 33.5 IRE (p-p 67 IRE)
    t = {b.name: b for b in bar_targets(0.75)}
    assert 2 * t["yellow"].amplitude == pytest.approx(67.1, abs=0.1)


def _psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse)


@pytest.mark.parametrize("factory", [ntsc_240p, ntsc_480i])
def test_smooth_image_roundtrip(factory):
    tm = factory()
    img = smooth_test_image(320, tm.height)
    out = IdealDecoder(tm).decode(IdealEncoder(tm).encode(img), width=320)
    h, w = img.shape[:2]
    inner = (slice(h // 20, h - h // 20), slice(w // 20, w - w // 20))
    assert _psnr(img[inner], out[inner]) > 40.0


def test_480i_field_mapping():
    """偶数行 = 第 1 フィールド、奇数行 = 第 2 フィールドが往復で保たれる。"""
    tm = ntsc_480i()
    img = np.zeros((tm.height, 128, 3))
    img[0::2] = (0.7, 0.1, 0.1)
    img[1::2] = (0.1, 0.1, 0.7)
    out = IdealDecoder(tm, DecoderConfig(yc_separation="comb")).decode(IdealEncoder(tm).encode(img), width=128)
    inner = slice(10, 118)
    np.testing.assert_allclose(out[20:460:2, inner], 0 * out[20:460:2, inner] + (0.7, 0.1, 0.1), atol=0.01)
    np.testing.assert_allclose(out[21:460:2, inner], 0 * out[21:460:2, inner] + (0.1, 0.1, 0.7), atol=0.01)


def test_decoder_tracks_burst_phase():
    """送り側の副搬送波位相が回っていても、バースト基準で正しく復調できる。"""
    tm = ntsc_240p()
    sig = IdealEncoder(tm).encode(color_bars(256, tm.height, 0.75))
    # 1 サンプル遅らせる = 副搬送波 45° 分の位相回転 (N = 8)
    shifted = np.roll(sig, 1)
    dec = IdealDecoder(tm, DecoderConfig(yc_separation="comb"))
    d = dec.demodulate(shifted)
    assert d.phase_error_deg == pytest.approx(-45.0, abs=1e-6)
    for m, t in zip(measure_bars(d, dec), bar_targets(0.75)):
        if t.name in STANDARD_ANGLES:
            assert abs(m.angle_deg - t.angle_deg) < 0.05


def test_clamp_and_agc_restore_levels():
    """AC 結合のような直流のずれ (ゆっくり動く) と利得の違いを、直流再生と AGC で元に戻せる。"""
    tm = ntsc_240p()
    img = smooth_test_image(320, tm.height)
    sig = IdealEncoder(tm).encode(img)
    ref = IdealDecoder(tm).decode(sig, width=320)
    n = np.arange(len(sig))
    distorted = 0.83 * sig + 0.12 + 0.05 * np.sin(2 * np.pi * n / len(sig))  # ゆっくり動く直流 + 利得
    out = IdealDecoder(tm, DecoderConfig(clamp=True, agc=True)).decode(distorted, width=320)
    assert _psnr(ref, out) > 40.0
    bad = IdealDecoder(tm).decode(distorted, width=320)
    assert _psnr(ref, bad) < 25.0
