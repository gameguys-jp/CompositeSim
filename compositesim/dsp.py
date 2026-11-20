"""理想モデル (L0) と計測で使う信号処理の小道具。"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps


def raised_cosine_step(x: np.ndarray) -> np.ndarray:
    """x = (t - t0) / rise。t0 を 50% 点とし、全幅 rise で 0→1 に遷移するステップ。"""
    y = np.clip(np.asarray(x, dtype=np.float64) + 0.5, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * y)


def soft_window(t: np.ndarray, t0: float, t1: float, rise: float) -> np.ndarray:
    """[t0, t1] で 1 になる窓 (両端はレイズドコサインのエッジ)。"""
    return raised_cosine_step((t - t0) / rise) - raised_cosine_step((t - t1) / rise)


def render_pulses(
    out: np.ndarray, fs: float, pulses: list[tuple[float, float]], rise: float, level: float
) -> None:
    """パルス列を out に加算する。フレームは周期的とみなし、端をまたぐエッジは巡回させる。"""
    n = out.shape[0]
    for t0, t1 in pulses:
        k0 = int(np.floor((t0 - rise) * fs))
        k1 = int(np.ceil((t1 + rise) * fs)) + 1
        k = np.arange(k0, k1)
        out[k % n] += level * soft_window(k / fs, t0, t1, rise)


def gaussian_lowpass(cutoff_hz: float, fs: float) -> np.ndarray:
    """-3 dB 点が cutoff_hz のガウス FIR (リンギングなし、ゼロ位相で使う)。"""
    sigma_f = cutoff_hz / np.sqrt(np.log(2.0))
    sigma_t = fs / (2.0 * np.pi * sigma_f)  # サンプル単位
    half = int(np.ceil(4.0 * sigma_t))
    k = np.arange(-half, half + 1)
    h = np.exp(-0.5 * (k / sigma_t) ** 2)
    return h / h.sum()


def bandpass(center_hz: float, half_width_hz: float, fs: float, numtaps: int = 101) -> np.ndarray:
    """center ± half_width を通す線形位相 FIR (Kaiser 窓)。"""
    if numtaps % 2 == 0:
        numtaps += 1
    return sps.firwin(
        numtaps,
        [center_hz - half_width_hz, center_hz + half_width_hz],
        pass_zero=False,
        fs=fs,
        window=("kaiser", 6.0),
    )


def zero_phase(x: np.ndarray, h: np.ndarray, axis: int = -1) -> np.ndarray:
    """奇数長・対称の FIR をゼロ位相で掛ける (出力長は入力と同じ)。"""
    if h.size % 2 == 0:
        raise ValueError("ゼロ位相フィルタには奇数長の FIR が必要")
    shape = [1] * x.ndim
    shape[axis] = h.size
    return sps.oaconvolve(x, h.reshape(shape), mode="same", axes=axis)
