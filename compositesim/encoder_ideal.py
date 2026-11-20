"""理想エンコーダ (精度レベル L0): 数式どおりのコンポジット信号を作る。

回路モデルではなく、後のフェーズで回路シミュレーションの結果を測るための「物差し」。

信号 (IRE) = 同期 + バースト + 映像
  映像  = マスク × (setup + (100 - setup) × (Y + U sin θ + V cos θ))
  バースト = -(40/2) × 包絡線 × sin θ   (-U 軸 = 180°)
  θ_n = 2π n / N   (n は絶対サンプル番号、N = samples_per_cycle)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import rgb_to_yuv
from .dsp import gaussian_lowpass, render_pulses, soft_window, zero_phase
from .timing import BURST_IRE_PP, SYNC_IRE, VOLTS_PER_IRE, VideoTiming


@dataclass(frozen=True)
class EncoderConfig:
    chroma_bandwidth: float | None = 1.3e6  # U/V の帯域制限 (-3 dB、ガウス)。None で制限なし
    luma_bandwidth: float | None = None  # Y の帯域制限。None で制限なし
    picture_start: float | None = None  # 画像を置く位置 (秒、同期前縁基準)。None で映像期間の先頭
    picture_width: float | None = None  # 画像の幅 (秒)。None で映像期間いっぱい
    setup_ire: float = 0.0  # NTSC-J は 0


def picture_window(timing: VideoTiming, start: float | None, width: float | None) -> tuple[float, float]:
    ps = timing.active_start if start is None else start
    pw = (timing.active_end - ps) if width is None else width
    return ps, pw


class IdealEncoder:
    def __init__(self, timing: VideoTiming, config: EncoderConfig | None = None) -> None:
        self.timing = timing
        self.config = config or EncoderConfig()
        t = timing.line_times()
        n = timing.samples_per_cycle
        self._theta_sin = np.sin(2 * np.pi * np.arange(n) / n)
        self._theta_cos = np.cos(2 * np.pi * np.arange(n) / n)
        self._active_mask = soft_window(t, timing.active_start, timing.active_end, timing.blank_rise)
        env = soft_window(t, timing.burst_start, timing.burst_end, timing.burst_rise)
        nz = np.nonzero(env > 0)[0]
        self._burst_slice = slice(int(nz[0]), int(nz[-1]) + 1)
        self._burst_env = env[self._burst_slice]
        self._burst_lines = timing.burst_lines()
        sync = np.zeros(timing.samples_per_frame)
        render_pulses(sync, timing.fs, timing.sync_pulses(), timing.sync_rise, SYNC_IRE)
        self._sync = sync
        self.picture_start, self.picture_width = picture_window(
            timing, self.config.picture_start, self.config.picture_width
        )
        fs = timing.fs
        self._u_lpf = gaussian_lowpass(self.config.chroma_bandwidth, fs) if self.config.chroma_bandwidth else None
        self._y_lpf = gaussian_lowpass(self.config.luma_bandwidth, fs) if self.config.luma_bandwidth else None

    def _phase_index(self, frame_index: int, lines: np.ndarray, cols: np.ndarray) -> np.ndarray:
        tm = self.timing
        n0 = tm.frame_offset(frame_index)
        return (n0 + lines[:, None] * tm.samples_per_line + cols[None, :]) % tm.samples_per_cycle

    def pixel_index(self, width: int) -> np.ndarray:
        """ライン内の各サンプルが参照する画素番号 (画像外は -1)。DAC の保持 (ゼロ次ホールド) に相当。"""
        t = self.timing.line_times()
        j = np.floor((t - self.picture_start) / self.picture_width * width).astype(np.int64)
        j[(j < 0) | (j >= width)] = -1
        return j

    def encode_ire(self, image: np.ndarray, frame_index: int = 0) -> np.ndarray:
        """1 フレーム分のコンポジット信号 (IRE、長さ samples_per_frame) を返す。"""
        tm = self.timing
        img = np.asarray(image, dtype=np.float64)
        if img.ndim != 3 or img.shape[0] != tm.height or img.shape[2] != 3:
            raise ValueError(f"画像は ({tm.height}, W, 3) であること: {img.shape}")
        spl = tm.samples_per_line
        out = self._sync.copy().reshape(tm.lines_per_frame, spl)

        # バースト
        bl = self._burst_lines
        cols = np.arange(spl)[self._burst_slice]
        idx = self._phase_index(frame_index, bl, cols)
        out[bl, self._burst_slice] += -(BURST_IRE_PP / 2) * self._burst_env * self._theta_sin[idx]

        # 映像
        rows = np.asarray(tm.active_lines)
        pix = self.pixel_index(img.shape[1])
        rgb = np.where((pix >= 0)[None, :, None], img[:, np.clip(pix, 0, None), :], 0.0)
        y, u, v = rgb_to_yuv(rgb)
        if self._y_lpf is not None:
            y = zero_phase(y, self._y_lpf, axis=1)
        if self._u_lpf is not None:
            u = zero_phase(u, self._u_lpf, axis=1)
            v = zero_phase(v, self._u_lpf, axis=1)
        idx = self._phase_index(frame_index, rows, np.arange(spl))
        c = u * self._theta_sin[idx] + v * self._theta_cos[idx]
        setup = self.config.setup_ire
        out[rows] += self._active_mask * (setup + (100.0 - setup) * (y + c))
        return out.reshape(-1)

    def encode(self, image: np.ndarray, frame_index: int = 0) -> np.ndarray:
        """1 フレーム分のコンポジット信号 (ボルト、75 Ω 終端時)。"""
        return self.encode_ire(image, frame_index) * VOLTS_PER_IRE
