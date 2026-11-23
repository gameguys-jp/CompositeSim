"""理想受像機: ゲンロック (タイミング既知) でコンポジット信号を復調する。

Phase 1 の物差し用。同期分離・H-AFC・バースト PLL などの受像機回路は Phase 5 で別途モデル化する。
副搬送波の基準位相は、フレーム内の全バーストの平均位相に合わせる (理想 PLL)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import yuv_to_rgb
from .dsp import bandpass, gaussian_lowpass, zero_phase
from .encoder_ideal import picture_window
from .timing import SYNC_IRE, VOLTS_PER_IRE, VideoTiming


def _ceil(x: float) -> int:
    """秒 × fs のサンプル数の切り上げ。整数になるはずの値 (151.9999999 など) の丸め誤差で 1 サンプルずれないようにする。"""
    return int(np.ceil(x - 1e-6))


def _floor(x: float) -> int:
    return int(np.floor(x + 1e-6))


@dataclass(frozen=True)
class DecoderConfig:
    yc_separation: str = "notch"  # "notch" (帯域通過で分離) | "comb" (1H くし形 + 帯域通過)
    chroma_bandwidth: float = 1.3e6  # 復調後の U/V 低域通過 (-3 dB、ガウス)
    chroma_bp_half_width: float = 1.3e6  # Y/C 分離の帯域通過の半幅
    chroma_bp_taps: int = 101
    setup_ire: float = 0.0
    picture_start: float | None = None
    picture_width: float | None = None
    clamp: bool = False  # 直流再生: ラインごとにバックポーチ (バーストの後) の電圧をブランキング (0 IRE) にする
    agc: bool = False  # 同期の深さ (ブランキング − 同期先端) が 40 IRE になるように利得をそろえる (フレームの平均)


@dataclass
class Demodulated:
    """復調結果。y, u, v は (lines, samples_per_line) の IRE。"""

    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    burst_u: np.ndarray  # (lines,) バーストのない行は NaN
    burst_v: np.ndarray
    phase_error_deg: float  # バースト平均位相の 180° からのずれ

    @property
    def burst_amplitude_pp(self) -> np.ndarray:
        return 2.0 * np.hypot(self.burst_u, self.burst_v)

    @property
    def burst_phase_deg(self) -> np.ndarray:
        return np.degrees(np.arctan2(self.burst_v, self.burst_u)) % 360.0


class IdealDecoder:
    def __init__(self, timing: VideoTiming, config: DecoderConfig | None = None) -> None:
        self.timing = timing
        self.config = config or DecoderConfig()
        fs = timing.fs
        self._bp = bandpass(timing.fsc, self.config.chroma_bp_half_width, fs, self.config.chroma_bp_taps)
        self._lpf = gaussian_lowpass(self.config.chroma_bandwidth, fs)
        self.picture_start, self.picture_width = picture_window(
            timing, self.config.picture_start, self.config.picture_width
        )
        # バースト測定窓: 包絡線の立ち上がり・立ち下がりを避け、副搬送波の整数周期分をとる
        n = timing.samples_per_cycle
        k0 = _ceil((timing.burst_start + 1.5 / timing.fsc) * fs)
        cycles = _floor((timing.burst_end - timing.burst_start) * timing.fsc - 3.0)
        self._burst_window = slice(k0, k0 + cycles * n)

    def _theta(self, frame_index: int) -> np.ndarray:
        tm = self.timing
        n = tm.frame_offset(frame_index) + np.arange(tm.samples_per_frame)
        return 2 * np.pi * (n % tm.samples_per_cycle) / tm.samples_per_cycle

    def measure_bursts(self, x_ire: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tm = self.timing
        spl = tm.samples_per_line
        x2 = x_ire.reshape(tm.lines_per_frame, spl)[:, self._burst_window]
        th = theta.reshape(tm.lines_per_frame, spl)[:, self._burst_window]
        bu = 2.0 * np.mean(x2 * np.sin(th), axis=1)
        bv = 2.0 * np.mean(x2 * np.cos(th), axis=1)
        no_burst = np.ones(tm.lines_per_frame, dtype=bool)
        no_burst[tm.burst_lines()] = False
        bu[no_burst] = np.nan
        bv[no_burst] = np.nan
        return bu, bv

    def restore_levels(self, x_ire: np.ndarray) -> np.ndarray:
        """直流再生 (clamp) と AGC。AC 結合を通った信号 (平均の映像レベルで直流がずれる) を、規格のレベルに戻す。"""
        tm = self.timing
        cfg = self.config
        if not (cfg.clamp or cfg.agc):
            return x_ire
        fs = tm.fs
        x2 = x_ire.reshape(tm.lines_per_frame, tm.samples_per_line)
        bp = slice(_ceil((tm.burst_end + tm.burst_rise + 0.1e-6) * fs), _floor((tm.active_start - 0.1e-6) * fs))
        if bp.stop <= bp.start:
            raise ValueError("バックポーチの測定窓がありません")
        blank = x2[:, bp].mean(axis=1)
        if cfg.clamp:
            x2 = x2 - blank[:, None]
            blank = np.zeros_like(blank)
        if cfg.agc:
            lines = tm.burst_lines()  # 通常の水平同期のライン
            tip = x2[lines, int(1.0e-6 * fs) : int((tm.hsync_width - 1.0e-6) * fs)].mean(axis=1)
            depth = float(np.mean(blank[lines] - tip))
            x2 = x2 * (-SYNC_IRE / depth)
        return x2.reshape(-1)

    def demodulate(self, signal_volts: np.ndarray, frame_index: int = 0) -> Demodulated:
        tm = self.timing
        x = np.asarray(signal_volts, dtype=np.float64) / VOLTS_PER_IRE
        if x.shape != (tm.samples_per_frame,):
            raise ValueError(f"信号長が 1 フレーム ({tm.samples_per_frame}) と一致しない: {x.shape}")
        x = self.restore_levels(x)
        theta = self._theta(frame_index)
        bu, bv = self.measure_bursts(x, theta)
        ok = ~np.isnan(bu)
        mean_angle = np.angle(np.mean(np.exp(1j * np.arctan2(bv[ok], bu[ok]))))
        eps = float(np.angle(np.exp(1j * (mean_angle - np.pi))))  # バーストが 180° に来るよう基準位相を回す

        if self.config.yc_separation == "notch":
            chroma = zero_phase(x, self._bp)
        elif self.config.yc_separation == "comb":
            # 1H くし形: 227.5 周期/ラインなので隣接ラインで副搬送波が反転する
            d = 0.5 * (x - np.roll(x, tm.samples_per_line))
            chroma = zero_phase(d, self._bp)
        else:
            raise ValueError(f"未知の Y/C 分離方式: {self.config.yc_separation}")
        luma = x - chroma
        u = 2.0 * zero_phase(chroma * np.sin(theta + eps), self._lpf)
        v = 2.0 * zero_phase(chroma * np.cos(theta + eps), self._lpf)
        setup = self.config.setup_ire
        shape = (tm.lines_per_frame, tm.samples_per_line)
        return Demodulated(
            y=((luma - setup) * (100.0 / (100.0 - setup))).reshape(shape),
            u=(u * (100.0 / (100.0 - setup))).reshape(shape),
            v=(v * (100.0 / (100.0 - setup))).reshape(shape),
            burst_u=bu,
            burst_v=bv,
            phase_error_deg=float(np.degrees(eps)),
        )

    def sample_positions(self, width: int) -> np.ndarray:
        """出力画素の中心に対応するライン内サンプル位置 (小数)。"""
        j = np.arange(width) + 0.5
        return (self.picture_start + j / width * self.picture_width) * self.timing.fs

    def to_image(self, demod: Demodulated, width: int) -> np.ndarray:
        """復調結果を (height, width, 3) の R'G'B' 画像 (0〜1、クリップなし) にする。"""
        rows = np.asarray(self.timing.active_lines)
        pos = self.sample_positions(width)
        k = np.floor(pos).astype(np.int64)
        w = pos - k
        planes = []
        for p in (demod.y, demod.u, demod.v):
            a = p[rows]
            planes.append(((1.0 - w) * a[:, k] + w * a[:, k + 1]) / 100.0)
        return yuv_to_rgb(*planes)

    def decode(self, signal_volts: np.ndarray, width: int, frame_index: int = 0) -> np.ndarray:
        return self.to_image(self.demodulate(signal_volts, frame_index), width)
