"""計測器: 同期パルス幅、バースト、カラーバーのベクトル、波形モニタ、ベクトルスコープ。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .color import rgb_to_yuv
from .decoder_ideal import Demodulated, IdealDecoder
from .patterns import BARS
from .timing import VOLTS_PER_IRE, VideoTiming


@dataclass(frozen=True)
class BarVector:
    name: str
    y: float  # IRE
    u: float  # IRE
    v: float  # IRE

    @property
    def amplitude(self) -> float:
        return float(np.hypot(self.u, self.v))

    @property
    def angle_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.v, self.u)) % 360.0)


def bar_targets(amplitude: float = 0.75) -> list[BarVector]:
    """カラーバーの理論値 (IRE)。"""
    out = []
    for name, rgb in BARS:
        y, u, v = rgb_to_yuv(amplitude * np.asarray(rgb, dtype=np.float64))
        out.append(BarVector(name, 100 * float(y), 100 * float(u), 100 * float(v)))
    return out


def measure_bars(demod: Demodulated, decoder: IdealDecoder, n_bars: int = len(BARS), fraction: float = 0.3) -> list[BarVector]:
    """各バーの中央 fraction 幅、中央半分の行で Y/U/V を平均する。"""
    tm = decoder.timing
    rows = np.asarray(tm.active_lines)
    rows = rows[len(rows) // 4 : 3 * len(rows) // 4]
    fs = tm.fs
    ps, pw = decoder.picture_start, decoder.picture_width
    bw = pw / n_bars
    out = []
    for i in range(n_bars):
        c = ps + (i + 0.5) * bw
        k0 = int(np.ceil((c - 0.5 * fraction * bw) * fs))
        k1 = int(np.floor((c + 0.5 * fraction * bw) * fs))
        sl = (rows[:, None], np.arange(k0, k1)[None, :])
        name = BARS[i][0] if n_bars == len(BARS) else f"bar{i}"
        out.append(BarVector(name, float(demod.y[sl].mean()), float(demod.u[sl].mean()), float(demod.v[sl].mean())))
    return out


def sync_pulses_measured(
    signal_volts: np.ndarray, timing: VideoTiming, threshold_ire: float = -20.0, min_width: float = 1.0e-6
) -> np.ndarray:
    """しきい値 (同期の 50% 点) を下回る区間を (開始秒, 幅秒) の配列で返す。端は線形補間。

    彩度の高い色 (赤・青のバーなど) は色信号の谷が -20 IRE を割るので、min_width 未満の区間は除く。
    """
    x = np.asarray(signal_volts) / VOLTS_PER_IRE - threshold_ire
    below = x < 0
    d = np.diff(below.astype(np.int8))
    falls = np.nonzero(d == 1)[0]  # k→k+1 で下回る
    rises = np.nonzero(d == -1)[0]
    if below[0]:
        rises = rises[1:]  # フレーム先頭をまたぐパルスは除く
    n = min(len(falls), len(rises))
    falls, rises = falls[:n], rises[:n]

    def cross(k: np.ndarray) -> np.ndarray:
        return k + x[k] / (x[k] - x[k + 1])

    t0 = cross(falls) / timing.fs
    t1 = cross(rises) / timing.fs
    keep = (t1 - t0) >= min_width
    return np.stack([t0[keep], (t1 - t0)[keep]], axis=1)


def plot_waveform(
    signal_volts: np.ndarray,
    timing: VideoTiming,
    path: str | Path,
    highlight_line: int | None = None,
    lines: np.ndarray | None = None,
) -> None:
    """波形モニタ: 全アクティブラインを重ね描きした輝度分布 + 1 ライン (任意) を強調。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spl = timing.samples_per_line
    x = (np.asarray(signal_volts) / VOLTS_PER_IRE).reshape(timing.lines_per_frame, spl)
    lines = np.asarray(timing.active_lines) if lines is None else np.asarray(lines)
    t_us = timing.line_times() * 1e6
    tt = np.broadcast_to(t_us, (len(lines), spl)).ravel()
    hist, xe, ye = np.histogram2d(tt, x[lines].ravel(), bins=(spl // 2, 380), range=((0, t_us[-1]), (-50, 140)))
    fig, ax = plt.subplots(figsize=(11, 5), dpi=110)
    ax.set_facecolor("black")
    ax.imshow(
        np.log1p(hist.T),
        origin="lower",
        aspect="auto",
        extent=(xe[0], xe[-1], ye[0], ye[-1]),
        cmap="viridis",
    )
    if highlight_line is not None:
        ax.plot(t_us, x[highlight_line], color="orange", lw=0.6, label=f"line {highlight_line + 1}")
        ax.legend(loc="upper right")
    for lvl in (-40, 0, 7.5, 100):
        ax.axhline(lvl, color="white", lw=0.4, alpha=0.4)
    ax.set_xlabel("time from sync leading edge [µs]")
    ax.set_ylabel("IRE")
    ax.set_title(f"Waveform monitor — {timing.name}")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_vectorscope(
    demod: Demodulated,
    timing: VideoTiming,
    path: str | Path,
    target_amplitudes: tuple[float, ...] = (0.75, 1.0),
    limit: float = 70.0,
) -> None:
    """ベクトルスコープ: アクティブラインの (U, V) 分布。目標位置にカラーバーの枠を描く。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = np.concatenate([np.asarray(timing.active_lines), timing.burst_lines()])
    u = demod.u[rows].ravel()
    v = demod.v[rows].ravel()
    hist, ue, ve = np.histogram2d(u, v, bins=400, range=((-limit, limit), (-limit, limit)))
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=110)
    ax.set_facecolor("black")
    ax.imshow(np.log1p(hist.T), origin="lower", extent=(-limit, limit, -limit, limit), cmap="viridis")
    th = np.linspace(0, 2 * np.pi, 361)
    for amp, style in zip(target_amplitudes, ("-", "--")):
        for bv in bar_targets(amp):
            if bv.amplitude < 1e-6:
                continue
            r, a = bv.amplitude, np.radians(bv.angle_deg)
            # 角度 ±3°、振幅 ±5% の枠
            rr = np.array([r * 0.95, r * 1.05, r * 1.05, r * 0.95, r * 0.95])
            aa = a + np.radians(np.array([-3, -3, 3, 3, -3]))
            ax.plot(rr * np.cos(aa), rr * np.sin(aa), "w" + style, lw=0.7)
            if amp == target_amplitudes[0]:
                ax.text(1.18 * r * np.cos(a), 1.18 * r * np.sin(a), bv.name[:3].upper(), color="w", fontsize=7, ha="center", va="center")
    ax.plot([-20 * 0.95, -20 * 1.05], [0, 0], color="orange", lw=2)  # バースト目標
    ax.plot(limit * 0.95 * np.cos(th), limit * 0.95 * np.sin(th), color="gray", lw=0.4)
    ax.axhline(0, color="gray", lw=0.4)
    ax.axvline(0, color="gray", lw=0.4)
    ax.set_xlabel("U (B−Y) [IRE]")
    ax.set_ylabel("V (R−Y) [IRE]")
    ax.set_title(f"Vectorscope — {timing.name}")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
