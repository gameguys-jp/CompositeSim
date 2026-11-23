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
        k0 = int(np.ceil((c - 0.5 * fraction * bw) * fs - 1e-6))  # 丸め誤差で 1 サンプルずれないように
        k1 = int(np.floor((c + 0.5 * fraction * bw) * fs + 1e-6))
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


# ---- DG / DP (微分利得・微分位相) -------------------------------------------------------------------------------


@dataclass
class StaircaseLine:
    """変調階段波 (DG / DP の試験信号) の 1 ライン。"""

    ire: np.ndarray  # (サンプル数,) 先頭に `lead` サンプルのブランキングを付けた波形 [IRE]
    windows: list[tuple[int, int]]  # 各段の計測区間 [k0, k1) (8 サンプルの整数倍、副搬送波の位相は 2πk/spc)
    levels: np.ndarray  # 各段の輝度 [IRE]
    spc: int


def modulated_staircase(
    fsc: float,
    spc: int = 8,
    levels: tuple[float, ...] = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0),
    chroma_ire_pp: float = 40.0,
    lead: int = 64,
    chroma_phase_deg: float = 0.0,
) -> StaircaseLine:
    """変調階段波: 同期・バーストのあとに、輝度の階段と一定振幅の副搬送波を重ねる (1 ライン = 227.5 周期)。

    輝度の段のエッジは 250 ns、副搬送波の包絡線は 300 ns のレイズドコサイン。
    """
    from .dsp import soft_window

    fs = spc * fsc
    n_line = int(round(spc * 227.5))
    n = lead + n_line
    k = np.arange(n)
    t = (k - lead) / fs  # ライン先頭 (同期前縁) からの時間
    x = np.zeros(n)
    x += -40.0 * soft_window(t, 0.0, 4.7e-6, 140e-9)
    theta = 2 * np.pi * k / spc
    b0 = 19 / fsc
    x += 20.0 * soft_window(t, b0, b0 + 9 / fsc, 300e-9) * np.sin(theta + np.pi)  # バースト (180°)
    t_act0, t_act1 = 10.9e-6, 61.4e-6
    w = (t_act1 - t_act0) / len(levels)
    windows = []
    for i, lv in enumerate(levels):
        s0, s1 = t_act0 + i * w, t_act0 + (i + 1) * w
        if lv:
            x += lv * soft_window(t, s0, s1 if i < len(levels) - 1 else t_act1, 250e-9)
        c0, c1 = s0 + 0.2 * w, s1 - 0.2 * w
        k0 = lead + int(np.ceil(c0 * fs / spc)) * spc
        k1 = lead + int(np.floor(c1 * fs / spc)) * spc
        windows.append((k0, k1))
    x += chroma_ire_pp / 2 * soft_window(t, t_act0 + 0.3e-6, t_act1 - 0.3e-6, 300e-9) * np.sin(theta + np.deg2rad(chroma_phase_deg))
    return StaircaseLine(x, windows, np.array(levels, dtype=float), spc)


@dataclass
class DgDp:
    amplitude: np.ndarray  # 各段の副搬送波の振幅 (信号の単位)
    phase_deg: np.ndarray  # 各段の副搬送波の位相 [°]
    levels: np.ndarray

    @property
    def dg_percent(self) -> np.ndarray:
        """最初の段 (ブランキング) に対する振幅の変化 [%]。"""
        return (self.amplitude / self.amplitude[0] - 1.0) * 100.0

    @property
    def dp_deg(self) -> np.ndarray:
        """最初の段に対する位相の変化 [°]。"""
        d = self.phase_deg - self.phase_deg[0]
        return (d + 180.0) % 360.0 - 180.0

    @property
    def dg_pp(self) -> float:
        """DG (p-p) [%]: 振幅の最大と最小の差を最大で割ったもの。"""
        return float((self.amplitude.max() - self.amplitude.min()) / self.amplitude.max() * 100.0)

    @property
    def dp_pp(self) -> float:
        return float(self.dp_deg.max() - self.dp_deg.min())


def measure_dgdp(y: np.ndarray, line: StaircaseLine) -> DgDp:
    """各段の計測区間で副搬送波を同期検波し、振幅と位相を求める (位相の基準は θ = 2πk/spc)。"""
    y = np.asarray(y, dtype=float)
    amp, ph = [], []
    for k0, k1 in line.windows:
        k = np.arange(k0, k1)
        seg = y[k0:k1] - y[k0:k1].mean()
        th = 2 * np.pi * k / line.spc
        s = 2 * np.mean(seg * np.sin(th))
        c = 2 * np.mean(seg * np.cos(th))
        amp.append(np.hypot(s, c))
        ph.append(np.degrees(np.arctan2(c, s)))
    return DgDp(np.array(amp), np.array(ph), line.levels)
