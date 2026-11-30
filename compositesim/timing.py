"""映像タイミングの定義 (NTSC-J 240p / 480i)。

時間の基準:
- サンプル格子は fs = samples_per_cycle * fsc で、主発振器 (副搬送波) の位相に同期した固定格子。
- フレーム先頭 (サンプル n = 0) は 1 ライン目の同期パルス前縁の 50% 点とする。
  副搬送波の位相もここを 0 とする (SCH 位相 = 0)。
- フレーム内の位置はすべて「ライン先頭 (同期前縁) からの秒」で表す。

垂直同期まわりは半ライン単位で表現する (half_lines)。
半ライン h はライン h // 2 の前半 (h が偶数) または後半 (h が奇数)。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction

import numpy as np

FSC_NTSC = 315e6 / 88  # 3.579545... MHz
VOLTS_PER_IRE = 0.714 / 100.0  # 75 Ω 終端時、100 IRE = 714 mV
SYNC_IRE = -40.0
BURST_IRE_PP = 40.0


class HalfLine(IntEnum):
    NORMAL = 0  # ライン前半: 通常の水平同期パルス
    PLAIN = 1  # ライン後半: パルスなし
    EQ = 2  # 等化パルス
    BROAD = 3  # 垂直同期パルス (末尾に切り込み)


@dataclass(frozen=True)
class VideoTiming:
    name: str
    lines_per_frame: int
    half_lines: tuple[HalfLine, ...]
    active_lines: tuple[int, ...]  # 出力画像の各行に対応するフレーム内ライン番号 (0 始まり)
    samples_per_cycle: int = 8
    cycles_per_line: Fraction = Fraction(455, 2)
    fsc: float = FSC_NTSC
    # 水平タイミング (秒、同期前縁 50% 点基準)
    hsync_width: float = 4.7e-6
    eq_width: float = 2.3e-6
    serration_width: float = 4.7e-6
    burst_start_cycles: float = 19.0
    burst_cycles: float = 9.0
    back_porch_end: float = 9.4e-6  # 同期 4.7 µs + バックポーチ 4.7 µs
    front_porch: float = 1.5e-6
    # エッジの遷移幅 (レイズドコサインの全幅)
    sync_rise: float = 140e-9
    blank_rise: float = 140e-9
    burst_rise: float = 300e-9
    # 同期パルス (開始, 終了) [s] の明示の列。None なら half_lines から作る (fc85 の XOR の複合同期のように、半ラインの種類で
    # 書けないとき)
    pulses: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        spl = self.samples_per_cycle * Fraction(self.cycles_per_line)
        if spl.denominator != 1:
            raise ValueError(
                f"samples_per_cycle={self.samples_per_cycle} では 1 ラインのサンプル数が整数にならない "
                f"(cycles_per_line={self.cycles_per_line})"
            )
        if len(self.half_lines) != 2 * self.lines_per_frame:
            raise ValueError("half_lines の長さは 2 * lines_per_frame であること")

    # ---- 基本量 ----
    @property
    def fs(self) -> float:
        return self.samples_per_cycle * self.fsc

    @property
    def samples_per_line(self) -> int:
        return int(self.samples_per_cycle * Fraction(self.cycles_per_line))

    @property
    def samples_per_frame(self) -> int:
        return self.samples_per_line * self.lines_per_frame

    @property
    def line_period(self) -> float:
        return float(self.cycles_per_line) / self.fsc

    @property
    def cycles_per_frame(self) -> Fraction:
        return Fraction(self.cycles_per_line) * self.lines_per_frame

    @property
    def height(self) -> int:
        return len(self.active_lines)

    @property
    def active_start(self) -> float:
        return self.back_porch_end

    @property
    def active_end(self) -> float:
        return self.line_period - self.front_porch

    @property
    def burst_start(self) -> float:
        return self.burst_start_cycles / self.fsc

    @property
    def burst_end(self) -> float:
        return (self.burst_start_cycles + self.burst_cycles) / self.fsc

    def frame_offset(self, frame_index: int) -> int:
        """フレーム先頭の絶対サンプル番号 (副搬送波位相の計算に使う)。"""
        return frame_index * self.samples_per_frame

    def line_has_burst(self, line: int) -> bool:
        return self.half_lines[2 * line] == HalfLine.NORMAL

    def burst_lines(self) -> np.ndarray:
        return np.array([ln for ln in range(self.lines_per_frame) if self.line_has_burst(ln)])

    def line_times(self) -> np.ndarray:
        """1 ライン内の各サンプルの時刻 (秒、同期前縁基準)。"""
        return np.arange(self.samples_per_line) / self.fs

    def sync_pulses(self) -> list[tuple[float, float]]:
        """フレーム内の同期パルス (開始, 終了) のリスト (秒、50% 点)。"""
        if self.pulses is not None:
            return [tuple(p) for p in self.pulses]
        half = self.line_period / 2
        pulses: list[tuple[float, float]] = []
        for h, kind in enumerate(self.half_lines):
            t0 = h * half
            if kind == HalfLine.NORMAL:
                pulses.append((t0, t0 + self.hsync_width))
            elif kind == HalfLine.EQ:
                pulses.append((t0, t0 + self.eq_width))
            elif kind == HalfLine.BROAD:
                pulses.append((t0, t0 + half - self.serration_width))
        return pulses


def _set_vertical_interval(half_lines: list[HalfLine], start: int) -> None:
    """前等化 6 / 垂直同期 6 / 後等化 6 の半ラインを start から書き込む。"""
    for i in range(6):
        half_lines[start + i] = HalfLine.EQ
        half_lines[start + 6 + i] = HalfLine.BROAD
        half_lines[start + 12 + i] = HalfLine.EQ


def _plain_half_lines(lines: int) -> list[HalfLine]:
    return [HalfLine.NORMAL if h % 2 == 0 else HalfLine.PLAIN for h in range(2 * lines)]


def ntsc_240p(samples_per_cycle: int = 8, first_active: int = 21, active_count: int = 240) -> VideoTiming:
    """ゲーム機風の 240p (ノンインタレース、262 ライン/フィールド、半ラインなし)。"""
    lines = 262
    hl = _plain_half_lines(lines)
    _set_vertical_interval(hl, 0)
    return VideoTiming(
        name="NTSC-J 240p",
        lines_per_frame=lines,
        half_lines=tuple(hl),
        active_lines=tuple(range(first_active, first_active + active_count)),
        samples_per_cycle=samples_per_cycle,
    )


def ntsc_480i(samples_per_cycle: int = 8) -> VideoTiming:
    """標準の 525 ライン・インタレース。

    第 1 フィールドの垂直帰線は 1 ライン目の先頭から、第 2 フィールドは 263.5 ライン目
    (0 始まりの半ライン 525) から始まる。
    出力画像の偶数行 = 第 1 フィールド (ライン 23〜262)、奇数行 = 第 2 フィールド (ライン 286〜525)。
    第 2 フィールドは垂直同期が半ライン遅れて始まるため、空間的に半ライン下 (= 1 行下) に来る。
    """
    lines = 525
    hl = _plain_half_lines(lines)
    _set_vertical_interval(hl, 0)
    _set_vertical_interval(hl, 525)
    field1 = range(22, 262)
    field2 = range(285, 525)
    active = tuple(ln for pair in zip(field1, field2) for ln in pair)
    return VideoTiming(
        name="NTSC-J 480i",
        lines_per_frame=lines,
        half_lines=tuple(hl),
        active_lines=active,
        samples_per_cycle=samples_per_cycle,
    )


TIMINGS = {"240p": ntsc_240p, "480i": ntsc_480i}
