"""デジタル部 (Ref-1 のタイミング発生と画素出力) の RTL モデル。

主クロック (4fsc、水晶発振器の出力) の立ち上がりで動く同期回路として書く。
- 水平カウンタ: 0〜909 (910 カウント/ライン)。半ライン = 455 カウント。
- 垂直: 半ラインのカウンタと、半ラインの種類の ROM (`VideoTiming.half_lines`)。
- 同期 (sync、正論理): 半ラインの種類ごとに幅を決める (通常 / 等化 / 垂直同期 (切り込みつき))。
- バーストゲート (bgate、正論理): 通常のラインの、同期前縁から `burst_start` カウント目から `burst_len` カウント。
- 副搬送波: 2 段のジョンソンカウンタ (÷4)。qa が qb より 1 カウント (90°) 進む。相補出力 nqa、nqb もある。
- 画素: ドットクロック = 主クロック / `dot_div`。映像期間の画素のコード (各色 `dac_bits` ビット) を出す。
  帰線期間はコード 0 (= 黒 = ブランキング) にする (アナログ側にブランキングのスイッチはない)。

出力はすべてレジスタの出力で、主クロックの立ち上がりから `t_pd` 遅れて変わる。
アナログ側のサンプル格子は 8fsc (主クロックの 2 倍) で、主クロックの立ち上がりを偶数番のサンプル (n = 2c) に置く。
カウント c の値は時刻 2cT + t_pd に出る。格子の言葉では、区間 2c + ⌊t_pd/T⌋ の中の位置 τ = frac(t_pd/T) のエッジ
(ZOH の入力の `tau`)。

フレームの先頭 (カウント 0) は第 1 ラインの同期の前縁 (を出すクロック)。カウントの絶対値は
フレーム番号 × (ライン数 × 910) から数える (副搬送波の位相はこれで決まる)。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..timing import HalfLine, VideoTiming

COUNTS_PER_LINE = 910
HALF = COUNTS_PER_LINE // 2


@dataclass(frozen=True)
class DigitalConfig:
    hsync: int = 67  # 4.68 µs
    eq: int = 33  # 2.30 µs
    serration: int = 67  # 垂直同期パルスの切り込み (半ラインの終わりの前)
    burst_start: int = 76  # 19 周期
    burst_len: int = 36  # 9 周期
    dot_div: int = 3  # ドットクロック = 4fsc / 3 (4.77 MHz)
    width_px: int = 256
    pic_start: int = 128  # 映像の開始カウント (8.94 µs)
    dac_bits: int = 4
    t_pd: float = 12e-9  # クロック → 出力の遅延 (74HC 程度)
    johnson_phase: int = 0  # カウント 0 でのジョンソンカウンタの状態 (0〜3)

    @property
    def pic_end(self) -> int:
        return self.pic_start + self.width_px * self.dot_div


@dataclass
class LogicSignals:
    """ロジック出力の波形 (格子上の ZOH + 区間内のエッジ位置)。

    区間内のエッジは 2 つまで: tau2 > 0 の区間では、前の値 → mid (位置 tau) → values (位置 tau2) と変わる。
    """

    names: list[str]
    values: np.ndarray  # (m, n) 0 / 1。区間 [nT, (n+1)T) の (エッジの後の) 値
    tau: np.ndarray  # (m, n) 区間内のエッジの位置 (0 ならエッジなし)
    n0: int  # 最初のサンプルの絶対番号
    tau2: np.ndarray | None = None  # (m, n) 区間内の 2 つ目のエッジの位置 (0 ならなし)。None なら 2 つ目はない
    mid: np.ndarray | None = None  # (m, n) 2 つのエッジの間の値 (tau2 > 0 のところだけ意味がある)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.values[self.index(name)]

    def levels(self, v_high: float = 5.0) -> np.ndarray:
        return self.values * v_high

    @property
    def n(self) -> int:
        return self.values.shape[1]


class TimingGenerator:
    """Ref-1 のデジタル部。`timing` から垂直の構造 (半ラインの ROM、映像のライン) だけを使う。"""

    def __init__(self, timing: VideoTiming, config: DigitalConfig | None = None):
        if timing.samples_per_cycle != 8 or Fraction(timing.cycles_per_line) != Fraction(455, 2):
            raise ValueError("Ref-1 のデジタル部は 8fsc の格子、910 カウント/ラインを前提にしています")
        self.timing = timing
        self.cfg = config or DigitalConfig()
        self.lines = timing.lines_per_frame
        self.counts_per_frame = self.lines * COUNTS_PER_LINE
        self._kind = np.asarray([int(k) for k in timing.half_lines], dtype=np.int8)
        row = np.full(self.lines, -1, dtype=np.int64)
        for r, ln in enumerate(timing.active_lines):
            row[ln] = r
        self._row = row

    # ---- 名前 ----
    @property
    def pixel_names(self) -> list[str]:
        b = self.cfg.dac_bits
        return [f"{c}{i}" for c in "rgb" for i in range(b)]

    @property
    def names(self) -> list[str]:
        return ["sync", "bgate", "qa", "nqa", "qb", "nqb"] + self.pixel_names

    # ---- 画像 → コード ----
    def quantize(self, image: np.ndarray) -> np.ndarray:
        """(H, W, 3) の 0〜1 の画像 → DAC のコード (H, width_px, 3)。幅が違えば最近傍で合わせる。"""
        img = np.clip(np.asarray(image, dtype=float), 0.0, 1.0)
        if img.shape[0] != self.timing.height:
            raise ValueError(f"画像の高さ {img.shape[0]} が映像のライン数 {self.timing.height} と違います")
        w = self.cfg.width_px
        if img.shape[1] != w:
            img = img[:, (np.arange(w) * img.shape[1]) // w]
        top = (1 << self.cfg.dac_bits) - 1
        return np.rint(img * top).astype(np.int64)

    def code_image(self, codes: np.ndarray) -> np.ndarray:
        """コード → 理想 DAC の値 (0〜1)。L0 との比較に使う。"""
        return codes / ((1 << self.cfg.dac_bits) - 1)

    # ---- カウント単位の状態 ----
    def counts(self, c_abs: np.ndarray, codes: np.ndarray | None) -> np.ndarray:
        """絶対カウント c → 各出力の値 (m, len(c))。codes は (H, width_px, 3) (None なら画素は 0)。"""
        cfg = self.cfg
        c_abs = np.asarray(c_abs, dtype=np.int64)
        c = c_abs % self.counts_per_frame
        line, pos = c // COUNTS_PER_LINE, c % COUNTS_PER_LINE
        h = c // HALF
        ph = c % HALF
        kind = self._kind[h]
        sync = (
            ((kind == HalfLine.NORMAL) & (ph < cfg.hsync))
            | ((kind == HalfLine.EQ) & (ph < cfg.eq))
            | ((kind == HalfLine.BROAD) & (ph < HALF - cfg.serration))
        )
        has_burst = self._kind[2 * line] == HalfLine.NORMAL
        bgate = has_burst & (pos >= cfg.burst_start) & (pos < cfg.burst_start + cfg.burst_len)
        j = (c_abs + cfg.johnson_phase) % 4  # ジョンソンカウンタ: (qa, qb) = 00 → 10 → 11 → 01
        qa = (j == 1) | (j == 2)
        qb = (j == 2) | (j == 3)
        out = [sync, bgate, qa, ~qa, qb, ~qb]
        b = cfg.dac_bits
        pix = np.zeros((len(c), 3), dtype=np.int64)
        if codes is not None:
            row = self._row[line]
            px = (pos - cfg.pic_start) // cfg.dot_div
            ok = (row >= 0) & (pos >= cfg.pic_start) & (pos < cfg.pic_end)
            pix[ok] = codes[row[ok], px[ok]]
        for ch in range(3):
            for i in range(b):
                out.append(((pix[:, ch] >> i) & 1).astype(bool))
        return np.array(out, dtype=np.uint8)

    # ---- 格子の波形 ----
    def edge_offset(self, T: float) -> tuple[int, float]:
        """出力のエッジの位置: (区間のずれ ⌊t_pd/T⌋, 区間内の位置 τ)。"""
        d = self.cfg.t_pd / T
        off = int(np.floor(d))
        return off, d - off

    def signals(self, n0: int, n: int, T: float, codes: np.ndarray | None = None) -> LogicSignals:
        """絶対サンプル番号 n0 から n サンプル分の波形。T は格子の間隔 (8fsc)。"""
        off, tau = self.edge_offset(T)
        k = np.arange(n0, n0 + n) - off  # このサンプルの値を決めたクロックの位置 (2c 以上)
        c = np.floor_divide(k, 2)
        vals = self.counts(c, codes)
        prev = self.counts(np.floor_divide(k - 1, 2), codes)
        edge = (k % 2 == 0) & np.any(vals != prev, axis=0)
        ta = np.where((vals != prev) & edge[None, :], tau, 0.0)
        return LogicSignals(self.names, vals, ta, n0)

    # ---- L0 との比較用のタイミング ----
    def video_timing(self, fsc: float | None = None) -> VideoTiming:
        """カウンタの値から作った `VideoTiming` (L0 のエンコーダ・理想受像機と比べるため)。"""
        cfg = self.cfg
        tm = self.timing
        fsc = tm.fsc if fsc is None else fsc
        fm = 4 * fsc
        return dataclasses.replace(
            tm,
            fsc=fsc,
            hsync_width=cfg.hsync / fm,
            eq_width=cfg.eq / fm,
            serration_width=cfg.serration / fm,
            burst_start_cycles=cfg.burst_start / 4,
            burst_cycles=cfg.burst_len / 4,
            back_porch_end=cfg.pic_start / fm,
            front_porch=(COUNTS_PER_LINE - cfg.pic_end) / fm,
        )

    def picture_window(self, fsc: float | None = None) -> tuple[float, float]:
        """画像を置く位置と幅 (秒、同期前縁基準)。"""
        fm = 4 * (self.timing.fsc if fsc is None else fsc)
        return self.cfg.pic_start / fm, self.cfg.width_px * self.cfg.dot_div / fm
