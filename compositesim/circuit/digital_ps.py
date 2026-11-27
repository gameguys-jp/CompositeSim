"""デジタル位相選択型 (Ref-2) のデジタル部の RTL モデル。

主クロックは 6fsc (21.48 MHz)。カウンタと出力のレジスタはその両エッジ (半クロック、12fsc) で動く。
- 水平: 半クロックのカウンタ 0〜2729 (2730 半クロック/ライン = 主クロック 1365 = 副搬送波 227.5 周期)。半ライン = 1365。
- 垂直: 半ラインのカウンタと、半ラインの種類の ROM (`VideoTiming.half_lines`)。同期の幅は Ref-1 と同じ (カウント × 3)。
- 副搬送波: 半クロック h の位相は 30°·(h mod 12) (12 相のリングカウンタ)。色相 i (0〜11) の方形波は (h + i) mod 12 < 6 で高。
  その基本波の位相 (C = U sinθ + V cosθ の規約で、バーストを 180° にそろえた後) は 30°·i。バーストは色相 6。
- 画素: 1 画素 = 8 半クロック (主クロック 4 つ、5.37 MHz)。画素はパレットの番号 (6 ビット) = 輝度 (2 ビット) × 16 + 色相 (4 ビット)。
- レベル: DAC (5 ビット) のコード。1 LSB = 5 IRE、0 = 同期先端 (−40 IRE)、8 = ブランキング。
  色相 0〜11 は、輝度ごとの低いコードと高いコードを方形波で切り替える (2 レベルの切り替え)。色相 12 は高いコード (灰色)、
  13 は中間のコード、14・15 は黒 (ブランキング)。バーストはブランキングの ±3 コード (±15 IRE)。
  帰線期間はブランキング (同期はコード 0)。
- 出力: コードの補数 nd0〜nd4 (反転加算器で正の向きに戻す)。半クロック h の値は時刻 (2h/3)T + t_pd に出る。

格子 (8fsc、T) との関係: 半クロックは 2/3 サンプルごと。h = 3q + r の値は、区間 2q + ⌊2r/3 + d⌋ の中の位置
frac(2r/3 + d) に出る (d = t_pd/T)。2 サンプルに半クロックが 3 つ入るので、1 つの区間に 2 つのエッジが入ることがある
(`LogicSignals.tau2`)。フレームの先頭 (h = 0) は第 1 ラインの同期の前縁。h の絶対値はフレーム番号 × (ライン数 × 2730) から
数える (副搬送波の位相はこれで決まる)。
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..color import yuv_to_rgb
from ..timing import HalfLine, VideoTiming
from .digital import LogicSignals

HC_PER_LINE = 2730  # 半クロック/ライン
HALF = HC_PER_LINE // 2
N_PHASE = 12
PALETTE_SIZE = 64


@dataclass(frozen=True)
class PhaseSelectConfig:
    hsync: int = 201  # 4.68 µs (半クロック)
    eq: int = 99  # 2.30 µs
    serration: int = 201  # 垂直同期パルスの切り込み (半ラインの終わりの前)
    burst_start: int = 228  # 19 周期
    burst_len: int = 108  # 9 周期
    dot: int = 8  # 1 画素の半クロック数 (5.37 MHz)
    width_px: int = 256
    pic_start: int = 480  # 映像の開始 (11.2 µs)
    dac_bits: int = 5
    step_ire: float = 5.0  # DAC の 1 LSB
    code_sync: int = 0
    code_blank: int = 8
    burst_codes: tuple[int, int] = (5, 11)  # (低、高)
    luma_codes: tuple[tuple[int, int], ...] = ((6, 14), (11, 19), (16, 24), (22, 28))  # 輝度ごとの (低、高)
    t_pd: float = 12e-9  # クロック → 出力の遅延

    @property
    def pic_end(self) -> int:
        return self.pic_start + self.width_px * self.dot


class PhaseSelectGenerator:
    """Ref-2 のデジタル部。`timing` から垂直の構造 (半ラインの ROM、映像のライン) だけを使う。"""

    def __init__(self, timing: VideoTiming, config: PhaseSelectConfig | None = None):
        if timing.samples_per_cycle != 8 or Fraction(timing.cycles_per_line) != Fraction(455, 2):
            raise ValueError("Ref-2 のデジタル部は 8fsc の格子、227.5 周期/ラインを前提にしています")
        self.timing = timing
        self.cfg = cfg = config or PhaseSelectConfig()
        top = (1 << cfg.dac_bits) - 1
        codes = [cfg.code_sync, cfg.code_blank, *cfg.burst_codes] + [c for lh in cfg.luma_codes for c in lh]
        if min(codes) < 0 or max(codes) > top:
            raise ValueError("DAC のコードが範囲外です")
        if len(cfg.luma_codes) != 4 or any((lo + hi) % 2 for lo, hi in cfg.luma_codes):
            raise ValueError("輝度は 4 段で、低いコードと高いコードの和は偶数 (中間のコードがある) にしてください")
        self.lines = timing.lines_per_frame
        self.hc_per_frame = self.lines * HC_PER_LINE
        self._kind = np.asarray([int(k) for k in timing.half_lines], dtype=np.int8)
        row = np.full(self.lines, -1, dtype=np.int64)
        for r, ln in enumerate(timing.active_lines):
            row[ln] = r
        self._row = row
        self._palette = self.palette_codes()

    # ---- 名前 ----
    @property
    def names(self) -> list[str]:
        return [f"nd{i}" for i in range(self.cfg.dac_bits)]

    # ---- パレット ----
    def palette_codes(self) -> np.ndarray:
        """パレットの番号 → (低いコード、高いコード)。形 (64, 2)。"""
        cfg = self.cfg
        out = np.full((PALETTE_SIZE, 2), cfg.code_blank, dtype=np.int64)
        for lum, (lo, hi) in enumerate(cfg.luma_codes):
            out[16 * lum : 16 * lum + N_PHASE] = (lo, hi)
            out[16 * lum + 12] = (hi, hi)
            out[16 * lum + 13] = ((lo + hi) // 2,) * 2
        return out

    def palette_yuv(self) -> np.ndarray:
        """パレットの理想の Y、U、V (100 IRE = 1)。理想の方形波 (DAC も理想) の直流と基本波。形 (64, 3)。

        基本波の振幅は (2/π) × (高 − 低)、位相は 30°·色相。バーストの基本波は (4/π) × 30 IRE = 38.2 IRE p-p
        (40 IRE より 4.5 % 小さい。受像機の ACC は色をその分だけ大きく見せる)。
        """
        cfg = self.cfg
        pal = self._palette
        lvl = (pal - cfg.code_blank) * cfg.step_ire / 100.0
        y = lvl.mean(axis=1)
        amp = (2.0 / math.pi) * (lvl[:, 1] - lvl[:, 0])
        hue = np.arange(PALETTE_SIZE) % 16
        ang = np.radians(30.0 * hue)
        chroma = hue < N_PHASE
        u = np.where(chroma, amp * np.cos(ang), 0.0)
        v = np.where(chroma, amp * np.sin(ang), 0.0)
        return np.stack([y, u, v], axis=1)

    def index_image(self, pix: np.ndarray) -> np.ndarray:
        """パレットの番号の画像 (H, W) → 理想の色の R'G'B' (H, W, 3) (L0 との比較用。0〜1 の外も取る)。"""
        yuv = self.palette_yuv()[np.asarray(pix)]
        return yuv_to_rgb(yuv[..., 0], yuv[..., 1], yuv[..., 2])

    def quantize(self, image: np.ndarray) -> np.ndarray:
        """(H, W, 3) の 0〜1 の画像 → パレットの番号 (H, width_px)。理想の Y、U、V で最も近い色。幅が違えば最近傍で合わせる。"""
        from ..color import rgb_to_yuv

        img = np.clip(np.asarray(image, dtype=float), 0.0, 1.0)
        if img.shape[0] != self.timing.height:
            raise ValueError(f"画像の高さ {img.shape[0]} が映像のライン数 {self.timing.height} と違います")
        w = self.cfg.width_px
        if img.shape[1] != w:
            img = img[:, (np.arange(w) * img.shape[1]) // w]
        yuv = np.stack(rgb_to_yuv(img), axis=-1)
        pal = self.palette_yuv()
        valid = np.arange(PALETTE_SIZE) % 16 <= 13  # 黒は色相 14 で 1 つだけ候補にする
        valid[14] = True
        cand = np.nonzero(valid)[0]
        d = ((yuv[..., None, :] - pal[cand]) ** 2).sum(axis=-1)
        return cand[np.argmin(d, axis=-1)]

    # ---- 半クロック単位の状態 ----
    def codes(self, h_abs: np.ndarray, pix: np.ndarray | None) -> np.ndarray:
        """絶対半クロック h → DAC のコード。pix は (H, width_px) のパレットの番号 (None なら映像は黒)。"""
        cfg = self.cfg
        h_abs = np.asarray(h_abs, dtype=np.int64)
        h = h_abs % self.hc_per_frame
        line, pos = h // HC_PER_LINE, h % HC_PER_LINE
        half = h // HALF
        ph = h % HALF
        kind = self._kind[half]
        sync = (
            ((kind == HalfLine.NORMAL) & (ph < cfg.hsync))
            | ((kind == HalfLine.EQ) & (ph < cfg.eq))
            | ((kind == HalfLine.BROAD) & (ph < HALF - cfg.serration))
        )
        phase = h_abs % N_PHASE
        code = np.full(h.shape, cfg.code_blank, dtype=np.int64)
        if pix is not None:
            row = self._row[line]
            ok = (row >= 0) & (pos >= cfg.pic_start) & (pos < cfg.pic_end)
            idx = np.asarray(pix)[row[ok], (pos[ok] - cfg.pic_start) // cfg.dot]
            lohi = self._palette[idx]
            high = (phase[ok] + idx % 16) % N_PHASE < 6
            code[ok] = np.where(high, lohi[:, 1], lohi[:, 0])
        has_burst = self._kind[2 * line] == HalfLine.NORMAL
        bgate = has_burst & (pos >= cfg.burst_start) & (pos < cfg.burst_start + cfg.burst_len)
        high = (phase + 6) % N_PHASE < 6
        code[bgate] = np.where(high[bgate], cfg.burst_codes[1], cfg.burst_codes[0])
        code[sync] = cfg.code_sync
        return code

    # ---- 格子の波形 ----
    def lattice(self, T: float) -> tuple[np.ndarray, np.ndarray]:
        """h = 3q + r (r = 0, 1, 2) の値が出る区間のずれ (2q からの) と区間内の位置 τ。"""
        d = self.cfg.t_pd / T
        o = 2.0 * np.arange(3) / 3.0 + d
        off = np.floor(o).astype(np.int64)
        tau = o - off
        if np.any(np.minimum(tau, 1.0 - tau) < 1e-6):
            raise ValueError("t_pd が格子の間隔の 1/3 の倍数に近く、エッジが格子点に重なります (区間内のエッジとして扱えない)")
        return off, tau

    def signals(self, n0: int, n: int, T: float, pix: np.ndarray | None = None) -> LogicSignals:
        """絶対サンプル番号 n0 から n サンプル分のロジック出力 (nd0〜) の波形。区間内のエッジは 2 つまで。"""
        off, tr = self.lattice(T)
        q = np.arange((n0 - 3 - int(off.max())) // 2, (n0 + n) // 2 + 2)
        h = (3 * q[:, None] + np.arange(3)[None, :]).ravel()
        kh = (2 * q[:, None] + off[None, :]).ravel()  # 半クロック h の値が出る区間 (h について広義単調増加)
        th = np.tile(tr, len(q))
        code = self.codes(h, pix)
        bits = ((((1 << self.cfg.dac_bits) - 1 - code)[None, :] >> np.arange(self.cfg.dac_bits)[:, None]) & 1).astype(np.uint8)
        k = np.arange(n0, n0 + n)
        last = np.searchsorted(kh, k, side="right") - 1  # 区間の終わりの値を決める半クロック
        first = np.searchsorted(kh, k, side="left")  # 区間の中の最初の半クロック
        cnt = last - first + 1
        if cnt.min() < 1 or cnt.max() > 2 or first.min() < 1:
            raise AssertionError("区間内の半クロックの数が 1〜2 でない")
        vals = bits[:, last]
        before = bits[:, first - 1]
        a = bits[:, first]
        e1 = a != before
        e2 = (cnt == 2)[None, :] & (vals != a)
        t_first, t_last = th[first][None, :], th[last][None, :]
        tau = np.where(e1, t_first, np.where(e2, t_last, 0.0))
        both = e1 & e2
        tau2 = np.where(both, t_last, 0.0)
        mid = np.where(both, a, vals)
        return LogicSignals(self.names, vals, tau, n0, tau2=tau2, mid=mid)

    def code_waveform(self, n0: int, n: int, T: float, pix: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """DAC のコードの段差の列: (時刻 [サンプル、絶対]、その時刻から後のコード)。区間 [n0, n0 + n) を覆う。試験用。"""
        off, tr = self.lattice(T)
        q = np.arange((n0 - 3 - int(off.max())) // 2, (n0 + n) // 2 + 2)
        h = (3 * q[:, None] + np.arange(3)[None, :]).ravel()
        t = (2 * q[:, None] + off[None, :] + tr[None, :]).ravel()
        return t, self.codes(h, pix)

    # ---- L0 との比較用のタイミング ----
    def video_timing(self, fsc: float | None = None) -> VideoTiming:
        """カウンタの値から作った `VideoTiming` (L0 のエンコーダ・理想受像機と比べるため)。"""
        cfg = self.cfg
        tm = self.timing
        fsc = tm.fsc if fsc is None else fsc
        fh = N_PHASE * fsc
        return dataclasses.replace(
            tm,
            fsc=fsc,
            hsync_width=cfg.hsync / fh,
            eq_width=cfg.eq / fh,
            serration_width=cfg.serration / fh,
            burst_start_cycles=cfg.burst_start / N_PHASE,
            burst_cycles=cfg.burst_len / N_PHASE,
            back_porch_end=cfg.pic_start / fh,
            front_porch=(HC_PER_LINE - cfg.pic_end) / fh,
        )

    def picture_window(self, fsc: float | None = None) -> tuple[float, float]:
        """画像を置く位置と幅 (秒、同期前縁基準)。"""
        fh = N_PHASE * (self.timing.fsc if fsc is None else fsc)
        return self.cfg.pic_start / fh, self.cfg.width_px * self.cfg.dot / fh


def palette_chart(gen: PhaseSelectGenerator) -> np.ndarray:
    """パレットの全色の図 (H, width_px): 縦に輝度 4 段、横に色相 16 (各 16 画素)。"""
    h, w = gen.timing.height, gen.cfg.width_px
    lum = np.minimum(np.arange(h) * 4 // h, 3)
    hue = np.minimum(np.arange(w) * 16 // w, 15)
    return 16 * lum[:, None] + hue[None, :]
