"""fc85 (仮想のゲーム機) の映像回路: 6fsc の主クロックのデジタル部 + Ref-3 (エンコーダ IC 型) のアナログ部 (PLAN §6.3)。

fc85 の側の仕様 (fc85 のセッションからの依頼。[P] は fc85 の仮の決めごと):
- 主クロック 6fsc (21.477 MHz)。ドット = ÷4 (1.5 fsc)、副搬送波 = ÷3 → ÷2 の方形波 (デューティ 50 %) [P]。
- 1 ライン 342 ドット = 1368 主クロック = 228 fsc、262 ライン、ノンインタレース (59.92 Hz)。1 フレーム = 358,416 主クロック
  = 59,736 fsc なので、副搬送波の相はラインごと・フレームごとに同じ。
- 複合同期 = HSYNC XOR VSYNC [P]。HSYNC はドット 0〜25 (4.84 µs)、VSYNC はライン 0〜2 (等化パルス・切り込みはない)。
  VSYNC の 3 ラインは極性が反転し、同期はドット 26 から次のラインのドット 0 まで (ライン 2 のドット 26 からはライン 3 の HSYNC
  とつながる)。
- 画素: 4 ビットの RGB の DAC。ラスタ全体 (262 × 342) のコード (x は HSYNC の始まりからのドット、y は VSYNC の始まりからの
  ライン)。fc85 はそのときの表示 (ACRTC の DISP の範囲。既定の表示はドット 64〜319、ライン 43〜234) の外を 0 にして渡し、
  ソフトが表示の位置と幅を変えられる。DAC は HSYNC (ドット 0〜25) か VSYNC (ライン 0〜2) の間だけ 0 とし (fc85 の配列でも
  必ず 0)、ほかはコードを読む (本番のランタイムは処理の区切りを VSYNC のラインに置き、区切りに画素がない前提を保つ)。
- エンコーダ (BA7230LS) は Ref-3 の回路と定数で代用する。BFP・PCP は Ref-3 のワンショット (複合同期の後縁から) [P]。

格子 (8fsc) との関係:
- 主クロック m の時刻は 4m/3 + 2 サンプル。副搬送波の立ち上がりは m ≡ 0 (mod 6) で、サンプル 8j + 2 (原点を 2 サンプルずらして
  Ref-1 のジョンソンカウンタの qa と同じ相にした。変調器の表を Ref-3 と共用する)。
- ドット 0 (ライン 0) は m = K (`dot_phase`)。通しのドット d の出力は時刻 (6 + 4K + 16d)/3 サンプル + t_pd に変わる。区間内の
  位置は (K + d) mod 3 で決まる 3 通り (ラインのドット数が 3 の倍数なので、ラインの中の位置 x で (K + x) mod 3)。
- K と K + 6 は同じ (副搬送波の 1 周期 = 主クロック 6 つずれるだけ)。K は 0〜5 に直す。
- 出力はすべてレジスタの出力で、クロックから t_pd 遅れる (XOR のゲートの遅れは入れない)。1 区間にエッジは信号ごとに 1 つまで
  (ドットは 16/3 サンプル、副搬送波のエッジは 4 サンプルごと)。

`VideoTiming` (L0・理想受像機・受像機の較正用) の時刻の原点は、ライン 0 のドット 0 の出力の変わる時刻 (サンプル 2 + 4K/3 + t_pd/T)。
L0 と比べるときは、このずれも回路の遅れとして同期でそろえる (`ref1_sim.evaluate_frame`)。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..timing import FSC_NTSC, HalfLine, VideoTiming, ntsc_240p
from .digital import DigitalConfig, LogicSignals, TimingGenerator
from .ref1_sim import LineLevels
from .ref3 import Ref3, Ref3Params
from .ref3_sim import FRONT, Ref3Model

ORIGIN3 = 6  # 主クロック 0 の時刻 [サンプルの 1/3] (= 2 サンプル)
DOT3 = 16  # ドット 1 つ [サンプルの 1/3] (主クロック 4 つ × 4/3)


@dataclass(frozen=True)
class Fc85Config:
    dot_phase: int = 0  # K: ドット 0 (ライン 0) の主クロックの番号 (副搬送波の立ち上がり = 0)。0〜11 (6 以上は 6 を引く)
    dots_per_line: int = 342
    lines: int = 262
    hsync: int = 26  # HSYNC のドット数 (ドット 0〜25)
    vsync: int = 3  # VSYNC のライン数 (ライン 0〜2)
    pic_x: tuple[int, int] = (64, 320)  # 既定の表示のドット [開始, 終わり) (`quantize`、L0・受像機のタイミング)
    pic_y: tuple[int, int] = (43, 235)  # 既定の表示のライン [開始, 終わり)
    dac_bits: int = 4
    t_pd: float = 12e-9  # クロック → 出力の遅延
    rev: str = "fc85-v3"  # 論理信号の式を変えたら上げる (フレームのキャッシュのキーに入る)

    def __post_init__(self) -> None:
        if not 0 <= self.dot_phase < 12:
            raise ValueError("dot_phase は 0〜11 (主クロック)")
        object.__setattr__(self, "dot_phase", self.dot_phase % 6)
        if self.dots_per_line % 3:
            raise ValueError("1 ラインのドット数は 3 の倍数 (1 ラインのサンプル数と副搬送波の周期の数が整数)")

    @property
    def width_px(self) -> int:
        return self.pic_x[1] - self.pic_x[0]

    @property
    def height(self) -> int:
        return self.pic_y[1] - self.pic_y[0]


class Fc85Generator:
    """fc85 の映像チップのロジック出力 (複合同期、副搬送波 qa・nqa、画素のビット)。`TimingGenerator` と同じ形で使う。

    bf: IC のワンショットの (遅れ, 幅) [s]。L0 のバーストの位置 (`video_timing`) にだけ使う。
    """

    def __init__(self, config: Fc85Config | None = None, bf: tuple[float, float] = (0.0, 0.0)):
        self.cfg = config or Fc85Config()
        c = self.cfg
        self.dots_per_frame = c.dots_per_line * c.lines
        self.samples_per_line = c.dots_per_line * DOT3 // 3
        self.samples_per_frame = self.samples_per_line * c.lines
        line, x = np.divmod(np.arange(self.dots_per_frame), c.dots_per_line)
        self.sync_dots = (x < c.hsync) ^ (line < c.vsync)  # フレームのドットごとの複合同期 (正論理)
        self.dac_on = (x >= c.hsync) & (line >= c.vsync)  # DAC がコードを読むドット (HSYNC・VSYNC の間は 0)
        if self.sync_dots[0] and self.sync_dots[-1]:
            raise ValueError("同期がフレームの境目をまたぐ設定には対応していない")
        self.bf = bf
        self.timing = self.video_timing()

    # ---- 名前 ----
    @property
    def pixel_names(self) -> list[str]:
        return [f"{ch}{i}" for ch in "rgb" for i in range(self.cfg.dac_bits)]

    @property
    def names(self) -> list[str]:
        return ["sync", "qa", "nqa"] + self.pixel_names

    # ---- 画像 → コード ----
    def quantize(self, image: np.ndarray) -> np.ndarray:
        """表示の範囲の (H, W, 3) の 0〜1 の画像 → ラスタ全体のコード (ライン数, 1 ラインのドット数, 3)。表示の外は 0。
        幅が違えば最近傍で合わせる。"""
        c = self.cfg
        img = np.clip(np.asarray(image, dtype=float), 0.0, 1.0)
        if img.shape[0] != c.height:
            raise ValueError(f"画像の高さ {img.shape[0]} が表示のライン数 {c.height} と違います")
        w = c.width_px
        if img.shape[1] != w:
            img = img[:, (np.arange(w) * img.shape[1]) // w]
        codes = np.zeros((c.lines, c.dots_per_line, 3), dtype=np.int64)
        codes[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]] = np.rint(img * ((1 << c.dac_bits) - 1))
        return codes

    def code_image(self, codes: np.ndarray) -> np.ndarray:
        """コード → 理想 DAC の値 (0〜1)。ラスタ全体なら表示の範囲を切り出す (L0 との比較用)。"""
        c = self.cfg
        codes = np.asarray(codes)
        if codes.shape[:2] == (c.lines, c.dots_per_line):
            codes = codes[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]]
        return codes / ((1 << c.dac_bits) - 1)

    # ---- エッジの位置 ----
    def _edge(self, d: np.ndarray, T: float, extra: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """通しのドット d の出力が変わる (+ extra サンプル) 区間と区間内の位置。位置は類 (K + d) mod 3 ごとに同じ浮動小数点の値。"""
        e3 = ORIGIN3 + 4 * self.cfg.dot_phase + DOT3 * np.asarray(d, dtype=np.int64)
        q, r = np.divmod(e3, 3)
        f = r / 3 + (self.cfg.t_pd / T + extra)
        fl = np.floor(f)
        return q + fl.astype(np.int64), f - fl

    # ドットのエッジ (同期・画素) の区間と位置は、サンプル番号 mod 16 (= ドット 3 つ) で決まる (本番のランタイムの相)
    edge_period = DOT3

    @property
    def block_start(self) -> int:
        """本番のランタイムの処理の区切り (絶対サンプル番号、LATENCY を足す前)。ライン 1 の中ほど (VSYNC の同期の間で、DAC は 0、
        bf のエッジもない。線形ブロック a の窓は区切りに画素がないことを前提にする)。"""
        return self.samples_per_line + self.samples_per_line // 2

    def edge_taus(self, k0: int, T: float) -> np.ndarray:
        """処理の先頭 k0 からの相 q (0〜15) の区間にドットのエッジがあれば、その区間内の位置 (なければ 0)。"""
        self._check_grid(T)
        P = self.edge_period
        out = np.zeros(P)
        d0 = int(self._dot_at(np.array([k0]), T)[0])
        kd, td = self._edge(np.arange(d0, d0 + 7), T)
        for k, t in zip(kd, td):
            q = int(k - k0) % P
            if out[q] and out[q] != t:
                raise AssertionError("ドットのエッジの位置が相で決まりません")
            out[q] = t
        if np.count_nonzero(out) != 3:
            raise AssertionError("16 サンプルにドットのエッジが 3 つではありません")
        return out

    # ---- モード L (`ref1_light.PixelLayout`) ----
    @property
    def light_start(self) -> int:
        """モード L のフレームの先頭 (絶対サンプル番号)。VSYNC の中 (ライン 1 の中ほど) に置き、画素の応答 (100 サンプルほど) が
        フレームの境目をまたがないようにする (最後の画素から 1.5 ライン、最初の画素まで 1.5 ライン)。"""
        return self.block_start

    def light_reference(self) -> np.ndarray:
        """モード L の線形化の基準の絵 (ラスタ): 既定の表示 (`pic_x`・`pic_y`) は灰色 (コード 2^{B−1})、外は黒。
        表示の外は fc85 が 0 にして渡すので、そのままなら基準と同じで誤差が出ない。クランプの期間 (ドット 29〜42) も黒にして、
        基準の周期定常を出力段の表の範囲に収める。"""
        c = self.cfg
        codes = np.zeros((c.lines, c.dots_per_line, 3), dtype=np.int64)
        codes[c.pic_y[0] : c.pic_y[1], c.pic_x[0] : c.pic_x[1]] = 1 << (c.dac_bits - 1)
        return codes

    def light_layout(self, T: float, a0: int, n: int):
        """モード L の画素の並び (`PixelLayout`): 3 ドット (16 サンプル) の組。行はライン 3〜261、組はドット 24 から
        (ドット 24・25 は HSYNC で DAC が 0。組の先頭がラインの先頭から 3 の倍数のドットなので、組の中の位置 g のエッジの
        区間内の位置と、組の先頭の副搬送波の位相がどの組も同じ)。サンプルはフレームの中 (絶対 a0 + i)。"""
        from .ref1_light import PixelLayout

        c = self.cfg
        if c.dots_per_line % 3 or n != self.samples_per_frame:
            raise NotImplementedError("1 ラインのドット数が 3 の倍数、1 フレームの処理だけ")
        x0 = c.hsync - c.hsync % 3
        d0 = c.vsync * c.dots_per_line + x0  # 組 (0, 0) の最初のドット (ライン 3、ドット 24)
        ke, _ = self._edge(d0 + np.arange(3), T)
        lay = PixelLayout(
            s0=int(ke[0]) - int(a0), spl=self.samples_per_line, dot=DOT3, width=(c.dots_per_line - x0) // 3,
            height=c.lines - c.vsync, raster=(c.lines, c.dots_per_line), ps=c.dots_per_line, grp=3,
            offs=tuple(int(v) for v in ke - ke[0]), nph=1, pb=d0, xm=c.hsync - x0,
            rect=(c.pic_y[0] - c.vsync, c.pic_y[1] - c.vsync, c.pic_x[0] - x0, c.pic_x[1] - x0),
        )  # fmt: skip
        if lay.s0 < 0 or (int(a0) + lay.s0) % 8 != (int(a0) + lay.s0 + lay.spl + lay.dot) % 8:
            raise NotImplementedError("組の先頭がフレームの前にあるか、組の位相がそろわない")
        return lay

    def light_sample_pixels(self, T: float, a0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """フレームの中のサンプル (区間の終わり) で出ている画素の入力の番号 (ラスタのドットの番号、DAC が 0 なら −1) と、
        その画素の基準が灰色 (既定の表示の中) か。"""
        c = self.cfg
        fd = np.mod(self._dot_at(np.arange(a0, a0 + n), T), self.dots_per_frame)
        line, x = np.divmod(fd, c.dots_per_line)
        on = self.dac_on[fd]
        pin = on & (line >= c.pic_y[0]) & (line < c.pic_y[1]) & (x >= c.pic_x[0]) & (x < c.pic_x[1])
        return np.where(on, fd, -1).astype(np.int64), pin

    def pixel_taus(self, T: float) -> list[float]:
        """ドットのエッジの区間内の位置 (類 (K + d) mod 3 = 0, 1, 2 の順ではなく、e3 mod 3 = 0, 1, 2 の順)。"""
        f = np.arange(3) / 3 + self.cfg.t_pd / T
        return [float(t) for t in f - np.floor(f)]

    def _check_grid(self, T: float) -> None:
        d = self.cfg.t_pd / T
        for t in self.pixel_taus(T) + [d - np.floor(d)]:
            if t < 1e-6 or t > 1 - 1e-6:
                raise ValueError("ロジックのエッジが格子点に乗る (t_pd を変える)")

    def _dot_at(self, k: np.ndarray, T: float) -> np.ndarray:
        """区間 k の終わりに出ているドット (区間 k の中で変わるなら変わった後)。"""
        k = np.asarray(k, dtype=np.int64)
        x = 3 * (k + 1 - self.cfg.t_pd / T) - ORIGIN3 - 4 * self.cfg.dot_phase
        d = np.floor(x / DOT3).astype(np.int64)
        for _ in range(2):  # 丸めの直し (区間が k 以下の最後のドット)
            d = np.where(self._edge(d + 1, T)[0] <= k, d + 1, d)
            d = np.where(self._edge(d, T)[0] > k, d - 1, d)
        return d

    def _dot_values(self, d: np.ndarray, codes: np.ndarray | None) -> np.ndarray:
        """通しのドット d → [sync, 画素のビット…] (m, len(d))。"""
        c = self.cfg
        fd = np.mod(d, self.dots_per_frame)
        rows = [self.sync_dots[fd]]
        pix = np.zeros((len(fd), 3), dtype=np.int64)
        if codes is not None:
            codes = np.asarray(codes)
            if codes.shape != (c.lines, c.dots_per_line, 3):
                raise ValueError(f"コードはラスタ全体 ({c.lines}, {c.dots_per_line}, 3)")
            on = self.dac_on[fd]  # HSYNC か VSYNC の間は 0
            line, x = np.divmod(fd[on], c.dots_per_line)
            pix[on] = codes[line, x]
        for ch in range(3):
            for i in range(c.dac_bits):
                rows.append((pix[:, ch] >> i) & 1)
        return np.array(rows, dtype=np.uint8)

    def _fsc(self, k: np.ndarray, T: float) -> tuple[np.ndarray, np.ndarray]:
        """区間 k の終わりの qa と区間内のエッジの位置。÷3 → ÷2 の出力は主クロック 3 つ (4 サンプル) ごとに変わる:
        区間 4i + 2 + ⌊δ⌋ の位置 frac(δ) (δ = t_pd/T)。i が偶数 (m ≡ 0 mod 6) で立ち上がる。"""
        dl = self.cfg.t_pd / T
        o = 2 + int(np.floor(dl))
        i = np.floor_divide(k - o, 4)
        qa = i % 2 == 0
        return qa, np.where((k - o) % 4 == 0, dl - np.floor(dl), 0.0)

    # ---- 格子の波形 ----
    def signals(self, n0: int, n: int, T: float, codes: np.ndarray | None = None) -> LogicSignals:
        """絶対サンプル番号 n0 から n サンプル分の波形。codes はラスタ全体のコード (None なら画素は 0)。"""
        self._check_grid(T)
        k = np.arange(n0, n0 + n, dtype=np.int64)
        d, dp = self._dot_at(k, T), self._dot_at(k - 1, T)
        kd, td = self._edge(d, T)
        va, vb = self._dot_values(d, codes), self._dot_values(dp, codes)
        tau_dot = np.where((va != vb) & (kd == k)[None, :], td[None, :], 0.0)
        qa, tq = self._fsc(k, T)
        vals = np.vstack([va[:1], qa[None], ~qa[None], va[1:]]).astype(np.uint8)
        tau = np.vstack([tau_dot[:1], tq[None], tq[None], tau_dot[1:]])
        return LogicSignals(self.names, vals, tau, n0)

    # ---- L0・受像機のためのタイミング ----
    def dot_time(self, fsc: float | None = None) -> float:
        """ドット 1 つの時間 [s] (= 2/(3 fsc))。"""
        return 2.0 / (3.0 * (FSC_NTSC if fsc is None else fsc))

    def video_timing(self, fsc: float | None = None) -> VideoTiming:
        """L0 のエンコーダ・理想受像機・受像機の較正に使う `VideoTiming` (同期は XOR の複合同期そのもの)。"""
        c = self.cfg
        fsc = FSC_NTSC if fsc is None else fsc
        dot = self.dot_time(fsc)
        hl = []
        for line in range(c.lines):  # VSYNC のラインはバーストなし (L0 用。実際の回路は後縁があればワンショットが出る)
            hl += [HalfLine.BROAD, HalfLine.BROAD] if line < c.vsync else [HalfLine.NORMAL, HalfLine.PLAIN]
        ds = np.diff(np.concatenate([[0], self.sync_dots.astype(np.int8), [0]]))
        pulses = tuple((float(a * dot), float(b * dot)) for a, b in zip(np.nonzero(ds == 1)[0], np.nonzero(ds == -1)[0]))
        t_d, t_w = self.bf
        return VideoTiming(
            name="fc85 240p",
            lines_per_frame=c.lines,
            half_lines=tuple(hl),
            active_lines=tuple(range(*c.pic_y)),
            samples_per_cycle=8,
            cycles_per_line=Fraction(2 * c.dots_per_line, 3),
            fsc=fsc,
            hsync_width=c.hsync * dot,
            burst_start_cycles=(c.hsync * dot + t_d) * fsc,
            burst_cycles=t_w * fsc,
            back_porch_end=c.pic_x[0] * dot,
            front_porch=(c.dots_per_line - c.pic_x[1]) * dot,
            pulses=pulses,
        )

    def picture_window(self, fsc: float | None = None) -> tuple[float, float]:
        """画像を置く位置と幅 (秒、ドット 0 の出力の変わる時刻から)。"""
        dot = self.dot_time(fsc)
        return self.cfg.pic_x[0] * dot, self.cfg.width_px * dot

    def receiver_config(self, fsc: float | None = None, width: int = 640, window=((22, 342), (19, 259)), **kw):
        """受像機の表示の窓をドット [x0, x1)・ライン [y0, y1) に合わせた設定 (工場での調整に当たる)。

        既定は fc85 の窓 (ドット 22〜341、ライン 19〜258)。表示の列 i はドット x0 + i (x1 − x0)/width、行はライン y0 から
        (240p は 1 ラインを 2 行に描く)。受像機の H の自走と表示の縦横の振幅は fc85 のライン周波数 (fsc / 228) に合わせる
        (規格の 227.5 fsc のままだと、行が 1 ラインで 0.22 % ずれてフィールドの途中で偶奇が入れ替わる)。
        """
        from ..receiver import ReceiverConfig

        (x0, x1), (y0, y1) = window
        vt = dataclasses.replace(self.video_timing(fsc), active_lines=tuple(range(y0, y1)))
        dot = self.dot_time(fsc)
        kw.setdefault("f_h", vt.fs / vt.samples_per_line)
        return ReceiverConfig.for_timing(vt, width=width, picture=(x0 * dot, (x1 - x0) * dot), **kw)


class Fc85OneShot:
    """IC のワンショット (BFP・PCP): 複合同期の後縁から t_d 後に立ち上がり、幅 t_w (Ref-3 の `OneShot` と同じ回路)。

    後縁は通常のライン (3〜261) はドット 26、VSYNC の 2・3 本目 (ライン 1、2) はドット 0 (XOR で同期がドット 26 から次のラインの
    ドット 0 まで続くため)。ライン 0 には後縁がない。区間内の位置は後縁のドットの類で決まり、入り・出がそれぞれ 2 通り。
    """

    def __init__(self, gen: Fc85Generator, T: float, t_delay: float, t_width: float):
        self.gen, self.T = gen, T
        s = gen.sync_dots
        self.trig = np.nonzero(s[np.arange(gen.dots_per_frame) - 1] & ~s)[0]  # 同期が終わった最初のドット (フレームの中)
        self.da, self.db = t_delay / T, (t_delay + t_width) / T
        _, ta = gen._edge(self.trig, T, self.da)
        _, tb = gen._edge(self.trig, T, self.db)
        self.taus_a = sorted({float(t) for t in ta})
        self.taus_b = sorted({float(t) for t in tb})
        for t in self.taus_a + self.taus_b:
            if t < 1e-6 or t > 1 - 1e-6:
                raise ValueError("ワンショットのエッジが格子点に乗る")
        gap = np.diff(np.concatenate([self.trig, self.trig[:1] + gen.dots_per_frame])).min() * DOT3 / 3
        if self.db + 1 >= gap or self.db - self.da < 1:
            raise ValueError("ワンショットのパルスが次の同期の後縁と重なるか、幅が 1 区間に満たない")

    def values(self, n0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """サンプル [n0, n0 + n) の bf の値 (エッジの後) と区間内のエッジの位置。"""
        g = self.gen
        spf = g.samples_per_frame
        f0 = (n0 - int(np.ceil(self.db)) - 64) // spf - 1
        f1 = (n0 + n) // spf + 1
        d = (np.arange(f0, f1 + 1, dtype=np.int64)[:, None] * g.dots_per_frame + self.trig[None, :]).ravel()
        ka, ta = g._edge(d, self.T, self.da)
        kb, tb = g._edge(d, self.T, self.db)
        sel = (kb >= n0) & (ka < n0 + n)
        vals = np.zeros(n, dtype=np.uint8)
        tau = np.zeros(n)
        for s, sa, e, sb in zip(ka[sel], ta[sel], kb[sel], tb[sel]):
            lo, hi = max(s, n0), min(e, n0 + n)
            if lo < hi:
                vals[lo - n0 : hi - n0] = 1
            if n0 <= s < n0 + n:
                tau[s - n0] = sa
            if n0 <= e < n0 + n:
                tau[e - n0] = sb
        return vals, tau


class Fc85Model(Ref3Model):
    """fc85 のタイミングの Ref-3 (回路と定数は Ref-3 と同じ。デジタル部・ワンショット・クランプのエッジの位置だけが違う)。

    変調器の表は Ref-3 と共用する (キャリアの相と位置が同じ)。出力段の表は区間を fc85 のラスタで作る。
    """

    def __init__(self, T: float, config: Fc85Config | None = None, params: Ref3Params | None = None, **kw):
        ref = Ref3(params)
        self._car = None
        gen = Fc85Generator(config, bf=(ref.t_bf_delay, ref.t_bf_width))
        super().__init__(None, T, params, gen=gen, **kw)

    def _one_shot(self):
        return Fc85OneShot(self.gen, self.T, self.ref.t_bf_delay, self.ref.t_bf_width)

    def _clamp_taus(self) -> tuple:
        return self.gen.pixel_taus(self.T), self.osh.taus_a, self.osh.taus_b

    def carrier(self) -> LogicSignals:
        """Ref-1 のデジタル部のサンプル 8〜15 (変調器の表のキーを Ref-3 とそろえる)。fc85 の qa・nqa と同じことを確かめる。"""
        if self._car is None:
            ref1 = TimingGenerator(ntsc_240p(), DigitalConfig(dac_bits=self.gen.cfg.dac_bits, t_pd=self.gen.cfg.t_pd))
            car = ref1.signals(8, 8, self.T)
            own = self.gen.signals(8, 8, self.T)
            for nm in ("qa", "nqa"):
                if not (np.array_equal(car[nm], own[nm]) and np.array_equal(car.tau[car.index(nm)], own.tau[own.index(nm)])):
                    raise AssertionError("fc85 の副搬送波が Ref-1 のキャリアと違う")
            self._car = car
        return self._car

    def _probe_section(self) -> tuple[int, int, np.ndarray]:
        from ..patterns import color_bars

        c = self.gen.cfg
        codes = self.gen.quantize(color_bars(c.width_px, c.height, 1.0))
        codes[c.pic_y[0] + 1 : c.pic_y[1] : 2, c.pic_x[0] : c.pic_x[1]] = (1 << c.dac_bits) - 1
        line = c.pic_y[0] + 2 * (c.height // 4)
        spl = self.gen.samples_per_line
        return line * spl - FRONT, 2 * spl + 2 * FRONT, codes

    def dot0(self) -> float:
        """ライン 0 のドット 0 の出力が変わる時刻 [サンプル] (ラインの先頭のサンプルから)。"""
        return (ORIGIN3 + 4 * self.gen.cfg.dot_phase) / 3 + self.gen.cfg.t_pd / self.T


def measure_levels(model: Fc85Model, line: int | None = None, method: str = "newton") -> LineLevels:
    """黒のライン (同期、バースト、ブランキング) と白のライン (表示の範囲) を続けて流し、出力のレベルを測る (Ref-1 と同じ量)。"""
    gen = model.gen
    c = gen.cfg
    spl = gen.samples_per_line
    line = c.pic_y[0] + 2 * (c.height // 4) if line is None else line
    codes = np.zeros((c.lines, c.dots_per_line, 3), dtype=np.int64)
    codes[line + 1, c.pic_x[0] : c.pic_x[1]] = (1 << c.dac_bits) - 1
    pre = 40
    n0 = line * spl - pre
    r = model.simulate(n0, 2 * spl + pre, codes, method=method)
    y = r.y
    a = pre + model.dot0()  # 黒のラインのドット 0
    dot = DOT3 / 3

    def at(x: float) -> int:
        return int(round(a + x))

    pic = slice(at(c.pic_x[0] * dot) + 40, at(c.pic_x[1] * dot) - 40)
    blank = float(y[pic].mean())
    white = float(y[pic.start + spl : pic.stop + spl].mean()) - blank
    sync = float(y[at(20) : at(c.hsync * dot) - 20].mean()) - blank
    b0 = at(c.hsync * dot + model.osh.da)
    k = np.arange(b0 + 24, b0 + 48)  # バーストの中央 3 周期
    th = 2 * np.pi * (k + n0) / 8
    A = np.stack([np.ones_like(th), np.sin(th), np.cos(th)], axis=1)
    c0, cu, cv = np.linalg.lstsq(A, y[k], rcond=None)[0]
    return LineLevels(white, sync, 2 * float(np.hypot(cu, cv)), float(np.degrees(np.arctan2(cv, cu)) % 360), blank)
