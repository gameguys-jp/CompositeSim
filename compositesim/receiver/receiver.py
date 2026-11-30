"""受像機 (Phase 5): コンポジット信号 → 表示 (ラスタ) の Y/U/V・RGB。

生成側の格子 (fs) で入力を受け取り、受像機自身の発振器 (H 発振、V 発振、VCXO) で同期をとる。
受像機の時間の基準は生成側と独立 (非同期) で、その揺らぎがグリッチの源になる。

構成 (PLAN §4.1 の三段構成):
1. 速いパス 1 (サンプル単位、線形): 入力の結合、同期の低域通過、色の路 (BPF、くし形なら 1H 遅延との差。バーストの比較用)。
   回路を FOH で厳密に離散化し、入力に直線補間の補償 (`COMP_LATENCY` サンプル遅れる) をかける。
   同期分離 (先端の保持 + ヒステリシスつきの比較器) もここ。
2. 遅いパス (ライン単位、逐次): H-AFC、V 積分と V 発振、キードクランプ、バースト PLL、ACC、キラー。
   1 ラインに 1 回、小さな状態を更新するだけ (CPU で軽い)。
3. 速いパス 2 (サンプル単位): 結合の後の信号にクランプの補正を足し、Y/C 分離 (トラップ + 遅延線 / くし形)、
   VCXO で同期検波、復調の低域通過、走査の時刻でラスタへ標本化。

時刻は受像機の内部のサンプル番号 (小数)。内部の番号 k は入力のサンプル k − `COMP_LATENCY` に当たる。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from ..circuit.library import chroma_bpf, luma_trap, rc_lowpass, rx_demod_lpf, rx_input, y_delay_line
from ..circuit.mna import StateSpace, compile_circuit
from ..color import yuv_to_rgb
from ..encoder_ideal import picture_window
from ..timing import FSC_NTSC, VOLTS_PER_IRE, VideoTiming
from .chroma import BurstPll, CarrierTrack, ChromaLine
from .filters import COMP_LATENCY, Delay, Fir, FohFilter, FracDelay, foh_compensator
from .sync import HAfc, SyncSeparator, VIntegrator, VOscillator

F_H_NOMINAL = 2 * FSC_NTSC / 455


@dataclass(frozen=True)
class ReceiverConfig:
    # ---- 入力 ----
    c_in: float = 10e-6  # 入力の結合容量
    r_in: float = 10e3  # バイアス抵抗 (時定数 c_in·r_in)
    dc_init: float = 0.0  # 結合容量の初期の充電 (V)。入力の平均を入れると、最初から定常に近い状態で始まる
    clamp: bool = True  # キードクランプ (バックポーチ)
    clamp_gain: float = 0.3  # 1 ラインで戻す割合
    clamp_window: tuple[float, float] = (8.1e-6, 8.8e-6)  # 同期前縁 (受像機の推定) からの秒
    # ---- Y/C 分離 ----
    yc: str = "trap"  # "trap" (輝度はトラップ、色は BPF) | "comb" (1H くし形 + BPF、輝度 = 遅延 − 色)
    chroma_bw: float = 1.6e6  # 色の BPF の帯域
    trap_q: float = 2.0
    comb_delay: float = 455 / (2 * FSC_NTSC)  # 1H 遅延線 (秒、規格の 1 ライン)
    # ---- 同期分離 ----
    sync_fc: float = 500e3  # 同期の路の低域通過
    sync_tip_tau: float = 2e-3  # 同期先端の保持の放電の時定数
    sync_slice: float = 0.10  # 先端からの切る電圧 (V)
    sync_hyst: float = 0.02  # 比較器のヒステリシス (V)
    sync_width: float = 4.7e-6  # 標準の同期パルスの幅 (H-AFC の換算と表示の位置の基準)
    # ---- H-AFC ----
    f_h: float = F_H_NOMINAL
    h_hold: float = 0.0  # H 発振の自走の周波数のずれ (比)
    afc_fn: float = 400.0  # ループの固有周波数 (Hz)
    afc_zeta: float = 0.7
    afc_gate: float = 4e-6  # のこぎり波の急な部分の半幅 (秒)
    afc_range: float = 0.03  # H 発振の可変範囲 (比)
    afc_vgate: bool = True  # 垂直帰線の間 (幅の違う同期パルス: 等化パルス、切り込みのある垂直同期) は比較を止める
    afc_vgate_width: tuple[float, float] = (0.7, 1.4)  # 通常の水平同期とみなすパルス幅 (sync_width に対する比)
    # ---- V ----
    v_free: float = 55.0  # V 発振の自走の周波数 (Hz)
    v_window: float = 0.8  # トリガを受け付ける位相
    v_tau: float = 40e-6  # V 積分の時定数
    v_thr: float = 0.5
    v_rearm: float = 0.3
    # ---- 色 ----
    f_sc: float = FSC_NTSC  # VCXO の公称周波数
    xtal_ppm: float = 0.0  # VCXO の水晶の偏差
    apc_fn: float = 200.0
    apc_zeta: float = 0.8
    apc_kdc: float = 2000.0  # 直流のループ利得 (Hz/rad)。周波数のずれ δ で定常の位相誤差 δ / K_dc
    apc_range: float = 500.0  # VCXO の可変範囲 (Hz)
    burst_gate: tuple[float, float] = (5.6e-6, 7.6e-6)  # 同期前縁からの秒
    burst_ire: float = 20.0  # バーストの片振幅の目標 (IRE、ACC の基準)
    acc: bool = True
    acc_rate: float = 0.05  # ラインごとに log 利得をこの割合だけ目標へ寄せる (時定数 20 ライン)
    acc_min: float = 0.2  # バーストがこれ (目標に対する比) より小さいラインでは ACC を更新しない
    acc_range: tuple[float, float] = (0.25, 4.0)
    killer: bool = True
    kill_rate: float = 0.02
    kill_on: float = 0.5
    kill_off: float = 0.3
    demod_bw: float = 1.0e6
    hue_deg: float = 0.0
    saturation: float = 1.0
    # ---- 輝度 ----
    contrast: float = 1.0
    brightness: float = 0.0  # IRE
    # ---- 表示 ----
    width: int = 640
    h_start: float = 9.4e-6  # 表示の左端 (同期前縁からの秒)
    h_width: float = 52.6e-6
    v_top: float = 17.4  # 表示の上端 (V の帰線からのライン数)
    height: int = 240  # 表示のライン数 (行の位置は半ライン単位の 2·height の格子)
    # ---- 初期状態 (電源投入時) ----
    h_phase0: float = 0.5  # H 発振の初期位相 (ラインの比)
    v_phase0: float = 0.0  # V 発振の初期位相
    sc_phase0: float = 0.0  # VCXO の初期位相 (rad)

    @classmethod
    def for_timing(cls, timing: VideoTiming, width: int = 640, picture: tuple[float, float] | None = None,
                   **kw) -> ReceiverConfig:  # fmt: skip
        """表示の窓 (左右・上下の位置と幅) を、`timing` の映像の窓に合わせた設定 (工場での調整に当たる)。

        picture: 横の窓 (同期前縁からの開始 [s], 幅 [s])。None なら L0 の映像期間 (`picture_window`)。
        """
        ps, pw = picture if picture is not None else picture_window(timing, None, None)
        interlaced = timing.lines_per_frame % 2 == 1
        height = timing.height // 2 if interlaced else timing.height  # 1 フィールドの表示のライン数
        base = cls(width=width, h_start=ps, h_width=pw, height=height, **kw)
        return dataclasses.replace(base, v_top=default_v_top(timing, base))


def default_v_top(timing: VideoTiming, cfg: ReceiverConfig) -> float:
    """第 1 フィールドの最初の映像のラインが表示の上端に来る `v_top` (V トリガの時刻を理想の同期から求める)。"""
    fs = timing.fs
    pulses = timing.sync_pulses()
    t = np.array([[a * fs, b * fs] for a, b in pulses]).reshape(-1)
    lv = np.tile([1, 0], len(pulses)).astype(np.int8)
    edges = _EdgeList(t, lv)
    vi = VIntegrator(cfg.v_tau * fs, cfg.v_thr, cfg.v_rearm)
    cross = vi.advance(timing.samples_per_frame / 2, edges)
    if not cross:
        raise ValueError("理想の同期で V トリガがかかりません")
    p_nom = fs / cfg.f_h
    first = timing.active_lines[0]
    return first + 0.5 * cfg.sync_width * fs / p_nom - cross[0] / p_nom


class _EdgeList:
    """エッジの列 (`VIntegrator` の入力用)。"""

    def __init__(self, t: np.ndarray, lvl: np.ndarray):
        self.edge_times, self.edge_levels = t, lvl

    def level_at(self, t: float) -> int:
        i = int(np.searchsorted(self.edge_times, t, side="right")) - 1
        return int(self.edge_levels[i]) if i >= 0 else 0


def _scaled(ss: StateSpace, k: float) -> StateSpace:
    return StateSpace(ss.A, ss.B, k * ss.C, k * ss.D, list(ss.input_names), list(ss.output_names), ss.u_dc)


def _line_ss(delay: float, sections: int) -> StateSpace:
    """輝度遅延線 (両終端で半分になる分を 2 倍して、低域の利得 1)。"""
    return _scaled(compile_circuit(y_delay_line(delay, sections, 1e3)), 2.0)


def _match_line_phase(d0: float, sections: int, ss_ref: StateSpace, f: float) -> float:
    """遅延線の長さ (段の L・C を決める設計の遅延) を、周波数 f での位相が ss_ref とそろうように選ぶ (d0 にいちばん近い根)。

    位相の差 φ(d) は d に対しほぼ傾き −2πf で減るので、d0 + φ(d0)/2πf から割線法で解く。
    """
    h_ref = complex(ss_ref.freq_response(np.array([f]))[0, 0, 0])

    def phi(d):
        return float(np.angle(complex(_line_ss(d, sections).freq_response(np.array([f]))[0, 0, 0]) / h_ref))

    d_a, p_a = d0, phi(d0)
    d_b = d0 + p_a / (2 * np.pi * f)
    p_b = phi(d_b)
    for _ in range(30):
        if abs(p_b) < 1e-12 or p_b == p_a:
            break
        d_a, d_b, p_a = d_b, d_b - p_b * (d_b - d_a) / (p_b - p_a), p_b
        p_b = phi(d_b)
    if abs(p_b) > 1e-9 or abs(d_b - d0) > 0.75 / f:
        raise RuntimeError(f"遅延線の位相を合わせられません (d = {d_b * 1e9:.1f} ns、残り {p_b:.2e} rad)")
    return d_b


def _cubic_weights(t: np.ndarray) -> np.ndarray:
    """3 次畳み込み補間 (Keys、a = −0.5) の重み。点 i−1, i, i+1, i+2。"""
    a = -0.5
    t2, t3 = t * t, t * t * t
    return np.stack(
        [
            a * t3 - 2 * a * t2 + a * t,
            (a + 2) * t3 - (a + 3) * t2 + 1,
            -(a + 2) * t3 + (2 * a + 3) * t2 - a * t,
            -a * t3 + a * t2,
        ],
        axis=-1,
    )


class _Buffer:
    """絶対番号つきの信号のバッファ (複数のチャンネル)。"""

    def __init__(self, names: list[str]):
        self.names = names
        self.start = 0
        self.data = {n: np.zeros(0) for n in names}

    @property
    def end(self) -> int:
        return self.start + len(self.data[self.names[0]])

    def append(self, **arrays: np.ndarray) -> None:
        for n in self.names:
            self.data[n] = np.concatenate([self.data[n], arrays[n]])

    def get(self, name: str, k0: int, k1: int) -> np.ndarray:
        return self.data[name][k0 - self.start : k1 - self.start]

    def trim(self, before: int) -> None:
        d = before - self.start
        if d > 0:
            for n in self.names:
                self.data[n] = self.data[n][d:]
            self.start = before


@dataclass
class LineInfo:
    """受像機の 1 走査線 (H 発振の 1 周期) の記録。"""

    index: int
    t_ref: float  # 位相比較の基準 (キックの前)
    t_scan: float  # 走査の基準 (キックの後)
    period: float  # 周期 (サンプル)
    afc_error: float  # 位相比較の出力 (サンプル)
    afc_gated: bool
    field: int  # V の帰線で数えたフィールドの番号
    y_pos: float  # V の帰線からのライン数
    row: int  # 表示の行 (半ライン単位の格子、範囲外は −1)
    clamp: float  # クランプの補正 (V、このラインの更新の後)
    chroma: ChromaLine


@dataclass
class ReceivedField:
    """V の帰線で区切った 1 フィールドの表示。"""

    index: int
    t_start: float  # 帰線の時刻 (内部のサンプル番号)
    synced: bool  # 同期 (V トリガ) による帰線か (False は自走)
    rows: np.ndarray  # (n,) 表示の行 (半ライン単位の格子 0..2·height−1)
    yuv: np.ndarray  # (3, n, width) IRE
    lines: list[LineInfo] = field(default_factory=list)  # このフィールドの全ライン (表示しないものを含む)

    @property
    def rgb(self) -> np.ndarray:
        return yuv_to_rgb(self.yuv[0] / 100.0, self.yuv[1] / 100.0, self.yuv[2] / 100.0)

    def image(self, height: int, parity: int | None = None, fill: float = 0.0) -> np.ndarray:
        """(height, width, 3) の画像。行 r = row // 2 (parity を指定すればその偶奇の行だけ)。"""
        w = self.yuv.shape[2]
        img = np.full((height, w, 3), fill)
        rgb = self.rgb
        for i, r2 in enumerate(self.rows):
            if parity is not None and r2 % 2 != parity:
                continue
            r = r2 // 2
            if 0 <= r < height:
                img[r] = rgb[i]
        return img

    def plane(self, which: int, height: int) -> np.ndarray:
        """Y/U/V の面 (height, width)、行 r = row // 2 (ない行は NaN)。"""
        out = np.full((height, self.yuv.shape[2]), np.nan)
        for i, r2 in enumerate(self.rows):
            r = r2 // 2
            if 0 <= r < height:
                out[r] = self.yuv[which, i]
        return out


class Receiver:
    def __init__(self, fs: float, config: ReceiverConfig | None = None):
        cfg = self.config = config or ReceiverConfig()
        self.fs = float(fs)
        T = 1.0 / fs
        self.P_nom = fs / F_H_NOMINAL
        # 表示の 1 ラインの周期 (縦の行の間隔と横の走査の振幅の基準)。工場での調整で設定のライン周波数 f_h に合わせる
        # (規格の f_h なら P_nom と同じ。fc85 の 228 fsc / ラインで P_nom を使うと、行が 1 ラインで 0.22 % ずれて
        # フィールドの途中で偶奇が入れ替わる)
        self.P_v = fs / cfg.f_h
        sec = fs  # 秒 → サンプル

        # ---- 回路 ----
        ss_in = compile_circuit(rx_input(cfg.c_in, cfg.r_in))
        r_s = 1e3
        ss_slpf = compile_circuit(rc_lowpass(r=r_s, c=1.0 / (2 * np.pi * cfg.sync_fc * r_s)))
        ss_bpf = _scaled(compile_circuit(chroma_bpf(cfg.f_sc, cfg.chroma_bw)), 2.0)
        ss_trap = _scaled(compile_circuit(luma_trap(cfg.f_sc, cfg.trap_q)), 2.0)
        ss_lpf = self.ss_lpf = _scaled(compile_circuit(rx_demod_lpf(cfg.demod_bw)), 2.0)
        # 速いパス 1: 入力 → 結合 (hp)、同期の路、色の路 (バーストの比較用)
        x0 = cfg.dc_init
        self.f_hp = FohFilter(ss_in, T, x0)
        self.f_sync = FohFilter(ss_in.then(ss_slpf), T, x0)
        self.f_chroma = FohFilter(ss_in.then(ss_bpf), T, x0)
        # 速いパス 2: クランプの後の信号 (結合の後の節点) → 色、輝度、復調の低域通過
        self.f_chroma2 = FohFilter(ss_bpf, T)
        self.f_u = FohFilter(ss_lpf, T)
        self.f_v = FohFilter(ss_lpf, T)
        # 遅延 (秒): 色の路 = BPF (fsc) + 復調の低域通過 (低域)
        d_c1 = self.f_chroma.group_delay(cfg.f_sc)
        d_c2 = self.f_chroma2.group_delay(cfg.f_sc)
        d_lpf = self.f_u.group_delay(0.1e6)
        if cfg.yc == "trap":
            d_trap = FohFilter(ss_trap, T).group_delay(0.1e6)
            d_line = d_c1 + d_lpf - d_trap
            luma_ss = ss_trap
        elif cfg.yc == "comb":
            d_line = d_c1  # 輝度 = 遅延 − 色 (BPF の遅延の近く。下で fsc の位相に合わせ直す)
            luma_ss = None
        else:
            raise ValueError(f"未知の Y/C 分離: {cfg.yc}")
        sections = max(8, int(np.ceil(d_line / 60e-9)))  # 1 段 60 ns 以下 (帯域 5 MHz 程度、テレビの遅延線と同じくらい)
        self.comb_gain = 1.0
        if cfg.yc == "comb":
            # 輝度 = 遅延 − 色 で色を打ち消すには、fsc での輝度の路 (遅延線) と色の路 (BPF) の応答が、位相も振幅もそろう必要がある。
            # 遅延線は遮断の近くで群遅延が伸びる (fsc で BPF より 50 ns 長い) ので、群遅延ではなく fsc の位相で長さを合わせ、
            # 引く色の利得を |L / B| にする (工場での調整に当たる)。群遅延で合わせると、平坦な色に色の 24 % が輝度として残る。
            d_line = _match_line_phase(d_line, sections, ss_bpf, cfg.f_sc)
        luma_ss = _line_ss(d_line, sections) if luma_ss is None else luma_ss.then(_line_ss(d_line, sections))
        self.f_luma = FohFilter(luma_ss, T)
        if cfg.yc == "comb":
            r = self.f_luma.gain(cfg.f_sc) / self.f_chroma2.gain(cfg.f_sc)
            self.comb_gain = float(r.real)  # 位相は合わせたので実数 (虚部は 1e-9 以下)
        d_y = self.f_luma.group_delay(0.1e6)
        self.d_c1 = d_c1 * sec  # 速いパス 1 の色の路の遅延 [サンプル]
        # 速いパス 2 の出力 (内部の番号 k) は、内部の時刻 k − d_out の信号に当たる
        self.d_out = 2 * COMP_LATENCY + (d_c2 + d_lpf) * sec
        self.n_y = int(round(COMP_LATENCY + (d_c2 + d_lpf - d_y) * sec))  # 輝度を色にそろえる整数遅延
        self.delays = {"chroma_sep": d_c1, "demod_lpf": d_lpf, "luma_path": d_y, "luma_line": d_line}
        h_comp = foh_compensator()
        self.comp_in = Fir(h_comp, x0)
        self.delay_in = Delay(COMP_LATENCY, x0)
        self.comp_a = Fir(h_comp)
        self.delay_a = Delay(COMP_LATENCY)
        self.comp_u, self.comp_v = Fir(h_comp), Fir(h_comp)
        self.delay_y = Delay(self.n_y)
        if cfg.yc == "comb":
            self.comb = FracDelay(cfg.comb_delay * sec)
            self.comb2 = FracDelay(cfg.comb_delay * sec)

        # ---- 同期 ----
        self.sep = SyncSeparator(cfg.sync_tip_tau * sec, cfg.sync_slice, cfg.sync_hyst)
        self.d_sync = self._calibrate_sync_delay()
        self.vint = VIntegrator(cfg.v_tau * sec, cfg.v_thr, cfg.v_rearm)
        T_V0 = sec / cfg.v_free
        self.vosc = VOscillator(T_V0, cfg.v_window, t_start=-cfg.v_phase0 * T_V0)
        P0 = self.P_nom * F_H_NOMINAL / (cfg.f_h * (1.0 + cfg.h_hold))
        wn = 2 * np.pi * cfg.afc_fn / F_H_NOMINAL  # rad / ライン
        self.afc = HAfc(P0, cfg.afc_gate * sec, cfg.sync_width * sec, 2 * cfg.afc_zeta * wn, wn * wn, cfg.afc_range,
                        t_ref0=cfg.h_phase0 * P0)  # fmt: skip
        self.kick_max = self.afc.a * 0.5 * self.P_nom

        # ---- 色 ----
        omega0 = 2 * np.pi * cfg.f_sc * (1.0 + cfg.xtal_ppm * 1e-6) / fs
        wc = 2 * np.pi * cfg.apc_fn / F_H_NOMINAL
        beta = wc * wc
        lam = 1.0 - beta / (2 * np.pi * cfg.apc_kdc / F_H_NOMINAL)
        self.burst_gain = self._calibrate_burst_gain()
        self.pll = BurstPll(omega0, 2 * cfg.apc_zeta * wc, beta / self.P_nom, lam, 2 * np.pi * cfg.apc_range / fs,
                            cfg.burst_ire * self.burst_gain, cfg.acc, cfg.acc_rate, cfg.acc_range, cfg.killer,
                            cfg.kill_rate, cfg.kill_on, cfg.kill_off, phi0=cfg.sc_phase0, acc_min=cfg.acc_min)  # fmt: skip
        self.carrier = CarrierTrack(0.0, cfg.sc_phase0, omega0, 1.0, self.pll.color_on)

        # ---- クランプ ----
        self.tau_clamp = cfg.c_in * cfg.r_in * sec
        self.clamp_t = [0.0]
        self.clamp_v = [0.0]

        # ---- 表示 ----
        self.h_sample0 = (cfg.h_start - 0.5 * cfg.sync_width) * sec - self.d_sync  # 走査の基準からの左端
        self.h_span = cfg.h_width * sec
        self.b1 = _Buffer(["hp", "c"])
        self.b2 = _Buffer(["Y", "U", "V"])
        self.s2 = 0  # 速いパス 2 の済んだところ (内部の番号)
        self.line_index = 0
        self.lines: list[LineInfo] = []
        self.pending: list[LineInfo] = []  # 表示の標本化を待つライン
        self.field_index = 0
        self.field_start = self.vosc.t_start
        self._field_meta: dict[int, tuple[float, bool]] = {0: (self.field_start, False)}
        self._field_acc: dict[int, dict] = {}
        self.last_trigger = -np.inf
        self.retraces: list[tuple[float, bool]] = []

    # ------------------------------------------------------------------ 同期の遅延の較正
    def _calibrate_sync_delay(self) -> float:
        """標準の同期パルス (−286 mV、幅 sync_width、エッジ 140 ns) を同期の路に通し、分離したパルスの中心の遅れを測る。"""
        cfg = self.config
        fs = self.fs
        n_lines = 12
        P = int(round(self.P_nom))
        t = np.arange(n_lines * P) / fs
        x = np.zeros_like(t)
        from ..dsp import soft_window

        centers = []
        for i in range(n_lines):
            t0 = (i + 0.25) * P / fs
            x += -0.286 * soft_window(t, t0, t0 + cfg.sync_width, 140e-9)
            centers.append((t0 + 0.5 * cfg.sync_width) * fs)
        f = FohFilter(compile_circuit(rx_input(cfg.c_in, cfg.r_in)).then(
            compile_circuit(rc_lowpass(r=1e3, c=1.0 / (2 * np.pi * cfg.sync_fc * 1e3)))), 1.0 / fs)  # fmt: skip
        comp, dly = Fir(foh_compensator()), Delay(COMP_LATENCY)
        v = f.process(comp.process(x), dly.process(x))
        sep = SyncSeparator(cfg.sync_tip_tau * fs, cfg.sync_slice, cfg.sync_hyst)
        sep.process(v)
        te, lv = sep.edge_times, sep.edge_levels
        falls, rises = te[lv == 1], te[lv == 0]
        d = []
        for c in centers[n_lines // 2 :]:
            a = falls[np.argmin(np.abs(falls - (c + COMP_LATENCY)))]
            b = rises[np.argmin(np.abs(rises - (c + COMP_LATENCY)))]
            d.append(0.5 * (a + b) - c - COMP_LATENCY)
        return float(np.mean(d))

    def _calibrate_burst_gain(self) -> float:
        """標準のバースト (片振幅 1、9 周期、エッジ 300 ns) を色の路に通し、バーストゲート (ハン窓) で測った振幅。

        BPF の包絡線の行き過ぎなどで 1 からずれる分を ACC の目標に含める (工場での調整に当たる)。
        """
        from ..dsp import soft_window

        cfg = self.config
        fs = self.fs
        n = int(2 * self.P_nom)
        t = np.arange(n) / fs
        t_le = 0.5 * self.P_nom / fs
        th = 2 * np.pi * cfg.f_sc * t
        x = -np.sin(th) * soft_window(t, t_le + 19 / cfg.f_sc, t_le + 28 / cfg.f_sc, 300e-9)
        f = FohFilter(compile_circuit(rx_input(cfg.c_in, cfg.r_in)).then(
            _scaled(compile_circuit(chroma_bpf(cfg.f_sc, cfg.chroma_bw)), 2.0)), 1.0 / fs)  # fmt: skip
        c = f.process(Fir(foh_compensator()).process(x), Delay(COMP_LATENCY).process(x))
        g0 = t_le * fs + COMP_LATENCY + self.d_c1 + cfg.burst_gate[0] * fs
        g1 = t_le * fs + COMP_LATENCY + self.d_c1 + cfg.burst_gate[1] * fs
        k = np.arange(int(np.ceil(g0)), int(np.floor(g1)) + 1)
        w = np.sin(np.pi * (np.arange(len(k)) + 0.5) / len(k)) ** 2
        w /= w.sum()
        ph = th[k - COMP_LATENCY]
        a_s = 2 * np.sum(w * c[k] * np.sin(ph))
        a_c = 2 * np.sum(w * c[k] * np.cos(ph))
        return float(np.hypot(a_s, a_c))

    # ------------------------------------------------------------------ 速いパス 1
    def _stage1(self, x: np.ndarray) -> None:
        xc = self.comp_in.process(x)
        xd = self.delay_in.process(x)
        hp = self.f_hp.process(xc, xd)
        vs = self.f_sync.process(xc, xd)
        c = self.f_chroma.process(xc, xd)
        if self.config.yc == "comb":
            c = 0.5 * (c - self.comb.process(c))
        self.sep.process(vs)
        self.b1.append(hp=hp, c=c)

    # ------------------------------------------------------------------ 遅いパス
    def _clamp_at(self, t: np.ndarray) -> np.ndarray:
        tt = np.asarray(self.clamp_t)
        j = np.clip(np.searchsorted(tt, t, side="right") - 1, 0, len(tt) - 1)
        return np.asarray(self.clamp_v)[j] * np.exp(-(t - tt[j]) / self.tau_clamp)

    def _line_need(self) -> float:
        """次のラインを処理するのに要る速いパス 1 の終わり。"""
        cfg = self.config
        o = max(cfg.clamp_window[1], cfg.burst_gate[1] + self.d_c1 / self.fs) * self.fs
        return max(self.afc.window_end, self.afc.t_ref + self.kick_max + o) + 8

    def _slow_step(self) -> None:
        cfg = self.config
        afc = self.afc
        sec = self.fs
        # V
        cross = self.vint.advance(afc.window_end, self.sep)
        if cross:
            self.last_trigger = cross[-1]
        for t_r, synced in self.vosc.advance(afc.window_end, cross):
            self.retraces.append((t_r, synced))
        pulses = self.sep.pulses(afc.win_start, afc.window_end)
        gated = False
        if cfg.afc_vgate:
            # パルス幅の弁別: 窓の中に (窓の端で切れていない) 通常でない幅のパルスがあれば、このラインは比較しない。
            # 窓の端で切れたパルスは判定しない (同期がとれていないときの引き込みを止めないため)
            w_lo, w_hi = (r * cfg.sync_width * sec for r in cfg.afc_vgate_width)
            gated = any(not (w_lo < b - a < w_hi) for a, b in pulses if afc.win_start < a and b < afc.window_end)
        res = afc.step(pulses, gated)
        t_le = res.t_ref_new - 0.5 * cfg.sync_width * sec - self.d_sync  # 同期前縁 (入力の時刻、内部の番号)
        # クランプ
        if cfg.clamp:
            k0, k1 = int(np.ceil(t_le + cfg.clamp_window[0] * sec)), int(np.floor(t_le + cfg.clamp_window[1] * sec)) + 1
            k0, k1 = max(k0, self.b1.start), max(k1, self.b1.start + 1)
            k = np.arange(k0, k1)
            m = float(np.mean(self.b1.get("hp", k0, k1) + self._clamp_at(k.astype(float))))
            t_c = float(k1)
            self.clamp_v.append(float(self._clamp_at(np.array([t_c]))[0]) - cfg.clamp_gain * m)
            self.clamp_t.append(t_c)
        # バースト
        g0, g1 = t_le + self.d_c1 + cfg.burst_gate[0] * sec, t_le + self.d_c1 + cfg.burst_gate[1] * sec
        k0, k1 = int(np.ceil(g0)), int(np.floor(g1)) + 1
        k0, k1 = max(k0, self.b1.start), max(k1, self.b1.start)
        kk = np.arange(k0, k1).astype(float)
        c = self.b1.get("c", k0, k1) / VOLTS_PER_IRE
        cl = self.pll.step(kk, c, float(k1), True)
        self.carrier.add(cl)
        # 表示の位置
        t_v, synced = self.vosc.t_start, False
        for t_r, s in reversed(self.retraces):
            if t_r <= res.t_ref_new:
                t_v, synced = t_r, s
                break
        if t_v != self.field_start:
            self.field_index += 1
            self.field_start = t_v
            self._field_meta[self.field_index] = (t_v, synced)
        y_pos = (res.t_ref_new - t_v) / self.P_v
        r2 = int(np.floor(2 * (y_pos - cfg.v_top) + 0.5))
        if not (0 <= r2 < 2 * cfg.height):
            r2 = -1
        info = LineInfo(self.line_index, res.t_ref, res.t_ref_new, res.period, res.error, res.gated, self.field_index,
                        y_pos, r2, self.clamp_v[-1], cl)  # fmt: skip
        self.line_index += 1
        self.lines.append(info)
        self.pending.append(info)

    # ------------------------------------------------------------------ 速いパス 2
    def _stage2(self, s_end: int) -> None:
        cfg = self.config
        s0 = self.s2
        if s_end <= s0:
            return
        k = np.arange(s0, s_end).astype(float)
        a = self.b1.get("hp", s0, s_end)
        if cfg.clamp:
            a = a + self._clamp_at(k)
        ac, ad = self.comp_a.process(a), self.delay_a.process(a)
        y = self.f_luma.process(ac, ad)
        c = self.f_chroma2.process(ac, ad)
        if cfg.yc == "comb":
            c = 0.5 * (c - self.comb2.process(c))
            y = y - self.comb_gain * c
        # c[k] は速いパス 1 の色 (バーストを比べた路) の c1[k − COMP_LATENCY] に当たる (補償の FIR の遅れ)。
        # VCXO の位相はその番号で引く
        phi, g, on = self.carrier.lookup(k - COMP_LATENCY)
        cg = 2.0 * g * on * cfg.saturation * c
        hue = np.radians(cfg.hue_deg)
        pu = cg * np.sin(phi + hue)
        pv = cg * np.cos(phi + hue)
        u = self.f_u.process(self.comp_u.process(pu), pu)
        v = self.f_v.process(self.comp_v.process(pv), pv)
        y = self.delay_y.process(y)
        Y = cfg.contrast * y / VOLTS_PER_IRE + cfg.brightness
        self.b2.append(Y=Y, U=cfg.contrast * u / VOLTS_PER_IRE, V=cfg.contrast * v / VOLTS_PER_IRE)
        self.s2 = s_end

    def _render(self) -> None:
        cfg = self.config
        W = cfg.width
        xf = (np.arange(W) + 0.5) / W
        while self.pending:
            ln = self.pending[0]
            if ln.row >= 0:
                th = (self.h_sample0 + xf * self.h_span) / self.P_v  # 走査の位相 (調整したライン周期で)
                t = ln.t_scan + th * ln.period + self.d_out
                if np.ceil(t[-1]) + 3 > self.s2:
                    break
                i = np.floor(t).astype(np.int64)
                w = _cubic_weights(t - i)
                planes = []
                for name in ("Y", "U", "V"):
                    d = self.b2.data[name]
                    base = i - 1 - self.b2.start
                    if base.min() < 0:
                        planes.append(np.zeros(W))
                        continue
                    planes.append(sum(w[:, a] * d[base + a] for a in range(4)))
                self._add_row(ln, np.array(planes))
            else:
                self._add_row(ln, None)
            self.pending.pop(0)

    def _add_row(self, ln: LineInfo, yuv: np.ndarray | None) -> None:
        f = ln.field
        acc = self._field_acc.setdefault(f, {"rows": [], "yuv": [], "lines": []})
        acc["lines"].append(ln)
        if yuv is not None:
            acc["rows"].append(ln.row)
            acc["yuv"].append(yuv)

    def _emit_ready(self, final: bool = False) -> list[ReceivedField]:
        out = []
        oldest_pending = self.pending[0].field if self.pending else self.field_index
        for f in sorted(self._field_acc):
            if f >= oldest_pending and not final:
                break
            acc = self._field_acc.pop(f)
            t_v, synced = self._field_meta.pop(f, (self.vosc.t_start, False))
            yuv = np.stack(acc["yuv"], axis=1) if acc["yuv"] else np.zeros((3, 0, self.config.width))
            out.append(ReceivedField(f, t_v, synced, np.array(acc["rows"], dtype=int), yuv, acc["lines"]))
        return out

    # ------------------------------------------------------------------ 公開
    def feed(self, x: np.ndarray) -> list[ReceivedField]:
        """入力 (受像機の端子の電圧、生成側の格子) の続きを渡し、表示が済んだフィールドを返す。"""
        self._stage1(np.asarray(x, dtype=float))
        while self._line_need() < self.b1.end:
            self._slow_step()
        s_end = int(np.floor(self.afc.t_ref - self.kick_max)) - 2
        self._stage2(min(s_end, self.b1.end))
        self._render()
        self._trim()
        return self._emit_ready()

    def flush(self) -> list[ReceivedField]:
        """残りのフィールドを (途中でも) 出す。"""
        return self._emit_ready(final=True)

    def _trim(self) -> None:
        keep1 = min(self.s2, int(self.afc.win_start)) - 64
        self.b1.trim(max(keep1, self.b1.start))
        if self.pending:
            ln = self.pending[0]
            keep2 = int(ln.t_scan + self.h_sample0 * ln.period / self.P_v + self.d_out) - 64
        else:
            keep2 = self.s2 - 64
        self.b2.trim(max(min(keep2, self.s2 - 64), self.b2.start))
        self.sep.trim(min(self.vint.t, self.afc.win_start) - 8)
        self.carrier.trim(self.s2 - 64)
        if len(self.clamp_t) > 4:
            tt = np.asarray(self.clamp_t)
            j = int(np.searchsorted(tt, self.s2 - 64, side="right")) - 1
            if j > 0:
                self.clamp_t, self.clamp_v = self.clamp_t[j:], self.clamp_v[j:]
