"""参照回路 Ref-1 (教科書的な、ゲーム機風のコンポジット映像の生成回路) のネットリスト。

構成 (信号の流れ):

    デジタル部 (digital.py) ─┬─ 画素 (各色 4 ビット) → ロジック出力 → 抵抗 DAC → バッファ → マトリクス (Y, R−Y, B−Y)
                            ├─ バーストゲート ─────────────────────────────────┐
                            ├─ ジョンソンカウンタ (qa, nqa, qb, nqb) ───┐       │
                            └─ 同期 (sync) ─────────────────────┐      │       │
    R−Y, B−Y → 加算 + 低域通過 (2 極) → 変調器の信号 (vsu / vsv) ←──────┼──────┼───────┘ (U 側にバーストのオフセット)
    ギルバートセル × 2 (U: キャリア qb / nqb、V: qa / nqa、90° 進み) → 差動バッファ (cu / cv)
    cu + cv → クロマ BPF (LC) → バッファ (cb)
    −Y → 輝度遅延線 (LC はしご) → バッファ (yb)
    yb + cb + sync → 反転加算 (オペアンプ) → エミッタフォロワ → 75 Ω → 220 µF → 75 Ω 終端 (out)

ロジック出力は「理想の段差 (ZOH の入力) → RC (立ち上がり) → 理想バッファ → 出力抵抗」の線形のモデル。
オペアンプは理想 (ngspice では利得 1e9 の VCVS)。

ブロック分割 (シミュレーションの単位、`blocks`):
- 理想オペアンプ・理想バッファの出力 (内部インピーダンス 0) で切ると、下流は上流の波形だけで決まるので、
  ブロックに分けても回路全体と同じ解になる (重ね合わせ)。
- L1 (線形): DAC + マトリクス + 変調器の信号段 → vsu、vsv
- MOD (非線形、位相別の表): 変調器 1 個 (U と V は同じ回路で、キャリアの位相が 2 サンプル違うだけ) → cu / cv
- OUT (非線形): DAC + マトリクス (輝度の路のため、L1 と重複) + 遅延線 + クロマ BPF + 加算 + 出力段 → out
  cu、cv は OUT の入力だが、変調器の出力の波形は区間内で滑らかでないので、格子点の値ではなく区間ごとの
  「状態への駆動」で渡す (`DiscreteDK.fine_drive_weights`)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..timing import FSC_NTSC
from .library import Q2N3904
from .netlist import Circuit

V_LOGIC = 5.0
VCC = 5.0
LOGIC_SIGNALS = ("sync", "bgate", "qa", "nqa", "qb", "nqb")


@dataclass(frozen=True)
class Ref1Params:
    dac_bits: int = 4
    # ロジック出力 (74HC 程度)
    r_slew: float = 100.0
    c_slew: float = 20e-12  # 立ち上がりの時定数 2 ns
    r_o: float = 50.0
    # DAC: 最上位ビット r_dac、以下 2 倍ずつ。終端は満了 (全ビット 1) で 1 V になるように決める
    r_dac: float = 2e3
    dac_full_scale: float = 1.0
    # マトリクス
    r_mx: float = 1e3
    c_mx: float = 10e-12
    # 変調器の信号段: vs = v_sig_bias − k_mod · (0.492 (B−Y) または 0.877 (R−Y))、バースト中は U 側に +k_mod · 0.2
    k_mod: float = 0.5
    v_sig_bias: float = 1.6
    v_car_bias: float = 3.2
    burst_u: float = 0.2  # バーストの振幅 (100 IRE = 1 の単位。20 IRE)
    r_uv: float = 2e3
    f_uv: float = 2.0e6  # 低域通過の 2 つの極の周波数
    r_uv2: float = 1e3
    r_ref: float = 1e3  # 非反転入力の分圧の合成抵抗
    # 変調器 (gilbert_modulator と同じ)
    r_e: float = 470.0
    r_tail: float = 680.0
    r_load: float = 1e3
    c_load: float = 5e-12
    r_car: float = 15e3
    r_bias: float = 470.0
    # クロマ BPF (両終端 1 kΩ、送り側は cu、cv から 2 kΩ ずつ)
    f_bpf: float = FSC_NTSC
    bw_bpf: float = 2.6e6
    r_bpf: float = 1e3
    # 輝度遅延線
    y_delay: float = 330e-9  # 色の路 (信号段の低域通過 176 ns + BPF 184 ns) と輝度の路 (354 ns) の遅延がそろう
    y_sections: int = 8
    z_delay: float = 1e3
    # 加算 (反転加算器)。利得は出力段の利得 a_out (ベース → 終端) で割って決める
    r_sum: float = 2e3
    c_sum: float = 5e-12
    a_out: float = 0.489  # ベース → 75 Ω 終端 (中域、フォロワの利得 0.978 × 1/2)
    v_base_blank: float = 2.52  # ブランキングでのベース電圧
    chroma_gain: float = 0.296  # 変調器の信号の偏差 (U、V の単位) → cb の振幅 (見積もり。trim_c で合わせる)
    # 加算器の利得の調整 (実機の半固定抵抗にあたる)。`ref1_sim.calibrate` で白 714 mV、同期 −286 mV、バースト 40 IRE p-p に合わせた値
    trim_y: float = 1.01275
    trim_sync: float = 1.02902
    trim_c: float = 1.05714
    r_src: float = 100.0  # 加算器の出力 → ベース
    # 出力段
    r_emit: float = 100.0
    r_s: float = 75.0
    c_couple: float = 220e-6
    r_term: float = 75.0
    c_term: float = 20e-12


def _divider(ckt: Circuit, name: str, node: str, frac: float, r_tot: float, extra: list[tuple[str, float, float]] | None = None) -> None:
    """vcc からの分圧で node を frac·VCC にする (合成抵抗 r_tot)。

    extra は追加の枝 (ノード, コンダクタンス, 枝に既にある直列抵抗) のリスト。枝の先は 0 V のときを基準にする。
    """
    g_tot = 1.0 / r_tot
    g_extra = sum(g for _, g, _ in (extra or []))
    g1 = frac * g_tot
    g2 = g_tot - g1 - g_extra
    if g2 <= 0:
        raise ValueError(f"{name}: 分圧が作れません")
    ckt.R(f"{name}_1", "vcc", node, 1.0 / g1).R(f"{name}_2", node, "0", 1.0 / g2)
    for k, (src, g, r_sub) in enumerate(extra or []):
        ckt.R(f"{name}_x{k}", src, node, 1.0 / g - r_sub)


class Ref1:
    """Ref-1 の回路。`full()` が回路全体、`l1()`、`mod()`、`out()` がブロック。"""

    burst_signal = "bgate"  # 変調器の信号段 (U) にバーストのオフセットを足す論理信号 (Ref-3 はワンショットの bf)

    def __init__(self, params: Ref1Params | None = None):
        self.p = params or Ref1Params()

    # ---- 名前 ----
    @property
    def pixel_signals(self) -> list[str]:
        return [f"{c}{i}" for c in "rgb" for i in range(self.p.dac_bits)]

    @property
    def logic_signals(self) -> list[str]:
        return list(LOGIC_SIGNALS) + self.pixel_signals

    # ---- 部品 ----
    def _logic(self, ckt: Circuit, sig: str, pin: str | None = None) -> None:
        """ロジック出力: 入力 v{sig} (0 / 5 V の段差) → RC → 理想バッファ → 出力抵抗 → ピン (既定はノード sig)。"""
        p = self.p
        pin = sig if pin is None else pin
        ckt.V(sig, f"{sig}_i", "0", 0.0)
        ckt.R(f"{sig}_s", f"{sig}_i", f"{sig}_r", p.r_slew).C(f"{sig}_s", f"{sig}_r", "0", p.c_slew)
        ckt.E(f"{sig}_b", f"{sig}_e", "0", f"{sig}_r", "0", 1.0)
        ckt.R(f"{sig}_o", f"{sig}_e", pin, p.r_o)

    def _dac(self, ckt: Circuit) -> None:
        """各色の抵抗 DAC (2 進の重み、ロジックの出力抵抗の分を引く) + バッファ → ノード r、g、b。"""
        p = self.p
        nb = p.dac_bits
        g_bits = sum(1.0 / (p.r_dac * 2**k) for k in range(nb))
        g_l = g_bits * (V_LOGIC / p.dac_full_scale - 1.0)  # 満了 = Σ g_i V / (Σ g_i + g_L) = dac_full_scale
        for ch in "rgb":
            node = f"dac_{ch}"
            for i in range(nb):
                ckt.R(f"d{ch}{i}", f"{ch}{i}", node, p.r_dac * 2 ** (nb - 1 - i) - p.r_o)
            ckt.R(f"dl{ch}", node, "0", 1.0 / g_l)
            ckt.OpAmp(f"ub{ch}", node, ch, ch)

    def _matrix(self, ckt: Circuit) -> None:
        """R, G, B → ny (= −Y)、ry (R−Y)、by (B−Y)。反転加算器 (帰還容量で帯域制限)。"""
        p = self.p

        def inverting(name, inputs: dict[str, float], out):
            sj = f"{name}_sj"
            for src, w in inputs.items():
                ckt.R(f"{name}_{src}", src, sj, p.r_mx / w)
            ckt.R(f"{name}_f", sj, out, p.r_mx).C(f"{name}_f", sj, out, p.c_mx)
            ckt.OpAmp(name, "0", sj, out)

        inverting("mx1", {"r": 0.299, "g": 0.587, "b": 0.114}, "ny")
        inverting("mx2", {"r": 1.0, "ny": 1.0}, "yr")  # Y − R
        inverting("mx3", {"yr": 1.0}, "ry")
        inverting("mx4", {"b": 1.0, "ny": 1.0}, "yb_")  # Y − B
        inverting("mx5", {"yb_": 1.0}, "by")

    def uv_gain(self, tag: str) -> float:
        """変調器の信号段の利得の調整 (信号とバーストの両方。Ref-3 が U と V の大きさをそろえるのに使う)。"""
        return 1.0

    def _uv(self, ckt: Circuit) -> None:
        """変調器の信号段 (U、V): 反転加算 (+ 非反転入力の分圧でバイアス) + 低域通過 2 極 + バッファ → vsu、vsv。"""
        p = self.p
        c1 = 1.0 / (2 * math.pi * p.r_uv * p.f_uv)
        c2 = 1.0 / (2 * math.pi * p.r_uv2 * p.f_uv)
        for tag, src, w, burst in (("u", "by", 0.492111, True), ("v", "ry", 0.877283, False)):
            g = p.k_mod * w * self.uv_gain(tag)  # vs の偏差 = −g · src
            r_in = p.r_uv / g
            noise_gain = 1.0 + p.r_uv / r_in
            sj, pn = f"s{tag}_sj", f"s{tag}_p"
            ckt.R(f"s{tag}_in", src, sj, r_in)
            ckt.R(f"s{tag}_f", sj, f"s{tag}_o", p.r_uv).C(f"s{tag}_f", sj, f"s{tag}_o", c1)
            ckt.OpAmp(f"s{tag}", pn, sj, f"s{tag}_o")
            # 非反転入力: vcc の分圧 (+ U はバーストゲートの枝)。出力 = v_p · noise_gain − g · src
            frac = p.v_sig_bias / noise_gain / VCC
            extra = []
            if burst:  # バーストゲート (5 V) で出力が +k_mod · burst_u 動くように
                dv_p = p.k_mod * self.uv_gain(tag) * p.burst_u / noise_gain
                extra = [(self.burst_signal, dv_p / V_LOGIC / p.r_ref, p.r_o)]
            _divider(ckt, f"s{tag}_d", pn, frac, p.r_ref, extra)
            ckt.R(f"s{tag}_l", f"s{tag}_o", f"s{tag}_c", p.r_uv2).C(f"s{tag}_l", f"s{tag}_c", "0", c2)
            ckt.OpAmp(f"s{tag}_b", f"s{tag}_c", f"vs{tag}", f"vs{tag}")

    def _refs(self, ckt: Circuit) -> None:
        """変調器の基準電圧 (vcc の分圧 + バッファ): ref_sb (信号側)、ref_cb (キャリア側)。"""
        p = self.p
        for name, v in (("sb", p.v_sig_bias), ("cb", p.v_car_bias)):
            _divider(ckt, f"rf{name}", f"rf{name}_d", v / VCC, 10e3)
            ckt.OpAmp(f"rf{name}", f"rf{name}_d", f"ref_{name}", f"ref_{name}")

    def _modulator(self, ckt: Circuit, tag: str, sig: str, carp: str, carn: str, out: str) -> None:
        """ギルバートセル (gilbert_modulator と同じ回路) + 差動の理想バッファ → out = v(op) − v(on)。"""
        p = self.p
        t = tag
        up, un, op, on = f"m{t}_up", f"m{t}_un", f"m{t}_op", f"m{t}_on"
        x1, x2, e1, e2, tl = f"m{t}_x1", f"m{t}_x2", f"m{t}_e1", f"m{t}_e2", f"m{t}_t"
        ckt.R(f"m{t}_cp1", carp, up, p.r_car - p.r_o).R(f"m{t}_cp2", up, "ref_cb", p.r_bias)
        ckt.R(f"m{t}_cn1", carn, un, p.r_car - p.r_o).R(f"m{t}_cn2", un, "ref_cb", p.r_bias)
        ckt.Q(f"m{t}1", x1, sig, e1, "q2n3904").Q(f"m{t}2", x2, "ref_sb", e2, "q2n3904")
        ckt.R(f"m{t}_e1", e1, tl, p.r_e).R(f"m{t}_e2", e2, tl, p.r_e).R(f"m{t}_t", tl, "0", p.r_tail)
        ckt.Q(f"m{t}3", op, up, x1, "q2n3904").Q(f"m{t}4", on, un, x1, "q2n3904")
        ckt.Q(f"m{t}5", on, up, x2, "q2n3904").Q(f"m{t}6", op, un, x2, "q2n3904")
        ckt.R(f"m{t}_lp", "vcc", op, p.r_load).C(f"m{t}_lp", op, "0", p.c_load)
        ckt.R(f"m{t}_ln", "vcc", on, p.r_load).C(f"m{t}_ln", on, "0", p.c_load)
        ckt.E(f"m{t}_o", out, "0", op, on, 1.0)

    def bpf_lc(self) -> tuple[float, float, float, float]:
        p = self.p
        w0, dw = 2 * math.pi * p.f_bpf, 2 * math.pi * p.bw_bpf
        g = math.sqrt(2.0)
        r = p.r_bpf
        return g / (r * dw), r * dw / (g * w0**2), g * r / dw, dw / (g * r * w0**2)  # c1, l1, l2, c2

    def _chroma(self, ckt: Circuit) -> None:
        """cu + cv → クロマ BPF → バッファ cb。"""
        p = self.p
        c1, l1, l2, c2 = self.bpf_lc()
        ckt.R("cs_u", "cu", "ca", 2 * p.r_bpf).R("cs_v", "cv", "ca", 2 * p.r_bpf)
        ckt.L("c1", "ca", "0", l1).C("c1", "ca", "0", c1)
        ckt.L("c2", "ca", "cm", l2).C("c2", "cm", "co", c2)
        ckt.R("cl", "co", "0", p.r_bpf)
        ckt.OpAmp("cbuf", "co", "cb", "cb")

    def _luma(self, ckt: Circuit) -> None:
        """ny (= −Y) → 輝度遅延線 (定 k 形 LC はしご、両終端) → バッファ yb (= −Y/2 の遅延)。"""
        p = self.p
        ts = p.y_delay / p.y_sections
        lsec, csec = p.z_delay * ts, ts / p.z_delay
        ckt.R("yd_s", "ny", "yd0", p.z_delay)
        for k in range(p.y_sections):
            ckt.L(f"yd{k}", f"yd{k}", f"yd{k + 1}", lsec).C(f"yd{k}", f"yd{k + 1}", "0", csec)
        ckt.R("yd_l", f"yd{p.y_sections}", "0", p.z_delay)
        ckt.OpAmp("ybuf", f"yd{p.y_sections}", "yb", "yb")

    def sum_gains(self) -> dict[str, float]:
        """加算器の各入力の利得 (Rf / R_i)。"""
        p = self.p
        a = p.a_out
        white = 0.714 / a  # ベースでの白 − ブランキング
        return {
            "yb": p.trim_y * white / 0.5,  # yb = −Y/2
            "cb": p.trim_c * white / p.chroma_gain,  # 色の偏差 1 (U、V の単位) → 100 IRE
            "sync": p.trim_sync * (0.286 / a) / V_LOGIC,
        }

    def _output(self, ckt: Circuit) -> None:
        """反転加算器 → エミッタフォロワ → 75 Ω → 結合容量 → 75 Ω 終端。"""
        p = self.p
        gains = self.sum_gains()
        r_in = {k: p.r_sum / g for k, g in gains.items()}
        r_in["sync"] -= p.r_o
        for k, r in r_in.items():
            ckt.R(f"o_{k}", k, "o_sj", r)
        ckt.R("o_f", "o_sj", "o_out", p.r_sum).C("o_f", "o_sj", "o_out", p.c_sum)
        ckt.OpAmp("o", "o_p", "o_sj", "o_out")
        noise_gain = 1.0 + p.r_sum * sum(1.0 / (p.r_sum / g) for g in gains.values())
        _divider(ckt, "o_d", "o_p", p.v_base_blank / noise_gain / VCC, 1e3)
        ckt.R("o_src", "o_out", "base", p.r_src)
        ckt.Q("out", "vcc", "base", "emit", "q2n3904")
        ckt.R("emit", "emit", "0", p.r_emit)
        ckt.R("s", "emit", "oa", p.r_s).C("couple", "oa", "out", p.c_couple)
        ckt.R("term", "out", "0", p.r_term).C("term", "out", "0", p.c_term)

    def _new(self, title: str) -> Circuit:
        ckt = Circuit(title)
        ckt.model("q2n3904", "npn", **Q2N3904)
        ckt.V("cc", "vcc", "0", VCC)
        return ckt

    # ---- 回路全体とブロック ----
    def full(self) -> Circuit:
        """回路全体 (ngspice との比較用)。入力は vcc とロジック出力 (v{信号名})。出力 out (コンポジット)。"""
        ckt = self._new("ref1")
        for sig in self.logic_signals:
            self._logic(ckt, sig)
        self._dac(ckt)
        self._matrix(ckt)
        self._uv(ckt)
        self._refs(ckt)
        self._modulator(ckt, "u", "vsu", "qb", "nqb", "cu")
        self._modulator(ckt, "v", "vsv", "qa", "nqa", "cv")
        self._chroma(ckt)
        self._luma(ckt)
        self._output(ckt)
        ckt.output("out", "out").output("vsu", "vsu").output("vsv", "vsv").output("cu", "cu").output("cv", "cv")
        ckt.output("cb", "cb").output("yb", "yb").output("emit", "emit")
        return ckt

    def l1(self) -> Circuit:
        """L1 (線形): 画素とバーストゲート → 変調器の信号 vsu、vsv。"""
        ckt = Circuit("ref1_l1")
        ckt.V("cc", "vcc", "0", VCC)
        for sig in ["bgate"] + self.pixel_signals:
            self._logic(ckt, sig)
        self._dac(ckt)
        self._matrix(ckt)
        self._uv(ckt)
        ckt.output("vsu", "vsu").output("vsv", "vsv")
        return ckt

    def mod(self) -> Circuit:
        """MOD (非線形): 信号 vsig (入力) とキャリア (carp、carn) → out = v(op) − v(on)。"""
        ckt = self._new("ref1_mod")
        ckt.V("sig", "vsig", "0", self.p.v_sig_bias)
        self._logic(ckt, "carp")
        self._logic(ckt, "carn")
        self._refs(ckt)
        self._modulator(ckt, "m", "vsig", "carp", "carn", "mout")
        ckt.output("out", "mout")
        return ckt

    def out(self) -> Circuit:
        """OUT (非線形): 画素と同期 (ロジック)、変調器の出力 cu、cv (入力) → out。"""
        ckt = self._new("ref1_out")
        ckt.V("cu", "cu", "0", 0.0).V("cv", "cv", "0", 0.0)
        for sig in ["sync"] + self.pixel_signals:
            self._logic(ckt, sig)
        self._dac(ckt)
        self._matrix(ckt)
        self._chroma(ckt)
        self._luma(ckt)
        self._output(ckt)
        ckt.output("out", "out").output("cb", "cb").output("yb", "yb").output("emit", "emit")
        return ckt
