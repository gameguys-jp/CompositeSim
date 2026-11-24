"""Ref-1 のブロック (教科書的な定数)。

どれも入力 = 独立電圧源 (理想的な前段出力や電源)、出力 = ノード電圧。
- `LINEAR_BLOCKS`: 線形ブロック (Phase 2)
- `NONLINEAR_BLOCKS`: 非線形デバイスを含むブロック (Phase 3)。トランジスタは 2N3904 (公開の SPICE モデル)。
- 発振器 (Phase 4): 水晶 (BVD 等価回路) + CMOS インバータのピアス発振回路 (`pierce_oscillator`)。
- 受像機と伝送路 (Phase 5): 入力の結合、復調後の低域通過、デジタル部の電源網 (線形ブロックに登録)。
  受像機の Y/C 分離は `chroma_bpf`、`luma_trap`、`y_delay_line` を定数を変えて使う。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..timing import FSC_NTSC
from .netlist import Circuit


def rc_lowpass(r=1e3, c=1e-9) -> Circuit:
    ckt = Circuit("rc_lowpass")
    ckt.V("in", "in", "0").R("1", "in", "out", r).C("1", "out", "0", c).output("out", "out")
    return ckt


def chroma_bpf(f0: float = FSC_NTSC, bw: float = 2.6e6, r: float = 1e3) -> Circuit:
    """3.58 MHz 中心の LC 帯域通過フィルタ (2 次バターワース原型からの 4 次 BPF、両終端 R)。

    変調器の方形波キャリアの高調波を落とす。中心での利得は 1/2 (両終端)。
    """
    w0, dw = 2 * math.pi * f0, 2 * math.pi * bw
    g1 = g2 = math.sqrt(2.0)
    c1, l1 = g1 / (r * dw), r * dw / (g1 * w0**2)  # 並列共振 (シャント)
    l2, c2 = g2 * r / dw, dw / (g2 * r * w0**2)  # 直列共振 (シリーズ)
    ckt = Circuit("chroma_bpf")
    ckt.V("in", "in", "0").R("s", "in", "a", r)
    ckt.L("1", "a", "0", l1).C("1", "a", "0", c1)
    ckt.L("2", "a", "m", l2).C("2", "m", "out", c2)
    ckt.R("load", "out", "0", r).output("out", "out")
    return ckt


def luma_trap(f0: float = FSC_NTSC, q: float = 2.0, r: float = 1e3, r_trap: float = 10.0) -> Circuit:
    """輝度路の 3.58 MHz トラップ (直列 LC のシャント)。`r_trap` が切り込みの深さを決める。"""
    rth = r / 2  # 送り端 R と負荷 R の並列
    w0 = 2 * math.pi * f0
    lt = q * rth / w0
    ct = 1.0 / (w0**2 * lt)
    ckt = Circuit("luma_trap")
    ckt.V("in", "in", "0").R("s", "in", "y", r)
    ckt.L("t", "y", "t1", lt).C("t", "t1", "t2", ct).R("t", "t2", "0", r_trap)
    ckt.R("load", "y", "0", r).output("out", "y")
    return ckt


def y_delay_line(delay: float = 400e-9, sections: int = 8, z0: float = 1e3) -> Circuit:
    """輝度遅延線 (定 k 形 LC はしご、両終端 z0)。色信号路の群遅延に輝度を合わせる。"""
    ts = delay / sections
    lsec, csec = z0 * ts, ts / z0
    ckt = Circuit("y_delay_line")
    ckt.V("in", "in", "0").R("s", "in", "n0", z0)
    for k in range(sections):
        ckt.L(str(k), f"n{k}", f"n{k + 1}", lsec).C(str(k), f"n{k + 1}", "0", csec)
    ckt.R("load", f"n{sections}", "0", z0).output("out", f"n{sections}")
    return ckt


def rgb_matrix(rf: float = 1e3, cf: float = 10e-12) -> Circuit:
    """R, G, B → Y, R−Y, B−Y のオペアンプ・マトリクス (反転加算器 + 反転器、帰還容量で帯域制限)。"""
    ckt = Circuit("rgb_matrix")
    ckt.V("r", "r", "0").V("g", "g", "0").V("b", "b", "0")

    def inverting(name, inputs: dict[str, float], out):
        sj = f"{name}_sj"
        for src, w in inputs.items():
            ckt.R(f"{name}_{src}", src, sj, rf / w)
        ckt.R(f"{name}_f", sj, out, rf).C(f"{name}_f", sj, out, cf)
        ckt.OpAmp(name, "0", sj, out)

    inverting("u1", {"r": 0.299, "g": 0.587, "b": 0.114}, "ny")  # ny = −Y
    inverting("u2", {"ny": 1.0}, "y")
    inverting("u3", {"r": 1.0, "ny": 1.0}, "yr")  # Y − R
    inverting("u4", {"yr": 1.0}, "ry")
    inverting("u5", {"b": 1.0, "ny": 1.0}, "yb")  # Y − B
    inverting("u6", {"yb": 1.0}, "by")
    ckt.output("y", "y").output("ry", "ry").output("by", "by")
    return ckt


def output_stage(r_e: float = 5.0, r_s: float = 75.0, c_couple: float = 220e-6, r_load: float = 75.0, c_load: float = 20e-12) -> Circuit:
    """出力段の線形近似: エミッタフォロワ出力抵抗 + 75 Ω + 結合コンデンサ + 75 Ω 終端 (+ 入力容量)。

    結合容量の時定数 (約 33 ms) は 1 フィールドより長く、遅いモードの扱いを試す。
    """
    ckt = Circuit("output_stage")
    ckt.V("in", "in", "0").R("e", "in", "e", r_e).R("s", "e", "a", r_s)
    ckt.C("c", "a", "out", c_couple).R("load", "out", "0", r_load).C("load", "out", "0", c_load)
    ckt.output("out", "out")
    return ckt


# ---- 受像機と伝送路 (Phase 5) ----------------------------------------------------------------------------------


def rx_input(c: float = 10e-6, r: float = 10e3) -> Circuit:
    """受像機の映像入力の結合 (C 結合 + バイアス抵抗、時定数 0.1 s)。75 Ω の終端は伝送路の側で扱う。"""
    ckt = Circuit("rx_input")
    ckt.V("in", "in", "0").C("c", "in", "a", c).R("b", "a", "0", r).output("out", "a")
    return ckt


def rx_demod_lpf(fc: float = 1.0e6, r: float = 1e3) -> Circuit:
    """復調後の色差の低域通過 (3 次バターワースの LC、両終端 R、利得 1/2)。"""
    w = 2 * math.pi * fc
    ckt = Circuit("rx_demod_lpf")
    ckt.V("in", "in", "0").R("s", "in", "a", r)
    ckt.C("1", "a", "0", 1.0 / (r * w)).L("2", "a", "out", 2.0 * r / w).C("3", "out", "0", 1.0 / (r * w))
    ckt.R("load", "out", "0", r).output("out", "out")
    return ckt


def supply_network(c_load: float = 300e-12, c_dec: float = 100e-9, r_esr: float = 0.05, r_s: float = 0.3, l_s: float = 30e-9) -> Circuit:
    """デジタル部の電源網 (交流分): ロジック出力 (入力 vlogic、0〜5 V) が負荷容量 `c_load` を充放電する電流が、
    電源の配線 (`r_s` + `l_s`) とデカップリング (`c_dec` + ESR) で電源の揺れ (出力 vdd) になる。

    電源 (レギュレータ) は交流的に接地。負荷容量はロジック出力と電源の間に置き、充放電の電流を線形で近似する。
    """
    ckt = Circuit("supply_network")
    ckt.V("logic", "lg", "0").C("load", "lg", "vdd", c_load)
    ckt.C("dec", "vdd", "d1", c_dec).R("esr", "d1", "0", r_esr)
    ckt.R("s", "vdd", "s1", r_s).L("s", "s1", "0", l_s)
    ckt.output("vdd", "vdd")
    return ckt


LINEAR_BLOCKS = {
    "rc_lowpass": rc_lowpass,
    "chroma_bpf": chroma_bpf,
    "luma_trap": luma_trap,
    "y_delay_line": y_delay_line,
    "rgb_matrix": rgb_matrix,
    "output_stage": output_stage,
    "rx_input": rx_input,
    "rx_demod_lpf": rx_demod_lpf,
    "supply_network": supply_network,
}


# ---- 非線形ブロック (Phase 3) --------------------------------------------------------------------------------

# 2N3904 (Fairchild の公開モデル)。温度係数 (XTI、EG、XTB) は TNOM で使わないので省く。
Q2N3904 = dict(
    IS=6.734e-15, BF=416.4, BR=0.7371, VAF=74.03, IKF=66.78e-3, ISE=6.734e-15, NE=1.259, ISC=0.0, NC=2.0,
    RB=10.0, RC=1.0, CJE=4.493e-12, VJE=0.75, MJE=0.2593, CJC=3.638e-12, VJC=0.75, MJC=0.3085, FC=0.5,
    TF=301.2e-12, XTF=2.0, VTF=4.0, ITF=0.4, TR=239.5e-9,
)  # fmt: skip
# 1N4148 (降伏 BV は使わない)
D1N4148 = dict(IS=4.352e-9, N=1.906, RS=0.6458, CJO=0.7048e-12, VJ=0.869, M=0.03, FC=0.5, TT=3.48e-9)


def diode_clipper(r=1e3, c_load=10e-12) -> Circuit:
    """逆並列ダイオードの振幅制限 (ダイオードの式と電荷の確認用)。"""
    ckt = Circuit("diode_clipper")
    ckt.model("d1n4148", "d", **D1N4148)
    ckt.V("in", "in", "0").R("1", "in", "a", r)
    ckt.D("1", "a", "0", "d1n4148").D("2", "0", "a", "d1n4148").C("l", "a", "0", c_load)
    ckt.output("out", "a")
    return ckt


def emitter_follower(
    v_bias: float = 2.0,
    r_src: float = 470.0,
    r_e: float = 100.0,
    vcc: float = 5.0,
    r_s: float = 75.0,
    c_couple: float = 220e-6,
    r_load: float = 75.0,
    c_load: float = 20e-12,
) -> Circuit:
    """出力段: エミッタフォロワ + 75 Ω の送り端抵抗 + 結合コンデンサ + 75 Ω 終端 (受像機の入力容量つき)。

    入力 `vin` はベースを駆動する前段 (加算回路) の出力 (内部抵抗 `r_src`)。`vcc` は電源 (入力として扱う)。
    DG/DP の主な原因: エミッタ電流で変わる re と、拡散容量・接合容量。
    """
    ckt = Circuit("emitter_follower")
    ckt.model("q2n3904", "npn", **Q2N3904)
    ckt.V("in", "in", "0", v_bias).V("cc", "vcc", "0", vcc)
    ckt.R("src", "in", "b", r_src)
    ckt.Q("1", "vcc", "b", "e", "q2n3904")
    ckt.R("e", "e", "0", r_e)
    ckt.R("s", "e", "a", r_s).C("c", "a", "out", c_couple)
    ckt.R("load", "out", "0", r_load).C("load", "out", "0", c_load)
    ckt.output("out", "out")
    return ckt


def gilbert_modulator(
    v_sig_bias: float = 1.6,
    v_car_bias: float = 3.2,
    vcc: float = 5.0,
    r_e: float = 470.0,
    r_tail: float = 680.0,
    r_load: float = 1e3,
    c_load: float = 5e-12,
    r_car: float = 15e3,
    r_bias: float = 470.0,
) -> Circuit:
    """BJT ギルバートセルの平衡変調器 (二重平衡)。

    - 下段 (Q1, Q2): 信号 (色差) の差動対。エミッタ抵抗 `r_e` で直線性を上げ、`r_tail` で電流を決める。
      `vsig` は Q1 のベース電圧 (Q2 は `v_sig_bias` に固定)。
    - 上段 (Q3〜Q6): キャリアで切り替える。`vcarp` / `vcarn` は相補のロジック出力 (0 / 5 V) で、
      `r_car` と `r_bias` の分圧で ±0.15 V 程度にして上段のベースに入れる (ベース容量でエッジが丸まる)。
    - 出力 `out` = コレクタ負荷の差動電圧 (op − on)。
    """
    ckt = Circuit("gilbert_modulator")
    ckt.model("q2n3904", "npn", **Q2N3904)
    ckt.V("sig", "sig", "0", v_sig_bias).V("carp", "carp", "0", 0.0).V("carn", "carn", "0", vcc)
    ckt.V("cc", "vcc", "0", vcc).V("sb", "sb", "0", v_sig_bias).V("cb", "cb", "0", v_car_bias)
    # 上段のベース: 分圧 (ロジック出力 → r_car → ベース ← r_bias ← バイアス)
    ckt.R("cp1", "carp", "up", r_car).R("cp2", "up", "cb", r_bias)
    ckt.R("cn1", "carn", "un", r_car).R("cn2", "un", "cb", r_bias)
    # 下段の差動対
    ckt.Q("1", "x1", "sig", "e1", "q2n3904").Q("2", "x2", "sb", "e2", "q2n3904")
    ckt.R("e1", "e1", "t", r_e).R("e2", "e2", "t", r_e).R("t", "t", "0", r_tail)
    # 上段 (二重平衡): x1 → (Q3: op, Q4: on)、x2 → (Q5: on, Q6: op)
    ckt.Q("3", "op", "up", "x1", "q2n3904").Q("4", "on", "un", "x1", "q2n3904")
    ckt.Q("5", "on", "up", "x2", "q2n3904").Q("6", "op", "un", "x2", "q2n3904")
    ckt.R("lp", "vcc", "op", r_load).C("lp", "op", "0", c_load)
    ckt.R("ln", "vcc", "on", r_load).C("ln", "on", "0", c_load)
    ckt.output("out", "op", "on")
    return ckt


NONLINEAR_BLOCKS = {
    "diode_clipper": diode_clipper,
    "emitter_follower": emitter_follower,
    "gilbert_modulator": gilbert_modulator,
}


# ---- 発振器 (Phase 4) -------------------------------------------------------------------------------------------

# CMOS インバータ (74HCU04 程度の駆動力: 5 V で VOL 0.4 V のとき約 6 mA)。容量は回路側に線形の C で置く。
NMOS_HC = dict(VTO=0.75, KP=100e-6, LAMBDA=0.05)
PMOS_HC = dict(VTO=-0.75, KP=40e-6, LAMBDA=0.05)
W_N, W_P, L_CH = 37e-6, 92.5e-6, 1e-6


@dataclass(frozen=True)
class Crystal:
    """水晶振動子の BVD 等価回路 (直列 R1-L1-C1 に並列 C0)。`f_load` は負荷容量 `c_load` での発振周波数 (仕様値)。"""

    f_load: float = 4 * FSC_NTSC
    c_load: float = 20e-12
    r1: float = 25.0
    c1: float = 18e-15
    c0: float = 5e-12

    @property
    def f_series(self) -> float:
        return self.f_load / math.sqrt(1.0 + self.c1 / (self.c0 + self.c_load))

    @property
    def l1(self) -> float:
        return 1.0 / ((2 * math.pi * self.f_series) ** 2 * self.c1)

    @property
    def q(self) -> float:
        return 2 * math.pi * self.f_series * self.l1 / self.r1


def cmos_inverter(ckt: Circuit, name: str, inp: str, out: str, vdd: str = "vdd", c_in: float = 5e-12, c_miller: float = 1e-12) -> Circuit:
    """CMOS インバータ 1 段 (PMOS + NMOS、基板はソースに接続)。入力容量と入出力間の容量を線形の C で置く。"""
    ckt.M(f"{name}p", out, inp, vdd, vdd, "pch", W=W_P, L=L_CH)
    ckt.M(f"{name}n", out, inp, "0", "0", "nch", W=W_N, L=L_CH)
    ckt.C(f"{name}i", inp, "0", c_in).C(f"{name}m", inp, out, c_miller)
    return ckt


def pierce_oscillator(
    xtal: Crystal = Crystal(),
    vdd: float = 5.0,
    c_a: float = 33e-12,
    c_b: float = 33e-12,
    r_f: float = 1e6,
    r_d: float = 220.0,
    c_out: float = 3e-12,
    c_clk: float = 15e-12,
) -> Circuit:
    """主発振器: 水晶 + CMOS インバータのピアス発振回路 (4fsc = 14.31818 MHz) と、クロックのバッファ。

    - U1 (x1 → x2): 発振用のインバータ。`r_f` で中点にバイアスする。
    - 水晶は x1 と x3 の間。x2 → `r_d` → x3。`c_a` (x1)、`c_b` (x3) が負荷容量。
    - U2 (x2 → clk): クロックのバッファ。clk にはカウンタの入力容量 `c_clk` がつく。
    - 出力: x1、x2、clk、水晶の電流 (lx、動作の確認と位相の基準に使う)。入力は vdd だけ。
    """
    ckt = Circuit("pierce_oscillator")
    ckt.model("nch", "nmos", **NMOS_HC).model("pch", "pmos", **PMOS_HC)
    ckt.V("dd", "vdd", "0", vdd)
    cmos_inverter(ckt, "u1", "x1", "x2")
    ckt.R("f", "x2", "x1", r_f).R("d", "x2", "x3", r_d)
    ckt.C("a", "x1", "0", c_a).C("b", "x3", "0", c_b).C("o", "x2", "0", c_out)
    # 水晶 (BVD): x1 − R1 − L1 − C1 − x3、並列に C0
    ckt.R("x1", "x1", "xm1", xtal.r1).L("x1", "xm1", "xm2", xtal.l1).C("x1", "xm2", "x3", xtal.c1).C("x0", "x1", "x3", xtal.c0)
    cmos_inverter(ckt, "u2", "x2", "clk")
    ckt.C("clk", "clk", "0", c_clk)
    ckt.output("x1", "x1").output("x2", "x2").output("clk", "clk").output_current("lx", "lx1")
    return ckt
