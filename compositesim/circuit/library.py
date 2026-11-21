"""Ref-1 の線形ブロック (教科書的な定数)。

どれも入力 = 独立電圧源 (理想的な前段出力)、出力 = ノード電圧。
"""

from __future__ import annotations

import math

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


LINEAR_BLOCKS = {
    "rc_lowpass": rc_lowpass,
    "chroma_bpf": chroma_bpf,
    "luma_trap": luma_trap,
    "y_delay_line": y_delay_line,
    "rgb_matrix": rgb_matrix,
    "output_stage": output_stage,
}
