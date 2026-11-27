"""参照回路 Ref-2 (デジタル位相選択型。方形波の位相をデジタルで選んで DAC から出す) のネットリスト。

構成 (信号の流れ):

    デジタル部 (digital_ps.py、6fsc の両エッジ) → DAC のコードの補数 nd0〜nd4 → ロジック出力
    → 抵抗 DAC (2 進の重み) → 反転加算器 (オペアンプ、帰還 R ‖ C) → LC 2 次の低域通過 (Q = 1/√2)
    → エミッタフォロワ → 75 Ω → 220 µF → 75 Ω 終端 (out)

色は DAC のコードそのもの (方形波で 2 つのレベルを切り替える) で、変調器もクロマのフィルタもない。方形波の高調波
(3fsc、5fsc …) と 12fsc の段差は、出力の低域通過 (既定 6 MHz) で弱めるだけ。

ロジック出力は Ref-1 と同じ「理想の段差 → RC → 理想バッファ → 出力抵抗」。オペアンプは理想 (ngspice では利得 1e9 の VCVS)。
非線形素子は出力段のトランジスタだけなので、回路全体を 1 つの DK のブロック (M = 1、解の表 R3) にする。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .library import Q2N3904
from .netlist import Circuit
from .ref1 import V_LOGIC, VCC, _divider


@dataclass(frozen=True)
class Ref2Params:
    dac_bits: int = 5
    # ロジック出力 (74HC 程度。Ref-1 と同じ)
    r_slew: float = 100.0
    c_slew: float = 20e-12
    r_o: float = 50.0
    # DAC: 1 LSB = step_ire (75 Ω 終端で)。コード code_blank でベースが v_base_blank
    step_ire: float = 5.0
    code_blank: int = 8
    # 反転加算器
    r_sum: float = 2e3
    c_sum: float = 5e-12
    a_out: float = 0.489  # ベース → 75 Ω 終端 (中域、フォロワの利得 0.978 × 1/2)
    v_base_blank: float = 2.52
    # 利得の調整 (実機の半固定抵抗にあたる)。`ref2_sim.calibrate` で白 714 mV に合わせた値
    trim: float = 1.03839
    # 出力の低域通過 (直列 R + L、ベースに C。Q = 1/√2 のバターワース)
    f_lpf: float = 6.0e6
    r_lpf: float = 300.0
    # 出力段 (Ref-1 と同じ)
    r_emit: float = 100.0
    r_s: float = 75.0
    c_couple: float = 220e-6
    r_term: float = 75.0
    c_term: float = 20e-12


class Ref2:
    """Ref-2 の回路。`full()` が回路全体 (= シミュレーションのブロック)。"""

    def __init__(self, params: Ref2Params | None = None):
        self.p = params or Ref2Params()

    @property
    def logic_signals(self) -> list[str]:
        return [f"nd{i}" for i in range(self.p.dac_bits)]

    def lsb_base(self) -> float:
        """ベースでの DAC の 1 LSB [V]。"""
        p = self.p
        return p.trim * 0.714 * p.step_ire / 100.0 / p.a_out

    def lpf_lc(self) -> tuple[float, float]:
        """低域通過の (L, C)。H = 1 / (LC s² + R C s + 1)、ω0 = 1/√(LC)、Q = √(L/C) / R = 1/√2。"""
        p = self.p
        w0 = 2 * math.pi * p.f_lpf
        return p.r_lpf / (math.sqrt(2.0) * w0), math.sqrt(2.0) / (p.r_lpf * w0)

    # ---- 部品 ----
    def _logic(self, ckt: Circuit, sig: str) -> None:
        """ロジック出力: 入力 v{sig} (0 / 5 V の段差) → RC → 理想バッファ → 出力抵抗 → ノード sig。"""
        p = self.p
        ckt.V(sig, f"{sig}_i", "0", 0.0)
        ckt.R(f"{sig}_s", f"{sig}_i", f"{sig}_r", p.r_slew).C(f"{sig}_s", f"{sig}_r", "0", p.c_slew)
        ckt.E(f"{sig}_b", f"{sig}_e", "0", f"{sig}_r", "0", 1.0)
        ckt.R(f"{sig}_o", f"{sig}_e", sig, p.r_o)

    def _dac(self, ckt: Circuit) -> None:
        """補数のコード (nd_i = 1 − ビット i) → 反転加算器 → o_out = 定数 + lsb · コード。"""
        p = self.p
        nb = p.dac_bits
        lsb = self.lsb_base()
        g = [2**i * lsb / (V_LOGIC * p.r_sum) for i in range(nb)]  # ビット i の入力のコンダクタンス
        for i in range(nb):
            ckt.R(f"o_{i}", f"nd{i}", "o_sj", 1.0 / g[i] - p.r_o)
        ckt.R("o_f", "o_sj", "o_out", p.r_sum).C("o_f", "o_sj", "o_out", p.c_sum)
        ckt.OpAmp("o", "o_p", "o_sj", "o_out")
        # o_out = v_p (1 + r_sum Σg) − lsb · (補数のコード)。ブランキングで v_base_blank
        noise_gain = 1.0 + p.r_sum * sum(g)
        comp_blank = (1 << nb) - 1 - p.code_blank
        _divider(ckt, "o_d", "o_p", (p.v_base_blank + lsb * comp_blank) / noise_gain / VCC, 1e3)

    def _lpf(self, ckt: Circuit) -> None:
        p = self.p
        lf, cf = self.lpf_lc()
        ckt.R("lp", "o_out", "lp_a", p.r_lpf).L("lp", "lp_a", "base", lf).C("lp", "base", "0", cf)

    def _output(self, ckt: Circuit) -> None:
        """エミッタフォロワ → 75 Ω → 結合容量 → 75 Ω 終端。"""
        p = self.p
        ckt.Q("out", "vcc", "base", "emit", "q2n3904")
        ckt.R("emit", "emit", "0", p.r_emit)
        ckt.R("s", "emit", "oa", p.r_s).C("couple", "oa", "out", p.c_couple)
        ckt.R("term", "out", "0", p.r_term).C("term", "out", "0", p.c_term)

    def full(self) -> Circuit:
        """回路全体。入力は vcc とロジック出力 (vnd0〜)。出力 out (コンポジット)、base、emit、o_out。"""
        ckt = Circuit("ref2")
        ckt.model("q2n3904", "npn", **Q2N3904)
        ckt.V("cc", "vcc", "0", VCC)
        for sig in self.logic_signals:
            self._logic(ckt, sig)
        self._dac(ckt)
        self._lpf(ckt)
        self._output(ckt)
        ckt.output("out", "out").output("base", "base").output("emit", "emit").output("o_out", "o_out")
        return ckt
