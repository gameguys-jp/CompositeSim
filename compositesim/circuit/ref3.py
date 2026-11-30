"""参照回路 Ref-3 (エンコーダ IC 型) のネットリスト (PLAN §6.2)。

構成 (信号の流れ):

    映像チップ (Ref-1 のデジタル部と DAC):
        画素 → ロジック出力 → 抵抗 DAC → バッファ (vd_r、vd_g、vd_b)、複合同期 (sync)、fsc (qa、nqa)
    エンコーダ IC:
        RGB 入力: vd → 結合コンデンサ C_in → 入力 in_ (R_b で V_ref へ、クランプの間は R_on でも V_ref へ)
                  → 入力バッファ (V_ref を引く) → r、g、b (黒で 0)
        ワンショット (bf): 同期の後縁から t_d 後に幅 t_w (バーストゲート兼クランプ。機能ブロックとして論理信号で入れる)
        マトリクス → 色差の信号段 (U 側に bf でバーストのオフセット) → vsu、vsv
        fsc → RC の遅れ (U、−45°) / CR の進み (V、+45°) → ギルバートセル × 2 → cu、cv
        クロマ BPF、輝度遅延線、加算 (+ 同期) → エミッタフォロワ → 75 Ω → 220 µF → 75 Ω 終端 (out)

ブロック分割 (`ref3_sim`):
- CL (クランプ): 結合コンデンサの電圧 + V_ref (V_x) を、チャンネルごとに切り替わる 1 状態の線形の系として解く。
- L1 (線形)、MOD_U・MOD_V (位相別の表、U と V でキャリアの波形が違う)、OUT (非線形) は Ref-1 と同じ分け方。
  L1 と OUT では、結合コンデンサの代わりに直列の電圧源 x{ch} (値 V_x、FOH) を置く (入力バッファの出力 = v_d − V_x)。
- 回路全体 (`full`) のクランプのスイッチは、ngspice の B 電源 (`clamp_spice_lines`) で足す。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .netlist import Circuit
from .ref1 import V_LOGIC, VCC, Ref1, Ref1Params, _divider

LOGIC_SIGNALS = ("sync", "bf", "qa", "nqa")


@dataclass(frozen=True)
class Ref3Params(Ref1Params):
    # RGB 入力 (結合コンデンサとクランプ)
    c_in: float = 0.1e-6
    r_in_bias: float = 470e3  # IC の入力のバイアス (リーク): τ_b = 47 ms
    r_clamp: float = 100.0  # クランプのオン抵抗: τ_on = 10 µs
    v_ref_in: float = 2.0  # IC の入力の基準 (回路全体の絶対値だけに効く)
    # ワンショット (しきい値 2/3 VCC で t = RC ln 3)
    r_bf_delay: float = 5.6e3
    c_bf_delay: float = 100e-12
    r_bf_width: float = 10e3
    c_bf_width: float = 220e-12
    # 副搬送波の移相器 (U: 直列 R → C、V: 直列 C → R)。C は None なら基本波が fsc で ±45° になる値。
    # キャリアは方形波で変調器はスイッチとして働くので、基本波の ±45° では U と V が直交しない (V の軸が 69.7°、大きさ 0.924 倍)。
    # V の C と U の信号段 (バーストを含む) の利得は、変調器の実際に効く軸が直交し大きさがそろうように選ぶ
    # (`ref3_sim.calibrate_quadrature`。V の利得を上げると 100 % の赤・シアンで V の変調器の信号が表の範囲を出るので、U を下げる)。
    r_q: float = 1e3
    c_q_u: float | None = None
    c_q_v: float | None = 2.7367e-11
    trim_u: float = 0.7329
    # 加算器の利得の調整 (`ref3_sim.calibrate` で白 714 mV、同期 −286 mV、バースト 40 IRE p-p に合わせた値)
    trim_y: float = 1.01332
    trim_sync: float = 1.02902
    trim_c: float = 1.57086


class Ref3(Ref1):
    """Ref-3 の回路。`full()` が回路全体、`l1()`、`mod_u()`、`mod_v()`、`out()` がブロック、`dac_channel()` がクランプの前段。"""

    burst_signal = "bf"

    def __init__(self, params: Ref3Params | None = None):
        super().__init__(params or Ref3Params())
        self.p: Ref3Params

    # ---- 名前 ----
    @property
    def logic_signals(self) -> list[str]:
        return list(LOGIC_SIGNALS) + self.pixel_signals

    # ---- 定数 ----
    @property
    def t_bf_delay(self) -> float:
        return self.p.r_bf_delay * self.p.c_bf_delay * math.log(3.0)

    @property
    def t_bf_width(self) -> float:
        return self.p.r_bf_width * self.p.c_bf_width * math.log(3.0)

    def carrier_caps(self) -> tuple[float, float]:
        """移相器の C (U、V)。None なら基本波が fsc で U が −45°、V が +45° になる値 (IC の入力バッファから駆動、負荷 r_car + r_bias)。"""
        p = self.p
        w = 2 * math.pi * p.f_bpf
        r_load = p.r_car + p.r_bias
        r_par = 1.0 / (1.0 / p.r_q + 1.0 / r_load)
        c_u = 1.0 / (w * r_par) if p.c_q_u is None else p.c_q_u
        c_v = 1.0 / (w * r_par) if p.c_q_v is None else p.c_q_v
        return c_u, c_v

    def _car_in(self, ckt: Circuit, carp: str, carn: str) -> tuple[str, str]:
        """IC の副搬送波の入力バッファ (理想)。U と V の移相器はここから駆動する (ピンのロジックの出力抵抗を通して互いの負荷が
        効かないので、MOD_U と MOD_V のブロックに分けても厳密)。"""
        ckt.OpAmp("cip", carp, "cin_p", "cin_p").OpAmp("cin", carn, "cin_n", "cin_n")
        return "cin_p", "cin_n"

    def uv_gain(self, tag: str) -> float:
        return self.p.trim_u if tag == "u" else 1.0

    # ---- 部品 ----
    def _dac_ch(self, ckt: Circuit, ch: str, out: str) -> None:
        """1 色の抵抗 DAC (Ref-1 と同じ) + バッファ → out。"""
        p = self.p
        nb = p.dac_bits
        g_bits = sum(1.0 / (p.r_dac * 2**k) for k in range(nb))
        g_l = g_bits * (V_LOGIC / p.dac_full_scale - 1.0)
        node = f"dac_{ch}"
        for i in range(nb):
            ckt.R(f"d{ch}{i}", f"{ch}{i}", node, p.r_dac * 2 ** (nb - 1 - i) - p.r_o)
        ckt.R(f"dl{ch}", node, "0", 1.0 / g_l)
        ckt.OpAmp(f"ub{ch}", node, out, out)

    def _rgb_in(self, ckt: Circuit, full: bool) -> None:
        """DAC → (結合コンデンサ + クランプ、または直列の電圧源 x{ch}) → 入力バッファ → r、g、b。"""
        p = self.p
        if full:
            _divider(ckt, "vri", "vri_d", p.v_ref_in / VCC, 10e3)
            ckt.OpAmp("vri", "vri_d", "vref_in", "vref_in")
        for ch in "rgb":
            self._dac_ch(ckt, ch, f"vd_{ch}")
            if full:
                ckt.C(f"in_{ch}", f"vd_{ch}", f"in_{ch}", p.c_in)
                ckt.R(f"inb_{ch}", f"in_{ch}", "vref_in", p.r_in_bias)
                ckt.E(f"ib_{ch}", ch, "0", f"in_{ch}", "vref_in", 1.0)
            else:
                ckt.V(f"x{ch}", f"vd_{ch}", f"in_{ch}", 0.0)
                ckt.E(f"ib_{ch}", ch, "0", f"in_{ch}", "0", 1.0)

    def clamp_spice_lines(self) -> list[str]:
        """回路全体のクランプのスイッチ (ngspice の B 電源、制御はワンショットの区分線形の入力 bf_i)。"""
        r = self.p.r_clamp
        return [f"bcl{ch} in_{ch} vref_in I=(v(bf_i)/{V_LOGIC!r})*(v(in_{ch})-v(vref_in))/{r!r}" for ch in "rgb"]

    def _modulator3(self, ckt: Circuit, tag: str, sig: str, carp: str, carn: str, out: str, lead: bool) -> None:
        """移相器 (lead: CR の進み、そうでなければ RC の遅れ) + ギルバートセル (Ref-1 と同じ) + 差動の理想バッファ。"""
        p = self.p
        t = tag
        c_u, c_v = self.carrier_caps()
        nodes = []
        for side, src in (("p", carp), ("n", carn)):
            q = f"m{t}_q{side}"
            if lead:
                ckt.C(f"m{t}_q{side}", src, q, c_v).R(f"m{t}_q{side}", q, "0", p.r_q)
            else:
                ckt.R(f"m{t}_q{side}", src, q, p.r_q).C(f"m{t}_q{side}", q, "0", c_u)
            nodes.append(q)
        up, un, op, on = f"m{t}_up", f"m{t}_un", f"m{t}_op", f"m{t}_on"
        x1, x2, e1, e2, tl = f"m{t}_x1", f"m{t}_x2", f"m{t}_e1", f"m{t}_e2", f"m{t}_t"
        ckt.R(f"m{t}_cp1", nodes[0], up, p.r_car).R(f"m{t}_cp2", up, "ref_cb", p.r_bias)
        ckt.R(f"m{t}_cn1", nodes[1], un, p.r_car).R(f"m{t}_cn2", un, "ref_cb", p.r_bias)
        ckt.Q(f"m{t}1", x1, sig, e1, "q2n3904").Q(f"m{t}2", x2, "ref_sb", e2, "q2n3904")
        ckt.R(f"m{t}_e1", e1, tl, p.r_e).R(f"m{t}_e2", e2, tl, p.r_e).R(f"m{t}_t", tl, "0", p.r_tail)
        ckt.Q(f"m{t}3", op, up, x1, "q2n3904").Q(f"m{t}4", on, un, x1, "q2n3904")
        ckt.Q(f"m{t}5", on, up, x2, "q2n3904").Q(f"m{t}6", op, un, x2, "q2n3904")
        ckt.R(f"m{t}_lp", "vcc", op, p.r_load).C(f"m{t}_lp", op, "0", p.c_load)
        ckt.R(f"m{t}_ln", "vcc", on, p.r_load).C(f"m{t}_ln", on, "0", p.c_load)
        ckt.E(f"m{t}_o", out, "0", op, on, 1.0)

    # ---- 回路全体とブロック ----
    def full(self) -> Circuit:
        """回路全体 (ngspice との比較用)。入力は vcc とロジック出力 (v{信号名})。クランプは `clamp_spice_lines` を足す。"""
        ckt = self._new("ref3")
        for sig in self.logic_signals:
            self._logic(ckt, sig)
        self._rgb_in(ckt, full=True)
        self._matrix(ckt)
        self._uv(ckt)
        self._refs(ckt)
        cp, cn = self._car_in(ckt, "qa", "nqa")
        self._modulator3(ckt, "u", "vsu", cp, cn, "cu", lead=False)
        self._modulator3(ckt, "v", "vsv", cp, cn, "cv", lead=True)
        self._chroma(ckt)
        self._luma(ckt)
        self._output(ckt)
        ckt.output("out", "out").output("vsu", "vsu").output("vsv", "vsv").output("cu", "cu").output("cv", "cv")
        ckt.output("cb", "cb").output("yb", "yb").output("emit", "emit")
        for ch in "rgb":
            ckt.output(ch, ch)
        return ckt

    def dac_channel(self, ch: str = "r") -> Circuit:
        """クランプの前段: 1 色の画素のロジック出力 → DAC のバッファ vd (CL ブロックが結合コンデンサを足す)。"""
        ckt = Circuit(f"ref3_dac_{ch}")
        for i in range(self.p.dac_bits):
            self._logic(ckt, f"{ch}{i}")
        self._dac_ch(ckt, ch, "vd")
        ckt.output("vd", "vd")
        return ckt

    def l1(self) -> Circuit:
        """L1 (線形): 画素・ワンショット (bf)・V_x (xr、xg、xb) → 変調器の信号 vsu、vsv。"""
        ckt = Circuit("ref3_l1")
        ckt.V("cc", "vcc", "0", VCC)
        for sig in ["bf"] + self.pixel_signals:
            self._logic(ckt, sig)
        self._rgb_in(ckt, full=False)
        self._matrix(ckt)
        self._uv(ckt)
        ckt.output("vsu", "vsu").output("vsv", "vsv")
        return ckt

    def _mod(self, lead: bool) -> Circuit:
        ckt = self._new("ref3_mod_" + ("v" if lead else "u"))
        ckt.V("sig", "vsig", "0", self.p.v_sig_bias)
        self._logic(ckt, "carp")
        self._logic(ckt, "carn")
        self._refs(ckt)
        cp, cn = self._car_in(ckt, "carp", "carn")
        self._modulator3(ckt, "m", "vsig", cp, cn, "mout", lead)
        ckt.output("out", "mout")
        return ckt

    def mod_u(self) -> Circuit:
        """MOD_U (非線形): 信号 vsig とキャリア (carp = qa、carn = nqa) → RC の遅れ → ギルバートセル → out。"""
        return self._mod(lead=False)

    def mod_v(self) -> Circuit:
        """MOD_V (非線形): MOD_U の移相器を CR の進みにしたもの。"""
        return self._mod(lead=True)

    def mod(self) -> Circuit:
        raise NotImplementedError("Ref-3 の変調器は mod_u と mod_v")

    def out(self) -> Circuit:
        """OUT (非線形): 画素と同期 (ロジック)、V_x (xr、xg、xb、FOH)、変調器の出力 cu、cv (入力) → out。"""
        ckt = self._new("ref3_out")
        ckt.V("cu", "cu", "0", 0.0).V("cv", "cv", "0", 0.0)
        for sig in ["sync"] + self.pixel_signals:
            self._logic(ckt, sig)
        self._rgb_in(ckt, full=False)
        self._matrix(ckt)
        self._chroma(ckt)
        self._luma(ckt)
        self._output(ckt)
        ckt.output("out", "out").output("cb", "cb").output("yb", "yb").output("emit", "emit")
        return ckt
