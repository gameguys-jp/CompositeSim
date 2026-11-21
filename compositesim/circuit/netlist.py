"""回路記述 (ネットリスト) の DSL と SPICE サブセットの入出力。

例:
    c = Circuit("rc")
    c.V("in", "in", "0")          # 独立電源 = 回路の入力
    c.R("1", "in", "out", "1k")
    c.C("1", "out", "0", "1n")
    c.output("out", "out")        # 出力 = ノード電圧

- ノード名・素子名は大文字小文字を区別しない (SPICE と同じ。内部では小文字にする)。
- 素子名は SPICE の頭文字を含めずに書いてもよい ("1" → R なら "r1")。
- 独立電源 (V / I) はすべて回路の入力になる。`dc` はシミュレーション時に入力を与えないときの既定値。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

GROUND_NAMES = frozenset({"0", "gnd"})

_SUFFIX = {
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "meg": 1e6,
    "g": 1e9,
    "t": 1e12,
    "mil": 25.4e-6,
}
_VALUE_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*(meg|mil|[fpnuµμmkgt])?[a-zω]*\s*$", re.IGNORECASE)


def parse_value(v: float | int | str) -> float:
    """SPICE の値表記 ("4.7k", "220p", "1meg", "10uF") を数値にする。"M" はミリ (SPICE の約束)。"""
    if isinstance(v, (int, float)):
        return float(v)
    m = _VALUE_RE.match(v)
    if not m:
        raise ValueError(f"値を解釈できません: {v!r}")
    num = float(m.group(1))
    suf = m.group(2)
    return num * _SUFFIX[suf.lower()] if suf else num


def format_value(x: float) -> str:
    return repr(float(x))


def _norm(name: str) -> str:
    n = str(name).strip().lower()
    if not n:
        raise ValueError("空の名前は使えません")
    return "0" if n in GROUND_NAMES else n


@dataclass(frozen=True)
class Element:
    kind: str  # SPICE の頭文字 (r c l v i e g f h k) または "opamp"
    name: str  # 頭文字を含む完全な名前 (小文字)
    nodes: tuple[str, ...]
    value: float = 0.0
    ref: tuple[str, ...] = ()  # F/H の制御電源、K の結合インダクタ


@dataclass(frozen=True)
class Output:
    name: str
    kind: str  # "v" (ノード間電圧) または "i" (素子電流)
    targets: tuple[str, ...]  # v: (p, n)、i: (素子名,)


@dataclass
class Circuit:
    title: str = "circuit"
    elements: list[Element] = field(default_factory=list)
    outputs: list[Output] = field(default_factory=list)
    _names: dict[str, Element] = field(default_factory=dict, repr=False)

    # ---- 素子 ------------------------------------------------------------
    def _add(self, kind: str, name: str, nodes, value=0.0, ref=()) -> Circuit:
        letter = "x" if kind == "opamp" else kind
        n = _norm(name)
        if not n.startswith(letter):
            n = letter + n
        if n in self._names:
            raise ValueError(f"素子名が重複しています: {n}")
        el = Element(kind, n, tuple(_norm(x) for x in nodes), float(value), tuple(_norm(r) for r in ref))
        self.elements.append(el)
        self._names[n] = el
        return self

    def _passive(self, kind, name, a, b, value):
        v = parse_value(value)
        if not math.isfinite(v) or v == 0.0:
            raise ValueError(f"{kind}{name}: 値は 0 以外の有限値にしてください ({value!r})")
        return self._add(kind, name, (a, b), v)

    def R(self, name: str, a: str, b: str, value) -> Circuit:
        return self._passive("r", name, a, b, value)

    def C(self, name: str, a: str, b: str, value) -> Circuit:
        return self._passive("c", name, a, b, value)

    def L(self, name: str, a: str, b: str, value) -> Circuit:
        return self._passive("l", name, a, b, value)

    def V(self, name: str, p: str, n: str, dc=0.0) -> Circuit:
        """独立電圧源 (入力)。電流は p から電源を通って n へ流れる向きが正 (SPICE と同じ)。"""
        return self._add("v", name, (p, n), parse_value(dc))

    def I(self, name: str, p: str, n: str, dc=0.0) -> Circuit:  # noqa: E743
        """独立電流源 (入力)。電流は p から電源を通って n へ流れる (p から流れ出る)。"""
        return self._add("i", name, (p, n), parse_value(dc))

    def E(self, name: str, p: str, n: str, cp: str, cn: str, gain) -> Circuit:
        """電圧制御電圧源: v(p,n) = gain · v(cp,cn)。"""
        return self._add("e", name, (p, n, cp, cn), parse_value(gain))

    def G(self, name: str, p: str, n: str, cp: str, cn: str, gm) -> Circuit:
        """電圧制御電流源: gm · v(cp,cn) が p から素子を通って n へ流れる。"""
        return self._add("g", name, (p, n, cp, cn), parse_value(gm))

    def F(self, name: str, p: str, n: str, vctrl: str, gain) -> Circuit:
        """電流制御電流源: gain · i(vctrl) が p から素子を通って n へ流れる。"""
        return self._add("f", name, (p, n), parse_value(gain), ref=(vctrl,))

    def H(self, name: str, p: str, n: str, vctrl: str, r) -> Circuit:
        """電流制御電圧源: v(p,n) = r · i(vctrl)。"""
        return self._add("h", name, (p, n), parse_value(r), ref=(vctrl,))

    def K(self, name: str, l1: str, l2: str, k) -> Circuit:
        """インダクタ間の結合 (M = k √(L1 L2))。"""
        kv = parse_value(k)
        if not 0.0 < abs(kv) <= 1.0:
            raise ValueError(f"結合係数は 0 < |k| <= 1: {k!r}")
        return self._add("k", name, (), kv, ref=(l1, l2))

    def OpAmp(self, name: str, inp: str, inn: str, out: str) -> Circuit:
        """理想オペアンプ (ナレータ・ノレータ対)。v(inp) = v(inn)、入力電流 0、出力電流は任意。"""
        return self._add("opamp", name, (inp, inn, out))

    # ---- 出力 ------------------------------------------------------------
    def output(self, name: str, p: str, n: str = "0") -> Circuit:
        """ノード間電圧 v(p) − v(n) を出力にする。"""
        self.outputs.append(Output(_norm(name), "v", (_norm(p), _norm(n))))
        return self

    def output_current(self, name: str, element: str) -> Circuit:
        """素子の電流を出力にする (V / L / E / H / R / オペアンプ出力)。向きは SPICE と同じ。"""
        self.outputs.append(Output(_norm(name), "i", (_norm(element),)))
        return self

    # ---- 合成 ------------------------------------------------------------
    def include(self, sub: Circuit, prefix: str, ports: dict[str, str], keep_inputs: bool = True) -> Circuit:
        """部分回路を取り込む。`ports` は部分回路のノード名 → この回路のノード名。

        それ以外の内部ノードと素子名には `prefix_` を付ける。部分回路の出力は取り込まない。
        `keep_inputs=False` なら、部分回路の独立電源を取り込まない (ポートを外から駆動するとき)。
        """
        p = _norm(prefix)
        pm = {_norm(k): _norm(v) for k, v in ports.items()}

        def node(x):
            if x == "0":
                return "0"
            return pm.get(x, f"{p}_{x}")

        def ename(el_name):
            return f"{el_name[0]}{p}_{el_name[1:]}"  # 頭文字 (素子の種類) は残す

        for el in sub.elements:
            if el.kind in ("v", "i") and not keep_inputs:
                continue
            new = Element(el.kind, ename(el.name), tuple(node(x) for x in el.nodes), el.value, tuple(ename(r) for r in el.ref))
            if new.name in self._names:
                raise ValueError(f"素子名が重複しています: {new.name}")
            self.elements.append(new)
            self._names[new.name] = new
        return self

    # ---- 参照 ------------------------------------------------------------
    def element(self, name: str) -> Element:
        return self._names[_norm(name)]

    @property
    def nodes(self) -> list[str]:
        """接地以外のノード (出現順)。"""
        seen: dict[str, None] = {}
        for el in self.elements:
            for n in el.nodes:
                if n != "0":
                    seen.setdefault(n, None)
        return list(seen)

    @property
    def inputs(self) -> list[Element]:
        return [el for el in self.elements if el.kind in ("v", "i")]

    @property
    def input_names(self) -> list[str]:
        return [el.name for el in self.inputs]

    @property
    def output_names(self) -> list[str]:
        return [o.name for o in self.outputs]

    # ---- SPICE 入出力 ----------------------------------------------------
    def to_spice(self, sources: dict[str, str] | None = None, analysis: str = "", options: str = "", opamp_gain: float = 1e9) -> str:
        """SPICE (ngspice) のデッキを作る。

        `sources` は入力名 → 電源の値の記述 (例: "PWL(...)"、"DC 0 AC 1")。無い入力は DC 既定値。
        理想オペアンプは利得 `opamp_gain` の VCVS で近似する。
        """
        sources = {_norm(k): v for k, v in (sources or {}).items()}
        lines = [f"* {self.title}"]
        for el in self.elements:
            n = el.nodes
            match el.kind:
                case "r" | "c" | "l":
                    lines.append(f"{el.name} {n[0]} {n[1]} {format_value(el.value)}")
                case "v" | "i":
                    spec = sources.get(el.name, f"DC {format_value(el.value)}")
                    lines.append(f"{el.name} {n[0]} {n[1]} {spec}")
                case "e" | "g":
                    lines.append(f"{el.name} {n[0]} {n[1]} {n[2]} {n[3]} {format_value(el.value)}")
                case "f" | "h":
                    lines.append(f"{el.name} {n[0]} {n[1]} {el.ref[0]} {format_value(el.value)}")
                case "k":
                    lines.append(f"{el.name} {el.ref[0]} {el.ref[1]} {format_value(el.value)}")
                case "opamp":
                    lines.append(f"e{el.name} {n[2]} 0 {n[0]} {n[1]} {format_value(opamp_gain)}")
        if options:
            lines.append(options)
        if analysis:
            lines.append(analysis)
        lines.append(".end")
        return "\n".join(lines) + "\n"

    @classmethod
    def from_spice(cls, text: str, title: str | None = None) -> Circuit:
        """SPICE サブセットを読む (R C L V I E G F H K の 1 行素子、継続行 "+"、コメント "*" / ";")。

        電源は DC 値だけを読む (過渡・AC の指定は無視する)。サブ回路とモデルは未対応。
        """
        raw = text.splitlines()
        first_title = raw[0].strip() if raw else "circuit"
        logical: list[str] = []
        for ln in raw[1:]:
            s = ln.split(";")[0].rstrip()
            if not s.strip() or s.lstrip().startswith("*"):
                continue
            if s.lstrip().startswith("+") and logical:
                logical[-1] += " " + s.lstrip()[1:]
            else:
                logical.append(s.strip())
        c = cls(title or first_title.lstrip("* ").strip() or "circuit")
        for s in logical:
            if s.startswith("."):
                if s.lower().startswith(".end"):
                    break
                continue
            tok = s.split()
            name, kind = tok[0].lower(), tok[0][0].lower()
            match kind:
                case "r" | "c" | "l":
                    c._passive(kind, name, tok[1], tok[2], tok[3])
                case "v" | "i":
                    c._add(kind, name, (tok[1], tok[2]), _dc_of(tok[3:]))
                case "e" | "g":
                    c._add(kind, name, tuple(tok[1:5]), parse_value(tok[5]))
                case "f" | "h":
                    c._add(kind, name, (tok[1], tok[2]), parse_value(tok[4]), ref=(tok[3],))
                case "k":
                    c.K(name, tok[1], tok[2], tok[3])
                case _:
                    raise ValueError(f"未対応の素子です: {s}")
        return c


def _dc_of(tok: list[str]) -> float:
    if not tok:
        return 0.0
    t = [x.lower() for x in tok]
    if t[0] == "dc" and len(t) > 1:
        return parse_value(t[1])
    try:
        return parse_value(t[0])
    except ValueError:
        return 0.0
