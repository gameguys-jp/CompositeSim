import numpy as np
import pytest

from compositesim.circuit import Circuit, build_mna, parse_value
from compositesim.circuit.library import LINEAR_BLOCKS, rc_lowpass


@pytest.mark.parametrize(
    "text, value",
    [("4.7k", 4700.0), ("220p", 220e-12), ("1meg", 1e6), ("1M", 1e-3), ("10uF", 10e-6), ("2.2µ", 2.2e-6),
     ("1e3", 1000.0), ("-3.3n", -3.3e-9), ("75", 75.0), ("1kOhm", 1000.0), (5, 5.0)],
)
def test_parse_value(text, value):
    assert parse_value(text) == pytest.approx(value, rel=1e-12)


def test_parse_value_rejects_garbage():
    with pytest.raises(ValueError):
        parse_value("abc")


def test_names_and_prefixes():
    c = Circuit("t")
    c.R("1", "A", "B", "1k").C("C2", "b", "gnd", "1n")
    assert c.element("r1").nodes == ("a", "b")
    assert c.element("c2").nodes == ("b", "0")  # gnd → 0、大文字小文字は区別しない
    with pytest.raises(ValueError):
        c.R("r1", "a", "0", 1.0)  # 名前の重複
    with pytest.raises(ValueError):
        c.C("x", "a", "0", 0.0)  # 0 の素子値


def _same_response(c1: Circuit, c2: Circuit, rtol=1e-9):
    f = np.logspace(3, 8, 31)
    h1, h2 = build_mna(c1).freq_response(f), build_mna(c2).freq_response(f)
    np.testing.assert_allclose(h1, h2, rtol=rtol, atol=rtol * np.abs(h1).max())


@pytest.mark.parametrize("name", [n for n in LINEAR_BLOCKS if n != "rgb_matrix"])
def test_spice_roundtrip(name):
    c = LINEAR_BLOCKS[name]()
    back = Circuit.from_spice(c.to_spice())
    for o in c.outputs:
        back.output(o.name, *o.targets)
    _same_response(c, back)


def test_spice_roundtrip_opamp_becomes_high_gain_vcvs():
    c = LINEAR_BLOCKS["rgb_matrix"]()
    back = Circuit.from_spice(c.to_spice(opamp_gain=1e9))
    for o in c.outputs:
        back.output(o.name, *o.targets)
    _same_response(c, back, rtol=1e-7)


def test_from_spice_continuation_and_comments():
    text = """title line
* comment
V1 in 0 DC 1.5 AC 1
R1 in out 1k ; inline comment
C1 out
+ 0 1n
.tran 1n 1u
.end
"""
    c = Circuit.from_spice(text)
    assert [el.name for el in c.elements] == ["v1", "r1", "c1"]
    assert c.element("v1").value == 1.5
    assert c.element("c1").nodes == ("out", "0")


def test_include_subcircuit():
    """1 段の RC を 2 回取り込むと、2 段の RC はしごになる。"""
    stage = Circuit("stage").R("1", "i", "o", "1k").C("1", "o", "0", "1n")
    c = Circuit("two").V("in", "in", "0")
    c.include(stage, "s1", {"i": "in", "o": "mid"}).include(stage, "s2", {"i": "mid", "o": "out"}).output("out", "out")
    assert {el.name for el in c.elements} == {"vin", "rs1_1", "cs1_1", "rs2_1", "cs2_1"}
    direct = Circuit("d").V("in", "in", "0").R("a", "in", "mid", "1k").C("a", "mid", "0", "1n")
    direct.R("b", "mid", "out", "1k").C("b", "out", "0", "1n").output("out", "out")
    _same_response(c, direct)


def test_rc_lowpass_netlist():
    deck = rc_lowpass().to_spice({"vin": "PWL(0 0 1n 1)"}, ".tran 1n 1u")
    assert "vin in 0 PWL(0 0 1n 1)" in deck
    assert "r1 in out 1000.0" in deck
    assert deck.rstrip().endswith(".end")
