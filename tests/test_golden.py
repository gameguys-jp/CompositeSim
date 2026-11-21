"""ngspice (ゴールデン) との突き合わせ。ngspice がなければスキップする。`-m "not ngspice"` で除外できる。"""

import numpy as np
import pytest

from compositesim.circuit.golden import compare_ac, compare_transient, random_levels
from compositesim.circuit.library import LINEAR_BLOCKS
from compositesim.circuit.spice import find_ngspice
from compositesim.timing import FSC_NTSC

pytestmark = [pytest.mark.ngspice, pytest.mark.skipif(find_ngspice() is None, reason="ngspice がない")]

T = 1 / (8 * FSC_NTSC)
N = 400


@pytest.mark.parametrize("name", list(LINEAR_BLOCKS))
def test_ac_matches_ngspice(name):
    # 理想オペアンプは ngspice では利得 1e9 の VCVS になるので、その分だけ差が出る
    tol = 1e-7 if name == "rgb_matrix" else 1e-8
    assert compare_ac(LINEAR_BLOCKS[name]()).max_rel_error < tol


@pytest.mark.parametrize("name", list(LINEAR_BLOCKS))
def test_transient_matches_ngspice(name):
    ckt = LINEAR_BLOCKS[name]()
    vals = random_levels(len(ckt.input_names), N, seed=1)
    r = compare_transient(ckt, np.arange(N) * T, vals, N * T, T / 64)
    assert r.max_rel_error < 3e-4  # ngspice 側の積分誤差 (下の収束テストを参照)
    assert r.rms_rel_error < 1e-4


def test_ngspice_converges_to_exact_solution():
    """ngspice の刻みを 1/16 にすると、厳密解との差が 2 次で縮む (差は ngspice 側の誤差である)。"""
    ckt = LINEAR_BLOCKS["chroma_bpf"]()
    vals = random_levels(1, N, seed=1)
    tb = np.arange(N) * T
    coarse = compare_transient(ckt, tb, vals, N * T, T / 16).max_rel_error
    fine = compare_transient(ckt, tb, vals, N * T, T / 256).max_rel_error
    assert fine < coarse / 30
