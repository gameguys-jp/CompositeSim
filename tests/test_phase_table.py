"""位相別の表 (同期スイッチ回路の実行時表現) を DK 参照と突き合わせる (CPU のみ)。"""

import numpy as np
import pytest

from compositesim.circuit.library import gilbert_modulator
from compositesim.circuit.nonlinear import NonlinearCircuit
from compositesim.circuit.phase_table import build_phase_table, validate_phase_table
from compositesim.timing import FSC_NTSC

T = 1 / (8 * FSC_NTSC)
TAU = 0.3436  # ロジックの伝搬遅延 (12 ns) の区間内の位置


def drive_with_edges(s, k):
    """キャリアが区間の途中 (τ) で切り替わる駆動。切り替わりは k mod 8 = 0、4 の区間。"""
    car = np.where((k % 8) < 4, 5.0, 0.0)
    edge = np.where(k % 4 == 0, TAU, 0.0)
    u = np.empty((s.shape[0], 6, s.shape[1]))
    u[:, 0], u[:, 1], u[:, 2], u[:, 3], u[:, 4], u[:, 5] = s, car, 5.0 - car, 5.0, 1.6, 3.2
    tau = np.zeros_like(u)
    tau[:, 1] = edge
    tau[:, 2] = edge
    return u, tau


@pytest.fixture(scope="module")
def table():
    dd = NonlinearCircuit(gilbert_modulator()).linearize().discretize(T, {"vsig": "foh"}, 2)
    return dd, build_phase_table(dd, drive_with_edges, 1.3, 1.9, memory=3, n_s=17)


def test_phase_table_with_subsample_edges(table):
    """キャリアのエッジが区間の途中にあっても、表 (2 次元の形) が DK 参照と合う。

    2 次元の形の表は、途中のサンプルから分岐して走らせて作る。分岐の最初の区間のエッジ (前のサンプルの値から変わる)
    を落とすと、誤差が 1 桁以上大きくなる (smooth で 1.7e-2)。
    """
    dd, tab = table
    k = np.arange(320)
    rng = np.random.default_rng(1)
    smooth = 1.6 + 0.25 * np.sin(2 * np.pi * k / 160)
    steps = np.repeat(1.6 + 0.25 * (2 * rng.random(64) - 1), 5)
    assert validate_phase_table(tab, dd, drive_with_edges, smooth, 3)[0] < 1e-3  # エッジなしと同じ 6.3e-4 (n_s = 17、M = 2)
    assert validate_phase_table(tab, dd, drive_with_edges, steps, 0)[0] < 4e-3
