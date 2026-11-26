"""Ref-1 の軽い版 (モード L、`circuit/ref1_light.py`): 係数の性質、線形化した鎖との一致、非線形の鎖との差。

軽い版の係数を作るのに、基準の絵の周期定常 (非線形の鎖を 3 フレーム) で 2 分ほどかかる (`out/cache` に保存して使い回す)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from compositesim.circuit.ref1_light import _Lin, build_light, simulate_light
from compositesim.circuit.ref1_sim import Ref1Model, oscillator_grid
from compositesim.patterns import color_bars
from compositesim.timing import VOLTS_PER_IRE, ntsc_240p

CACHE = Path(__file__).resolve().parents[1] / "out" / "cache"


@pytest.fixture(scope="module")
def light():
    tm = ntsc_240p()
    T, _ = oscillator_grid()
    model = Ref1Model(tm, T)
    return model, build_light(model, ds=10)


def test_light_structure(light):
    """係数の性質: 画素の応答は DAC の値に比例 (重み 1, 2, 4, 8)、周期定常に収束、遅いモードは残りより遅い、切った誤差が tol 以下。"""
    _, lm = light
    inf = lm.info
    assert inf["bit_prop"] < 1e-6
    assert np.allclose(inf["wts"], [1, 2, 4, 8], rtol=1e-6)
    assert inf["shoot_res"][-1] < 1e-5
    assert lm.bound <= 1e-5
    assert inf["lam_next"] < np.abs(np.linalg.eigvals(lm.As)).min()
    assert inf["jac_spread"] < 3e-3  # 灰色の有効画面で表の微分はほぼ一定
    # 4 種類の画素の位相がそろう (画素の先頭は偶数のサンプル)
    rr, jj = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    assert set(np.unique(lm.phase(rr, jj))) == {0, 1, 2, 3}


def test_light_matches_linearized(light):
    """軽い版の式 (FIR + 遅いモード) を、線形化した鎖をそのまま回した応答と比べる (2 行に乱数の画素、ほかは灰色)。

    画面の中の画素だけなら、違いは速いモードを Lf で切った分 (上限 `bound`) と変調器の中心差分 (O(ε²)) だけ。
    有効画面の端の画素は、基準の灰色の帰線 → 灰色の過渡で変調器の入力が 6 mV ほど動き、線形化の点がずれる (軽い版は
    画面の中の応答を使う)。その分は 1e-4 V (0.012 IRE) ほどで、線形化そのものの誤差 (0.4 IRE ほど) よりずっと小さい。
    """
    model, lm = light
    lin = _Lin(model)
    rng = np.random.default_rng(5)
    gray = np.full((lm.height, lm.width, 3), lm.ref, dtype=np.int64)
    r = 57
    i0 = lm.s0 + lm.spl * r - 64  # フレームの中の窓の先頭
    nw = 4 * lm.spl
    a = lm.a0 + i0
    ref_in = lin.inputs(a, nw, gray)
    yb, _ = simulate_light(lm, [gray], x0=np.zeros(lm.ds))
    for cols, tol in ((slice(8, lm.width - 8), 1.5 * lm.bound), (slice(None), 2e-4)):
        codes = gray.copy()
        codes[r : r + 2, cols] = rng.integers(0, 16, codes[r : r + 2, cols].shape)
        d = lin.deviation(a, nw, ref_in, codes)
        y_lin, _ = lin.out_lin(lm.info["Jm"], *(x[None] for x in d))
        ya, _ = simulate_light(lm, [codes], x0=np.zeros(lm.ds))
        y_light = (ya[0] - yb[0])[i0 : i0 + nw]
        assert np.abs(y_light).max() > 0.1
        assert np.abs(y_light - y_lin[0]).max() < tol, cols


def test_light_close_to_full(light):
    """カラーバー (75 %) の 1 フレームを、非線形の鎖 (直流の動作点から、表の参照) と比べる。

    線形化の誤差 (灰色から遠い色・エッジの非線形) を許す: 実測は最大 1.2 IRE、実効値 0.43 IRE。先頭の 2000 サンプルは
    直流の動作点から始めた速い過渡 (軽い版は遅いモードだけ持ち越す) なので除く。
    """
    model, lm = light
    codes = model.gen.quantize(color_bars(lm.width, lm.height, 0.75))
    path = CACHE / f"light_full_bars75_{lm.a0}_{lm.n}.npy"
    if path.exists():
        yf = np.load(path)
    else:
        yf = model.simulate(lm.a0, lm.n, codes, method="table").y
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, yf)
    yl, _ = simulate_light(lm, [codes])
    e = (yl[0] - yf)[2000:] / VOLTS_PER_IRE
    assert np.abs(e).max() < 2.0
    assert np.sqrt(np.mean(e**2)) < 0.6
