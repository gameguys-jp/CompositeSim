"""Ref-3 の軽い版 (モード L、`circuit/ref3_light.py`): クランプの偏差 δV が厳密なこと、δV の分の形の一致、非線形の鎖との差。

係数を作るのに、基準の絵の周期定常 (非線形の鎖を 3 フレーム) と画素の応答で 2 分ほどかかる (`out/cache` に保存して使い回す)。
"""

from __future__ import annotations

import numpy as np
import pytest

from compositesim.circuit.ref1_sim import oscillator_grid
from compositesim.circuit.ref3_light import (_Lin3, _reference3, build_light3, clamp_dev, clamp_periodic, dv_esystem,
                                             dv_lifted, dv_response, dv_rowsystem, row_linear, simulate_light3)  # fmt: skip
from compositesim.circuit.ref3_sim import Ref3Model
from compositesim.patterns import color_bars
from compositesim.timing import VOLTS_PER_IRE, ntsc_240p


@pytest.fixture(scope="module")
def light3():
    T, _ = oscillator_grid()
    model = Ref3Model(ntsc_240p(), T)
    lm = build_light3(model)
    gray = np.full((lm.base.height, lm.base.width, 3), lm.base.ref, dtype=np.int64)
    vxg, vdc = clamp_periodic(model, lm.a0, lm.n, gray)
    return model, lm, gray, vxg, vdc


def _bars(model, lm):
    return model.gen.quantize(color_bars(lm.base.width, lm.base.height, 0.75))


def test_light3_structure(light3):
    """係数の性質: 周期定常に収束、画素の速い部分と δV の FIR を切った誤差が上限以下、δV と 1 サンプルの変化の上限。"""
    _, lm = light3[:2]
    assert lm.info["shoot_res"][-1] < 1e-5
    assert lm.info["jac_spread"] < 3e-3
    assert lm.base.bound <= 1e-5 and lm.bound <= 1e-7  # 実測 6.7e-6、9.6e-8 (Lv 32)
    assert 1e-3 < lm.vb < 5e-3 and lm.eb < 2e-5  # 実測 2.8e-3 V、9.8e-6 V
    assert lm.info["clamp_tail"] < 1e-15
    assert lm.base.ds % 2 == 1  # 出力段の閉ループは実の 1 つ (結合コンデンサ) の後が複素の組


def test_light3_clamp_dev_exact(light3):
    """δV (偏差の漸化式、パターンは bf のフレームの周期、δR は灰色のコードからの偏差) が、クランプ (ClampModel) の
    V_x と灰色の絵の V_x の差と一致する (フレームの先頭は直流の定常状態)。"""
    model, lm, _, vxg, _ = light3
    codes = _bars(model, lm)
    codes[100:120] = np.random.default_rng(3).integers(0, 1 << lm.base.dac_bits, codes[100:120].shape)
    dv = clamp_dev(lm, codes, lm.dv0)
    vx = model.clamp_run(model.signals(lm.a0, lm.n + 1, codes))
    assert np.abs(dv).max() > 1e-3
    assert np.abs(dv[: lm.n].T - (vx[:, : lm.n] - vxg)).max() < 1e-15


def test_light3_dv_forms(light3):
    """δV → y の 3 つの形が一致する: サンプルごとの時変の FIR + 閉ループ (`dv_response`)、8 サンプルを 1 行にまとめた
    時不変の系 (`dv_lifted`)、行の差 e で駆動する形 (`dv_esystem`、G δV[8k] は行の先頭の δV)。"""
    model, lm = light3[:2]
    codes = _bars(model, lm)
    dv = clamp_dev(lm, codes, lm.dv0)
    u = dv[1:]
    yv, _, _ = dv_response(lm, u, np.tile(lm.dv0, (lm.lv - 1, 1)), lm.z0)
    A, B, C, D = dv_lifted(lm)
    one = np.kron(np.ones((8, 1)), np.eye(3))
    x = np.linalg.solve(np.eye(A.shape[0]) - A, B @ one @ lm.dv0)
    es = dv_esystem(lm)
    e = np.diff(dv, axis=0).reshape(-1, 24)
    xi = np.zeros(A.shape[0])
    rows = range(0, len(e), 7)  # 行を間引いて比べる (状態は全部の行で進める)
    Y, Ye = [], []
    for k in range(len(e)):
        if k in rows:
            Y.append(C @ x + D @ u[8 * k : 8 * k + 8].reshape(-1))
            Ye.append(es["C"] @ xi + es["G"] @ dv[8 * k] + es["D"] @ e[k])
        x = A @ x + B @ u[8 * k : 8 * k + 8].reshape(-1)
        xi = es["A"] @ xi + es["B"] @ e[k]
    ref = yv.reshape(-1, 8)[list(rows)]
    assert np.abs(yv).max() > 1e-4
    assert np.abs(np.array(Y) - ref).max() < 1e-12
    assert np.abs(np.array(Ye) - ref).max() < 1e-12


def test_light3_row_system(light3):
    """行の中で δV を直線とみなした形 (本番の xl): 行の差 Δ で駆動する系 (`dv_rowsystem`) が、直線にした δV
    (`row_linear`) の `dv_response` と一致し、直線とみなさない式との差が上限 (`export_ref3_light` の bound_row と同じ式) 以下。"""
    from compositesim.runtime.export import l1_gain
    from compositesim.runtime.lti import TapSystem

    model, lm = light3[:2]
    H, W = lm.base.height, lm.base.width
    top = (1 << lm.base.dac_bits) - 1
    rs = dv_rowsystem(lm)
    bound = lm.eb * l1_gain(TapSystem(rs["A"], rs["B0"], rs["C"], rs["D0"], [(c, 0) for c in range(24)]), fast=0.5).sum(axis=1).max()
    assert bound < 1e-4  # 実測 5.3e-5 V (0.0074 IRE)
    uh = np.tile(lm.dv0, (lm.lv - 1, 1))
    half = np.concatenate([np.full((H // 2, W, 3), top), np.zeros((H - H // 2, W, 3), dtype=np.int64)])
    for codes in (_bars(model, lm), half):
        dv = clamp_dev(lm, codes, lm.dv0)
        du = row_linear(dv)
        assert np.abs(du[::8] - dv[::8]).max() == 0
        y, _, _ = dv_response(lm, dv[1:], uh, lm.z0)
        yl, _, _ = dv_response(lm, du[1:], uh, lm.z0)
        assert 1e-6 < np.abs(yl - y).max() <= bound  # 実測 9.1e-6、1.2e-5 V
        dl = dv[8::8] - dv[:-8:8]
        xi = np.zeros(rs["A"].shape[0])
        Y = np.empty((len(dl), 8))
        for k in range(len(dl)):
            Y[k] = rs["C"] @ xi + rs["G"] @ dv[8 * k] + rs["D"] @ dl[k]
            xi = rs["A"] @ xi + rs["B"] @ dl[k]
        assert np.abs(Y.reshape(-1) - yl).max() < 1e-12


def test_light3_close_to_full(light3):
    """灰色の絵の周期定常から始めた非線形の鎖 (表の参照、V_x はクランプの厳密な値) と、軽い版 (状態 0 から) を比べる。

    灰色は同じ (偏差 0)。カラーバー (75 %) は線形化の誤差の分だけ違う (実測 最大 1.5 IRE、実効値 0.36 IRE。Ref-1 の軽い版と
    同じ程度)。直流の動作点から始めると、出力の結合コンデンサの過渡 (78 IRE、時定数 34 ms) の遅いモードの大きさが
    線形化で 13 % ずれる (起動の後の数フレームだけ)。
    """
    model, lm, gray, vxg, vdc = light3
    n, a0 = lm.n, lm.a0
    lin = _Lin3(model, vxg, a0, vdc)
    rf = _reference3(model, lin, a0, n, lin.gray_segment(a0, n), gray, 2, True, None)
    zero = {"x": np.zeros(lm.base.ds), "dv": np.zeros(3), "uh": np.zeros((lm.lv - 1, 3)), "z": np.zeros(lm.A.shape[0])}
    codes = _bars(model, lm)
    m0 = 512
    u1, t1, u2, t2 = lin.inputs(a0 - m0, m0 + n, codes)
    dv = clamp_dev(lm, codes, np.zeros(3))
    dvx = np.zeros((3, m0 + n + 2))
    dvx[:, m0 : m0 + n + 1] = dv.T
    dvx[:, m0 + n + 1] = dv[-1]
    u1[lin.foh1] += dvx
    u2[lin.foh2] += dvx[:, : m0 + n]
    su, sv = lin.front(u1, t1)
    w, pu, yu = lin.drives(u2, t2, lin.mod_ext(a0 - m0, m0 + n, su, sv))
    yn, _, _ = lin.out_nl(w[m0:], pu[m0:], yu[m0:], rf["X0"])
    yl, _ = simulate_light3(lm, [codes], state=zero)
    e = (yl[0] - yn) / VOLTS_PER_IRE
    assert np.abs(e).max() < 2.0
    assert np.sqrt(np.mean(e**2)) < 0.5
