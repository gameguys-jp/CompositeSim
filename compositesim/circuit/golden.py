"""ngspice (ゴールデン) との突き合わせ。

検証の連鎖:
1. 連続時間モデル (MNA → 状態空間 → モーダル形) と ngspice を比べる。
   - AC: 周波数応答。両者とも線形方程式を解くだけなので、丸め誤差の範囲で一致するはず。
   - 過渡: 区分線形入力に対する厳密解 (`ModalSystem.eval_pwl`) を ngspice の時刻点で評価して比べる。
     差は ngspice の時間積分の誤差なので、刻みや許容誤差を締めると減っていく。
2. 離散モデル (ZOH、サブサンプルのエッジ) は、連続時間の厳密解を格子点で評価したものと一致する (テストで確認)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import spice
from .discretize import ModalSystem, pwc_to_pwl
from .mna import compile_circuit
from .netlist import Circuit


@dataclass
class AcResult:
    f: np.ndarray
    h_spice: np.ndarray  # (f, 出力, 入力)
    h_model: np.ndarray

    @property
    def max_rel_error(self) -> float:
        return float(np.abs(self.h_model - self.h_spice).max() / np.abs(self.h_spice).max())


@dataclass
class TranResult:
    t: np.ndarray
    y_spice: np.ndarray  # (出力, 時刻)
    y_model: np.ndarray
    t_pts: np.ndarray
    v_pts: np.ndarray

    @property
    def scale(self) -> float:
        return float(np.abs(self.y_model).max())

    @property
    def max_rel_error(self) -> float:
        return float(np.abs(self.y_model - self.y_spice).max() / self.scale)

    @property
    def rms_rel_error(self) -> float:
        return float(np.sqrt(np.mean((self.y_model - self.y_spice) ** 2)) / self.scale)


def compare_ac(circuit: Circuit, f_start: float = 1e3, f_stop: float = 1e8, points_per_decade: int = 20, model: ModalSystem | None = None) -> AcResult:
    model = model or ModalSystem.from_state_space(compile_circuit(circuit))
    f, hs = spice.ac_response(circuit, f_start, f_stop, points_per_decade)
    return AcResult(f, hs, model.freq_response(f))


def compare_transient(
    circuit: Circuit,
    t_break: np.ndarray,
    values: np.ndarray,
    t_stop: float,
    tmax: float,
    ramp: float = 1e-10,
    options: str = spice.DEFAULT_TRAN_OPTIONS,
    model: ModalSystem | None = None,
    max_eval_points: int = 20000,
) -> TranResult:
    """区分一定の入力 (各エッジを幅 `ramp` の直線にする) で ngspice と比べる。"""
    model = model or ModalSystem.from_state_space(compile_circuit(circuit))
    t_pts, v_pts = pwc_to_pwl(t_break, values, ramp)
    t, ys = spice.transient(circuit, t_pts, v_pts, t_stop, tmax, options)
    if len(t) > max_eval_points:  # 重根ブロックの評価は遅いので、比較点を間引く
        idx = np.unique(np.linspace(0, len(t) - 1, max_eval_points).astype(int))
        t, ys = t[idx], ys[:, idx]
    return TranResult(t, ys, model.eval_pwl(t_pts, v_pts, t), t_pts, v_pts)


def random_levels(n_inputs: int, n_samples: int, hold: int = 8, levels: int = 4, seed: int = 0) -> np.ndarray:
    """`hold` サンプルずつ一定の、乱数の段階値 (0〜0.75)。デジタル出力をまねた試験入力。"""
    rng = np.random.default_rng(seed)
    n_hold = -(-n_samples // hold)
    return np.repeat(rng.integers(0, levels, (n_inputs, n_hold)) / levels, hold, axis=1)[:, :n_samples]


# ---- 図 (開発者向けの確認用 PNG。環境を選ばないようラベルは英語) --------------------------------------------
MODEL_COLOR, SPICE_COLOR = "#2a78d6", "#eb6834"  # 系列 1 (モデル) と 系列 2 (ngspice)


def _style(ax):
    ax.grid(True, color="#e4e3df", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9992")
    ax.tick_params(colors="#55544f", labelsize=8)


def plot_transient(r: TranResult, path, title: str, output: int = 0) -> None:
    """上: 出力波形の重ね描き、下: 差 (モデル − ngspice)。差は別のグラフにする (軸を 2 つ重ねない)。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a0, a1) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    t_us = r.t * 1e6
    a0.plot(t_us, r.y_model[output], color=MODEL_COLOR, linewidth=1.6, label="model (exact)")
    a0.plot(t_us, r.y_spice[output], color=SPICE_COLOR, linewidth=1.0, linestyle=(0, (4, 3)), label="ngspice")
    a0.set_ylabel("output [V]", fontsize=9)
    a0.legend(frameon=False, fontsize=8, loc="upper right")
    a0.set_title(title, fontsize=10, loc="left")
    a1.plot(t_us, (r.y_model[output] - r.y_spice[output]) * 1e6, color=MODEL_COLOR, linewidth=0.8)
    a1.set_ylabel("model − ngspice [µV]", fontsize=9)
    a1.set_xlabel("time [µs]", fontsize=9)
    for ax in (a0, a1):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_ac(r: AcResult, path, title: str, output: int = 0, input_: int = 0) -> None:
    """上: 振幅特性の重ね描き、下: 相対誤差 |H_model − H_spice| / max|H|。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a0, a1) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    hm, hs = r.h_model[:, output, input_], r.h_spice[:, output, input_]
    db = lambda h: 20 * np.log10(np.maximum(np.abs(h), 1e-12))  # noqa: E731
    a0.semilogx(r.f, db(hm), color=MODEL_COLOR, linewidth=1.6, label="model")
    a0.semilogx(r.f, db(hs), color=SPICE_COLOR, linewidth=1.0, linestyle=(0, (4, 3)), label="ngspice")
    a0.set_ylabel("gain [dB]", fontsize=9)
    a0.legend(frameon=False, fontsize=8, loc="lower left")
    a0.set_title(title, fontsize=10, loc="left")
    a1.loglog(r.f, np.maximum(np.abs(hm - hs) / np.abs(hs).max(), 1e-18), color=MODEL_COLOR, linewidth=0.8)
    a1.set_ylabel("relative error", fontsize=9)
    a1.set_xlabel("frequency [Hz]", fontsize=9)
    for ax in (a0, a1):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
