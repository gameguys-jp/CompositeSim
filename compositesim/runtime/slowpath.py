"""受像機の遅いパスの実行時実装 (Rust の cdylib、`native/slowpath`) を ctypes で呼ぶ。

定数と初期状態は、作り終えた `Receiver` (NumPy 参照実装) のオブジェクトから読み出して渡す
(較正の結果を含めて同じ値になる)。式は `Receiver._slow_step` と同じで、float64 で計算する。
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..timing import VOLTS_PER_IRE

CRATE = Path(__file__).resolve().parents[2] / "native" / "slowpath"
LIB_NAME = {"win32": "compositesim_slow.dll", "darwin": "libcompositesim_slow.dylib"}.get(sys.platform, "libcompositesim_slow.so")

# パラメータの順番 (lib.rs の `SlowPath::from_params` と同じ)。p_nom は表示の 1 ラインの周期 (`Receiver.P_v`、縦の行の間隔)
PARAMS = [
    "p_nom", "v_tau", "v_thr", "v_rearm", "v_period", "v_window", "v_t_start",
    "afc_p0", "afc_w", "afc_w_nom", "afc_a", "afc_b", "afc_p_min", "afc_p_max", "afc_t_ref", "afc_win_start", "afc_p",
    "vgate", "vgate_lo", "vgate_hi", "sync_half", "d_sync", "kick_max", "need_o",
    "clamp_on", "clamp_tau", "clamp_gain", "clamp_w0", "clamp_w1",
    "d_c1", "bg0", "bg1", "volts_per_ire",
    "omega0", "alpha", "beta", "lam", "nu_max", "b_target", "acc", "acc_rate", "acc_lo", "acc_hi", "acc_min",
    "killer", "kill_rate", "kill_on", "kill_off", "pll_phi", "pll_t", "pll_nu", "pll_gain", "pll_lock", "pll_color_on",
    "v_top", "height", "field_start", "sep_level0", "line_index", "field_index", "vint_t", "vint_v", "vint_armed",
]  # fmt: skip
# 1 ラインの記録 (lib.rs の `SlowPath::step` の r と同じ)
RECORD = [
    "index", "t_ref", "t_scan", "period", "afc_error", "afc_gated", "field", "y_pos", "row", "clamp_t", "clamp_v",
    "field_t_v", "field_synced", "ch_t", "ch_phi", "ch_omega", "ch_gain", "ch_on", "ch_error", "ch_lock", "ch_amp",
]  # fmt: skip
STATE = ["afc_t_ref", "afc_win_start", "window_end", "vint_t", "vosc_t_start", "line_need", "field_index", "field_start", "kick_max"]
R = {name: i for i, name in enumerate(RECORD)}

_lib = None


def build(quiet: bool = True) -> Path:
    """cargo でビルドする (release)。返り値は DLL のパス。"""
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RuntimeError("cargo が見つかりません (Rust のツールチェインが要ります)")
    subprocess.run([cargo, "build", "--release", "--quiet" if quiet else "-v"], cwd=CRATE, check=True)
    return CRATE / "target" / "release" / LIB_NAME


def _sources_newer(lib: Path) -> bool:
    t = lib.stat().st_mtime
    return any(p.stat().st_mtime > t for p in [*CRATE.glob("src/*.rs"), CRATE / "Cargo.toml"])


def load() -> ctypes.CDLL:
    """DLL を読み込む (無いか、ソースの方が新しければビルドする)。"""
    global _lib
    if _lib is not None:
        return _lib
    path = CRATE / "target" / "release" / LIB_NAME
    if not path.exists() or _sources_newer(path):
        path = build()
    lib = ctypes.CDLL(str(path))
    c_size, c_i64, pd = ctypes.c_size_t, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)
    lib.sp_n_params.restype = lib.sp_n_record.restype = lib.sp_n_state.restype = c_size
    lib.sp_new.argtypes, lib.sp_new.restype = [pd, c_size], ctypes.c_void_p
    lib.sp_free.argtypes = [ctypes.c_void_p]
    lib.sp_push_edges.argtypes = [ctypes.c_void_p, pd, ctypes.POINTER(ctypes.c_int8), c_size]
    run_args = [ctypes.c_void_p, ctypes.c_void_p, c_size, c_size, c_size, c_i64, c_size, pd, c_size]
    lib.sp_run_f32.argtypes = lib.sp_run_f64.argtypes = run_args
    lib.sp_run_f32.restype = lib.sp_run_f64.restype = c_size
    lib.sp_state.argtypes = [ctypes.c_void_p, pd]
    if (lib.sp_n_params(), lib.sp_n_record(), lib.sp_n_state()) != (len(PARAMS), len(RECORD), len(STATE)):
        raise RuntimeError("Rust 側と Python 側でパラメータ・記録の数が違います (DLL が古い?)")
    _lib = lib
    return lib


def available() -> bool:
    try:
        load()
        return True
    except Exception:  # noqa: BLE001
        return False


def params_from_receiver(rx) -> np.ndarray:
    """作り終えた `Receiver` (まだ何も流していない) の定数と初期状態。"""
    cfg, fs = rx.config, rx.fs
    afc, pll, vint, vosc = rx.afc, rx.pll, rx.vint, rx.vosc
    w_lo, w_hi = (r * cfg.sync_width * fs for r in cfg.afc_vgate_width)
    need_o = max(cfg.clamp_window[1], cfg.burst_gate[1] + rx.d_c1 / fs) * fs
    p = {
        "p_nom": rx.P_v, "v_tau": vint.tau, "v_thr": vint.thr, "v_rearm": vint.rearm,
        "v_period": vosc.period, "v_window": vosc.window, "v_t_start": vosc.t_start,
        "afc_p0": afc.P0, "afc_w": afc.W, "afc_w_nom": afc.w_nom, "afc_a": afc.a, "afc_b": afc.b,
        "afc_p_min": afc.P_min, "afc_p_max": afc.P_max, "afc_t_ref": afc.t_ref, "afc_win_start": afc.win_start, "afc_p": afc.P,
        "vgate": float(cfg.afc_vgate), "vgate_lo": w_lo, "vgate_hi": w_hi, "sync_half": 0.5 * cfg.sync_width * fs,
        "d_sync": rx.d_sync, "kick_max": rx.kick_max, "need_o": need_o,
        "clamp_on": float(cfg.clamp), "clamp_tau": rx.tau_clamp, "clamp_gain": cfg.clamp_gain,
        "clamp_w0": cfg.clamp_window[0] * fs, "clamp_w1": cfg.clamp_window[1] * fs,
        "d_c1": rx.d_c1, "bg0": cfg.burst_gate[0] * fs, "bg1": cfg.burst_gate[1] * fs, "volts_per_ire": VOLTS_PER_IRE,
        "omega0": pll.omega0, "alpha": pll.alpha, "beta": pll.beta, "lam": pll.lam, "nu_max": pll.nu_max,
        "b_target": pll.b_target, "acc": float(pll.acc), "acc_rate": pll.acc_rate, "acc_lo": pll.acc_range[0],
        "acc_hi": pll.acc_range[1], "acc_min": pll.acc_min, "killer": float(pll.killer), "kill_rate": pll.kill_rate,
        "kill_on": pll.kill_on, "kill_off": pll.kill_off, "pll_phi": pll.phi, "pll_t": pll.t, "pll_nu": pll.nu,
        "pll_gain": pll.gain, "pll_lock": pll.lock, "pll_color_on": float(pll.color_on),
        "v_top": cfg.v_top, "height": cfg.height, "field_start": rx.field_start, "sep_level0": rx.sep.level0,
        "line_index": rx.line_index, "field_index": rx.field_index, "vint_t": vint.t, "vint_v": vint.v,
        "vint_armed": float(vint.armed),
    }  # fmt: skip
    if rx.clamp_t != [0.0] or rx.line_index:
        raise ValueError("遅いパスは、何も流していない受像機から作ってください")
    return np.array([float(p[name]) for name in PARAMS])


class SlowPath:
    """Rust の遅いパス 1 つ (受像機 1 台分)。"""

    def __init__(self, params: np.ndarray, max_lines: int = 1024):
        self.lib = load()
        p = np.ascontiguousarray(params, dtype=np.float64)
        self._h = self.lib.sp_new(p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(p))
        if not self._h:
            raise RuntimeError("sp_new に失敗しました")
        self.out = np.empty((max_lines, len(RECORD)))
        self._state = np.empty(len(STATE))

    @classmethod
    def from_receiver(cls, rx, **kw) -> SlowPath:
        return cls(params_from_receiver(rx), **kw)

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self.lib.sp_free(h)
            self._h = None

    def push_edges(self, t: np.ndarray, lvl: np.ndarray) -> None:
        t = np.ascontiguousarray(t, dtype=np.float64)
        lvl = np.ascontiguousarray(lvl, dtype=np.int8)
        if len(t):
            self.lib.sp_push_edges(self._h, t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                   lvl.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), len(t))  # fmt: skip

    def run_ptr(self, ptr: int, dtype, stride: int, hp_off: int, c_off: int, start: int, length: int) -> np.ndarray:
        """信号のポインタ (固定されたホストのメモリ) を渡して、処理できるラインを全部処理する。返り値 (n, len(RECORD))。"""
        fn = self.lib.sp_run_f32 if dtype == np.float32 else self.lib.sp_run_f64
        outs = []
        while True:
            n = fn(self._h, ctypes.c_void_p(ptr), stride, hp_off, c_off, int(start), int(length),
                   self.out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(self.out))  # fmt: skip
            outs.append(self.out[:n].copy())
            if n < len(self.out):
                break
        return np.concatenate(outs) if len(outs) > 1 else outs[0]

    def run(self, data: np.ndarray, start: int) -> np.ndarray:
        """data: (N, 2) の (hp, c) (float32 か float64、行優先)。絶対番号 start から。"""
        data = np.ascontiguousarray(data)
        if data.dtype not in (np.float32, np.float64) or data.ndim != 2 or data.shape[1] != 2:
            raise ValueError("data は (N, 2) の float32 / float64")
        return self.run_ptr(data.ctypes.data, data.dtype, 2, 0, 1, start, len(data))

    def state(self) -> dict[str, float]:
        self.lib.sp_state(self._h, self._state.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return dict(zip(STATE, self._state.tolist()))
