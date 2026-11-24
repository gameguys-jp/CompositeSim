"""本番のランタイム (Rust + wgpu の cdylib、`native/runtime`) を ctypes で呼ぶ (試験と計測用)。

DLL が無いか、ソース (Rust・WGSL) の方が新しければ cargo でビルドする。
"""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

CRATE = Path(__file__).resolve().parents[2] / "native" / "runtime"
LIB_NAME = {"win32": "compositesim_rt.dll", "darwin": "libcompositesim_rt.dylib"}.get(sys.platform, "libcompositesim_rt.so")
INFO_LEN = 1 << 20
ERR_LEN = 4096  # 毎フレームの呼び出しのエラーの文字列 (大きいと確保と 0 埋めが重い)

_lib = None


def available() -> bool:
    return shutil.which("cargo") is not None or (CRATE / "target" / "release" / LIB_NAME).exists()


def build(quiet: bool = True) -> Path:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RuntimeError("cargo が見つかりません (Rust のツールチェインが要ります)")
    subprocess.run(
        [cargo, "build", "--release", "--quiet" if quiet else "-v"],
        cwd=CRATE,
        check=True,
    )
    return CRATE / "target" / "release" / LIB_NAME


def _sources_newer(lib: Path) -> bool:
    t = lib.stat().st_mtime
    src = [
        *CRATE.glob("src/**/*.rs"),
        *CRATE.glob("src/**/*.wgsl"),
        CRATE / "Cargo.toml",
    ]
    src += [*CRATE.parent.glob("slowpath/src/*.rs")]
    return any(p.stat().st_mtime > t for p in src)


def load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    path = CRATE / "target" / "release" / LIB_NAME
    if not path.exists() or _sources_newer(path):
        path = build()
    lib = ctypes.CDLL(str(path))
    c_size, c_char_p, c_int = ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int
    lib.csrt_linear_run.argtypes = [c_char_p, c_char_p, c_char_p, c_int, c_size, ctypes.c_void_p, c_size, ctypes.c_void_p, c_size,
                                    ctypes.c_char_p, c_size]  # fmt: skip
    lib.csrt_linear_run.restype = c_int
    lib.csrt_ref1_run.argtypes = [
        c_char_p,
        c_char_p,
        c_int,
        c_size,
        ctypes.c_void_p,
        c_size,
        ctypes.c_char_p,
        c_size,
    ]
    lib.csrt_ref1_run.restype = c_int
    lib.csrt_chain_run.argtypes = [c_char_p, c_char_p, c_int, c_size, ctypes.c_void_p, c_size, ctypes.c_void_p, c_size, ctypes.c_void_p, ctypes.c_void_p, c_size, c_size,
                                   ctypes.c_char_p, c_size]  # fmt: skip
    lib.csrt_chain_run.restype = c_int
    lib.csrt_chain_new.argtypes = [c_char_p, c_char_p, ctypes.c_char_p, c_size]
    lib.csrt_chain_new.restype = ctypes.c_void_p
    lib.csrt_chain_free.argtypes = [ctypes.c_void_p]
    lib.csrt_chain_free.restype = None
    lib.csrt_chain_size.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.csrt_chain_size.restype = None
    lib.csrt_chain_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_size, ctypes.c_char_p, c_size]
    lib.csrt_chain_step.restype = c_int
    lib.csrt_chain_submit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_size, ctypes.c_char_p, c_size]
    lib.csrt_chain_submit.restype = c_int
    lib.csrt_chain_flush.argtypes = [ctypes.c_void_p, ctypes.c_char_p, c_size]
    lib.csrt_chain_flush.restype = c_int
    lib.csrt_chain_read_rgba.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_size, ctypes.c_char_p, c_size]
    lib.csrt_chain_read_rgba.restype = c_int
    lib.csrt_chain_read_yuv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_size, ctypes.c_char_p, c_size]
    lib.csrt_chain_read_yuv.restype = c_int
    lib.csrt_chain_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p, c_size]
    lib.csrt_chain_info.restype = None
    _lib = lib
    return lib


def _info():
    return ctypes.create_string_buffer(INFO_LEN)


def _check(rc: int, info) -> dict:
    s = info.value.decode("utf-8", errors="replace")
    if rc != 0:
        raise RuntimeError(s)
    return json.loads(s) if s else {}


def linear_run(
    bundle: Path,
    name: str,
    inputs: np.ndarray,
    p: int,
    backend: str = "",
    checked: bool = False,
) -> tuple[np.ndarray, dict]:
    """線形ブロック 1 つを流す。inputs: (frames, n, n_sig) の float32 (bits なら (frames, n) の uint32)。返り値 (frames, n, p)。"""
    lib = load()
    inp = np.ascontiguousarray(inputs)
    if inp.dtype not in (np.float32, np.uint32):
        raise TypeError("inputs は float32 か uint32")
    frames, n = inp.shape[:2]
    out = np.zeros((frames, n, p), dtype=np.float32)
    info = _info()
    rc = lib.csrt_linear_run(str(bundle).encode(), name.encode(), backend.encode(), int(checked), frames, inp.ctypes.data, inp.size,
                             out.ctypes.data, out.size, info, INFO_LEN)  # fmt: skip
    return out, _check(rc, info)


def ref1_run(bundle: Path, frames: int, n: int, backend: str = "", checked: bool = False) -> tuple[np.ndarray, dict]:
    """Ref-1 の生成側 (`export.export_ref1` のバンドル) を frames フレーム流す。返り値 (frames, n) [V]。"""
    lib = load()
    out = np.zeros((frames, n), dtype=np.float32)
    info = _info()
    rc = lib.csrt_ref1_run(
        str(bundle).encode(),
        backend.encode(),
        int(checked),
        frames,
        out.ctypes.data,
        out.size,
        info,
        INFO_LEN,
    )
    return out, _check(rc, info)


def chain_run(bundle: Path, frames: int, shape: tuple[int, int], x: np.ndarray | None = None, backend: str = "", checked: bool = False,
              max_rows: int = 0) -> tuple[np.ndarray, dict, np.ndarray | None, np.ndarray | None]:  # fmt: skip
    """鎖 (`export.export_chain`、または受像機だけの `export.export_receiver` のバンドル) を frames ブロック回す。

    x: ホストの信号源なら (frames, n) の入力。返り値: (最後の表示 (2H, W, 3)、情報、描いた順の行 (k, W, 3)、その行の番号 (k,))。
    max_rows = 0 なら行は返さない (None)。最後のブロックはカーネルごとの時間を測る (max_rows = 0 のとき)。
    """
    lib = load()
    inp = None if x is None else np.ascontiguousarray(x, dtype=np.float32)
    disp = np.zeros((*shape, 3), dtype=np.float32)
    rows = np.zeros((max(max_rows, 1), shape[1], 3), dtype=np.float32)
    idx = np.zeros(max(max_rows, 1), dtype=np.int32)
    info = _info()
    rc = lib.csrt_chain_run(str(bundle).encode(), backend.encode(), int(checked), frames, None if inp is None else inp.ctypes.data,
                            0 if inp is None else inp.size, disp.ctypes.data, disp.size, rows.ctypes.data if max_rows else None,
                            idx.ctypes.data if max_rows else None, max_rows, shape[1] * 3, info, INFO_LEN)  # fmt: skip
    res = _check(rc, info)
    if not max_rows:
        return disp, res, None, None
    k = res["n_rows"]
    return disp, res, rows[:k], idx[:k]


class NativeChain:
    """エミュレータ向けの C ABI (`csrt_chain_*`) を Python から使う (試験と CLI 用)。"""

    def __init__(self, bundle: Path, backend: str = ""):
        self.lib = load()
        self._err = ctypes.create_string_buffer(ERR_LEN)
        err = self._err
        self.h = self.lib.csrt_chain_new(str(bundle).encode(), backend.encode(), err, ERR_LEN)
        if not self.h:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        sz = np.zeros(4, dtype=np.uint32)
        self.lib.csrt_chain_size(self.h, sz.ctypes.data)
        self.n, self.H2, self.W, self.host_source = int(sz[0]), int(sz[1]), int(sz[2]), bool(sz[3])

    def close(self) -> None:
        if self.h:
            self.lib.csrt_chain_free(self.h)
            self.h = None

    def __del__(self):
        self.close()

    def step(self, x: np.ndarray | None = None) -> None:
        err = self._err
        inp = None if x is None else np.ascontiguousarray(x, dtype=np.float32)
        rc = self.lib.csrt_chain_step(self.h, None if inp is None else inp.ctypes.data, 0 if inp is None else inp.size, err, ERR_LEN)
        if rc:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))

    def submit(self, x: np.ndarray | None = None) -> None:
        """パイプライン化した 1 フレーム (表示は 1 フレーム遅れる。最後に flush)。"""
        err = self._err
        inp = None if x is None else np.ascontiguousarray(x, dtype=np.float32)
        rc = self.lib.csrt_chain_submit(self.h, None if inp is None else inp.ctypes.data, 0 if inp is None else inp.size, err, ERR_LEN)
        if rc:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))

    def flush(self) -> None:
        err = self._err
        if self.lib.csrt_chain_flush(self.h, err, ERR_LEN):
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))

    def rgba(self) -> np.ndarray:
        """表示 (2H, W, 4) の uint8。"""
        out = np.zeros(self.H2 * self.W, dtype=np.uint32)
        err = self._err
        if self.lib.csrt_chain_read_rgba(self.h, out.ctypes.data, out.size, err, ERR_LEN):
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        return out.view(np.uint8).reshape(self.H2, self.W, 4)

    def yuv(self) -> np.ndarray:
        """表示 (2H, W, 3) の YUV (IRE)。"""
        out = np.zeros((self.H2, self.W, 3), dtype=np.float32)
        err = self._err
        if self.lib.csrt_chain_read_yuv(self.h, out.ctypes.data, out.size, err, ERR_LEN):
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        return out

    def info(self) -> dict:
        buf = self._err
        self.lib.csrt_chain_info(self.h, buf, ERR_LEN)
        return json.loads(buf.value.decode("utf-8", errors="replace"))
