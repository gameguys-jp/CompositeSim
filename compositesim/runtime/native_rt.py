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
