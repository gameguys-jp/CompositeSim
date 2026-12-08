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
ABI_VERSION = 1  # C ABI の版 (`include/compositesim_rt.h` の CSRT_ABI_VERSION、`lib.rs` の ABI_VERSION と同じ)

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


def _sources_newer(lib: Path, extra: tuple[Path, ...] = ()) -> bool:
    t = lib.stat().st_mtime
    src = [
        *CRATE.glob("src/**/*.rs"),
        *CRATE.glob("src/**/*.wgsl"),
        CRATE / "Cargo.toml",
    ]
    src += [*CRATE.parent.glob("slowpath/src/*.rs"), *extra]
    return any(p.stat().st_mtime > t for p in src)


# 「送信だけ」のモード: 受像側の PC のアプリ (native/tv) と、エミュレータの機械の送り手 (native/link、C)
TV_CRATE = CRATE.parent / "tv"
TV_EXE = TV_CRATE / "target" / "release" / ("csrt_tv.exe" if sys.platform == "win32" else "csrt_tv")
LINK_DIR = CRATE.parent / "link"


def tv_exe(quiet: bool = True) -> Path:
    """受像側のアプリ (csrt_tv)。無いか、ソース (ランタイムを含む) の方が新しければ cargo でビルドする。"""
    extra = (*TV_CRATE.glob("src/**/*.rs"), TV_CRATE / "Cargo.toml")
    if not TV_EXE.exists() or _sources_newer(TV_EXE, extra):
        cargo = shutil.which("cargo")
        if cargo is None:
            raise RuntimeError("cargo が見つかりません (Rust のツールチェインが要ります)")
        subprocess.run([cargo, "build", "--release", "--quiet" if quiet else "-v"], cwd=TV_CRATE, check=True)
    return TV_EXE


def load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    path = CRATE / "target" / "release" / LIB_NAME
    if not path.exists() or _sources_newer(path):
        path = build()
    lib = ctypes.CDLL(str(path))
    lib.csrt_abi_version.argtypes = []
    lib.csrt_abi_version.restype = ctypes.c_uint32
    if lib.csrt_abi_version() != ABI_VERSION:
        raise RuntimeError(f"{path}: C ABI の版 {lib.csrt_abi_version()} がこのモジュールの版 {ABI_VERSION} と違います")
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
    lib.csrt_chain_set_depth.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, c_size]
    lib.csrt_chain_set_depth.restype = c_int
    lib.csrt_chain_read_rgba.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_size, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, c_size]
    lib.csrt_chain_pixel_size.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.csrt_chain_pixel_size.restype = c_int
    lib.csrt_chain_set_pixels.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_size, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, c_size,
                                          ctypes.c_char_p, c_size]  # fmt: skip
    lib.csrt_chain_set_pixels.restype = c_int
    lib.csrt_chain_set_palette.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_size, ctypes.c_char_p, c_size]
    lib.csrt_chain_set_palette.restype = c_int
    lib.csrt_chain_read_rgba.restype = c_int
    lib.csrt_chain_map_rgba.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, c_size]
    lib.csrt_chain_map_rgba.restype = c_int
    lib.csrt_chain_read_yuv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, c_size, ctypes.c_char_p, c_size]
    lib.csrt_chain_read_yuv.restype = c_int
    lib.csrt_chain_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p, c_size]
    lib.csrt_chain_info.restype = None
    lib.csrt_chain_set_param.argtypes = [ctypes.c_void_p, c_char_p, ctypes.c_double, ctypes.c_char_p, c_size]
    lib.csrt_chain_set_param.restype = c_int
    lib.csrt_chain_get_param.argtypes = [ctypes.c_void_p, c_char_p, ctypes.POINTER(ctypes.c_double)]
    lib.csrt_chain_get_param.restype = c_int
    lib.csrt_chain_param_info.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, c_size, ctypes.c_void_p]
    lib.csrt_chain_param_info.restype = c_int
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


def ref1_run(bundle: Path, frames: int, n: int, backend: str = "", checked: bool = False,
             pixels: np.ndarray | None = None) -> tuple[np.ndarray, dict]:  # fmt: skip
    """生成側 (`export.export_ref1`・`export_ref1_light`・`export_ref2` のバンドル) を frames フレーム流す。返り値 (frames, n) [V]。

    pixels: フレームごとの画素。(frames, 行, 横, 4) の RGBA8 か、(frames, 行, 横) のパレットの番号 (Ref-2)。
    なければバンドルの画素のまま。
    """
    lib = load()
    out = np.zeros((frames, n), dtype=np.float32)
    info = _info()
    pix = None if pixels is None else np.ascontiguousarray(pixels, dtype=np.uint8)
    if pix is not None and (len(pix) != frames or not (pix.ndim == 3 or (pix.ndim == 4 and pix.shape[-1] == 4))):
        raise ValueError("pixels は (frames, 行, 横, 4) の RGBA8 か (frames, 行, 横) のパレットの番号")
    rc = lib.csrt_ref1_run(
        str(bundle).encode(),
        backend.encode(),
        int(checked),
        frames,
        None if pix is None else pix.ctypes.data,
        0 if pix is None else pix.size,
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

    def set_depth(self, depth: int) -> None:
        """パイプラインの深さ (1 か 2)。submit は depth 個前のフレームを待ち、表示は depth − 1 個前に渡したフレームまで。"""
        self._check(self.lib.csrt_chain_set_depth(self.h, depth, self._err, ERR_LEN))

    def _check(self, rc: int) -> None:
        if rc:
            raise RuntimeError(self._err.value.decode("utf-8", errors="replace"))

    def rgba(self, row0: int = 0, row_step: int = 1, out: np.ndarray | None = None) -> np.ndarray:
        """段 2 を送り終えた最新のブロックの表示 (行 row0 から row_step おき、W, 4) の uint8。
        out (同じ形の C 順の uint8) を渡すとそこに書く (エミュレータのように出力を使い回す計測用)。"""
        rows = -(-(self.H2 - row0) // row_step)
        if out is None:
            out = np.zeros((rows, self.W, 4), dtype=np.uint8)
        if out.shape != (rows, self.W, 4) or out.dtype != np.uint8 or not out.flags.c_contiguous:
            raise ValueError("out の形が違います")
        self._check(self.lib.csrt_chain_read_rgba(self.h, out.ctypes.data, rows * self.W, row0, row_step, self._err, ERR_LEN))
        return out

    def rgba_mapped(self) -> np.ndarray:
        """`rgba()` と同じ表示 (2H, W, 4) を、写さずに見る (`csrt_chain_map_rgba`)。次の submit / step まで有効な view。"""
        p = ctypes.c_void_p()
        self._check(self.lib.csrt_chain_map_rgba(self.h, ctypes.byref(p), self._err, ERR_LEN))
        buf = (ctypes.c_uint8 * (self.H2 * self.W * 4)).from_address(p.value)
        return np.frombuffer(buf, dtype=np.uint8).reshape(self.H2, self.W, 4)

    PIX_RGBA8, PIX_CODE16, PIX_INDEX8, PIX_CODE32 = 0, 1, 2, 3

    def pixel_size(self) -> tuple[int, int, int] | None:
        """映像チップの出力 (横の画素数、行数、DAC のビット数)。Ref-1 の回路がなければ None。"""
        out = np.zeros(3, dtype=np.uint32)
        if self.lib.csrt_chain_pixel_size(self.h, out.ctypes.data):
            return None
        return int(out[0]), int(out[1]), int(out[2])

    def set_pixels(self, pix: np.ndarray, fmt: int | None = None) -> None:
        """次に送るフレームの画素。(H, W, 4) uint8 / (H, W) uint32 は RGBA8、(H, W) uint16 は DAC のコード、(H, W) uint8 はパレット番号。
        広い DAC の DAC のコード (u32) は fmt=PIX_CODE32 を渡す。"""
        a = np.asarray(pix)
        if fmt is None:
            if a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 4:
                fmt, a = self.PIX_RGBA8, a.view(np.uint32)[..., 0]
            elif a.dtype == np.uint32 and a.ndim == 2:
                fmt = self.PIX_RGBA8
            elif a.dtype == np.uint16 and a.ndim == 2:
                fmt = self.PIX_CODE16
            elif a.dtype == np.uint8 and a.ndim == 2:
                fmt = self.PIX_INDEX8
            else:
                raise ValueError(f"画素の形 {a.shape} {a.dtype} は扱えません")
        h, w = a.shape[:2]
        stride = a.strides[0]
        if a.strides[1] != a.itemsize:
            a = np.ascontiguousarray(a)
            stride = a.strides[0]
        n_bytes = stride * (h - 1) + w * a.itemsize
        self._check(self.lib.csrt_chain_set_pixels(self.h, a.ctypes.data, n_bytes, fmt, w, h, stride, self._err, ERR_LEN))

    def set_palette(self, rgba: np.ndarray) -> None:
        """パレット (n, 4) uint8 または (n,) uint32 の RGBA8。"""
        p = np.asarray(rgba)
        p = np.ascontiguousarray(p.view(np.uint32)[..., 0] if p.dtype == np.uint8 else p, dtype=np.uint32)
        self._check(self.lib.csrt_chain_set_palette(self.h, p.ctypes.data, p.size, self._err, ERR_LEN))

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

    def set_param(self, name: str, value: float) -> None:
        """実行中に変えるパラメータ ("rx.hue_deg" など。PLAN §13)。次の submit・step から効く。"""
        self._check(self.lib.csrt_chain_set_param(self.h, name.encode(), float(value), self._err, ERR_LEN))

    def get_param(self, name: str) -> float | None:
        """パラメータの今の値 (名前がないか、このバンドルで使えなければ None)。"""
        v = ctypes.c_double()
        return v.value if self.lib.csrt_chain_get_param(self.h, name.encode(), ctypes.byref(v)) == 0 else None

    def params(self) -> dict[str, tuple[float, float, float]]:
        """使えるパラメータ: 名前 → (下限, 上限, 今の値)。"""
        out, i = {}, 0
        name = ctypes.create_string_buffer(64)
        v = np.zeros(3)
        while self.lib.csrt_chain_param_info(self.h, i, name, 64, v.ctypes.data) == 0:
            out[name.value.decode()] = tuple(float(x) for x in v)
            i += 1
        return out
