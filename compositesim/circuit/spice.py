"""ngspice (ゴールデン) の実行と結果の読み込み。

ngspice はバッチモード (`ngspice_con -b -r out.raw deck.cir`) で動かし、raw ファイル (ASCII / バイナリ) を読む。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .netlist import Circuit, format_value

# 比較用の厳しめの設定。ngspice の誤差は刻み (tmax) と reltol で決まり、締めるほど厳密解へ近づく。
# reltol=1e-8 は LC フィルタで "timestep too small" になることがあるので 1e-7 にとどめる。
DEFAULT_TRAN_OPTIONS = ".options reltol=1e-7 abstol=1e-15 vntol=1e-11"


class NgspiceError(RuntimeError):
    pass


def find_ngspice() -> str | None:
    exe = shutil.which("ngspice_con") or shutil.which("ngspice")
    if exe:
        return exe
    local = os.environ.get("LOCALAPPDATA")
    if local:
        p = Path(local) / "Programs" / "ngspice" / "Spice64" / "bin" / "ngspice_con.exe"
        if p.exists():
            return str(p)
    return None


@dataclass
class RawPlot:
    name: str
    vectors: dict[str, np.ndarray]


def read_raw(path: str | Path) -> list[RawPlot]:
    data = Path(path).read_bytes()
    plots: list[RawPlot] = []
    pos = 0
    while pos < len(data):
        header: dict[str, str] = {}
        var_names: list[str] = []
        while True:
            nl = data.index(b"\n", pos)
            line = data[pos:nl].decode("latin-1").rstrip("\r")
            pos = nl + 1
            if line.startswith("Variables:"):
                nv = int(header["no. variables"])
                for _ in range(nv):
                    nl = data.index(b"\n", pos)
                    parts = data[pos:nl].decode("latin-1").split()
                    var_names.append(parts[1].lower())
                    pos = nl + 1
                continue
            if line.startswith("Binary:") or line.startswith("Values:"):
                kind = line.split(":")[0]
                break
            if ":" in line:
                k, v = line.split(":", 1)
                header[k.strip().lower()] = v.strip()
        nv, npts = int(header["no. variables"]), int(header["no. points"])
        cplx = "complex" in header.get("flags", "").lower()
        if kind == "Binary":
            width = nv * (2 if cplx else 1)
            n_bytes = npts * width * 8
            arr = np.frombuffer(data[pos : pos + n_bytes], dtype="<f8").reshape(npts, width)
            pos += n_bytes
            if cplx:
                arr = arr[:, 0::2] + 1j * arr[:, 1::2]
        else:
            arr = np.empty((npts, nv), dtype=complex if cplx else float)
            toks: list[str] = []
            for p in range(npts):
                need = nv + 1
                while len(toks) < need:
                    nl = data.find(b"\n", pos)
                    nl = len(data) if nl < 0 else nl
                    toks.extend(data[pos:nl].decode("latin-1").split())
                    pos = nl + 1
                vals = toks[1:need]
                toks = toks[need:]
                for i, s in enumerate(vals):
                    if cplx:
                        re_, im_ = s.split(",")
                        arr[p, i] = complex(float(re_), float(im_))
                    else:
                        arr[p, i] = float(s)
        plots.append(RawPlot(header.get("plotname", ""), {n: arr[:, i] for i, n in enumerate(var_names)}))
        while pos < len(data) and data[pos : pos + 1] in (b"\n", b"\r"):
            pos += 1
    return plots


def run_deck(deck: str, timeout: float = 300.0, keep_dir: str | Path | None = None) -> list[RawPlot]:
    exe = find_ngspice()
    if exe is None:
        raise NgspiceError("ngspice が見つかりません")
    with tempfile.TemporaryDirectory(prefix="ngspice_") as tmp:
        d = Path(keep_dir) if keep_dir else Path(tmp)
        d.mkdir(parents=True, exist_ok=True)
        cir, raw = d / "deck.cir", d / "out.raw"
        cir.write_text(deck, encoding="ascii")
        if raw.exists():
            raw.unlink()
        r = subprocess.run([exe, "-b", "-r", str(raw), str(cir)], capture_output=True, text=True, timeout=timeout, cwd=d)
        if not raw.exists() or r.returncode != 0:
            raise NgspiceError(f"ngspice が失敗しました (code {r.returncode})\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
        return read_raw(raw)


def _output_vectors(circuit: Circuit, vec: dict[str, np.ndarray]) -> np.ndarray:
    def node(n):
        if n == "0":
            return 0.0
        return vec[f"v({n})"]

    rows = []
    for o in circuit.outputs:
        if o.kind == "v":
            rows.append(node(o.targets[0]) - node(o.targets[1]))
            continue
        el = circuit.element(o.targets[0])
        if el.kind == "r":
            rows.append((node(el.nodes[0]) - node(el.nodes[1])) / el.value)
            continue
        name = ("e" + el.name) if el.kind == "opamp" else el.name
        for key in (f"i({name})", f"{name}#branch"):
            if key in vec:
                rows.append(vec[key])
                break
        else:
            raise NgspiceError(f"電流ベクトル {name} が raw にありません")
    n = max(np.size(r) for r in rows)
    return np.array([np.broadcast_to(r, (n,)) for r in rows])


def ac_response(circuit: Circuit, f_start: float, f_stop: float, points_per_decade: int = 40, opamp_gain: float = 1e9) -> tuple[np.ndarray, np.ndarray]:
    """ngspice の .ac で周波数応答を求める。返り値は (f, H[f, 出力, 入力])。"""
    H, f = [], None
    for name in circuit.input_names:
        src = {el.name: f"DC {format_value(el.value)} AC {1 if el.name == name else 0}" for el in circuit.inputs}
        deck = circuit.to_spice(src, f".ac dec {int(points_per_decade)} {float(f_start)!r} {float(f_stop)!r}", opamp_gain=opamp_gain)
        vec = run_deck(deck)[-1].vectors
        f = vec["frequency"].real
        H.append(_output_vectors(circuit, vec))
    return f, np.stack(H, axis=-1).transpose(1, 0, 2)


def pwl_spec(t_pts: np.ndarray, v_pts: np.ndarray) -> str:
    """区分線形の点列を ngspice の PWL 記述にする (継続行で折り返す)。"""
    body, line = [], []
    for t, v in zip(t_pts, v_pts):
        line.append(f"{float(t)!r} {float(v)!r}")
        if len(line) == 6:
            body.append(" ".join(line))
            line = []
    if line:
        body.append(" ".join(line))
    return "PWL(" + "\n+ ".join(body) + ")"


def transient(
    circuit: Circuit,
    t_pts: np.ndarray,
    v_pts: np.ndarray,
    t_stop: float,
    tmax: float,
    options: str = DEFAULT_TRAN_OPTIONS,
    opamp_gain: float = 1e9,
) -> tuple[np.ndarray, np.ndarray]:
    """区分線形入力 (点 t_pts と値 v_pts[入力, 点]) で過渡解析する。

    返り値は ngspice の時刻点 t と出力 y[出力, len(t)]。初期状態は t = 0 の入力での DC 動作点。
    """
    v_pts = np.atleast_2d(np.asarray(v_pts, dtype=float))
    src = {name: pwl_spec(t_pts, v_pts[k]) for k, name in enumerate(circuit.input_names)}
    tmax, t_stop = float(tmax), float(t_stop)
    deck = circuit.to_spice(src, f".tran {tmax!r} {t_stop!r} 0 {tmax!r}", options=options, opamp_gain=opamp_gain)
    vec = run_deck(deck)[-1].vectors
    return vec["time"].real, _output_vectors(circuit, vec)
