"""本番のランタイム (Rust + wgpu、`native/runtime`) に渡す「バンドル」を書き出す (オフライン)。

バンドルは配列とスカラの集まり: `manifest.json` ({"arrays": {名前: {dtype, shape, offset}}, "scalars": {...}}) と
`data.bin` (リトルエンディアン、C の順)。係数は float64 で作り、配列にするときに 1 回だけ丸める。

線形ブロック (`linear_block`) は `backend/chunked.py` と同じ分け方 (チャンク内のテプリッツ、チャンクが状態に残す分 K、
先頭の状態からの応答 P、チャンクをまたぐ伝搬はモードの座標でスキャン) を、本番のシェーダの並びにして書く:

- 窓の行 (jw = H − lag + jj、信号) × 出力 (行 i、出力 o) のテプリッツ Tw と K を、入力の信号の列の窓に並べ替える。
- 列は [モード (実の固有値は 1 列、複素は実部・虚部の 2 列)、写す列 (前の j チャンクの寄与)]。
  スキャンの単位 `units` は (列, 種類 0 実 / 1 複素 / 2 写す, j)。
- 累乗の表 mu[j, 列] = λ^{L·j} (j = 0..R。複素は実部・虚部の 2 列)。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..backend.chunked import _modal_coords
from .lti import TapSystem

_DT = {"f32": np.float32, "f64": np.float64, "i32": np.int32, "u32": np.uint32}


class BundleWriter:
    def __init__(self) -> None:
        self.arrays: dict[str, tuple[str, np.ndarray]] = {}
        self.scalars: dict[str, float] = {}

    def array(self, name: str, a, dtype: str = "f32") -> None:
        if name in self.arrays:
            raise ValueError(f"配列 {name} が重複しています")
        self.arrays[name] = (
            dtype,
            np.ascontiguousarray(np.asarray(a), dtype=_DT[dtype]),
        )

    def scalar(self, name: str, v: float) -> None:
        self.scalars[name] = float(v)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        meta, off = {}, 0
        with open(path / "data.bin", "wb") as f:
            for name, (dt, a) in self.arrays.items():
                b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
                meta[name] = {"dtype": dt, "shape": list(a.shape), "offset": off}
                f.write(b)
                pad = -len(b) % 8
                f.write(b"\0" * pad)
                off += len(b) + pad
        (path / "manifest.json").write_text(
            json.dumps({"arrays": meta, "scalars": self.scalars}, indent=1),
            encoding="utf-8",
        )
        return path


def chunk_matrices(sys: TapSystem, L: int) -> dict:
    """窓の行に並べた Tw ((L + H)·n_sig, L·p)、K ((L + H)·n_sig, d)、P (d, L·p) (`ChunkedLinear` と同じ)。"""
    A, B, C, D = (np.asarray(m, dtype=float) for m in (sys.A, sys.B, sys.C, sys.D))
    d, m, p = A.shape[0], B.shape[1], C.shape[0]
    n_sig = 1 + max(s for s, _ in sys.taps)
    H = max(lag for _, lag in sys.taps)
    if H > L or min(lag for _, lag in sys.taps) < 0:
        raise ValueError("タップの遅れは 0 以上、チャンク長以下")
    Ak = np.empty((L + 1, d, d))
    Ak[0] = np.eye(d)
    for i in range(1, L + 1):
        Ak[i] = A @ Ak[i - 1]
    CA = np.einsum("od,kde->koe", C, Ak[:L])  # C A^k
    AB = np.einsum("kde,ej->kdj", Ak[:L], B)  # A^k B
    h = np.einsum("od,kdj->koj", C, AB)
    Tm = np.zeros((L, m, L, p))
    for k in range(L):
        Tm[k, :, k, :] = D.T
        for jj in range(k):
            Tm[jj, :, k, :] = h[k - 1 - jj].T
    K3 = AB[::-1].transpose(0, 2, 1)  # (L, m, d): K[jj, j] = A^{L−1−jj} B[:, j]
    Tw = np.zeros((L + H, n_sig, L, p))
    Kw = np.zeros((L + H, n_sig, d))
    for j, (sg, lag) in enumerate(sys.taps):
        Tw[H - lag : H - lag + L, sg] += Tm[:, j]
        Kw[H - lag : H - lag + L, sg] += K3[:, j]
    P = CA.transpose(2, 0, 1).reshape(d, L * p)
    return {
        "Tw": Tw.reshape((L + H) * n_sig, L * p),
        "K": Kw.reshape((L + H) * n_sig, d),
        "P": P,
        "n_sig": n_sig,
        "H": H,
        "F": Ak[L],
    }


def linear_block(bw: BundleWriter, name: str, sys: TapSystem, n: int, L: int, x0: np.ndarray, hist: np.ndarray,
                 bits: bool = False, scale: float = 1.0, R: int = 64, max_cond: float = 100.0, max_terms: int = 3) -> dict:  # fmt: skip
    """線形ブロックを書く。x0: 先頭の状態 (実数形)、hist: 前の H サンプルの信号 (H, n_sig) (bits なら u32 の語 (H,))。

    bits: 入力は u32 のビット (信号 i = ビット i) で、値は scale 倍 (論理の電圧) として係数に掛けておく。
    返り値は書いた次元 (L, S, n_sig, H, p, c, terms)。
    """
    if n % L:
        raise ValueError(f"n = {n} がチャンク長 {L} で割り切れません")
    cm = chunk_matrices(sys, L)
    A = np.asarray(sys.A, dtype=float)
    d, p = A.shape[0], sys.C.shape[0]
    n_sig, H = cm["n_sig"], cm["H"]
    Tw, K, P = cm["Tw"] * scale, cm["K"] * scale, cm["P"]
    S = n // L
    terms = 0
    Kc, Pc, X0, Xe, mu, units = [], [], [], [], [], []
    col = 0
    if d:
        md = None
        for J in range(1, max_terms + 1):
            md = _modal_coords(A, L, max_cond, terms=J)
            if md is not None:
                terms = J
                break
        if md is None:
            raise ValueError(f"{name}: A をモードの座標にできません (チャンク長 {L})")
        lam, W, Vt, groups = md
        jj = np.arange(R + 1)
        for i, lm in enumerate(lam):
            kw, pv = K @ W[i], Vt[:, i] @ P  # (rows,)、(L·p,)
            pw = lm ** (L * jj)
            tol = 1e-13 * max(np.abs(W[i]).max(), 1e-300)
            if lm.imag == 0.0 and np.abs(W[i].imag).max() <= tol and np.abs(Vt[:, i].imag).max() <= 1e-13 * np.abs(Vt[:, i]).max():
                Kc.append(kw.real[:, None])
                Pc.append(pv.real[None, :])
                X0.append(W[i].real[:, None])
                Xe.append(Vt[:, i].real[None, :])
                mu.append(pw.real[:, None])
                units.append((col, 0, 0))
                col += 1
            else:
                Kc.append(np.stack([kw.real, kw.imag], axis=1))
                Pc.append(np.stack([pv.real, -pv.imag], axis=0))
                X0.append(np.stack([W[i].real, W[i].imag], axis=1))
                Xe.append(np.stack([Vt[:, i].real, -Vt[:, i].imag], axis=0))
                mu.append(np.stack([pw.real, pw.imag], axis=1))
                units.append((col, 1, 0))
                col += 2
        for j, Xj, Yj in groups:
            r = Yj.shape[0]
            Kc.append(K @ Yj.T)
            Pc.append(Xj.T @ P)
            X0.append(Yj.T)
            Xe.append(Xj.T)
            mu.append(np.zeros((R + 1, r)))
            units += [(col + q, 2, j) for q in range(r)]
            col += r
    c = col
    k = lambda s: f"{name}.{s}"
    bw.array(k("Tw"), Tw)
    if c:
        X0m, Xem = np.hstack(X0), np.vstack(Xe)
        bw.array(k("Kc"), np.hstack(Kc))
        bw.array(k("Pc"), np.vstack(Pc))
        bw.array(k("z0"), np.asarray(x0, dtype=float) @ X0m)
        bw.array(k("M"), Xem @ X0m)
        bw.array(k("mu"), np.hstack(mu))
        # タイルの間の累乗 mur[t, 列] = λ^{L·R·t} (t = 0..T、繰り上がりの並列スキャン用)
        T = -(-S // R)
        mur = []
        for (cc, kind, _), lm in zip(units, lam):
            pw = lm ** (L * R * np.arange(T + 1))
            mur.append(pw.real[:, None] if kind == 0 else np.stack([pw.real, pw.imag], axis=1))
        mur.append(np.zeros((T + 1, c - sum(m.shape[1] for m in mur))))
        bw.array(k("mur"), np.hstack(mur))
        bw.array(k("units"), np.array(units, dtype=np.int64).reshape(-1, 3), "u32")
    else:
        bw.array(k("units"), np.zeros((0, 3)), "u32")
    if bits:
        bw.array(k("hist"), np.asarray(hist).reshape(H), "u32")
    else:
        bw.array(k("hist"), np.asarray(hist, dtype=float).reshape(H, n_sig))
    for nm, v in {
        "L": L,
        "S": S,
        "n_sig": n_sig,
        "H": H,
        "p": p,
        "c": c,
        "R": R,
        "bits": int(bits),
        "terms": terms,
    }.items():
        bw.scalar(k(nm), v)
    out = {"L": L, "S": S, "n_sig": n_sig, "H": H, "p": p, "c": c, "terms": terms}
    if c:
        out.update(X0=X0m, Xe=Xem)  # 実の状態 x ↔ 列の座標 z: z = x X0、x = z Xe
    return out


def export_ref1(g, path: str | Path, seg: int | None = None) -> dict:
    """Ref-1 の生成側 (`Ref1Gpu`、device="cpu" で作ったもの) を、本番のランタイムのバンドルに書く。

    `Ref1Gpu` と違い、論理出力のビット (u32) をそのまま線形ブロック a の入力にする (タップを縮めない)。
    F 群への論理入力の駆動は変調器のカーネルでビットから作る。返り値は書いた次元。
    """
    from ..circuit.ref1 import V_LOGIC
    from .ref1_gpu import LATENCY

    bw = BundleWriter()
    n, warm = g.n, g.warm
    seg = int(seg or g.seg)
    lo, inv, NS, P, J, NT = g.mod_par
    R, nF = g.r_ext, len(g.F)
    dk = g.model.out_dk
    NN = dk.BN0.shape[1]
    if n % P or n % seg or J > 4 or nF > 4 or NN != 4 or len(g.sig_names) > 32:
        raise NotImplementedError("n は位相の数と区間長の倍数、表の記憶 J ≤ 4、|F| ≤ 4、NN = 4、信号 ≤ 32 本")
    iv = g.init_vals
    L = g.lti_a.chunk
    HB, HY = 4, max(J + 3, LATENCY)
    # ---- 線形ブロック ----
    sa = g.sys_a
    v0 = np.asarray(iv["v0"], dtype=float)
    xA = sa.steady_state(v0)
    yA0 = sa.C @ xA + sa.D @ v0 + g.off_a
    dims = {
        "a": linear_block(
            bw,
            "a",
            sa,
            n,
            L,
            xA,
            np.full(1, iv["b0"], np.uint32),
            bits=True,
            scale=V_LOGIC,
        )
    }
    sb = g.lti_b.sys
    dims["b"] = linear_block(bw, "b", sb, n, L, np.zeros(sb.d), np.zeros((0, 1 + max(s for s, _ in sb.taps))))
    sn = g.lti_n.sys
    dims["n"] = linear_block(bw, "n", sn, n, L, np.asarray(iv["zN"], dtype=float), np.zeros((0, NN)))
    # ---- 変調器 ----
    coef = g.mod_coef.double().numpy()
    coef = np.concatenate([coef, np.zeros(coef.shape[:-1] + (4 - J,))], axis=-1)
    k = lambda s: f"ref1.{s}"
    bw.array(k("mod_coef"), coef)
    bw.array(k("Q0"), g.Q0)
    bw.array(k("ec"), g.ext_const)
    bw.array(k("WF"), g.WF_ext)  # (|F|, R)
    bw.array(k("wl_w"), V_LOGIC * g.BF_logic)  # (タップ, |F|)
    bw.array(k("wl_taps"), np.array(g.taps_a, dtype=np.int64).reshape(-1, 2), "u32")
    bw.array(k("wl_op"), g._v_op_taps() @ g.BF_logic)
    bw.array(k("off_a"), g.off_a)
    # ---- 出力段の F 群 ----
    F, oi = g.F, g.oi
    for nm, M in {"Ad": dk.Ad[np.ix_(F, F)], "BN0": dk.BN0[F], "BN1": dk.BN1[F], "Cv": dk.Cv[:, F], "DvN0": dk.DvN0, "Cy": dk.Cy[oi, F],
                      "DyN0": dk.DyN0[oi], "DyN1": dk.DyN1[oi], "xF0": iv["xF"], "N0": iv["N0"]}.items():  # fmt: skip
        bw.array(k(nm), M)
    bw.array(k("tab"), g.tab_coef.double().numpy())  # (n0, n1, 4)
    lo0, inv0, n0s, lo1, inv1, n1s = g.tab_par
    # ---- 1 回目の N の分 (一定): q = z0 Gz + N_last Gn (z0 は線形ブロック n の列の座標) ----
    CvL, CyL, AdL, BN0L, BN1L = g.CvL, g.CyL, g.AdL, g.BN0L, g.BN1L
    Xe_n = dims["n"]["Xe"]
    x_chk = np.asarray(iv["zN"]) @ dims["n"]["X0"] @ Xe_n
    if np.abs(x_chk - iv["zN"]).max() > 1e-9 * max(np.abs(iv["zN"]).max(), 1.0):
        raise ValueError("線形ブロック n の列の座標から実の状態に戻せません")
    bw.array(k("Gz"), Xe_n @ np.vstack([CvL @ AdL, CyL]).T)
    bw.array(k("Gn"), np.vstack([CvL @ (AdL @ BN1L + BN0L), CyL @ BN1L]).T)
    # ---- デジタル部と履歴 ----
    bw.array(k("tbits"), g.tbits.numpy().astype(np.int64), "u32")
    bw.array(k("pix"), g.pix.numpy(), "i32")
    bw.array(k("cbits"), g.cbits.numpy().astype(np.int64), "u32")
    bw.array(k("bits_hist"), np.full(HB, iv["b0"], dtype=np.int64), "u32")
    bw.array(k("ya_hist"), np.tile(yA0, (HY, 1)))
    sc = {"n": n, "HB": HB, "HY": HY, "warm": warm, "seg": seg, "passes": g.passes, "latency": LATENCY, "P": P, "NS": NS, "J": J, "NT": NT, "R": R, "F": nF, "NN": NN,
              "lo": lo, "inv": inv, "ph0": (g.k - 1) % P, "y_op": g.y_op, "lo0": lo0, "inv0": inv0, "n0": n0s, "lo1": lo1, "inv1": inv1, "n1": n1s}  # fmt: skip
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    bw.save(path)
    return dict(
        sc,
        dims={nm: {a: b for a, b in d.items() if not isinstance(b, np.ndarray)} for nm, d in dims.items()},
    )
