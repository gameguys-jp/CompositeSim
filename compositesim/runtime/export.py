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
from .lti import TapSystem, reduce_balanced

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


REC_MAX_D = 8  # 状態がこれ以下のブロックは、チャンクの中を漸化式で回す (`linear_block` の rec)


def linear_block(bw: BundleWriter, name: str, sys: TapSystem, n: int, L: int, x0: np.ndarray, hist: np.ndarray,
                 bits: bool = False, scale: float = 1.0, R: int = 64, max_cond: float = 100.0, max_terms: int = 3,
                 rec: bool | None = None) -> dict:  # fmt: skip
    """線形ブロックを書く。x0: 先頭の状態 (実数形)、hist: 前の H サンプルの信号 (H, n_sig) (bits なら u32 の語 (H,))。

    bits: 入力は u32 のビット (信号 i = ビット i) で、値は scale 倍 (論理の電圧) として係数に掛けておく。
    rec: チャンクの中の応答を、テプリッツの行列積の代わりに漸化式 (ゼロ状態から、係数はシェーダに焼き込む) で求める。
    チャンクの先頭の状態による分 (自由応答) は w · Pc で足す (`native/runtime/src/linear.rs` の rec)。
    None なら状態が REC_MAX_D 以下のとき。返り値は書いた次元 (L, S, n_sig, H, p, c, terms, rec)。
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
    if rec is None:
        rec = 0 < d <= REC_MAX_D
    rec = bool(rec and c)
    bw.scalar(k("rec"), int(rec))
    if rec:
        # 漸化式の係数 (実の状態、タップの並び)。b = x_end X0 (チャンクの中のゼロ状態からの終端 → 列の座標)
        bw.array(k("rA"), A)
        bw.array(k("rB"), np.asarray(sys.B, dtype=float) * scale)
        bw.array(k("rC"), np.asarray(sys.C, dtype=float))
        bw.array(k("rD"), np.asarray(sys.D, dtype=float) * scale)
        bw.array(k("rtaps"), np.array(sys.taps, dtype=np.int64).reshape(-1, 2), "u32")
        bw.array(k("rX0"), X0m)
    out = {"L": L, "S": S, "n_sig": n_sig, "H": H, "p": p, "c": c, "terms": terms, "rec": int(rec)}
    if c:
        out.update(X0=X0m, Xe=Xem)  # 実の状態 x ↔ 列の座標 z: z = x X0、x = z Xe
    return out


REDUCED_CHUNK_A = 20  # モード C の線形ブロック a のチャンク長の目安 (RTX 3090 Ti で 35 より 12 % 速い)


def divisor_near(n: int, target: int, lo: int = 8, hi: int = 64) -> int:
    """n の約数で [lo, hi] にあり、target に最も近いもの (同じ近さなら大きい方)。"""
    cand = [L for L in range(lo, hi + 1) if n % L == 0]
    if not cand:
        raise ValueError(f"n = {n} に [{lo}, {hi}] の約数がありません")
    return min(cand, key=lambda L: (abs(L - target), -L))


def _terms(L: int) -> int:
    """チャンク長 L で写す列に回すチャンクの数の上限 (L = 35 で 3。|λ| ≈ 0.645 の縮退に近い組が L·J ≈ 70 で消える)。"""
    return max(3, -(-105 // L))


def ref1_reduced(g, tol: float = 1e-7) -> dict[str, tuple[TapSystem, np.ndarray]]:
    """モード C: Ref-1 の線形ブロック a・b・n を平衡化と特異摂動で縮める (`lti.reduce_balanced`)。

    入力の振れ幅は実行時に取りうる範囲の上限で重みをかける (誤差の上限 2 Σσ ≤ tol [V] は入力の全範囲で成り立つ):
    - a: 論理出力のビット (0 か V_LOGIC)。
    - b: 変調器 (U と V) の細かい点の値を表の係数の範囲 (B スプラインは係数の凸結合) で押さえ、縮めたタップ QE で写す。
    - n: 出力段の表の係数の範囲 (N は表の係数の凸結合) と動作点の差。
    返り値: 名前 → (縮めた系、先頭の状態)。a は定常 (直流は特異摂動で元と同じ)、n は元の状態を写す。
    """
    from ..circuit.ref1 import V_LOGIC

    iv = g.init_vals
    out = {}
    ra = reduce_balanced(g.sys_a, V_LOGIC, tol)
    out["a"] = (ra.sys, ra.sys.steady_state(np.asarray(iv["v0"], dtype=float)))
    u_op = g.model.fd_u.u_op
    rng = max(np.abs(tb.coef_f - u_op).max() for tb in g.model.mod.fine)
    rb = reduce_balanced(g.lti_b.sys, 2.0 * np.abs(g.QE).sum(axis=0) * rng, tol)
    out["b"] = (rb.sys, np.zeros(rb.sys.d))
    NN = g.model.out_dk.BN0.shape[1]
    N0 = np.asarray(iv["N0"], dtype=float)
    tab = g.tab_coef.double().cpu().numpy()[..., :NN]
    rn = reduce_balanced(g.lti_n.sys, np.abs(tab - N0).max(axis=tuple(range(tab.ndim - 1))), tol)
    out["n"] = (rn.sys, rn.Ti @ np.asarray(iv["zN"], dtype=float))
    return out


def export_ref1(g, path: str | Path | None, seg: int | None = None, bw: BundleWriter | None = None,
                reduce: float | None = None, chunks: dict[str, int] | None = None) -> dict:  # fmt: skip
    """Ref-1 の生成側 (`Ref1Gpu`、device="cpu" で作ったもの) を、本番のランタイムのバンドルに書く。

    `Ref1Gpu` と違い、論理出力のビット (u32) をそのまま線形ブロック a の入力にする (タップを縮めない)。
    F 群への論理入力の駆動は変調器のカーネルでビットから作る。返り値は書いた次元。

    reduce: 線形ブロック a・b・n の状態を平衡化で減らす (モード C、`ref1_reduced`)。値は誤差の上限 [V]。
    chunks: 線形ブロックごとのチャンク長 (名前 → L、n の約数)。既定は `Ref1Gpu` と同じ (縮めたときの a は
    `REDUCED_CHUNK_A` に近い n の約数: 状態が減ると、テプリッツの分が軽くなる短いチャンクが速い)。
    """
    from ..circuit.ref1 import V_LOGIC
    from .ref1_gpu import LATENCY

    own = bw is None
    bw = BundleWriter() if own else bw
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
    v0 = np.asarray(iv["v0"], dtype=float)
    xA = g.sys_a.steady_state(v0)
    yA0 = g.sys_a.C @ xA + g.sys_a.D @ v0 + g.off_a
    if reduce:
        blocks = ref1_reduced(g, reduce)
    else:
        blocks = {"a": (g.sys_a, xA), "b": (g.lti_b.sys, np.zeros(g.lti_b.sys.d)), "n": (g.lti_n.sys, np.asarray(iv["zN"], dtype=float))}
    (sa, xa), (sb, xb), (sn, xn) = blocks["a"], blocks["b"], blocks["n"]
    ch = {"a": divisor_near(n, REDUCED_CHUNK_A)} if reduce else {}
    ch.update(chunks or {})
    Lb = {nm: int(ch.get(nm, L)) for nm in ("a", "b", "n")}
    dims = {"a": linear_block(bw, "a", sa, n, Lb["a"], xa, np.full(1, iv["b0"], np.uint32), bits=True, scale=V_LOGIC, max_terms=_terms(Lb["a"]))}
    dims["b"] = linear_block(bw, "b", sb, n, Lb["b"], xb, np.zeros((0, 1 + max(s for s, _ in sb.taps))), max_terms=_terms(Lb["b"]))
    dims["n"] = linear_block(bw, "n", sn, n, Lb["n"], xn, np.zeros((0, NN)), max_terms=_terms(Lb["n"]))
    full = {"a": g.sys_a.d, "b": g.lti_b.sys.d, "n": g.lti_n.sys.d}
    for nm in dims:
        dims[nm]["d"] = blocks[nm][0].d
        dims[nm]["d_full"] = full[nm]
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
    # 線形ブロック n の出力は [Cv (Ad x + BN0 N), Cy x] (x = z + BN1 N) なので、区間の先頭の値は C z0 + D N_last
    Xe_n = dims["n"]["Xe"]
    x_chk = xn @ dims["n"]["X0"] @ Xe_n
    if np.abs(x_chk - xn).max() > 1e-9 * max(np.abs(xn).max(), 1.0):
        raise ValueError("線形ブロック n の列の座標から実の状態に戻せません")
    bw.array(k("Gz"), Xe_n @ sn.C.T)
    bw.array(k("Gn"), sn.D.T)
    # ---- デジタル部と履歴 ----
    bw.array(k("tbits"), g.tbits.numpy().astype(np.int64), "u32")
    bw.array(k("pix"), g.pix.numpy(), "i32")
    # 画素: 映像チップの出力 (DAC のコード r | g << B | b << 2B) を u16 で 2 画素 / 語。実行時に `csrt_chain_set_pixels` で差し替える
    dg = g.digital
    B = int(dg.cfg.dac_bits)
    pnames = [f"{c}{i}" for c in "rgb" for i in range(B)]
    shift = g.sig_names.index(pnames[0])
    if g.sig_names[shift : shift + 3 * B] != pnames or 3 * B > 16:
        raise ValueError("画素のビットが論理信号の並びで連続していないか、u16 に収まりません")
    codes = dg.codes.cpu().numpy().astype(np.int64)
    packed = (codes[..., 0] | (codes[..., 1] << B) | (codes[..., 2] << 2 * B)).reshape(-1)
    if not np.array_equal(packed << shift, g.cbits.cpu().numpy().astype(np.int64)):
        raise ValueError("画素のコードと論理出力のビットが合いません")
    p16 = np.append(packed, [0] * (len(packed) % 2)).astype(np.uint16)
    bw.array(k("pix_raw"), p16.view(np.uint32).astype(np.int64), "u32")
    bw.array(k("bits_hist"), np.full(HB, iv["b0"], dtype=np.int64), "u32")
    bw.array(k("ya_hist"), np.tile(yA0, (HY, 1)))
    sc = {"n": n, "HB": HB, "HY": HY, "warm": warm, "seg": seg, "passes": g.passes, "latency": LATENCY, "P": P, "NS": NS, "J": J, "NT": NT, "R": R, "F": nF, "NN": NN,
              "lo": lo, "inv": inv, "ph0": (g.k - 1) % P, "y_op": g.y_op, "lo0": lo0, "inv0": inv0, "n0": n0s, "lo1": lo1, "inv1": inv1, "n1": n1s,
              "pw": codes.shape[1], "ph": codes.shape[0], "dac_bits": B, "pix_shift": shift}  # fmt: skip
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    if own:
        bw.save(path)
    return dict(
        sc,
        dims={nm: {a: b for a, b in d.items() if not isinstance(b, np.ndarray)} for nm, d in dims.items()},
    )


def export_receiver(path: str | Path | None, fs: float, config, n: int, lag: int = 4 * 910, L: int = 35, max_lines: int = 1024,
                    max_draw: int = 512, max_edges: int = 1 << 13, bw: BundleWriter | None = None) -> dict:  # fmt: skip
    """受像機 (`ReceiverRuntime` と同じ分け方) を本番のランタイムのバンドルに書く。較正は NumPy 版の `Receiver` で済ませる。

    線形ブロック r1 (段 1: [hp, vs, c])、r2 (段 2: [輝度, 色])、rd (検波: [U, V]) と、くし形・表示・同期分離の定数、
    遅いパスのパラメータ (`slowpath.PARAMS` の順)、表の最初の行を書く。返り値は書いた次元。
    """
    from ..color import KB, KR, U_SCALE, V_SCALE
    from ..receiver.filters import COMP_LATENCY, foh_compensator
    from ..receiver.receiver import Receiver
    from ..timing import VOLTS_PER_IRE
    from .lti import fold_fir, foh_system, stack
    from .receiver_rt import HOST_HIST, comb_taps
    from .slowpath import params_from_receiver

    rx = Receiver(fs, config)
    cfg = rx.config
    if n % L:
        raise ValueError("n はチャンク長の倍数")
    own = bw is None
    bw = BundleWriter() if own else bw
    h = foh_compensator()
    dl = np.zeros(COMP_LATENCY + 1)
    dl[-1] = 1.0
    one = np.ones(1)
    s1 = fold_fir(stack([foh_system(f.model, 0, 1) for f in (rx.f_hp, rx.f_sync, rx.f_chroma)]), {0: (0, h), 1: (0, dl)})
    s2 = fold_fir(stack([foh_system(rx.f_luma.model, 0, 1), foh_system(rx.f_chroma2.model, 0, 1)]), {0: (0, h), 1: (0, dl)})
    sd = fold_fir(stack([foh_system(rx.f_u.model, 0, 1), foh_system(rx.f_v.model, 2, 3)]), {0: (0, h), 1: (0, one), 2: (1, h), 3: (1, one)})
    x0 = float(cfg.dc_init)
    H = lambda s: max(lag for _, lag in s.taps)  # noqa: E731
    dims = {
        "r1": linear_block(bw, "r1", s1, n, L, s1.steady_state(np.full(len(s1.taps), x0)), np.full((H(s1), 1), x0)),
        "r2": linear_block(bw, "r2", s2, n, L, np.zeros(s2.d), np.zeros((H(s2), 1))),
        "rd": linear_block(bw, "rd", sd, n, L, np.zeros(sd.d), np.zeros((H(sd), 2))),
    }
    comb = cfg.yc == "comb"
    off, f = comb_taps(cfg.comb_delay * fs) if comb else (0, np.zeros(1))
    W = int(cfg.width)
    xf = (np.arange(W) + 0.5) / W
    ct = rx.carrier
    k = lambda s: f"rx.{s}"  # noqa: E731
    bw.array(k("comb_f"), f)
    bw.array(k("th"), (rx.h_sample0 + xf * rx.h_span) / rx.P_nom, "f64")
    bw.array(k("sp_params"), params_from_receiver(rx), "f64")
    bw.array(k("ct0"), [ct.t[0], ct.phi[0], ct.omega[0], ct.gain[0], float(ct.on[0])], "f64")
    bw.array(k("cl0"), [rx.clamp_t[0], rx.clamp_v[0]], "f64")
    sc = {
        "n": n, "lag": lag, "cap": 2 * n + 2 * lag, "host_hist": HOST_HIST, "comp_lat": COMP_LATENCY, "comb": int(comb), "comb_off": off,
        "nf": len(f), "hc": off + len(f) - 1 if comb else 1, "comb_gain": rx.comb_gain, "sat2": 2.0 * cfg.saturation,
        "s": cfg.contrast / VOLTS_PER_IRE, "br": cfg.brightness, "hue": np.radians(cfg.hue_deg), "clamp": int(cfg.clamp),
        "inv_tau_clamp": 1.0 / rx.tau_clamp, "n_y": rx.n_y, "d_out": rx.d_out, "P_nom": rx.P_nom, "KR": KR, "KB": KB, "U_SCALE": U_SCALE,
        "V_SCALE": V_SCALE, "W": W, "H2": 2 * int(cfg.height),
        "lnr": -1.0 / (cfg.sync_tip_tau * fs), "slice": cfg.sync_slice, "hyst": cfg.sync_hyst, "ML": max_lines, "MD": max_draw,
        "max_edges": max_edges,
    }  # fmt: skip
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    if own:
        bw.save(path)
    return dict(sc, dims={nm: {a: b for a, b in d.items() if not isinstance(b, np.ndarray)} for nm, d in dims.items()})


def export_channel(path: str | Path | None, fs: float, config, n: int, digital=None, L: int = 35, bw: BundleWriter | None = None) -> dict:
    """伝送路 (`ChannelGpu` と同じ式) を本番のランタイムのバンドルに書く。

    FIR (ケーブルの反射、なければ利得 1 タップ) は 0 でないタップ (遅れ, 係数) だけを書く。クロストークの電源の回路は
    ドットクロックのビットを入力にする線形ブロック chx (値は 5 V 倍)。ハムの位相は周期の単位 (1 サンプルあたり hum_f)。
    """
    from ..channel import Channel
    from .lti import zoh_edge_system

    ch = Channel(fs, config, digital)
    cfg = ch.config
    own = bw is None
    bw = BundleWriter() if own else bw
    k = lambda s: f"ch.{s}"  # noqa: E731
    h = np.asarray(ch.fir.h, dtype=float) if ch.fir is not None else np.array([ch.gain])
    nz = np.nonzero(h)[0]
    if not len(nz):
        nz = np.array([0])
    bw.array(k("fir_lag"), nz, "u32")
    bw.array(k("fir_h"), h[nz])
    harm = np.asarray(cfg.hum_harmonics, dtype=float)
    bw.array(k("hum_harm"), harm if len(harm) else np.zeros(1))
    dg = ch.dig
    d = dg.t_pd * fs
    off = int(np.floor(d))
    sc = {
        "n": n, "H": int(nz.max()), "latency": ch.latency, "hum_v": cfg.hum_v, "hum_f": cfg.hum_freq / fs, "hum_ph0": cfg.hum_phase / (2 * np.pi),
        "n_harm": len(harm), "noise_rms": cfg.noise_rms, "seed": cfg.seed, "crosstalk": cfg.crosstalk, "cpl": cfg.counts_per_line,
        "pic_start": dg.pic_start, "dot_div": dg.dot_div, "dot_off": off,
    }  # fmt: skip
    if not 0 <= cfg.seed < 2**31:
        raise ValueError("seed は 0 以上 2^31 未満 (Triton の Philox と同じ鍵にする)")
    dims = {}
    if cfg.crosstalk:
        sys = zoh_edge_system(ch.pdn, d - off, [True], [0])
        Hx = max(lag for _, lag in sys.taps)
        dims["chx"] = linear_block(bw, "chx", sys, n, L, np.zeros(sys.d), np.zeros(Hx, dtype=np.uint32), bits=True, scale=5.0)
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    if own:
        bw.save(path)
    return dict(sc, dims={nm: {a: b for a, b in dd.items() if not isinstance(b, np.ndarray)} for nm, dd in dims.items()})


def export_chain(path: str | Path, fs: float, n: int, channel=None, receiver=None, ref1=None, lag: int = 4 * 910,
                 reduce: float | None = None, ref1_chunks: dict[str, int] | None = None, **kw) -> dict:  # fmt: skip
    """信号源 (ref1 = `Ref1Gpu` (device="cpu") なら Ref-1 の回路、None ならホストから渡す) → 伝送路 → 受像機を 1 つのバンドルに書く。

    reduce: Ref-1 の線形ブロックを縮める (モード C、`export_ref1`)。
    """
    bw = BundleWriter()
    out = {"source": "ref1" if ref1 is not None else "host"}
    if ref1 is not None:
        if ref1.n != n:
            raise ValueError("Ref-1 のフレーム長が n と違います")
        out["ref1"] = export_ref1(ref1, None, bw=bw, reduce=reduce, chunks=ref1_chunks)
    out["ch"] = export_channel(None, fs, channel, n, bw=bw)
    out["rx"] = export_receiver(None, fs, receiver, n, lag=lag, bw=bw, **kw)
    bw.scalar("chain.ref1", float(ref1 is not None))
    bw.save(path)
    return out
