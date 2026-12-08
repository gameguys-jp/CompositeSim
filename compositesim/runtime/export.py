"""本番のランタイム (Rust + wgpu、`native/runtime`) に渡す「バンドル」を書き出す (オフライン)。

バンドルは配列とスカラの集まり: `manifest.json` ({"format": 版, "arrays": {名前: {dtype, shape, offset}}, "scalars": {...}}) と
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

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg

from ..backend.chunked import _modal_coords
from .lti import TapSystem, reduce_balanced

_DT = {"f32": np.float32, "f64": np.float64, "i32": np.int32, "u32": np.uint32}

# バンドルの版 (manifest.json の format。`native/runtime/src/bundle.rs` の FORMAT と同じ値)。書き出しかランタイムを変えて、
# 前の版のランタイムとバンドルの組が読めなくなる (読み違える) ときに上げる。バンドルに書く版は、使った項目が要る版
# (`BundleWriter.need`。ほかは 1) で、ランタイムは自分の版以下を読む。
# 版 2: 広い DAC の画素 (`ref1.pix_fmt` = 3) と調整できる伝送路 (`ch.rt`)。
BUNDLE_FORMAT = 2


class BundleWriter:
    def __init__(self) -> None:
        self.arrays: dict[str, tuple[str, np.ndarray]] = {}
        self.scalars: dict[str, float] = {}
        #: manifest.json に書く版 (`need` で上げる)
        self.format = 1

    def need(self, v: int) -> None:
        """このバンドルを正しく読むのに版 v 以上のランタイムが要る項目を書いた。"""
        if v > BUNDLE_FORMAT:
            raise ValueError(f"バンドルの版 {v} は書き出しの版 {BUNDLE_FORMAT} より新しい")
        self.format = max(self.format, v)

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
            json.dumps({"format": self.format, "arrays": meta, "scalars": self.scalars}, indent=1),
            encoding="utf-8",
        )
        return path


def chunk_matrices(sys: TapSystem, L: int) -> dict:
    """窓の行に並べた Tw ((L + H)·n_sig, L·p)、K ((L + H)·n_sig, d)、P (d, L·p) (`ChunkedLinear` と同じ)。
    相で変わる系 (`TapSystem.Bph`) は、チャンクの中の区間 jj を相 jj mod P の B・D で駆動する (L は P の倍数)。"""
    A, B, C, D = (np.asarray(m, dtype=float) for m in (sys.A, sys.B, sys.C, sys.D))
    d, m, p = A.shape[0], B.shape[1], C.shape[0]
    n_sig = 1 + max(s for s, _ in sys.taps)
    H = max(lag for _, lag in sys.taps)
    if H > L or min(lag for _, lag in sys.taps) < 0:
        raise ValueError("タップの遅れは 0 以上、チャンク長以下")
    Pn = sys.period
    if L % Pn:
        raise ValueError(f"チャンク長 {L} が入力の行列の相の周期 {Pn} の倍数ではありません")
    Ak = np.empty((L + 1, d, d))
    Ak[0] = np.eye(d)
    for i in range(1, L + 1):
        Ak[i] = A @ Ak[i - 1]
    CA = np.einsum("od,kde->koe", C, Ak[:L])  # C A^k
    Tm = np.zeros((L, m, L, p))
    if Pn == 1:
        AB = np.einsum("kde,ej->kdj", Ak[:L], B)  # A^k B
        h = np.einsum("od,kdj->koj", C, AB)
        for k in range(L):
            Tm[k, :, k, :] = D.T
            for jj in range(k):
                Tm[jj, :, k, :] = h[k - 1 - jj].T
        K3 = AB[::-1].transpose(0, 2, 1)  # (L, m, d): K[jj, j] = A^{L−1−jj} B[:, j]
    else:
        ABp = np.einsum("kde,qej->qkdj", Ak[:L], np.asarray(sys.Bph, dtype=float))  # (P, L, d, m): A^k B_q
        hp = np.einsum("od,qkdj->qkoj", C, ABp)
        Dph = np.asarray(sys.Dph, dtype=float)
        for k in range(L):
            Tm[k, :, k, :] = Dph[k % Pn].T
            for jj in range(k):
                Tm[jj, :, k, :] = hp[jj % Pn, k - 1 - jj].T
        K3 = np.stack([ABp[jj % Pn, L - 1 - jj].T for jj in range(L)])  # (L, m, d)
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


# 状態がこれ以下のブロックは、チャンクの中を漸化式で回す (`linear_block` の rec)。9 は Ref-3 のモード C の b (1e-7 で状態 9) を
# 入れるため (行列積より 3090 Ti で 70 µs、Adreno の 1 GHz で 1.9 ms 速い。8 → 9 で Ref-1・Ref-2・受像機のバンドルは変わらない)
REC_MAX_D = 9
TYPED_R = 60  # 画素の種類ごとのスロットのとき、繰り上がりのタイル (チャンク数。gemm_k の 1 ワークグループ)
TYPED_G = 4  # 種類をそろえる行の組 (gemm_k の 1 スレッドの行)。3 種類が 20 行ずつでも 15 組に入る


@dataclass
class WindowPlan:
    """ビット入力の線形ブロックの窓の組み方 (`window_plan`、`linear_block(typed=…)`)。

    窓に通すのは画素のビット [sh, sh + nw) だけ。チャンクの種類 = 窓の中で画素の番号が変わりうる行の組
    (スロット = 番号が変わらない窓の行の並び)。窓に画素がないチャンクは種類 ntp (窓の分は 0)。
    それ以外のビット (論理信号) はフレームごとに同じなので、チャンクの窓の模様ごとの応答の表にする。ただしチャンク 0 の
    履歴の行 (前のフレームの終わり。最初のフレームでは行 0 の語 b0 で、周期の値と違う) は模様に入れず、実行時に語から足す。
    """

    sh: int
    nw: int
    slots: list  # 種類 t → スロット q → 窓の行の list
    ttype: np.ndarray  # (S,) 種類 (ntp: 窓に画素がない)
    tpat: np.ndarray  # (S,) 論理信号の模様の番号
    pats: np.ndarray  # (NP, L + H) 窓の行ごとの論理信号の語
    R: int
    G: int
    krows: np.ndarray  # (T·R,) gemm_k の行の枠 → チャンク (0xffffffff: なし)
    kgrp: np.ndarray  # (T·R/G,) 組の種類


def typed_groups(ttype: np.ndarray, ntp: int, R: int, G: int) -> tuple[np.ndarray, np.ndarray] | None:
    """タイル (R チャンク) ごとに、行を G 行の組 (R / G 個) に分け、組の中の種類をそろえる (窓に画素がない行はどの組にも入れる)。

    返り値: (行の枠 → チャンク (T·R,)、無い枠は 0xffffffff、組の種類 (T·R/G,))。組めなければ None。
    """
    S = len(ttype)
    T = -(-S // R)
    rows = np.full(T * R, 0xFFFFFFFF, dtype=np.int64)
    grp = np.zeros(T * (R // G), dtype=np.int64)
    for t in range(T):
        idx = np.arange(t * R, min(S, (t + 1) * R))
        ty = ttype[idx]
        wild = [int(i) for i in idx[ty == ntp]] + [0xFFFFFFFF] * (t * R + R - min(S, (t + 1) * R))
        groups = []
        for k in range(ntp):
            rk = [int(i) for i in idx[ty == k]]
            for i in range(0, len(rk), G):
                gr = rk[i : i + G]
                while len(gr) < G:
                    if not wild:
                        return None
                    gr.append(wild.pop())
                groups.append((k, gr))
        while wild:
            groups.append((0, [wild.pop() for _ in range(G)]))
        for gi, (k, gr) in enumerate(groups):
            grp[t * (R // G) + gi] = k
            rows[t * R + gi * G : t * R + (gi + 1) * G] = gr
    return rows, grp


def window_plan(pix: np.ndarray, tbits: np.ndarray, L: int, H: int, sh: int, nw: int, hist: np.ndarray, R: int = TYPED_R,
                G: int = TYPED_G, max_types: int = 8, max_pats: int = 4096) -> WindowPlan | None:  # fmt: skip
    """フレームの画素の番号 pix (n,、-1 は画素なし) と論理信号の語 tbits (n,) から、チャンク長 L・履歴 H の窓の組み方を作る。

    画素のビットは画素の番号で決まり (番号が同じなら同じ値、-1 なら 0)、論理信号はフレームごとに同じことを前提にする
    (実行時に変わるのは画素の値だけ)。チャンク 0 の履歴の行 (前のフレームの終わり) と行 0 は画素がなく、最初のフレームの前の
    履歴 hist (H,) にも画素のビットがないこと。種類や模様が多すぎるか、gemm_k の組が作れなければ None。
    """
    pix, tbits = np.asarray(pix, dtype=np.int64), np.asarray(tbits, dtype=np.int64)
    n = len(pix)
    pmask = ((1 << nw) - 1) << sh
    if n % L or len(tbits) != n or np.any(tbits & pmask) or R % G:
        return None
    # 窓はフレームで折り返す (チャンク 0 の履歴 = 前のフレームの終わり)。そこと行 0 には画素がないこと
    if H and (np.any(pix[n - H :] >= 0) or pix[0] >= 0 or np.any(np.asarray(hist, dtype=np.int64) & pmask)):
        return None
    S = n // L
    rows = (np.arange(S)[:, None] * L - H + np.arange(L + H)[None, :]) % n
    pw = pix[rows]
    blank = (pw < 0).all(axis=1)
    ch = pw[:, 1:] != pw[:, :-1]
    sets: dict = {}
    for si in np.nonzero(~blank)[0]:
        sets.setdefault(tuple((np.nonzero(ch[si])[0] + 1).tolist()), []).append(int(si))
    types: list = []  # 変わる行の組の極大なもの (包含で束ねる)
    for key in sorted(sets, key=len, reverse=True):
        if not any(set(key) <= set(t) for t in types):
            types.append(key)
    if len(types) > max_types:
        return None
    ntp = len(types)
    ttype = np.full(S, ntp, dtype=np.int64)
    for key, ss in sets.items():
        ttype[ss] = next(i for i, t in enumerate(types) if set(key) <= set(t))
    slots = []
    for t in types:
        b = [0, *t, L + H]
        slots.append([list(range(b[q], b[q + 1])) for q in range(len(b) - 1)])
    words = tbits[rows]
    words[0, :H] = 0  # チャンク 0 の履歴の行の論理信号は実行時に語から (`linear_block` の HYT・HBT)
    pats, tpat = np.unique(words, axis=0, return_inverse=True)
    if len(pats) > max_pats:
        return None
    gr = typed_groups(ttype, ntp, R, G)
    if gr is None:
        return None
    return WindowPlan(sh, nw, slots, ttype, tpat.reshape(-1), pats, R, G, *gr)


def linear_block(bw: BundleWriter, name: str, sys: TapSystem, n: int, L: int, x0: np.ndarray, hist: np.ndarray,
                 bits: bool = False, scale: float = 1.0, R: int = 64, max_cond: float = 100.0, max_terms: int = 3,
                 rec: bool | None = None, hold: tuple[int, int] | None = None,
                 typed: tuple[np.ndarray, np.ndarray, int, int] | None = None, cum: np.ndarray | None = None) -> dict:  # fmt: skip
    """線形ブロックを書く。x0: 先頭の状態 (実数形)、hist: 前の H サンプルの信号 (H, n_sig) (bits なら u32 の語 (H,))。

    bits: 入力は u32 のビット (信号 i = ビット i) で、値は scale 倍 (論理の電圧) として係数に掛けておく。
    hold: (P, φ) なら、入力はサンプル [P·c + φ, P·c + φ + P) の中で一定 (論理出力がクロックのエッジでだけ変わる)。
    窓の行をこの組 (スロット) にまとめ、窓 · Tw・窓 · Kc の K を減らす (厳密)。スロット q の先頭の行は
    max(q·P − c0, 0) (c0 = `{name}.hold_c0`)。チャンク長は P の倍数。
    typed: (画素の番号 pix、論理信号の語 tbits、画素のビットの先頭 sh、数 nw)。窓には画素のビットだけを画素の種類ごとの
    スロットで通し (`window_plan`)、論理信号は窓の模様ごとの表 (出力への分 YT、b への分 BT) にする (厳密)。
    組めれば hold より優先し、繰り上がりのタイルは TYPED_R チャンク。行列積のブロック (rec でない) だけ。
    rec: チャンクの中の応答を、テプリッツの行列積の代わりに漸化式 (ゼロ状態から、係数はシェーダに焼き込む) で求める。
    チャンクの先頭の状態による分 (自由応答) は w · Pc で足す (`native/runtime/src/linear.rs` の rec)。
    cum: (p, n_sig) なら、チャンクの中の出力 k に、同じチャンクの入力 jj < k の cum · u[jj] を足す (テプリッツの遅れ 1 以上。
    チャンクの先頭からの入力の和に比例する出力。Ref-3 のモード C の x の G(1) V_k、`Ref3Split.x_reduced`)。チャンクの先頭までの
    分は呼び出し側が別に足す (`{name}.dirc`)。窓の履歴がなく (H = 0)、行列積のブロックだけ。
    None なら状態が REC_MAX_D 以下のとき。返り値は書いた次元 (L, S, n_sig, H, p, c, terms, rec)。
    """
    if n % L:
        raise ValueError(f"n = {n} がチャンク長 {L} で割り切れません")
    if sys.period > 1:  # 相で変わる系は行列積 (係数をシェーダに焼き込む漸化式は時不変だけ)
        if rec:
            raise ValueError(f"{name}: 入力の行列が相で変わる系は漸化式にできません")
        rec = False
    cm = chunk_matrices(sys, L)
    A = np.asarray(sys.A, dtype=float)
    d, p = A.shape[0], sys.C.shape[0]
    n_sig, H = cm["n_sig"], cm["H"]
    Tw, K, P = cm["Tw"] * scale, cm["K"] * scale, cm["P"]
    if cum is not None:
        cum = np.asarray(cum, dtype=float)
        if H or bits or hold is not None or typed is not None or rec is not False or cum.shape != (p, n_sig):
            raise ValueError(f"{name}: cum は履歴のない f32 の入力の行列積のブロック (rec=False) で (p, n_sig)")
        Tw4 = Tw.reshape(L, n_sig, L, p).copy()
        for k_ in range(1, L):
            Tw4[:k_, :, k_, :] += cum.T
        Tw = Tw4.reshape(L * n_sig, L * p)
    S = n // L
    plan = None
    if typed is not None and bits and not (rec if rec is not None else 0 < d <= REC_MAX_D):
        plan = window_plan(typed[0], typed[1], L, H, typed[2], typed[3], hist)
    if plan is not None:
        hold = None
        R = plan.R
        sh, nw, ntp = plan.sh, plan.nw, len(plan.slots)
        nq = max(len(sl) for sl in plan.slots)
        Tw3, K3 = Tw.reshape(L + H, n_sig, -1), K.reshape(L + H, n_sig, -1)
        Twt = np.zeros((ntp, nq, nw, Tw3.shape[2]))
        Kt = np.zeros((ntp, nq, nw, K3.shape[2]))
        tfirst = np.full((ntp, nq), L + H - 1, dtype=np.int64)  # 足りないスロットは最後の行 (係数は 0)
        for t, sl in enumerate(plan.slots):
            for q, ws in enumerate(sl):
                Twt[t, q] = Tw3[ws, sh : sh + nw].sum(axis=0)
                Kt[t, q] = K3[ws, sh : sh + nw].sum(axis=0)
                tfirst[t, q] = ws[0]
        # 論理信号の模様 (画素のビットは 0) の窓の値 → 出力への分 YT と状態への分 KT
        vp = ((plan.pats[:, :, None] >> np.arange(n_sig)) & 1).astype(float)  # (NP, L + H, n_sig)
        YT = np.einsum("pws,wsk->pk", vp, Tw3)
        KT = np.einsum("pws,wsd->pd", vp, K3)
        # チャンク 0 の履歴の行 w < H の論理信号のビット (語から読む) → 出力・状態への分
        tbl = [b for b in range(n_sig) if not sh <= b < sh + nw]
        HYT = Tw3[:H][:, tbl].reshape(H * len(tbl), -1)
        HKT = K3[:H][:, tbl].reshape(H * len(tbl), -1)
        Tw, K = Twt.reshape(-1, Tw3.shape[2]), Kt.reshape(-1, K3.shape[2])
    if hold is not None:
        Ph, ph = hold
        if L % Ph:
            raise ValueError(f"{name}: チャンク長 {L} が一定の区間 {Ph} の倍数ではありません")
        # 窓の行 w (サンプル s·L − H + w) のスロット: floor((w − H − φ) / P)。s·L は P の倍数なのでチャンクによらない
        key = (np.arange(L + H) - H - ph) // Ph
        nq = key[-1] - key[0] + 1
        c0 = -(Ph * key[0] + H + ph)  # スロット q の先頭の行 = max(q·P − c0, 0)
        first = np.maximum(np.arange(nq) * Ph - c0, 0)
        if not np.array_equal(first, [np.nonzero(key == key[0] + q)[0][0] for q in range(nq)]):
            raise AssertionError("スロットの先頭の行")
        G = np.zeros((nq, L + H))
        G[key - key[0], np.arange(L + H)] = 1.0
        Tw = np.einsum("qw,wsk->qsk", G, Tw.reshape(L + H, n_sig, -1)).reshape(nq * n_sig, -1)
        K = np.einsum("qw,wsk->qsk", G, K.reshape(L + H, n_sig, -1)).reshape(nq * n_sig, -1)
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
        if plan is not None:
            bw.array(k("YT"), YT)
            bw.array(k("BT"), KT @ X0m)  # b への分 (Kc = K X0 と同じ座標)
            bw.array(k("HYT"), HYT)
            bw.array(k("HBT"), HKT @ X0m)
            bw.array(k("tbl"), np.array(tbl, dtype=np.int64), "u32")
            bw.array(k("tfirst"), tfirst, "u32")
            bw.array(k("ttype"), plan.ttype, "u32")
            bw.array(k("tpat"), plan.tpat, "u32")
            bw.array(k("krows"), plan.krows, "u32")
            bw.array(k("kgrp"), plan.kgrp, "u32")
            for nm, v in {"win_sh": sh, "win_n": nw, "ntp": ntp, "nq": nq, "kg": plan.G}.items():
                bw.scalar(k(nm), v)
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
    if hold is not None:
        bw.scalar(k("hold_p"), Ph)
        bw.scalar(k("hold_c0"), int(c0))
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
    out = {"L": L, "S": S, "n_sig": n_sig, "H": H, "p": p, "c": c, "terms": terms, "rec": int(rec),
           "slots": Tw.shape[0] // n_sig if plan is None else nq, "types": 0 if plan is None else ntp,
           "patterns": 0 if plan is None else len(plan.pats), "R": R}
    if c:
        out.update(X0=X0m, Xe=Xem)  # 実の状態 x ↔ 列の座標 z: z = x X0、x = z Xe
    return out


NATIVE_CHUNK_A = 20  # 線形ブロック a のチャンク長の目安 (偶数で窓の 2 行をまとめられる。RTX 3090 Ti でモード A・C とも最速の近く)
# 縮めた (漸化式の) 線形ブロック b のチャンク長の目安。4 の倍数なら入力 (変調器の 7 語 / 行) を 4 行ずつ vec4 7 個で読める
# (`linear.rs` の rec_k)。RTX 3090 Ti で 56 が最速 (rec_k 35: 51 µs、28: 44 µs、56: 38 µs)
NATIVE_CHUNK_B = 56
# 受像機の漸化式のブロック (r1・rd) のチャンク長の目安 (4 の倍数で、履歴を 8 行にそろえると入力を vec4 で読める)。
# RTX 3090 Ti で 35 → 20: r1.rec_k 26 → 20 µs、rd.rec_k 34 → 24 µs
NATIVE_CHUNK_RX = 20
# モード L の遅いモードのチャンク長の目安 (`export_ref1_light`)。出力のカーネルのワークグループはその倍数 (256 以下)
NATIVE_CHUNK_L = 56
# Ref-2 の線形ブロック a (ビットの語の窓 → 6 出力、状態 4、漸化式) のチャンク長の目安。RTX 3090 Ti で a の 3 起動の計が
# 20: 58 µs、28: 54 µs、40・56: 65 µs、70: 82 µs (rec_out が出力 6 語 / 行を書く時間が大半)
NATIVE_CHUNK_A2 = 28
NATIVE_OUT_SEG = 28  # 出力段の F 群の区間長 (n の融合後、RTX 3090 Ti で 20〜28 が速く 35 は遅い。n の約数でなければ `Ref1Gpu` の値)
# 出力段の F 群のウォームアップの行数。誤差は 1 行で 1/300 以下に縮み (前の行の N を通る帰還だけ。線形部の固有値は 1e-15)、
# float64 で全区間の先頭を流すと 4 行で最悪 1.2e-10 V (100 % のカラーバー。PLAN §9、`test_out_warmup_converges`)。
# 区間 28 + 4 = 32 行がカーネルの読み書きの組 (B = 8 行) に割り切れる
NATIVE_OUT_WARM = 4


def _pad_hist(sys: TapSystem, mult: int = 4) -> TapSystem:
    """入力の履歴の行数 (最大の遅れ) を mult の倍数にする (係数 0 のタップを足す。出力は同じ)。漸化式のブロックの rec_k は、
    入力の行がチャンクの先頭で 16 B にそろうとき vec4 で読む (`linear.rs`)。"""
    H = max(lag for _, lag in sys.taps)
    Hp = -(-H // mult) * mult
    if Hp == H:
        return sys
    z = lambda M: np.column_stack([M, np.zeros(M.shape[0])])  # noqa: E731
    return TapSystem(sys.A, z(np.asarray(sys.B, dtype=float)), sys.C, z(np.asarray(sys.D, dtype=float)), [*sys.taps, (sys.taps[0][0], Hp)])


def divisor_near(n: int, target: int, lo: int = 8, hi: int = 64, even: bool = False, mult: int = 1) -> int:
    """n の約数で [lo, hi] にあり、target に最も近いもの (同じ近さなら大きい方)。mult (even なら 2) の倍数のものを
    優先する (なければ他も)。"""
    cand = [L for L in range(lo, hi + 1) if n % L == 0]
    mult = max(mult, 2 if even else 1)
    if any(L % mult == 0 for L in cand):
        cand = [L for L in cand if L % mult == 0]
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
    - b: 変調器 (U と V) の細かい点の値を表の係数の範囲 (B スプラインは係数の凸結合) で押さえ、縮めたタップ QE で写す
      (Ref-3 は U と V で表が別なので、両方の範囲の大きい方)。
    - n: 出力段の表の係数の範囲 (N は表の係数の凸結合) と動作点の差。
    返り値: 名前 → (縮めた系、先頭の状態)。a は定常 (直流は特異摂動で元と同じ)、n は元の状態を写す。
    """
    from ..circuit.ref1 import V_LOGIC

    iv = g.init_vals
    out = {}
    ra = reduce_balanced(g.sys_a, V_LOGIC, tol)
    out["a"] = (ra.sys, ra.sys.steady_state(np.asarray(iv["v0"], dtype=float)))
    md = g.model
    tabs = [(md.fd_u.u_op, md.mod.fine)] if hasattr(md, "mod") else [(md.fd_u.u_op, md.mod_u.fine), (md.fd_v.u_op, md.mod_v.fine)]
    rng = max(np.abs(tb.coef_f - u_op).max() for u_op, fine in tabs for tb in fine)
    rb = reduce_balanced(g.lti_b.sys, 2.0 * np.abs(g.QE).sum(axis=0) * rng, tol)
    out["b"] = (rb.sys, np.zeros(rb.sys.d))
    NN = g.model.out_dk.BN0.shape[1]
    N0 = np.asarray(iv["N0"], dtype=float)
    tab = g.tab_coef.double().cpu().numpy()[..., :NN]
    rn = reduce_balanced(g.lti_n.sys, np.abs(tab - N0).max(axis=tuple(range(tab.ndim - 1))), tol)
    out["n"] = (rn.sys, rn.Ti @ np.asarray(iv["zN"], dtype=float))
    return out


def _impulse(sys: TapSystem, K: int) -> np.ndarray:
    """インパルス応答 (K, 出力, タップ)。h[0] = D、h[k] = C A^{k−1} B。"""
    A, B, C, D = (np.asarray(x, dtype=float) for x in (sys.A, sys.B, sys.C, sys.D))
    h = np.zeros((K,) + D.shape)
    h[0] = D
    x = B.copy()
    for k in range(1, K):
        h[k] = C @ x
        x = A @ x
    return h


def _tail_l1(sys: TapSystem, K: int) -> np.ndarray:
    """Σ_{k≥K} |h[k]| の上限 (出力, タップ)。モードに分けて等比級数で足す (遅いモードの尾も厳密に押さえる)。"""
    A = np.asarray(sys.A, dtype=float)
    if not A.size:
        return np.zeros(np.shape(sys.D))
    lam, V = np.linalg.eig(A)
    a = np.abs(lam)
    if a.max() >= 1:
        raise ValueError("安定でない系の L1 ノルムは求められません")
    cv = np.abs(np.asarray(sys.C, dtype=float) @ V)
    wb = np.abs(np.linalg.solve(V, np.asarray(sys.B, dtype=float)))
    return np.einsum("om,m,mi->oi", cv, a ** (K - 1) / (1 - a), wb)


def _tail_l1_split(sys: TapSystem, K: int, fast: float, M: int = 64) -> np.ndarray:
    """`_tail_l1` の、A が対角にできない (0 の固有値の鎖。FIR の履歴を状態に入れた系) ときの形。
    遅いモード (|λ| > fast) と速いモードを順序つきの実シュール形とシルベスタ方程式で分け (`lti.reduce_balanced` と同じ)、
    遅いモードはモードの等比級数、速いモードは |c Aᵏ b| ≤ ‖c‖ ‖Aᵏ‖ ‖b‖ と ‖A^M‖ の等比級数で押さえる。"""
    A, B, C = (np.asarray(x, dtype=float) for x in (sys.A, sys.B, sys.C))
    d = A.shape[0]
    Ts, Z, k1 = scipy.linalg.schur(A, output="real", sort=lambda x, y: np.hypot(x, y) > fast)
    X = scipy.linalg.solve_sylvester(Ts[:k1, :k1], -Ts[k1:, k1:], -Ts[:k1, k1:]) if 0 < k1 < d else np.zeros((k1, d - k1))
    P = Z.copy()
    P[:, k1:] += Z[:, :k1] @ X
    Pi = Z.T.copy()
    Pi[:k1] -= X @ Z.T[k1:]
    s, f = slice(0, k1), slice(k1, d)
    tail = _tail_l1(TapSystem(Pi[s] @ A @ P[:, s], Pi[s] @ B, C @ P[:, s], sys.D, sys.taps), K)
    if k1 < d:
        Af = Pi[f] @ A @ P[:, f]
        pw = [np.eye(d - k1)]
        for _ in range(M):
            pw.append(Af @ pw[-1])
        nr = [np.linalg.norm(p, 2) for p in pw]
        q = nr[M]
        if q >= 1:
            raise ValueError("速いモードの累乗が縮みません (fast か M を見直す)")
        # Σ_{m ≥ K − 1} ‖A^m‖ ≤ Σ_{t ≥ ⌊(K − 1)/M⌋} M · max_r ‖A^r‖ · ‖A^M‖^t
        geo = M * max(nr[:M]) * q ** ((K - 1) // M) / (1 - q)
        tail = tail + np.outer(np.linalg.norm(C @ P[:, f], axis=1), np.linalg.norm(Pi[f] @ B, axis=0)) * geo
    return tail


def l1_gain(sys: TapSystem, K: int = 4096, fast: float | None = None) -> np.ndarray:
    """出力 o、タップ i の L1 ノルム Σ_k |h[k]| の上限 (出力, タップ): 最悪の入力 (|u| ≤ 1) に対する出力の振れの上限。
    fast: A が対角にできないとき、この絶対値以下の固有値のモードを分けて押さえる (`_tail_l1_split`)。"""
    tail = _tail_l1(sys, K) if fast is None else _tail_l1_split(sys, K, fast)
    return np.abs(_impulse(sys, K)).sum(axis=0) + tail


def _fac_bound(g, K: int = 2048) -> np.ndarray:
    """変調器の記憶の項の差 s'[k − 1 − jj] − s'[k − 1] (jj = 1..J−1) の上限 [V] (U と V の大きい方)。

    s' は線形ブロック a の出力 (s_u、s_v) に前置の補正 s − Δ²s/12 をかけたもの。ビット列の全体で厳密に押さえる:
    画素のビットは 1 画素 (dot_div カウント = 2·dot_div サンプル) の間一定、sync・bgate はカウント (2 サンプル) の間一定、電源 cc は一定。
    Ref-3 のワンショット (bf、bfr、bff) は 1 サンプルごとに変わりうるとする。区切りの位置は全通りで最大をとる
    (信号ごとに別々にとるので、さらに大きめ)。Ref-3 はクランプの V_x の分 (`Ref3Split.fac_extra`) を足す。
    """
    from ..circuit.ref1 import V_LOGIC

    sa = g.sys_a
    if sa.period > 1:
        return _fac_bound_phased(g, K)
    sub = TapSystem(sa.A, sa.B, np.asarray(sa.C)[:2], np.asarray(sa.D)[:2], sa.taps)
    h = _impulse(sub, K)  # (K, 2, タップ)
    tail = _tail_l1(sub, K)
    names = g.sig_names
    spc = g.model.gen.timing.samples_per_cycle // 4  # 主クロック (4fsc) の 1 カウントのサンプル数
    run = {nm: 0 if nm == "cc" else (spc if nm in ("sync", "bgate") else 1 if nm in ("bf", "bfr", "bff") else spc * int(g.digital.cfg.dot_div))
           for nm in names}  # fmt: skip
    nsig = len(names)
    G = np.zeros((K + 4, 2, nsig))  # 前置の補正 (1 サンプルの非因果) のため前後に余白
    for j, (sg, lag) in enumerate(sa.taps):
        G[lag + 2 : lag + 2 + K, :, sg] += h[:, :, j][: K + 2 - lag]
    Gp = G.copy()
    Gp[1:-1] = G[1:-1] - (G[2:] - 2 * G[1:-1] + G[:-2]) / 12
    J = g.mod_coef.shape[-1]
    out = np.zeros(J - 1)
    for jj in range(1, J):
        dG = -Gp.copy()
        dG[jj:] += Gp[:-jj]
        tot = np.zeros(2)
        for sg, nm in enumerate(names):
            R = run[nm]
            if R == 0:
                continue
            col = dG[:, :, sg]
            best = np.zeros(2)
            for ph in range(R):
                idx = (np.arange(len(col)) + ph) // R
                sums = np.zeros((idx[-1] + 1, 2))
                np.add.at(sums, idx, col)
                best = np.maximum(best, np.maximum(np.clip(sums, 0, None).sum(0), np.clip(-sums, 0, None).sum(0)))
            tot += best
        # 尾 (K 以降) は区切りを使わずに: 差の尾 ≤ 2 × 応答の尾 (前置の補正の係数の和 1 + 4/12 も掛ける)
        tot += 2 * (1 + 4 / 12) * tail.sum(axis=1)
        out[jj - 1] = V_LOGIC * tot.max()
    if hasattr(g, "fac_extra"):
        out = out + g.fac_extra(J)
    return out


def _fac_bound_phased(g, K: int = 2048) -> np.ndarray:
    """`_fac_bound` の、線形ブロック a の入力の行列が相で変わる (fc85、`TapSystem.Bph`) ときの形。

    出力のサンプル m (相 φ) の入力のサンプル m − e への核は、行 m − i (相 (φ − i) mod P) の B・D で駆動したもの
    H_φ[i] = h^{(φ−i) mod P}[i] をタップの遅れだけずらして信号ごとに足したもの。前置の補正は隣の出力の相の核で、
    差 s'[k−1−jj] − s'[k−1] は相 (k − 1 − jj) と (k − 1) の核の差。fc85 の画素や同期の続く長さは 5〜6 サンプルで
    格子にそろわないので、電源 cc 以外のビットは 1 サンプルごとに変わりうるとする (緩いが正しい上限)。出力の相の最大をとる。
    尾 (K 以降) は相ごとの応答の尾の和で押さえる。
    """
    from ..circuit.ref1 import V_LOGIC

    sa = g.sys_a
    Pn = sa.period
    Bph, Dph = np.asarray(sa.Bph, dtype=float), np.asarray(sa.Dph, dtype=float)[:, :2]
    C2 = np.asarray(sa.C, dtype=float)[:2]
    subs = [TapSystem(sa.A, Bph[q], C2, Dph[q], sa.taps) for q in range(Pn)]
    h = np.stack([_impulse(s, K) for s in subs])  # (P, K, 2, タップ)
    tail = sum(_tail_l1(s, K) for s in subs)  # (2, タップ)
    names = g.sig_names
    nsig = len(names)
    # G[φ, e + 2, :, sg]: 出力の相 φ のサンプル m の、入力 b_sg[m − e] の係数 (前後に余白 2)
    G = np.zeros((Pn, K + 4, 2, nsig))
    i = np.arange(K)
    for phi in range(Pn):
        hq = h[(phi - i) % Pn, i]  # (K, 2, タップ)
        for j, (sg, lag) in enumerate(sa.taps):
            G[phi, lag + 2 : lag + 2 + K, :, sg] += hq[:, :, j][: K + 2 - lag]
    # 前置の補正 s'[m] = s[m] − (s[m+1] − 2 s[m] + s[m−1]) / 12 (s[m ± 1] は隣の相の核を 1 ずらしたもの)
    Gp = G.copy()
    nxt, prv = np.roll(G, -1, axis=0), np.roll(G, 1, axis=0)
    Gp[:, 1:-1] = G[:, 1:-1] - (nxt[:, 2:] - 2 * G[:, 1:-1] + prv[:, :-2]) / 12
    J = g.mod_coef.shape[-1]
    sig = [sg for sg, nm in enumerate(names) if nm != "cc"]
    out = np.zeros(J - 1)
    for jj in range(1, J):
        best = np.zeros(2)
        for phi in range(Pn):  # φ = (k − 1) mod P
            dG = -Gp[phi].copy()
            dG[jj:] += Gp[(phi - jj) % Pn][:-jj]
            col = dG[:, :, sig]  # (K + 4, 2, 信号)
            tot = np.maximum(np.clip(col, 0, None).sum(axis=(0, 2)), np.clip(-col, 0, None).sum(axis=(0, 2)))
            best = np.maximum(best, tot)
        best = best + 2 * (1 + 4 / 12) * tail.sum(axis=1)
        out[jj - 1] = V_LOGIC * best.max()
    if hasattr(g, "fac_extra"):
        out = out + g.fac_extra(J)
    return out


Q16_K = 8421376.0  # 2^23 + 2^15: 16 ビットの語 qq を仮数に入れた f32 (= 2^23 + qq) から引く値 (q = qq − 2^15)


def _mod_nv(u32: int) -> int:
    """u32 の枠の数 → 1 セルの vec4 の数。4 の倍数にしない (1 セルが 64 B の倍数だと、隣のセルを読むスレッドの読み出しが
    同じバンクに重なって遅い。RTX 3090 Ti で vec4 8 個: 273 µs、詰め物 1 個で 9 個: 204 µs)。詰め物の読み出しはコンパイラが消す。"""
    nv = max(-(-u32 // 4), 1)
    return nv + 1 if nv % 4 == 0 else nv


def _q16_exp(cmax: float) -> int:
    """16 ビットの項の刻み 2^e (|係数| ≤ 32767 · 2^e となる最小の e)。"""
    e = int(np.ceil(np.log2(max(cmax, 1e-30) / 32767.0)))
    while 32767.0 * 2.0**e < cmax:
        e += 1
    return e


def mod_terms(g, tol: float | None) -> tuple[list[tuple[int, int, int, int, int, int, int]], dict]:
    """変調器の表の項 (チャンネル t、成分 j) の選択と、1 セルの u32 の枠への詰め方 (モード C)。

    表の成分は j = 0 が F (2 次元の主項)、j ≥ 1 が H_{j+1} (記憶の補正。差 s'[k−1−j] − s'[k−1] に掛かる)。
    項ごとに、f32 で持つか、16 ビットの固定小数点 (刻み 2^e、2 項で 1 枠) で持つか、落とすかを選ぶ (F は落とさない)。
    項 (t, j) の誤差の上限 (U と V の和):
    - 落とす: 2 · L1_t · max|c_{t,j}| · fmax_j
    - 16 ビット: 2 · L1_t · 2^{e−1} · fmax_j (係数の丸めは刻みの半分。B スプラインは係数の凸結合なので補間した値も同じ)
    L1_t は下流 (線形ブロック b の出力と F 群への駆動) へのチャンネル t の L1 ノルム (格子点は Q0 で全チャンネルに入る)、
    fmax_j は差の上限 (`_fac_bound`、F は 1)。上限の和が tol [V] 以下で、1 セルの vec4 の数が最小 (同じなら上限が最小) の
    選び方をとる (上限の大きい順に f32 → 16 ビット → 落とす、と割り当てる組を全部見る)。
    tol が None なら全部を f32 で持つ (モード A。F を先に)。

    返り値: u32 の枠ごとの (種類, t0, j0, e0, t1, j1, e1) の並び (長さは 4 × vec4 の数) と、次元 (dict)。
    種類 0: f32 の項 (t0, j0)、1: 16 ビットの項 2 つ (下位 (t0, j0)、上位 (t1, j1)。t1 = −1 は空き)、2: 詰め物。
    16 ビットの語 qq は係数 (qq − 2^15) · 2^e (`mod_pack`)。
    """
    coef = g.mod_coef.double().cpu().numpy()  # (P, NS, NS, NT, J)
    NT, J = coef.shape[-2:]
    r = int(g.r_ext)
    nF = r + 1  # チャンネル r は格子点の値。r + 1 以降は詰め物 (係数 0)
    Fs = [(t, 0) for t in range(nF)]
    H = [(t, j) for t in range(nF) for j in range(1, J)]
    cmax = np.abs(coef).max(axis=(0, 1, 2))  # (NT, J)
    qexp = {tj: _q16_exp(cmax[tj]) for tj in Fs + H}
    if tol is None:
        f32, q16, bound = Fs + H, [], 0.0
    else:
        sb = g.lti_b.sys
        Q0 = np.asarray(g.Q0, dtype=float)
        WF = np.asarray(g.WF_ext, dtype=float)
        Bx = np.column_stack([sb.B, sb.B @ Q0])
        Cx = np.vstack([sb.C, np.zeros((WF.shape[0], sb.d))])
        Dx = np.vstack([np.column_stack([sb.D, sb.D @ Q0]), np.column_stack([WF, WF @ Q0])])
        L1 = l1_gain(TapSystem(sb.A, Bx, Cx, Dx, [(i, 0) for i in range(r + 1)])).max(axis=0)  # (r + 1,)
        fm = np.concatenate([[1.0], _fac_bound(g)])
        full = {(t, j): 2 * L1[t] * cmax[t, j] * fm[j] for t, j in Fs + H}
        qerr = {(t, j): 2 * L1[t] * 2.0 ** (qexp[t, j] - 1) * fm[j] for t, j in Fs + H}
        order = sorted(Fs + H, key=lambda tj: -full[tj])
        N = len(order)
        best = None
        for a in range(N + 1):
            for b in range(N - a + 1):
                if any(j == 0 for _, j in order[a + b :]):
                    continue
                err = sum(qerr[tj] for tj in order[a : a + b]) + sum(full[tj] for tj in order[a + b :])
                if err > tol:
                    continue
                key = (_mod_nv(a + -(-b // 2)), err, b)
                if best is None or key < best[0]:
                    best = (key, a, b)
        if best is None:
            raise ValueError(f"変調器の表: 誤差の上限 {tol:g} V に収まる詰め方がありません")
        (_, bound, _), a, b = best
        f32 = sorted(order[:a])
        q16 = sorted(order[a : a + b])
    slots = [(0, t, j, 0, -1, 0, 0) for t, j in f32]
    for i in range(0, len(q16), 2):
        t0, j0 = q16[i]
        t1, j1 = q16[i + 1] if i + 1 < len(q16) else (-1, 0)
        slots.append((1, t0, j0, qexp[t0, j0], t1, j1, qexp[t1, j1] if t1 >= 0 else 0))
    nv = _mod_nv(len(slots))
    slots += [(2, -1, 0, 0, -1, 0, 0)] * (4 * nv - len(slots))
    dims = {"terms": len(f32) + len(q16), "q16": len(q16), "terms_full": nF * J, "nv": nv, "nv_full": _mod_nv(len(Fs + H)),
            "bound": float(bound)}  # fmt: skip
    return slots, dims


def mod_pack(coef: np.ndarray, slots: list) -> np.ndarray:
    """表の係数 (P, NS, NS, NT, J) を u32 の枠 (P, NS, NS, 枠) に詰める (`mod_terms`)。

    f32 の項はそのビット、16 ビットの項は qq = round(c / 2^e) + 2^15 (下位、上位の順)。シェーダは
    bitcast<f32>(qq | 0x4b000000) = 2^23 + qq から fma(·, 2^e, −Q16_K · 2^e) で係数に戻す (2 の冪の倍なので厳密)。
    """
    out = np.zeros(coef.shape[:3] + (len(slots),), dtype=np.uint32)

    def q16(t, j, e):
        q = np.rint(coef[..., t, j] / 2.0**e)
        if np.abs(q).max() > 32767:
            raise ValueError("16 ビットの項が範囲を超えます")
        return (q + 32768).astype(np.uint32)

    for i, (kind, t0, j0, e0, t1, j1, e1) in enumerate(slots):
        if kind == 0:
            out[..., i] = coef[..., t0, j0].astype(np.float32).view(np.uint32)
        elif kind == 1:
            hi = q16(t1, j1, e1) if t1 >= 0 else np.uint32(32768)
            out[..., i] = q16(t0, j0, e0) | (hi << np.uint32(16))
    return out


def mod_unpack(pk: np.ndarray, slots: list, NT: int, J: int) -> np.ndarray:
    """`mod_pack` の逆 (シェーダと同じ式を float32 で)。持たない (落とした) 項は 0。試験用。"""
    out = np.zeros(pk.shape[:3] + (NT, J), dtype=np.float64)
    for i, (kind, t0, j0, e0, t1, j1, e1) in enumerate(slots):
        w = pk[..., i]
        if kind == 0:
            out[..., t0, j0] = w.view(np.float32)
        elif kind == 1:
            for t, j, e, h in ((t0, j0, e0, w & 0xFFFF), (t1, j1, e1, w >> 16)):
                if t >= 0:
                    d = (h.astype(np.uint32) | np.uint32(0x4B000000)).view(np.float32)
                    out[..., t, j] = (d * np.float32(2.0**e) + np.float32(-Q16_K * 2.0**e)).astype(np.float32)
    return out


def export_ref1(g, path: str | Path | None, seg: int | None = None, bw: BundleWriter | None = None,
                reduce: float | None = None, chunks: dict[str, int] | None = None, typed_a: bool = True) -> dict:  # fmt: skip
    """Ref-1 の生成側 (`Ref1Gpu`、device="cpu" で作ったもの) を、本番のランタイムのバンドルに書く。

    `Ref1Gpu` と違い、論理出力のビット (u32) をそのまま線形ブロック a の入力にする (タップを縮めない)。
    F 群への論理入力の駆動は変調器のカーネルでビットから作る。返り値は書いた次元。

    reduce: 線形ブロック a・b・n の状態を平衡化で減らし (`ref1_reduced`)、変調器の表の弱い項を 16 ビットにするか落とす (`mod_terms`)。
    モード C。値は誤差の上限 [V] (ブロックごと)。
    seg: 出力段の F 群の区間長。既定は `NATIVE_OUT_SEG`。ウォームアップは `NATIVE_OUT_WARM` 行 (`Ref1Gpu` の warm によらない)。
    chunks: 線形ブロックごとのチャンク長 (名前 → L、n の約数)。既定は `Ref1Gpu` と同じ。a は `NATIVE_CHUNK_A` に近い
    偶数の約数 (論理出力が変わらない 2 サンプルの組を 1 つのスロットにまとめ、テプリッツの分が軽くなる短いチャンクが速い)。
    typed_a: a の窓を画素の種類ごとのスロットにする (`window_plan`。組めないか False なら 2 サンプルの組のスロット)。
    """
    from ..circuit.ref1 import V_LOGIC
    from .ref1_gpu import LATENCY

    own = bw is None
    bw = BundleWriter() if own else bw
    n, warm = g.n, NATIVE_OUT_WARM
    seg = int(seg or (NATIVE_OUT_SEG if n % NATIVE_OUT_SEG == 0 else g.seg))
    lo, inv, NS, P, J, NT = g.mod_par
    R, nF = g.r_ext, len(g.F)
    dk = g.model.out_dk
    NN = dk.BN0.shape[1]
    if np.any(dk.state_rates()[g.F] ** warm >= 1e-7):  # `Ref1Gpu` が F 群を選ぶ基準 (線形部) をウォームアップの行数で
        raise ValueError("出力段の F 群の状態がウォームアップの行数に対して遅すぎます")
    # n が P の倍数でない (480i) と、変調器の表の相は処理ごとに n mod P 進む (ランタイムの `FramePhase` が処理の先頭の相を書く)
    if n % seg or J > 4 or nF > 4 or NN != 4 or len(g.sig_names) > 32:
        raise NotImplementedError("n は区間長の倍数、表の記憶 J ≤ 4、|F| ≤ 4、NN = 4、信号 ≤ 32 本")
    iv = g.init_vals
    L = g.lti_a.chunk
    HB, HY = 4, -(-max(J + 3, LATENCY) // 4) * 4  # HY は 4 の倍数 (a の出力の行列積が vec4 で書ける)
    # ---- 線形ブロック ----
    v0 = np.asarray(iv["v0"], dtype=float)
    xA = g.sys_a.steady_state(v0)
    yA0 = g.sys_a.C @ xA + g.sys_a.D @ v0 + g.off_a + getattr(g, "ya_extra", 0.0)  # Ref-3 は V_x の分 (線形ブロック x) を足す
    if reduce:
        blocks = ref1_reduced(g, reduce)
    else:
        blocks = {"a": (g.sys_a, xA), "b": (g.lti_b.sys, np.zeros(g.lti_b.sys.d)), "n": (g.lti_n.sys, np.asarray(iv["zN"], dtype=float))}
    (sa, xa), (sb, xb), (sn, xn) = blocks["a"], blocks["b"], blocks["n"]
    # 線形ブロック n の直達項 (その行の N = 前のサンプルの N に掛かる) は F 群の DvN0・DyN1 に畳み込む (厳密。同じ行の N を使う
    # ので固定点の 1 回目からこの分は正しい)。n の出力は状態だけ (C x) になり、本番では F 群のカーネルに融合できる
    Dn = np.asarray(sn.D, dtype=float)  # (3, NN)
    sn = TapSystem(sn.A, sn.B, sn.C, np.zeros_like(Dn), sn.taps)
    blocks["n"] = (sn, xn)
    # 縮めたとき: n は漸化式のブロックになるので、チャンクを F 群の区間にそろえて融合する。
    # a の入力の行列が相で変わる (fc85) なら、チャンクは相の周期の倍数 (`chunk_matrices`)
    ch = {"a": divisor_near(n, NATIVE_CHUNK_A, even=True, mult=sa.period)}
    if reduce:
        ch["n"] = seg
        ch["b"] = divisor_near(n, NATIVE_CHUNK_B, mult=4)
    ch.update(chunks or {})
    Lb = {nm: int(ch.get(nm, L)) for nm in ("a", "b", "n")}
    # 論理出力 (画素の番号と論理信号) は主クロック (2 サンプル) の組 [2c + φ, 2c + φ + 2) の中で変わらない。
    # a のチャンクが偶数なら、窓の 2 行を 1 つのスロットにまとめる (実行時の画素もこの組で変わる: 画素の番号で決まるので)
    tb, px = g.tbits.numpy(), g.pix.numpy()
    hold = next(((2, ph) for ph in (0, 1) if n % 2 == 0 and Lb["a"] % 2 == 0
                 and np.array_equal(np.roll(tb, -ph)[0::2], np.roll(tb, -ph)[1::2])
                 and np.array_equal(np.roll(px, -ph)[0::2], np.roll(px, -ph)[1::2])), None)  # fmt: skip
    if hold is not None and hold[1] == 1 and int(iv["b0"]) != (int(tb[0]) | (int(g.cbits[int(px[0])]) if px[0] >= 0 else 0)):
        raise ValueError("最初のフレームの前の履歴 (b0) が行 0 と組になりません")
    # 画素のビットは 1 画素の間変わらない: 窓を画素の種類ごとのスロットにし、論理信号は窓の模様の表にする (組めなければ hold)
    nb_pix = 3 * int(g.digital.cfg.dac_bits)
    dims = {"a": linear_block(bw, "a", sa, n, Lb["a"], xa, np.full(1, iv["b0"], np.uint32), bits=True, scale=V_LOGIC,
                              max_terms=_terms(Lb["a"]), hold=hold,
                              typed=(px, tb, g.sig_names.index("r0"), nb_pix) if typed_a else None)}  # fmt: skip
    dims["b"] = linear_block(bw, "b", sb, n, Lb["b"], xb, np.zeros((0, 1 + max(s for s, _ in sb.taps))), max_terms=_terms(Lb["b"]))
    dims["n"] = linear_block(bw, "n", sn, n, Lb["n"], xn, np.zeros((0, NN)), max_terms=_terms(Lb["n"]))
    full = {"a": g.sys_a.d, "b": g.lti_b.sys.d, "n": g.lti_n.sys.d}
    for nm in dims:
        dims[nm]["d"] = blocks[nm][0].d
        dims[nm]["d_full"] = full[nm]
    # ---- 変調器: 表の項 (チャンネル t、成分 j) を vec4 に詰める (モード C では弱い項を 16 ビットにするか落とす) ----
    coef = g.mod_coef.double().numpy()  # (P, NS, NS, NT, J)
    slots, dims["mod"] = mod_terms(g, reduce)
    k = lambda s: f"ref1.{s}"
    bw.array(k("mod_pk"), mod_pack(coef, slots), "u32")  # (P · uv, NS, NS, 枠)。uv = 2 なら後ろの P 相が V の表
    bw.array(k("mod_slots"), np.array(slots, dtype=np.int64), "i32")
    bw.array(k("Q0"), g.Q0)
    bw.array(k("ec"), g.ext_const)
    bw.array(k("WF"), g.WF_ext)  # (|F|, R)
    bw.array(k("wl_w"), V_LOGIC * g.BF_logic)  # (タップ, |F|)
    bw.array(k("wl_taps"), np.array(g.taps_a, dtype=np.int64).reshape(-1, 2), "u32")
    bw.array(k("wl_op"), g._v_op_taps() @ g.BF_logic)
    Pe = int(getattr(g, "edge_P", 1))  # 区間内のエッジの位置の相の周期 (fc85)。F 群への論理入力の重みも相ごと (相 0 は wl_w)
    if Pe > 1:
        wop = g._v_op_taps() @ g.BF_logic_ph
        if np.abs(wop - wop[0]).max() > 1e-12 * max(np.abs(wop).max(), 1e-300):
            raise ValueError("F 群の動作点の駆動が相で変わります")
        bw.array(k("wl_wp"), V_LOGIC * g.BF_logic_ph)  # (相, タップ, |F|)
        bw.scalar(k("wl_ph"), Pe)
    bw.array(k("off_a"), g.off_a)
    # ---- 出力段の F 群 ----
    F, oi = g.F, g.oi
    for nm, M in {"Ad": dk.Ad[np.ix_(F, F)], "BN0": dk.BN0[F], "BN1": dk.BN1[F], "Cv": dk.Cv[:, F], "DvN0": dk.DvN0 + Dn[:2], "Cy": dk.Cy[oi, F],
                      "DyN0": dk.DyN0[oi], "DyN1": dk.DyN1[oi] + Dn[2], "xF0": iv["xF"], "N0": iv["N0"]}.items():  # fmt: skip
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
    # 画素: 映像チップの出力 (DAC のコード r | g << B | b << 2B) を u16 で 2 画素 / 語 (3B > 16 の広い DAC は u32 で 1 画素 / 語、
    # `pix_fmt` = 3 = PIX_CODE32)。実行時に `csrt_chain_set_pixels` で差し替える
    dg = g.digital
    B = int(dg.cfg.dac_bits)
    pnames = [f"{c}{i}" for c in "rgb" for i in range(B)]
    shift = g.sig_names.index(pnames[0])
    if g.sig_names[shift : shift + 3 * B] != pnames or B > 10:
        raise ValueError("画素のビットが論理信号の並びで連続していないか、DAC が 10 ビットを超えます")
    codes = dg.codes.cpu().numpy().astype(np.int64)
    packed = _write_pix_codes(bw, codes, B)
    if not np.array_equal(packed << shift, g.cbits.cpu().numpy().astype(np.int64)):
        raise ValueError("画素のコードと論理出力のビットが合いません")
    bw.array(k("bits_hist"), np.full(HB, iv["b0"], dtype=np.int64), "u32")
    bw.array(k("ya_hist"), np.tile(yA0, (HY, 1)))
    sc = {"n": n, "HB": HB, "HY": HY, "warm": warm, "seg": seg, "passes": g.passes, "latency": LATENCY, "P": P, "NS": NS, "J": J, "NT": NT, "NV": dims["mod"]["nv"], "R": R, "F": nF, "NN": NN,
              "lo": lo, "inv": inv, "ph0": (g.k - 1) % P, "y_op": g.y_op, "lo0": lo0, "inv0": inv0, "n0": n0s, "lo1": lo1, "inv1": inv1, "n1": n1s,
              "pw": codes.shape[1], "ph": codes.shape[0], "dac_bits": B, "pix_shift": shift,
              "uv": int(getattr(g, "uv_tables", 1))}  # fmt: skip
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    if own:
        bw.save(path)
    return dict(
        sc,
        dims={nm: {a: b for a, b in d.items() if not isinstance(b, np.ndarray)} for nm, d in dims.items()},
    )


def _write_pix_codes(bw: BundleWriter, codes: np.ndarray, B: int) -> np.ndarray:
    """最初の画素 (DAC のコード (H, W, 3)) を `ref1.pix_raw` に書く。返り値は詰めた語 r | g << B | b << 2B (画素ごと)。

    3B ≤ 16 は u16 で 2 画素 / 語。広い DAC (3B > 16) は u32 で 1 画素 / 語、`ref1.pix_fmt` = 3 (PIX_CODE32)。
    """
    codes = np.asarray(codes, dtype=np.int64)
    if codes.min() < 0 or codes.max() >= 1 << B:
        raise ValueError(f"画素のコードが {B} ビットに収まりません")
    packed = (codes[..., 0] | (codes[..., 1] << B) | (codes[..., 2] << 2 * B)).reshape(-1)
    if 3 * B > 16:
        bw.array("ref1.pix_raw", packed, "u32")
        bw.scalar("ref1.pix_fmt", 3)
        bw.need(2)  # 版 1 のランタイムは u16 で読む
    else:
        p16 = np.append(packed, [0] * (len(packed) % 2)).astype(np.uint16)
        bw.array("ref1.pix_raw", p16.view(np.uint32).astype(np.int64), "u32")
    return packed


def export_ref3(sp, path: str | Path | None, seg: int | None = None, bw: BundleWriter | None = None,
                chunks: dict[str, int] | None = None, reduce: float | None = None) -> dict:  # fmt: skip
    """Ref-3 の生成側 (`ref3_rt.Ref3Split`) を書く。Ref-1 の分 (`export_ref1`。変調器の表は U と V の 2 組) に、
    クランプ (`ref3.*`) と線形ブロック x (V_x → a の出力に足す) を足す。

    reduce: モード C (誤差の上限 [V])。a・b・n と変調器の表は Ref-1 と同じ。x は直流の利得 + 差分 ΔV で駆動される系にして、
    差分の系を ΔV の上限 (`Ref3Split.vx_bounds`) の重みで縮める (`Ref3Split.x_reduced`)。

    クランプ: E (パターン 4)、C (パターン、遅れ 0..2、DAC のビット。論理の電圧を掛けたもの)、フレームの先頭の V_x (vc)、
    V_x の列 (行 HV + j が V_x[K + j + 1]) の最初の履歴 (vx_hist)、bf・bfr・bff のビットの位置。
    """
    own = bw is None
    bw = BundleWriter() if own else bw
    dims = export_ref1(sp, None, seg=seg, bw=bw, chunks=chunks, reduce=reduce)
    n = sp.n
    Lx = int((chunks or {}).get("x", divisor_near(n, NATIVE_CHUNK_A)))
    HV = 4
    H = max(lag for _, lag in sp.sys_x.taps)
    if H > HV:
        raise ValueError("線形ブロック x の遅れが V_x の履歴より長い")
    # モード A: V_x の列 (行 j が V_{K+j+1}、タップ (ch, 0)・(ch, 1))。
    # モード C (`x_reduced`): 行 j が ΔV_{K+j+1} (遅れ 0)。V_k の分はチャンクの先頭の V から gemm_y で足し (`x.dirc` = G(1)、
    # `linear.rs` の `DirEpi`。VXB の ΔV の面の後ろにチャンクごとの V_{K+s·L} の面、`ref3.rs`)、チャンクの中の変化は
    # テプリッツに畳む (`linear_block(cum=G(1))`)
    if reduce:
        sx, gdir, xbound = sp.x_reduced(reduce)
        xd = linear_block(bw, "x", sx, n, Lx, np.zeros(sx.d), np.zeros((0, 3)), max_terms=_terms(Lx), rec=False, cum=gdir)
        bw.array("x.dirc", gdir)  # (p, 3)
    else:
        sx, xbound = sp.sys_x, 0.0
        x0, hist = sx.steady_state(np.concatenate([sp.V0, sp.V0])), np.tile(sp.V0, (H, 1))
        xd = linear_block(bw, "x", sx, n, Lx, x0, hist, max_terms=_terms(Lx), rec=False)
    bw.scalar("x.acc", 1)
    k = lambda s: f"ref3.{s}"
    bw.array(k("E"), sp.clamp_E)  # (相 · 4)
    bw.array(k("C"), sp.clamp_C)  # (相 · 4, 3, B)。パターン = 4 · 相 + 種類 (相は処理の先頭からのサンプル mod ph)
    bw.array(k("vc"), np.append(sp.V0, 0.0))
    bw.array(k("vx_hist"), np.tile(sp.V0, (HV, 1)))
    S = sp.S
    sc = {"HV": HV, "bf": S["bf"], "bfr": S["bfr"], "bff": S["bff"], "lags": sp.clamp_C.shape[1]}
    if sp.edge_P > 1:
        if sp.n % sp.edge_P:
            raise ValueError("フレームの長さが相の周期の倍数ではありません")
        sc["ph"] = sp.edge_P
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    dims["dims"]["x"] = {a: b for a, b in xd.items() if not isinstance(b, np.ndarray)} | {"d": sx.d, "d_full": sp.sys_x.d,
                                                                                         "bound": float(xbound)}  # fmt: skip
    dims["clamp_tail"] = float(sp.clamp_tail)
    if own:
        bw.save(path)
    return dims


def export_ref1_light(lm, path: str | Path | None, codes: np.ndarray | None = None, bw: BundleWriter | None = None,
                      L: int | None = None) -> dict:  # fmt: skip
    """Ref-1 の軽い版 (モード L、`circuit.ref1_light.build_light`) を書く (`native/runtime/src/light.rs`)。

    codes: 最初の画素のコード (H, W, 3)。既定は基準の灰色。L: 遅いモードのチャンク長 (`NATIVE_CHUNK_L` に近い n の約数)。
    遅いモードは線形ブロック `lt` (状態 x、注入 x_{k+1} = A x_k + G δv、出力 C x) の繰り上がり (`program_scan`) だけを使う:
    - ETV = [ET, TV]、HTV = [HT (vec4), TV]。TV[ch, コード] はチャンネル ch の δv。
    - ET[φ, q, ch, 列]: チャンクの行 q の注入 (チャンネル ch の δv = 1) がチャンクの終端の値 b = x_end X0 に足す分 (A^{L−1−q} G_φ,ch) X0。
    - HT[φ, k] (k < LE = LF + L − 1): k < LF は速い部分 h_φ[k]、k ≥ LF は同じチャンクの中で注入した画素の遅いモードの出力
      C A^{k−LF} G_φ (チャンクの先頭より前の注入はチャンクの先頭の状態 w に入っていて、w · Pc で足す)。
    φ は応答の種類 (組の先頭の位相 · GRP + 組の中の位置)。画素の並びが Ref-1 の形でなければ (fc85: 3 ドットの組、基準が
    灰色の範囲)、並び (`PixelLayout`) を GRP・NPH・LW・LH・PB・PS・XM・RECT (行 r0・r1、位置 x0・x1)・OFFS で書く。
    """
    own = bw is None
    bw = BundleWriter() if own else bw
    n, ds, lf = lm.n, lm.ds, lm.lf
    lay = lm.layout
    if lm.k0 > lm.s0:
        raise ValueError("最初の画素の応答の起点がフレームの前にあります")
    sys = TapSystem(lm.As, np.hstack([np.zeros((ds, 1)), np.eye(ds)]), lm.Cs[None, :],
                    np.concatenate([[1.0], np.zeros(ds)])[None, :], [(j, 0) for j in range(1 + ds)])  # fmt: skip
    L = int(L or divisor_near(n, NATIVE_CHUNK_L))
    dims = linear_block(bw, "lt", sys, n, L, lm.x_init, np.zeros((0, 1 + ds)), rec=True, max_terms=_terms(L))

    def k(s_: str) -> str:
        return f"ref1.{s_}"

    A, X0 = np.asarray(lm.As, dtype=float), dims["X0"]
    Am = [np.eye(ds)]
    for _ in range(L - 1):
        Am.append(A @ Am[-1])
    le = lf + L - 1
    ht = np.zeros((lm.kinds, le, 4))
    ht[:, :lf, :3] = lm.h.transpose(0, 2, 1)
    for m in range(L - 1):
        ht[:, lf + m, :3] = np.einsum("d,pcd->pc", lm.Cs @ Am[m], lm.G)
    et = np.stack([np.einsum("de,pce,dk->pck", Am[L - 1 - q], lm.G, X0) for q in range(L)], axis=1)  # (種類, L, 3, c)
    # シェーダの束縛を 8 つまでにするため、δv の表 TV を後ろにつなぐ (HTV は vec4 の列、TV は 4 語ずつ)
    tv = lm.tv.reshape(-1)
    bw.array(k("HTV"), np.concatenate([ht.reshape(-1), tv, np.zeros(-len(tv) % 4)]))
    bw.array(k("ETV"), np.concatenate([et.reshape(-1), tv]))
    bw.array(k("w0"), lm.w0)
    B = lm.dac_bits
    codes = lm.ref_codes() if codes is None else np.asarray(codes, dtype=np.int64)
    if codes.shape != lay.raster + (3,):
        raise ValueError("画素のコードの大きさが違います")
    _write_pix_codes(bw, codes, B)
    sc = {"light": 2, "n": n, "LF": lf, "LE": le, "DS": ds, "A0": lm.s0 - lm.k0, "SPL": lm.spl, "DOT": lm.dot, "A8": (lm.a0 + lm.k0) % 8,
          "pw": lay.raster[1], "ph": lay.raster[0], "dac_bits": B}  # fmt: skip
    if not lay.simple:
        if lay.nph not in (1, 4) or len(lay.offs) != lay.grp or lay.grp > 4:
            raise NotImplementedError("画素の並びの位相は 1 か 4 種類、組は 4 画素まで")
        rect = lay.rect or (0, lay.height, 0, lay.grp * lay.width)
        sc.update(GRP=lay.grp, NPH=lay.nph, LW=lay.width, LH=lay.height, PB=lay.pb, PS=lay.ps, XM=lay.xm,
                  R0=rect[0], R1=rect[1], X0=rect[2], X1=rect[3])  # fmt: skip
        bw.array(k("OFFS"), np.asarray(lay.offs + (0,) * (4 - lay.grp), dtype=np.int64), "u32")
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    if own:
        bw.save(path)
    dims.update(d=ds, d_full=ds)
    return dict(sc, bound=lm.bound, dims={"lt": {a: b for a, b in dims.items() if not isinstance(b, np.ndarray)}})


# Ref-3 の軽い版の xl のチャンク長 (行 = 8 サンプル) の目安 (入力が行の差 3 本の xl の 3 起動が、実機の 1 GHz 換算で
# 5: 0.38、7: 0.36、13: 0.30 ms)
NATIVE_CHUNK_XL = 13


def export_ref3_light(lm, path: str | Path | None, codes: np.ndarray | None = None, bw: BundleWriter | None = None,
                      L: int | None = None, Lx: int | None = None, tol: float = 1e-6) -> dict:  # fmt: skip
    """Ref-3 の軽い版 (モード L、`circuit.ref3_light.build_light3`) を書く (`light.rs` + `ref3l.rs`)。

    画素の部分は Ref-1 の軽い版 (`export_ref1_light`)。結合コンデンサの電圧の偏差 δV の分:
    - クランプ (`ref3l.*`): E (パターン)、C (パターン、遅れ、ビット)、rref (パターン、遅れ: 基準のコードの分)、bfw (bf の表、
      1 サンプル 1 ビット)、vc (フレーム 0 の先頭の δV)、画素の幾何 S0・SPL・DOT (組の並びは `ref1.*`)。相で変わる回路
      (fc85) はパターン = 4 · 相 + 種類 (ph = パターン数 / 4)。基準が黒の画素 (fc85 の既定の表示の外) は rref を引かない。
    - 線形ブロック xl: `dv_rowsystem` (8 サンプル 1 行、行の中で δV を直線とみなした入力 Δ = 行の δV の差 3、出力 8) を
      Δ の上限 8 eb の重みで縮めた系。G δV[8k] はチャンクの先頭の δV から足し (`xl.dirc` = G)、チャンクの中の変化は
      テプリッツに畳む (cum)。出力は生成側の出力に足す。
    tol: xl の縮約の誤差の上限 [V] (画素の速い部分を切る上限 1e-5 V より小さく、線形化の誤差 (1 IRE ほど) よりずっと小さい)。
    Lx: xl のチャンク長 (行)。直線とみなした誤差の上限は dims の xl の bound_row (K 行の応答と、残りはモードの等比級数)。
    """
    from ..circuit.ref3_light import dv_rowsystem

    own = bw is None
    bw = BundleWriter() if own else bw
    out = export_ref1_light(lm.base, None, codes=codes, bw=bw, L=L)
    n = lm.n
    if n % 8:
        raise ValueError("フレームのサンプル数が 8 の倍数ではありません")
    rs = dv_rowsystem(lm)
    full = TapSystem(rs["A"], rs["B"], rs["C"], rs["D"], [(c, 0) for c in range(3)])
    red = reduce_balanced(full, 8 * lm.eb, tol)
    err = TapSystem(rs["A"], rs["B0"], rs["C"], rs["D0"], [(c, 0) for c in range(24)])
    bound_row = lm.eb * float(l1_gain(err, fast=0.5).sum(axis=1).max())
    n8 = n // 8
    Lx = int(Lx or divisor_near(n8, NATIVE_CHUNK_XL, lo=2, hi=16))
    xd = linear_block(bw, "xl", red.sys, n8, Lx, np.zeros(red.sys.d), np.zeros((0, 3)), max_terms=_terms(Lx), rec=False,
                      cum=rs["cum"])  # fmt: skip
    bw.array("xl.dirc", rs["G"])  # (8, 3)
    bw.scalar("xl.acc", 1)
    k = lambda s: f"ref3l.{s}"  # noqa: E731
    bw.array(k("E"), lm.E)
    bw.array(k("C"), lm.Cc)  # (パターン, 3, B)
    bw.array(k("rref"), lm.rref)  # (パターン, 3)
    if len(lm.E) > 4:  # 相で変わるクランプ (fc85): パターン = 4 · 相 + 種類 (相はフレームの中のサンプル mod ph)
        bw.scalar(k("ph"), len(lm.E) // 4)
    bits = np.zeros(-(-n // 32) * 32, dtype=np.int64)
    bits[:n] = lm.bf
    bw.array(k("bfw"), (bits.reshape(-1, 32) << np.arange(32)).sum(axis=1), "u32")
    bw.array(k("vc"), np.append(lm.dv0, 0.0))
    for nm, v in {"S0": lm.base.s0, "SPL": lm.base.spl, "DOT": lm.base.dot}.items():
        bw.scalar(k(nm), v)
    if own:
        bw.save(path)
    out["dims"]["xl"] = {a: b for a, b in xd.items() if not isinstance(b, np.ndarray)} | {"d": red.sys.d, "d_full": full.d,
                                                                                           "bound": float(red.bound), "bound_row": bound_row}  # fmt: skip
    out["bound_dv"] = float(lm.bound)
    return out


def export_ref2(sp, path: str | Path | None, seg: int | None = None, bw: BundleWriter | None = None,
                chunks: dict[str, int] | None = None, pix: np.ndarray | None = None) -> dict:  # fmt: skip
    """Ref-2 の生成側 (`runtime.ref2_rt.Ref2Split`) を書く (`native/runtime/src/ref2.rs`)。

    出力段の F 群のカーネルは Ref-1 と同じ (入力は線形ブロック a の出力 [q0, q1, r, kw…] だけ)。出力の遅れは 0
    (フレーム f の出力はサンプル [f·n, f·n + n))。pix: 最初の画素 (パレットの番号 (H, W))。既定は黒 (色相 14)。
    seg: F 群の区間長 (既定 `NATIVE_OUT_SEG`)。chunks: 線形ブロックのチャンク長 (a、n。n は区間と同じにすると F 群に融合する)。
    """
    from ..circuit.ref1 import V_LOGIC
    from .ref2_rt import half_clock_constants

    own = bw is None
    bw = BundleWriter() if own else bw
    n, warm = sp.n, NATIVE_OUT_WARM
    if sp.warm != warm:
        raise ValueError("F 群は本番のウォームアップの行数で選んでください (Ref2Split の warm)")
    seg = int(seg or NATIVE_OUT_SEG)
    NN, nF = sp.NN, len(sp.F)
    if n % seg or nF > 4 or NN != 4 or 3 * sp.B > 32:
        raise NotImplementedError("n は区間長の倍数、|F| ≤ 4、NN = 4、ビットの語は 32 ビットまで")
    HB, HY = len(sp.hist), 4
    sa = sp.sys_a
    H = max(lag for _, lag in sa.taps)
    if HB < H or HY < warm:
        raise ValueError("履歴の行数")
    # ---- 線形ブロック (n の直達項は F 群の DvN0・DyN1 に畳み込む。`export_ref1` と同じ) ----
    sn = sp.sys_n
    Dn = np.asarray(sn.D, dtype=float)
    sn = TapSystem(sn.A, sn.B, sn.C, np.zeros_like(Dn), sn.taps)
    ch = {"a": divisor_near(n, NATIVE_CHUNK_A2), "n": seg}
    ch.update(chunks or {})
    dims = {"a": linear_block(bw, "a", sa, n, int(ch["a"]), sp.x_a0, sp.hist[HB - H :], bits=True, scale=V_LOGIC,
                              max_terms=_terms(int(ch["a"])))}  # fmt: skip
    dims["n"] = linear_block(bw, "n", sn, n, int(ch["n"]), sp.z0, np.zeros((0, NN)), max_terms=_terms(int(ch["n"])))
    for nm, sy in (("a", sa), ("n", sn)):
        dims[nm]["d"] = dims[nm]["d_full"] = sy.d
    k = lambda s_: f"ref2.{s_}"  # noqa: E731
    m = sp.Fm
    for nm, M in {"Ad": m["Ad"], "BN0": m["BN0"], "BN1": m["BN1"], "Cv": m["Cv"], "DvN0": m["DvN0"] + Dn[:2], "Cy": m["Cy"], "DyN0": m["DyN0"],
                  "DyN1": m["DyN1"] + Dn[2], "xF0": sp.xF0, "N0": sp.N0}.items():  # fmt: skip
        bw.array(k(nm), M)
    bw.array(k("tab"), sp.tab.coef.astype(float))  # (n0, n1, NN)
    lo0, inv0, n0s, lo1, inv1, n1s = sp.tab_par
    Xe_n = dims["n"]["Xe"]
    if np.abs(sp.z0 @ dims["n"]["X0"] @ Xe_n - sp.z0).max() > 1e-9 * max(np.abs(sp.z0).max(), 1.0):
        raise ValueError("線形ブロック n の列の座標から実の状態に戻せません")
    bw.array(k("Gz"), Xe_n @ sn.C.T)
    bw.array(k("Gn"), sn.D.T)
    # ---- デジタル部 ----
    bw.array(k("lt"), sp.lt, "u32")
    cfg = sp.gen.cfg
    tm = sp.gen.timing
    pw, ph = cfg.width_px, tm.height
    pix = np.full((ph, pw), 14, dtype=np.int64) if pix is None else np.asarray(pix, dtype=np.int64)
    if pix.shape != (ph, pw) or pix.min() < 0 or pix.max() > 63:
        raise ValueError("画素はパレットの番号 (H, W)、0〜63")
    p8 = np.append(pix.reshape(-1), [0] * (-pix.size % 4)).astype(np.uint8)
    bw.array(k("pix_raw"), p8.view(np.uint32).astype(np.int64), "u32")
    bw.array(k("bits_hist"), sp.hist.astype(np.int64), "u32")
    bw.array(k("ya_hist"), np.zeros((HY, sa.C.shape[0])))
    hs = sp.hc
    sc = {"n": n, "HB": HB, "HY": HY, "warm": warm, "seg": seg, "passes": sp.passes, "F": nF, "NN": NN, "P": sa.C.shape[0], "y_op": sp.y_op,
          "lo0": lo0, "inv0": inv0, "n0": n0s, "lo1": lo1, "inv1": inv1, "n1": n1s, "pw": pw, "ph": ph, "dac_bits": sp.B,
          "a0": hs[0][0][0], "c0": len(hs[0]), "a1": hs[1][0][0], "c1": len(hs[1]), "mpar": sp.mpar, "latency": 0,
          **{f"hc_{nm}": v for nm, v in half_clock_constants(sp).items()}}  # fmt: skip
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    if own:
        bw.save(path)
    return dict(sc, fold_err=sp.fold_err, dims={nm: {a: b for a, b in d.items() if not isinstance(b, np.ndarray)} for nm, d in dims.items()})


def export_receiver(path: str | Path | None, fs: float, config, n: int, lag: int = 4 * 910, L: int = 35, max_lines: int | None = None,
                    max_draw: int | None = None, max_edges: int | None = None, bw: BundleWriter | None = None, L_rec: int | None = None,
                    light_rx: bool = False) -> dict:  # fmt: skip
    """受像機 (`ReceiverRuntime` と同じ分け方) を本番のランタイムのバンドルに書く。較正は NumPy 版の `Receiver` で済ませる。

    線形ブロック r1 (段 1: [hp, vs, c])、r2 (段 2: [輝度, 色])、rd (検波: [U, V]) と、くし形・表示・同期分離の定数、
    遅いパスのパラメータ (`slowpath.PARAMS` の順)、表の最初の行を書く。返り値は書いた次元。
    L: 行列積のブロック (r2) のチャンク長。L_rec: 漸化式のブロック (r1・rd) のチャンク長 (既定は `NATIVE_CHUNK_RX` に近い 4 の倍数)。
    light_rx: 軽い受像機 (`receiver.light.LightReceiver`、段 2 を 4fsc)。r2 は 2 サンプルを 1 行にまとめた系 (`lift2`、
    出力 [輝度 (相 phy), 色 (相 0)] と、くし形で輝度が奇数の相なら [色 (相 1)])、rd は 2T で離散化した系、
    段 2 のくし形は 4fsc の遅延 (comb2_*)。n_y は 4fsc の行、d_out は補償の FIR の遅れを足した値。
    max_lines・max_draw・max_edges (1 回の処理の表の行数の上限): 既定は 1 回の処理のライン数 nl から
    1024・512・8192 (1 回の処理のライン数 nl が多いとき (Ref-2 の 480i は 1 回の処理が 2 フレーム) は、2 のべき乗の
    nl + 128 以上・nl + 32・8 nl 以上に広げる)。
    """
    from ..color import KB, KR, U_SCALE, V_SCALE
    from ..receiver.filters import COMP_LATENCY, foh_compensator
    from ..receiver.receiver import Receiver
    from ..timing import VOLTS_PER_IRE
    from ..receiver.light import LightReceiver
    from .lti import fold_fir, foh_system, lift2, stack
    from .receiver_rt import HOST_HIST, comb_taps
    from .slowpath import params_from_receiver

    rx = LightReceiver(fs, config) if light_rx else Receiver(fs, config)
    cfg = rx.config
    nl = int(np.ceil(n * cfg.f_h / fs))
    pow2 = lambda v: 1 << int(np.ceil(np.log2(v)))  # noqa: E731
    max_lines = max(1024, pow2(nl + 128)) if max_lines is None else max_lines
    max_draw = max(512, nl + 32) if max_draw is None else max_draw
    max_edges = max(1 << 13, pow2(8 * nl)) if max_edges is None else max_edges
    dec = 2 if light_rx else 1
    if n % (2 * dec) or lag % 2:
        raise ValueError("n は 2·dec の倍数、lag は偶数")
    n2 = n // dec
    if light_rx or n2 % L:  # (fc85 のフレーム 477,888 サンプルは 35 で割り切れない)
        L = divisor_near(n2, L)
    own = bw is None
    bw = BundleWriter() if own else bw
    h = foh_compensator()
    dl = np.zeros(COMP_LATENCY + 1)
    dl[-1] = 1.0
    one = np.ones(1)
    s1 = fold_fir(stack([foh_system(f.model, 0, 1) for f in (rx.f_hp, rx.f_sync, rx.f_chroma)]), {0: (0, h), 1: (0, dl)})
    s2 = fold_fir(stack([foh_system(rx.f_luma.model, 0, 1), foh_system(rx.f_chroma2.model, 0, 1)]), {0: (0, h), 1: (0, dl)})
    fu, fv = (rx.f_u4, rx.f_v4) if light_rx else (rx.f_u, rx.f_v)
    sd = fold_fir(stack([foh_system(fu.model, 0, 1), foh_system(fv.model, 2, 3)]), {0: (0, h), 1: (0, one), 2: (1, h), 3: (1, one)})
    comb = cfg.yc == "comb"
    phy = rx.ph_y if light_rx else 0
    if light_rx:
        s2 = lift2(s2, [(0, phy), (1, 0)] + ([(1, 1)] if comb and phy else []))
    x0 = float(cfg.dc_init)
    H = lambda s: max(lag for _, lag in s.taps)  # noqa: E731
    # 漸化式のブロック (r1・rd) は、入力の履歴を 4 行の倍数に、チャンクを 4 の倍数にして、rec_k が入力を vec4 で読めるようにする
    Lr = L_rec or divisor_near(n, NATIVE_CHUNK_RX, mult=4)
    Lr2 = Lr if dec == 1 else divisor_near(n2, NATIVE_CHUNK_RX, mult=4)
    s1, sd = (_pad_hist(s) if s.d <= REC_MAX_D else s for s in (s1, sd))
    dims = {
        "r1": linear_block(bw, "r1", s1, n, Lr if s1.d <= REC_MAX_D else L, s1.steady_state(np.full(len(s1.taps), x0)),
                           np.full((H(s1), 1), x0)),
        "r2": linear_block(bw, "r2", s2, n2, L, np.zeros(s2.d), np.zeros((H(s2), dec))),
        "rd": linear_block(bw, "rd", sd, n2, Lr2 if sd.d <= REC_MAX_D else L, np.zeros(sd.d), np.zeros((H(sd), 2))),
    }  # fmt: skip
    off, f = comb_taps(cfg.comb_delay * fs) if comb else (0, np.zeros(1))
    off2, f2 = comb_taps(cfg.comb_delay * fs / dec) if comb else (0, np.zeros(1))
    W = int(cfg.width)
    xf = (np.arange(W) + 0.5) / W
    ct = rx.carrier
    k = lambda s: f"rx.{s}"  # noqa: E731
    bw.array(k("comb_f"), f)
    bw.array(k("comb2_f"), f2)
    if light_rx:
        bw.array(k("hb"), rx.hb)
    bw.array(k("th"), (rx.h_sample0 + xf * rx.h_span) / rx.P_v, "f64")  # 走査の位相 (表示のライン周期 P_v で)
    bw.array(k("sp_params"), params_from_receiver(rx), "f64")
    bw.array(k("ct0"), [ct.t[0], ct.phi[0], ct.omega[0], ct.gain[0], float(ct.on[0])], "f64")
    bw.array(k("cl0"), [rx.clamp_t[0], rx.clamp_v[0]], "f64")
    sc = {
        "n": n, "lag": lag, "cap": 2 * n + 2 * lag, "host_hist": HOST_HIST, "comp_lat": COMP_LATENCY, "comb": int(comb), "comb_off": off,
        "nf": len(f), "hc": off + len(f) - 1 if comb else 1, "comb_gain": rx.comb_gain, "sat2": 2.0 * cfg.saturation,
        "s": cfg.contrast / VOLTS_PER_IRE, "br": cfg.brightness, "hue": np.radians(cfg.hue_deg), "clamp": int(cfg.clamp),
        "inv_tau_clamp": 1.0 / rx.tau_clamp, "n_y": rx.ny_rows if light_rx else rx.n_y,
        "d_out": rx.d_out4 if light_rx else rx.d_out, "dec": dec, "phy": phy, "comb2_off": off2, "nf2": len(f2),
        "hc2": off2 + len(f2) - 1 if comb else 1, "P_nom": rx.P_v, "KR": KR, "KB": KB, "U_SCALE": U_SCALE,
        "V_SCALE": V_SCALE, "W": W, "H2": 2 * int(cfg.height),
        "lnr": -1.0 / (cfg.sync_tip_tau * fs), "slice": cfg.sync_slice, "hyst": cfg.sync_hyst, "ML": max_lines, "MD": max_draw,
        "max_edges": max_edges,
    }  # fmt: skip
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    # 設定 (実行中に変えるパラメータの初期値と、遅いパスの定数を作り直す式の元。`params.rs` の `RxCfg`、PLAN §13)
    from ..receiver.receiver import F_H_NOMINAL

    cv = {"fs": rx.fs, "f_h": cfg.f_h, "f_h_nom": F_H_NOMINAL, "f_sc": cfg.f_sc, "afc_range": cfg.afc_range, "apc_kdc": cfg.apc_kdc,
          "h_phase0": cfg.h_phase0,
          "hue_deg": cfg.hue_deg, "saturation": cfg.saturation, "contrast": cfg.contrast, "brightness": cfg.brightness,
          "h_hold": cfg.h_hold, "v_free": cfg.v_free, "xtal_ppm": cfg.xtal_ppm, "afc_fn": cfg.afc_fn, "afc_zeta": cfg.afc_zeta,
          "apc_fn": cfg.apc_fn, "apc_zeta": cfg.apc_zeta, "acc": cfg.acc, "killer": cfg.killer, "clamp": cfg.clamp}  # fmt: skip
    for nm, v in cv.items():
        bw.scalar(k(f"cfg.{nm}"), float(v))
    if own:
        bw.save(path)
    return dict(sc, dims={nm: {a: b for a, b in d.items() if not isinstance(b, np.ndarray)} for nm, d in dims.items()})


#: 調整できる伝送路 (`export_channel(adjustable=True)`) の FIR の履歴 (最大の遅れ)。ケーブルの長さの上限は、反射 max_echoes 個が
#: すべて入る (H − 33) / (2 max_echoes − 1) / fs · 速度係数 · c (`params.rs` の `Cable::max_length`。既定の 64 個、8fsc で 110 m ほど)
CHANNEL_RT_H = 2048


def export_channel(path: str | Path | None, fs: float, config, n: int, digital=None, L: int = 35, bw: BundleWriter | None = None,
                   adjustable: bool = False) -> dict:  # fmt: skip
    """伝送路 (`ChannelGpu` と同じ式) を本番のランタイムのバンドルに書く。

    FIR (ケーブルの反射、なければ利得 1 タップ) は 0 でないタップ (遅れ, 係数) だけを書く。クロストークの電源の回路は
    ドットクロックのビットを入力にする線形ブロック chx (値は 5 V 倍)。ハムの位相は周期の単位 (1 サンプルあたり hum_f)。
    adjustable: 実行中に雑音・ハム・クロストーク・ケーブルを変えられる形 (`ch.rt`、PLAN §13)。FIR はランタイムがケーブルの
    項目から同じ式で作り (履歴 `CHANNEL_RT_H`、ケーブルがなくても FIR の遅れ 16 サンプル)、chx はいつも書く。
    """
    from ..channel import FIR_HALF, Channel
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
    if adjustable:
        if sc["H"] > CHANNEL_RT_H:
            raise ValueError(f"ケーブルの FIR が調整できる形の履歴 ({CHANNEL_RT_H}) より長い")
        sc.update({"rt": 1, "H": CHANNEL_RT_H, "latency": FIR_HALF, "fs": float(fs), "z0": cfg.z0, "vf": cfg.velocity_factor,
                   "max_echoes": cfg.max_echoes, "length": cfg.length, "r_source": cfg.r_source, "r_load": cfg.r_load,
                   "hum_freq": cfg.hum_freq})  # fmt: skip
        bw.need(2)  # 版 1 のランタイムは書いた FIR を遅れ 16 と読み違える
    if not 0 <= cfg.seed < 2**31:
        raise ValueError("seed は 0 以上 2^31 未満 (Triton の Philox と同じ鍵にする)")
    dims = {}
    if cfg.crosstalk or adjustable:
        # 電源の回路はクロストークの値によらない (調整できる形は 0 でも書く)
        pdn = ch.pdn if cfg.crosstalk else Channel(fs, replace(cfg, crosstalk=1.0), digital).pdn
        sys = zoh_edge_system(pdn, d - off, [True], [0])
        Hx = max(lag for _, lag in sys.taps)
        dims["chx"] = linear_block(bw, "chx", sys, n, L, np.zeros(sys.d), np.zeros(Hx, dtype=np.uint32), bits=True, scale=5.0)
    for nm, v in sc.items():
        bw.scalar(k(nm), v)
    if own:
        bw.save(path)
    return dict(sc, dims={nm: {a: b for a, b in dd.items() if not isinstance(b, np.ndarray)} for nm, dd in dims.items()})


def export_chain(path: str | Path, fs: float, n: int, channel=None, receiver=None, ref1=None, lag: int = 4 * 910,
                 reduce: float | None = None, ref1_chunks: dict[str, int] | None = None, ref1_codes: np.ndarray | None = None,
                 adjustable: bool = False, **kw) -> dict:  # fmt: skip
    """信号源 → 伝送路 → 受像機を 1 つのバンドルに書く。

    ref1 (生成側): `Ref1Gpu` (device="cpu") なら Ref-1 の回路、`LightModel` なら軽い版 (モード L、最初の画素は ref1_codes)、
    `Ref2Split` なら Ref-2 (最初の画素は ref1_codes のパレットの番号)、`Ref3Split` なら Ref-3、`Light3Model` なら
    Ref-3 の軽い版、None ならホストから渡す。
    reduce: Ref-1 の線形ブロックを縮める (モード C、`export_ref1`)。
    adjustable: 伝送路を実行中に変えられる形で書く (`export_channel`)。受像機のパラメータはいつも変えられる。
    """
    from ..circuit.ref1_light import LightModel
    from ..circuit.ref3_light import Light3Model
    from .ref2_rt import Ref2Split
    from .ref3_rt import Ref3Split

    bw = BundleWriter()
    out = {"source": "ref1" if ref1 is not None else "host"}
    if ref1 is not None:
        if ref1.n != n:
            raise ValueError("生成側のフレーム長が n と違います")
        if isinstance(ref1, LightModel):
            out["source"] = "light"
            out["ref1"] = export_ref1_light(ref1, None, codes=ref1_codes, bw=bw)
        elif isinstance(ref1, Light3Model):
            out["source"] = "light3"
            out["ref1"] = export_ref3_light(ref1, None, codes=ref1_codes, bw=bw)
        elif isinstance(ref1, Ref2Split):
            out["source"] = "ref2"
            out["ref2"] = export_ref2(ref1, None, bw=bw, pix=ref1_codes)
        elif isinstance(ref1, Ref3Split):
            out["source"] = "ref3"
            out["ref1"] = export_ref3(ref1, None, bw=bw, chunks=ref1_chunks, reduce=reduce)
        else:
            out["ref1"] = export_ref1(ref1, None, bw=bw, reduce=reduce, chunks=ref1_chunks)
    out["ch"] = export_channel(None, fs, channel, n, bw=bw, adjustable=adjustable)
    out["rx"] = export_receiver(None, fs, receiver, n, lag=lag, bw=bw, **kw)
    bw.scalar("chain.ref1", float(ref1 is not None))
    bw.save(path)
    return out
