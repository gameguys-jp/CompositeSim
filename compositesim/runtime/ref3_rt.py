"""Ref-3 の生成側を本番のランタイムの形に分けたもの (`export.export_ref3` → `native/runtime/src/ref1.rs` の Ref-3 の部分)。

Ref-1 (`Ref1Gpu`) と同じ分け方 (論理出力のビット → 線形ブロック a、変調器の表 → 線形ブロック b、N → 線形ブロック n、
出力段の F 群) に、次を足したもの:

- **bf (IC のワンショット)**: 区間内のエッジの位置が向きで違う (立ち上がり τ_a、立ち下がり τ_b)。値 bf、立ち上がりの印 bfr、
  立ち下がりの印 bff の 3 ビット (タイミングのビット) にすると、区間の駆動は Γ·bf − g(τ_a)·bfr + g(τ_b)·bff、
  格子点の値は bf − bfr + bff (= 前の値) で、タップに対して時不変 (厳密)。
- **クランプ (CL)**: チャンネルごとに V_{k+1} = (1 − E_p) V_k + R_k。パターン p (0 外、1 中、2 入り、3 出) は bf・bfr・bff、
  R_k は DAC のコード (遅れ 0..2) のビットの線形結合。DAC のロジックの RC (1 サンプルで ~3e-8 に減衰) は状態にせず遅れ 2 までの
  タップに畳む (落とす項の上限を `clamp_tol` で確かめる)。(E, R) の合成は E = E1 + E2 − E1·E2、R = R1 (1 − E2) + R2
  (E は 1 − a を直接持ち、クランプの外の 7e-7 も f32 で精度よく持つ)。V_x は黒で 0 の近くにある (結合コンデンサの電圧 + V_ref)。
- **線形ブロック x**: V_x → [s_u, s_v (L1)、q0, q1, r (OUT の線形群)] (どちらも FOH)。入力の行 j は V_x[K + j + 1]
  (区間 K + j の終わりの値)。a の出力 YA に足す (`{name}.acc`)。状態は FOH の後ろの値を引いた形 (ζ = z − Γ1 V、
  ξ = x − Bf1 V) で因果的にする。V_x は OUT の F 群と直達には効かない (確かめる)。
- **変調器の表**: U と V で別 (表の位相の並び 2P の後ろ半分が V。Ref-1 は V を U の表の位相 +2 で引く)。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import scipy.linalg
import torch

from ..backend.dk_runtime import _pow2
from ..circuit.ref1 import V_LOGIC
from ..circuit.ref3_sim import CLAMP_INPUTS
from .lti import TapSystem, _real, phased, reduce_balanced, stack
from .ref1_gpu import DigitalGpu, Ref1Gpu, compress_taps

PATTERNS = 4  # クランプの外・中・入り (τ_a)・出 (τ_b)
CLAMP_LAGS = 3  # R_k に効く DAC のコードの遅れ 0..2


def _components(A: np.ndarray, B: np.ndarray) -> list[int]:
    """A の連結成分 (`Ref1Gpu._blocks`) のうち、B が駆動する状態を含むもの (それ以外は常に 0)。"""
    keep: list[int] = []
    for idx in Ref1Gpu._blocks(A):
        if np.abs(B[idx]).max() > 0:
            keep += idx
    return sorted(keep)


def _bw(t: np.ndarray) -> np.ndarray:
    t2, t3 = t * t, t * t * t
    return np.stack([(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6], axis=-1)


def _run(sys: TapSystem, v: np.ndarray, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """タップの値 v (N, タップ数) → 出力 (N, p) と終端の状態 (float64 の逐次)。相で変わる系は行 k を相 k mod P で駆動する。"""
    x = np.asarray(x0, dtype=float).copy()
    y = np.empty((v.shape[0], sys.C.shape[0]))
    for k in range(v.shape[0]):
        y[k] = sys.C @ x + sys.d_at(k) @ v[k]
        x = sys.A @ x + sys.b_at(k) @ v[k]
    return y, x


class Ref3Split:
    """`Ref3Model` を本番のランタイムの形に分けたもの。`export.export_ref1` が読む `Ref1Gpu` の属性を持つ (float64、CPU)。

    n: 1 回の処理のサンプル数 (生成側のフレームの倍数)。start: 先頭の絶対サンプル番号 (`Ref1Gpu` と同じく、鎖では
    フレームの境目 + LATENCY。出力は LATENCY サンプル遅れるので、出力の先頭がフレームの境目になる)。
    warm: F 群のウォームアップの行数 (F 群の選び方の基準)。passes: 固定点の回数 (本番のランタイム)。
    """

    def __init__(self, model, n: int | None = None, codes: np.ndarray | None = None, start: int = 0, passes: int = 2, warm: int = 4,
                 seg: int = 70, f_loop: float = 1e3, tol: float = 1e-9, chunk: int = 35, clamp_tol: float = 1e-15,
                 x_scale: float = 0.05):  # fmt: skip
        self.model = model
        gen = self.gen = model.gen
        T = model.T
        tm = gen.timing
        spf = tm.samples_per_line * tm.lines_per_frame
        self.n = n = int(n or spf)
        if n % spf:
            raise ValueError("n は生成側のフレームの倍数")
        self.seg, self.warm, self.passes = seg, warm, passes
        self.k = self.start = int(start)
        self.lti_a = SimpleNamespace(chunk=chunk)
        dk = model.out_dk
        names_out = dk.nlc.input_names
        pix = gen.pixel_names
        self.sig_names = ["sync", "bf", "bfr", "bff", *pix, "cc"]  # 論理信号 + 電源 (一定)
        S = self.S = {nm: i for i, nm in enumerate(self.sig_names)}
        osh = model.osh
        self.B = B = int(gen.cfg.dac_bits)
        # 区間内のエッジの位置: Ref-3 はどれも 1 通り。fc85 (`edge_period`) は処理の先頭からのサンプルの相 q (mod P) で決まる
        # (ドットのエッジ = 同期と画素、bf の入り・出)。相ごとの入力の行列 (`TapSystem.Bph`) にする
        P = self.edge_P = int(getattr(gen, "edge_period", 1))
        sig = model.signals(self.k, n)
        if P == 1:
            off, tau = gen.edge_offset(T)
            tau_ph, ta_ph, tb_ph = np.array([tau]), np.array([osh.tau_a]), np.array([osh.tau_b])
        else:
            off = 0
            if n % P:
                raise ValueError("n はエッジの相の周期の倍数")
            tau_ph = gen.edge_taus(self.k, T)
            ta_ph, tb_ph = self._bf_phases(sig, P)
        self.tau_ph, self.ta_ph, self.tb_ph = tau_ph, ta_ph, tb_ph

        # ---- OUT の状態の分け方 (`Ref1Gpu` と同じ) ----
        a = dk.state_rates()
        bn = np.abs(dk.BN0).sum(1) + np.abs(dk.BN1).sum(1)
        cv = np.abs(dk.Cv).sum(0)
        score = bn * cv / np.maximum(1.0 - a, 1e-12)
        fast = a**warm < 1e-7
        F: list[int] = []
        for idx in Ref1Gpu._blocks(dk.Ad):
            if all(fast[i] for i in idx) and max(score[i] for i in idx) > f_loop:
                F += idx
        F = sorted(F)
        L = [i for i in range(len(a)) if i not in F]
        self.F, self.L = F, L
        oi = self.oi = dk.nlc.output_names.index("out")
        Ad = dk.Ad
        if np.abs(Ad[np.ix_(F, L)]).max(initial=0) > 0 or np.abs(Ad[np.ix_(L, F)]).max(initial=0) > 0:
            raise ValueError("F 群と線形群が Ad で結合しています")
        AdL, CvL, CyL = Ad[np.ix_(L, L)], dk.Cv[:, L], dk.Cy[oi : oi + 1, L]
        vx = [names_out.index(k) for k in CLAMP_INPUTS]
        logic_out = [j for j, nm in enumerate(names_out) if nm not in ("vcc", "vcu", "vcv") and j not in vx]
        bf_max = max(np.abs(dk.Bf0[:, vx]).max(), np.abs(dk.Bf1[:, vx]).max())
        if (max(np.abs(dk.Bf0[np.ix_(F, vx)]).max(), np.abs(dk.Bf1[np.ix_(F, vx)]).max()) > 1e-12 * bf_max
                or np.abs(dk.Bz[:, vx]).max() > 0 or np.abs(dk.Dvu[:, vx]).max() > 0 or np.abs(dk.Dyu[:, vx]).max() > 0):  # fmt: skip
            raise NotImplementedError("V_x は OUT の線形群の状態にだけ (FOH で) 効くとしている")
        if np.abs(dk.Bf0[:, logic_out]).max() > 0 or np.abs(dk.Bf1[:, logic_out]).max() > 0:
            raise NotImplementedError("OUT の論理入力は ZOH")
        u_op = dk.model.op.u
        if np.abs(u_op[vx]).max() > 0:
            raise NotImplementedError("V_x の動作点は 0 としている")
        sig_out = [S[names_out[j][1:]] for j in logic_out]
        if P > 1 and any(names_out[j][1:] not in ["sync", *pix] for j in logic_out):
            raise NotImplementedError("OUT の論理入力は、ドットのエッジで変わる信号 (同期・画素) だけとしている")
        Gs = []  # 相ごとの論理入力の前の値の重み (エッジのない相は 0: 前の値と今の値が同じ)
        for t in tau_ph:
            G = np.zeros_like(dk.Bz)
            if t > 0:
                for j in logic_out:
                    G[:, j] = dk._dm.state_to_real(dk._dm.edge_weight(np.array([t]), j)[:, 0])
            Gs.append(G)

        # ---- 論理入力 → [L1 の s_u, s_v; 線形群の q (端子電圧へ), r (出力へ)] ----
        dm = model.l1
        l1_in = model.l1_inputs
        cols, dcols, taps = [], [], []  # cols[i]: 相ごとの駆動の列 (P 個)

        def add(tap, g, dcol):
            taps.append(tap)
            cols.append(g)
            dcols.append(dcol)

        def ew(j, t):
            return dm.edge_weight(np.array([t]), j)[:, 0] if t > 0 else np.zeros(dm.Gam.shape[0], dtype=complex)

        Dl = np.real(np.asarray(dm.D))
        for j, nm in enumerate(l1_in):
            if "v" + nm in CLAMP_INPUTS:
                continue
            g, dj = dm.Gam[:, j], Dl[:, j]
            if nm == "cc":
                add((S["cc"], 0), [g] * P, dj)
            elif nm == "bf":  # 区間の駆動 Γ bf − g(τ_a) bfr + g(τ_b) bff、格子点の値 (前の値) bf − bfr + bff
                add((S["bf"], 0), [g] * P, dj)
                add((S["bfr"], 0), [-ew(j, t) for t in ta_ph], -dj)
                add((S["bff"], 0), [ew(j, t) for t in tb_ph], dj)
            else:
                ge = [ew(j, t) for t in tau_ph]
                add((S[nm], 0), [g - e for e in ge], np.zeros_like(dj))
                add((S[nm], 1), ge, dj)
        B1s = []
        for q in range(P):
            A1, B1, C1, _ = _real(dm, np.column_stack([c[q] for c in cols]))
            B1s.append(B1)
        if C1.shape[0] != 2:
            raise ValueError("L1 の出力は [s_u, s_v]")
        Dl1 = np.column_stack(dcols)
        sys_l1 = phased(A1, np.stack(B1s), C1, np.stack([Dl1] * P), taps)
        nl = len(logic_out)
        Bol, Dol = [], []
        for G in Gs:
            Bnow, Bprev = dk.Bz - G, G
            Bol.append(np.hstack([Bnow[np.ix_(L, logic_out)], Bprev[np.ix_(L, logic_out)]]))
            Dol.append(np.vstack([np.hstack([CvL @ Bnow[np.ix_(L, logic_out)] + dk.Dvu[:, logic_out], CvL @ Bprev[np.ix_(L, logic_out)]]),
                                  np.hstack([np.zeros((1, nl)), dk.Dyu[oi : oi + 1, logic_out]])]))  # fmt: skip
        sys_ol = phased(AdL, np.stack(Bol), np.vstack([CvL @ AdL, CyL]), np.stack(Dol), [(s, 0) for s in sig_out] + [(s, 1) for s in sig_out])
        sys_a = self.sys_a = stack([sys_l1, sys_ol])
        self.d_l1 = sys_l1.d
        self.taps_a = sys_a.taps
        v_op = np.zeros(len(sys_a.taps))
        for i, (s, _) in enumerate(sys_a.taps):
            if s in sig_out:
                v_op[i] = u_op[logic_out[sig_out.index(s)]]
        vo = np.array([v_op[sys_a.taps.index(t)] for t in sys_ol.taps])
        dc_ol = sys_ol.C @ np.linalg.solve(np.eye(len(L)) - sys_ol.A, sys_ol.B @ vo) + sys_ol.D @ vo
        self.off_a = np.concatenate([np.zeros(2), -dc_ol])
        # F 群への論理入力の重み (相ごと (P, タップ, |F|)。BF_logic は相 0)
        self.BF_logic_ph = np.zeros((P, len(sys_a.taps), len(F)))
        for q, G in enumerate(Gs):
            Bnow, Bprev = dk.Bz - G, G
            for jj, j in enumerate(logic_out):
                self.BF_logic_ph[q, sys_a.taps.index((sig_out[jj], 0))] += Bnow[F, j]
                self.BF_logic_ph[q, sys_a.taps.index((sig_out[jj], 1))] += Bprev[F, j]
        self.BF_logic = self.BF_logic_ph[0]
        self._names_out, self._logic_out = names_out, logic_out

        # ---- 変調器 → 線形群・F 群 (U と V で表は別、OUT への重みは同じ) ----
        fd_u, fd_v = model.fd_u, model.fd_v
        for fd in (fd_u, fd_v):
            if np.abs(fd.dv).max() > 0 or np.abs(fd.dy).max() > 0:
                raise NotImplementedError("変調器の出力の直達には未対応")
        if not np.array_equal(fd_u.W, fd_v.W):
            raise NotImplementedError("U と V の変調器から OUT への重みが違う")
        W = fd_u.W
        M = W.shape[0] - 1
        sys_e = TapSystem(AdL, W[:, L].T, np.vstack([CvL @ AdL, CyL]), np.vstack([CvL @ W[:, L].T, np.zeros((1, M + 1))]),
                          [(i, 0) for i in range(M + 1)])  # fmt: skip
        sys_ew = TapSystem(AdL, sys_e.B, np.vstack([sys_e.C, np.zeros((2, len(L)))]),
                           np.vstack([sys_e.D, dk.Cv[:, F] @ W[:, F].T]), sys_e.taps)  # fmt: skip
        QE, _ = compress_taps(sys_ew, tol)
        self.QE = QE
        r = self.r_ext = QE.shape[1]
        self.lti_b = SimpleNamespace(sys=TapSystem(sys_e.A, sys_e.B @ QE, sys_e.C, sys_e.D @ QE, [(i, 0) for i in range(r)]))
        self.WF_ext = W[:, F].T @ QE
        tabs = (model.mod_u.fine, model.mod_v.fine)
        t0 = tabs[0][0]
        P, J, NS = t0.period, t0.coef_f.shape[1], t0.n_s
        for tb in tabs[0] + tabs[1]:
            if tb.period != P or tb.coef_f.shape[1:] != (J, NS, NS) or tb.lo != t0.lo or tb.step != t0.step:
                raise ValueError("U と V の変調器の表の格子が違います")
        if len(tabs[0]) != M or len(tabs[1]) != M:
            raise ValueError("変調器の表の細かい点の数が駆動の重みと違います")
        NT = _pow2(r + 1, 2)
        coef = np.zeros((2 * P, NS, NS, NT, J))
        for h, tl in enumerate(tabs):
            blk = coef[h * P : (h + 1) * P]
            for i, tb in enumerate(tl):
                cf = tb.coef_f.transpose(0, 2, 3, 1)  # (P, NS, NS, J)
                for t in range(r):
                    blk[:, :, :, t, :] += QE[i + 1, t] * cf
            blk[:, :, :, r, :] = tl[M - 1].coef_f.transpose(0, 2, 3, 1)
        self.mod_coef = torch.as_tensor(coef)
        self.mod_par = (float(t0.lo), float(1 / t0.step), NS, P, J, NT)
        self.uv_tables = 2
        self.Q0 = QE[0]
        self.ext_const = QE.sum(axis=0) * (fd_u.u_op + fd_v.u_op)

        # ---- N → 線形群 ----
        BN0L, BN1L = dk.BN0[L], dk.BN1[L]
        Bz = AdL @ BN1L + BN0L
        NN = dk.BN0.shape[1]
        self.lti_n = SimpleNamespace(sys=TapSystem(AdL, Bz, np.vstack([CvL @ AdL, CyL]), np.vstack([CvL @ Bz, CyL @ BN1L]),
                                                   [(i, 0) for i in range(NN)]))  # fmt: skip
        self.BN1L = BN1L

        # ---- 出力段の表 ----
        tab = self.tab = model.out_table()
        if tab.n_v != 2:
            raise NotImplementedError("出力段の表は 2 次元を想定")
        cf = tab.coef.astype(np.float32)
        NNp = _pow2(NN)
        cf = np.concatenate([cf, np.zeros(cf.shape[:-1] + (NNp - cf.shape[-1],), np.float32)], axis=-1)
        self.tab_coef = torch.as_tensor(cf)
        shp = tab.shape
        self.tab_par = (float(tab.lo[0]), float(1 / tab.step[0]), int(shp[0]), float(tab.lo[1]), float(1 / tab.step[1]), int(shp[1]))
        self.y_op = float(dk.model.op.y[oi])

        # ---- クランプ: V_{k+1} = (1 − E_p) V_k + Σ_lag Σ_bit C[p, lag, bit] · bit(コード_{k−lag}) ----
        # 相で変わる回路は、パターン p = 4 q + 種類 (相 q、種類 0 外、1 中、2 入り、3 出)
        Pe = self.edge_P  # (P は上で変調器の表の周期に使った)
        if Pe == 1:
            self.clamp_E, self.clamp_C, tail = model.clamp.taps(B)
        else:
            E4, C4, tail = model.clamp.taps_phased(B, tau_ph, ta_ph, tb_ph)
            self.clamp_E, self.clamp_C = E4.reshape(-1), C4.reshape(Pe * PATTERNS, CLAMP_LAGS, B)
        if self.clamp_C.shape != (Pe * PATTERNS, CLAMP_LAGS, B):
            raise AssertionError("クランプの係数の形")
        self.clamp_tail = tail
        if tail > clamp_tol:
            raise ValueError(f"クランプの DAC の RC をタップに畳む誤差 {tail:.2e} V / サンプルが大きすぎます")

        # ---- 線形ブロック x: V_x (FOH) → [s_u, s_v, q0, q1, r]。タップ (ch, 0) = V_{k+1}、(ch, 1) = V_k ----
        foh = [l1_in.index(k[1:]) for k in CLAMP_INPUTS]
        dmf = model.l1_foh
        Ax1, Bg1, Cx1, _ = _real(dm, dmf.Gam1[:, foh])
        _, Bg0, _, _ = _real(dm, dmf.Gam0[:, foh])
        Bl1, Dl1 = Ax1 @ Bg1 + Bg0, Cx1 @ Bg1  # ζ = z − Γ1 V: ζ' = Φ ζ + (Φ Γ1 + Γ0) V_k、s = c ζ + c Γ1 V_k
        k1 = _components(Ax1, Bl1)
        Bf0L, Bf1L = dk.Bf0[np.ix_(L, vx)], dk.Bf1[np.ix_(L, vx)]
        Bo = AdL @ Bf1L + Bf0L  # ξ = x − Bf1 V: ξ' = Ad ξ + (Ad Bf1 + Bf0) V_k、q = Cv x_{k+1}、r = Cy x_k
        ko = _components(AdL, np.hstack([Bo, Bf1L]))
        Z3 = np.zeros((3, 3))
        CoL = np.vstack([CvL @ AdL, CyL])
        sys_x = TapSystem(
            scipy.linalg.block_diag(Ax1[np.ix_(k1, k1)], AdL[np.ix_(ko, ko)]),
            np.vstack([np.hstack([np.zeros((len(k1), 3)), Bl1[k1]]), np.hstack([np.zeros((len(ko), 3)), Bo[ko]])]),
            scipy.linalg.block_diag(Cx1[:, k1], CoL[:, ko]),
            np.vstack([np.hstack([np.zeros((2, 3)), Dl1]), np.hstack([CvL @ Bf1L, CvL @ Bo]), np.hstack([Z3[:1], CyL @ Bf1L])]),
            [(c, 0) for c in range(3)] + [(c, 1) for c in range(3)],
        )
        # 最小実現 (平衡化して数値的に 0 の特異値の状態だけを除く。直流は同じ。z0 の分け方には元の系を使う)
        self.sys_x_full = sys_x
        self.sys_x = reduce_balanced(sys_x, x_scale, 0.0).sys
        self._x_split = (len(k1), ko, Bf1L)

        # ---- デジタル部: タイミングのビット (同期 + bf・bfr・bff + 電源) と画素の番号 ----
        if self.edge_P == 1:
            self.digital = DigitalGpu(gen, self.sig_names[:-1], codes, "cpu", off)
        else:
            from .fc85_rt import Fc85Digital

            self.digital = Fc85Digital(gen, self.sig_names[:-1], codes, T)
        cc_bit = 1 << (len(self.sig_names) - 1)
        tb, px = self.digital.static(torch.arange(self.k, self.k + n), cc_bit)
        bfv = sig.values[sig.index("bf")].astype(np.int64)
        bft = sig.tau[sig.index("bf")]
        bfr = ((bft > 0) & (bfv == 1)).astype(np.int64)
        bff = ((bft > 0) & (bfv == 0)).astype(np.int64)
        tbn = tb.numpy().astype(np.int64) | (bfv << S["bf"]) | (bfr << S["bfr"]) | (bff << S["bff"])
        if not np.array_equal((tbn >> S["sync"]) & 1, sig.values[sig.index("sync")].astype(np.int64)):
            raise AssertionError("同期のビットが回路のモデルと違います")
        self.tbits = torch.as_tensor(tbn.astype(np.int32))
        self.pix = px
        self.cbits = self.digital.pack(codes if codes is not None else np.zeros(tuple(self.digital.codes.shape), int))
        self._init_state()

    @staticmethod
    def _bf_phases(sig, P: int) -> tuple[np.ndarray, np.ndarray]:
        """bf の入り・出の区間内の位置を相ごとに (P,) (なければ 0)。同じ相・同じ向きで位置が違えば止める。"""
        v, t = sig.values[sig.index("bf")], sig.tau[sig.index("bf")]
        out = []
        for want in (1, 0):
            e = np.nonzero((t > 0) & (v == want))[0]
            ph = np.zeros(P)
            for q in range(P):
                ts = np.unique(t[e[e % P == q]])
                if len(ts) > 1:
                    raise ValueError("bf のエッジの位置が相と向きで決まりません")
                if len(ts):
                    ph[q] = ts[0]
            out.append(ph)
        return out[0], out[1]

    # ---- 語と初期状態 ----
    def words(self, codes: np.ndarray | None, k0: int, n: int) -> np.ndarray:
        """絶対サンプル [k0, k0 + n) の論理出力の語 (タイミングはフレームの周期)。"""
        idx = (np.arange(k0, k0 + n) - self.start) % self.n
        tb, px = self.tbits.numpy()[idx].astype(np.int64), self.pix.numpy()[idx]
        cb = (self.digital.pack(codes) if codes is not None else self.cbits).numpy().astype(np.int64)
        return tb | np.where(px >= 0, cb[np.maximum(px, 0)], 0)

    def _codes(self, w: np.ndarray, ch: int) -> np.ndarray:
        return (np.asarray(w, dtype=np.int64) >> (self.S["r0"] + ch * self.B)) & ((1 << self.B) - 1)

    def clamp_maps(self, w: np.ndarray, H: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """語の列 w (前に H ≥ 2 行の履歴。w[H] は処理の先頭からのサンプル 0 (相 0)) → 区間ごとの (E (N,), R (N, 3))。"""
        S = self.S
        cur = np.asarray(w[H:], dtype=np.int64)
        p = np.where((cur >> S["bfr"]) & 1, 2, np.where((cur >> S["bff"]) & 1, 3, (cur >> S["bf"]) & 1))
        p = p + PATTERNS * (np.arange(len(cur)) % self.edge_P)
        E = self.clamp_E[p]
        R = np.zeros((len(cur), 3))
        for lag in range(CLAMP_LAGS):
            wl = np.asarray(w[H - lag : len(w) - lag], dtype=np.int64)
            for ch in range(3):
                c = self._codes(wl, ch)
                for b in range(self.B):
                    R[:, ch] += self.clamp_C[p, lag, b] * ((c >> b) & 1)
        return E, R

    def _init_state(self) -> None:
        """先頭の前は先頭の入力が一定 (直流の定常状態)。`Ref3Model.simulate` と同じ。"""
        dk = self.model.out_dk
        b0 = int(self.words(None, self.start, 1)[0])
        S = self.S
        if (b0 >> S["bfr"]) & 1 or (b0 >> S["bff"]) & 1:
            raise ValueError("先頭のサンプルに bf のエッジがあります")
        v0 = np.array([V_LOGIC * ((b0 >> s) & 1) for s, _ in self.taps_a], dtype=float)
        xA = self.sys_a.steady_state(v0)
        # クランプ: V_x = DAC の出力 (結合コンデンサに電流が流れない)
        cm = self.model.clamp
        u0 = [V_LOGIC * ((self._codes(np.array([b0]), ch)[0] >> np.arange(self.B)) & 1).astype(float) for ch in range(3)]
        V0 = np.array([cm.steady(u)[cm.nx] for u in u0])
        vx0 = np.concatenate([V0, V0])
        xX = self.sys_x_full.steady_state(vx0)
        xXr = self.sys_x.steady_state(vx0)
        self.ya_extra = self.sys_x.C @ xXr + self.sys_x.D @ vx0
        # OUT の DK の直流解
        names = dk.nlc.input_names
        u = np.empty(len(names))
        for j, nm in enumerate(names):
            if nm == "vcc":
                u[j] = 5.0
            elif nm in ("vcu", "vcv"):
                u[j] = dk.model.op.u[j]
            elif nm in CLAMP_INPUTS:
                u[j] = V0[CLAMP_INPUTS.index(nm)]
            else:
                u[j] = V_LOGIC * ((b0 >> S[nm[1:]]) & 1)
        st = dk.initial_state(u)
        x_all, N0 = st.x[0], st.N[0]
        n1, ko, Bf1L = self._x_split
        xLx = np.zeros(len(self.L))
        xLx[ko] = xX[n1:]
        xLx += Bf1L @ V0  # ξ → 実の状態
        xN = x_all[self.L] - xA[self.d_l1 :] - xLx
        z0 = xN - self.BN1L @ N0
        # 分け方の確かめ: 残り (N の分) は N0 の一定入力での定常状態
        sn = self.lti_n.sys
        zs = np.linalg.solve(np.eye(sn.d) - sn.A, sn.B @ N0)
        if np.abs(z0 - zs).max() > 1e-9 * max(np.abs(x_all).max(), 1.0):
            raise AssertionError(f"線形群の直流の状態が分け方と合いません ({np.abs(z0 - zs).max():.2e})")
        self.V0, self.xX0, self.xA0 = V0, xXr, xA
        self.init_vals = {"v0": v0, "zN": z0, "N0": N0, "xF": x_all[self.F], "b0": b0}

    # ---- モード C (縮約) ----
    def vx_bounds(self, frames: int = 2) -> tuple[float, float]:
        """V_x の上限 Vmax と 1 サンプルの変化 ΔV の上限 [V] (どの絵でも成り立つ)。

        R は DAC のコードのビットの非負の結合 (C ≥ 0) なので V_x ≥ 0 で、漸化式 V' = (1 − E) V + R は V と R について単調。
        画素のビットは全面が白 (画素の位置のコードが最大) の絵で最大なので、どの絵の V_x も白の絵の V_x 以下 (先頭の直流の
        定常状態も白の方が大きい)。白の V_x は周期定常に向かって増えるので、フレームの最大が変わらなくなったところの最大が上限。
        ΔV = R − E V ∈ [−E V_白, R_白] から |ΔV| ≤ max(E V_白, R_白)。
        """
        from ..circuit.ref3_sim import affine_scan

        if getattr(self, "_vxb", None) is not None and self._vxb[0] == frames:
            return self._vxb[1]
        if (self.clamp_C < 0).any():
            raise NotImplementedError("クランプの R の係数に負の値があります (単調性で押さえられない)")
        white = np.full(tuple(self.digital.codes.shape), (1 << self.B) - 1)
        w = self.words(white, self.start, frames * self.n)
        cm = self.model.clamp
        c0 = self._codes(w[:1], 0)[0]
        V0 = cm.steady(V_LOGIC * ((c0 >> np.arange(self.B)) & 1).astype(float))[cm.nx]
        E, R = self.clamp_maps(np.concatenate([np.full(2, w[0], dtype=np.int64), w]), 2)
        V = affine_scan(1.0 - E, R[:, 0], V0)  # 白は 3 チャンネルとも同じ
        n = self.n
        m_last, m_prev = V[(frames - 1) * n : frames * n].max(), V[(frames - 2) * n : (frames - 1) * n].max()
        if m_last - m_prev > 1e-9 * m_last:
            raise ValueError("白の絵の V_x が周期定常になっていません (frames を増やす)")
        out = float(V.max()), float(max((E * V[:-1]).max(), R[:, 0].max()))
        self._vxb = (frames, out)
        return out

    def x_reduced(self, tol: float) -> tuple[TapSystem, np.ndarray, float]:
        """モード C の線形ブロック x: y = G(1) V_k + (差分 ΔV_{k+1} = V_{k+1} − V_k で駆動される系)。

        状態 ξ = x − (I − A)^{-1}(B0 + B1) V_k は ξ' = A ξ + (B0 − (I − A)^{-1}(B0 + B1)) ΔV で、出力は C ξ + D0 ΔV + G(1) V_k
        (厳密)。差分の系を ΔV の上限 (`vx_bounds`) の重みで平衡化して縮める (誤差の上限 tol [V]、直流の利得 G(1) はそのまま)。
        系の入力は ΔV_{k+1} (信号 0..2、遅れ 0。クランプのカーネルが ΔV を f32 の V どうしの引き算で書く)。
        V_{k+1} と V_k を別々のタップにして B·V_{k+1} − B·V_k を float32 で求めると、遅いモード (|λ| = 0.999999、ΔV の重みが大きい)
        が丸めの差を積み上げて 7e-6 V ずれた。先頭 (直流の定常状態、ΔV = 0) の状態は 0。
        G(1) V_k は直達だけなので行列積の窓に入れない: チャンク (先頭のサンプル K0) の中で V_k = V_{K0} + Σ_{j<k} ΔV_{j+1} なので、
        G(1) V_{K0} をチャンクの先頭の V から gemm_y の累積の初期値で足し (`x.dirc`)、残りはテプリッツの遅れ 1 以上に G(1) として
        畳む (`export.linear_block(cum=G(1))`)。返り値 (系, G(1) (5 × 3), 上限)。
        """
        sx = self.sys_x
        A, B, C, D = (np.asarray(m, dtype=float) for m in (sx.A, sx.B, sx.C, sx.D))
        i0 = [sx.taps.index((c, 0)) for c in range(3)]
        i1 = [sx.taps.index((c, 1)) for c in range(3)]
        B0, B1, D0, D1 = B[:, i0], B[:, i1], D[:, i0], D[:, i1]
        Bt = np.linalg.solve(np.eye(sx.d) - A, B0 + B1)
        G1 = D0 + D1 + C @ Bt
        _, dv = self.vx_bounds()
        r = reduce_balanced(TapSystem(A, B0 - Bt, C, D0, [(c, 0) for c in range(3)]), dv, tol)
        return r.sys, G1, r.bound

    def fac_extra(self, J: int) -> np.ndarray:
        """V_x の分の、変調器の記憶の差 s'[k − 1 − jj] − s'[k − 1] (jj = 1..J−1) の上限 [V] (`export._fac_bound` に足す)。

        s の V_x の分は h * V (h は x の s_u・s_v への応答) なので、jj サンプルの差は jj 個の h * ΔV の和: |差| ≤ jj · ‖h'‖₁ · max|ΔV|
        (h' は前置の補正 s − Δ²s/12 をかけたもの、‖h'‖₁ ≤ (1 + 4/12) ‖h‖₁。2 つのタップは別々に数える)。
        """
        from .export import l1_gain

        sx = self.sys_x
        sub = TapSystem(sx.A, sx.B, np.asarray(sx.C)[:2], np.asarray(sx.D)[:2], sx.taps)
        _, dv = self.vx_bounds()
        return np.arange(1, J) * (1 + 4 / 12) * l1_gain(sub).sum(axis=1).max() * dv

    def _v_op_taps(self) -> np.ndarray:
        """タップの並び (taps_a) での OUT の動作点の入力 (F 群の駆動を偏差にするため)。"""
        names, u_op = self._names_out, self.model.out_dk.model.op.u
        out = np.zeros(len(self.taps_a))
        for i, (s, _) in enumerate(self.taps_a):
            nm = "v" + self.sig_names[s]
            if nm in names and names.index(nm) in self._logic_out:
                out[i] = u_op[names.index(nm)]
        return out

    # ---- float64 の逐次の参照 (本番の分け方の検算用。固定点は毎サンプル厳密に解く) ----
    def _mod_tot(self, sp: list[np.ndarray], m: np.ndarray, base: int) -> np.ndarray:
        """表のサンプル m の値 (len(m), NT) (U と V の和)。sp[w][i] は s'(base + i)。"""
        lo, inv, NS, P, J, NT = self.mod_par
        coef = self.mod_coef.numpy()
        tot = np.zeros((len(m), NT))
        for w in range(2):
            at = lambda q: sp[w][q - base]  # noqa: E731
            s0, s1 = at(m), at(m - 1)
            fac = np.stack([np.ones(len(m))] + [at(m - 1 - j) - s1 for j in range(1, J)], axis=1)  # (n, J)
            ph = w * P + m % P
            u0, u1 = (s0 - lo) * inv, (s1 - lo) * inv
            i0 = np.clip(np.floor(u0).astype(int), 1, NS - 3)
            i1 = np.clip(np.floor(u1).astype(int), 1, NS - 3)
            wa, wb = _bw(np.clip(u0 - i0, 0, 1)), _bw(np.clip(u1 - i1, 0, 1))
            for ia in range(4):
                for ib in range(4):
                    c = coef[ph, i0 - 1 + ia, i1 - 1 + ib]  # (n, NT, J)
                    tot += (wa[:, ia] * wb[:, ib])[:, None] * np.einsum("ntj,nj->nt", c, fac)
        return tot

    def simulate(self, codes: np.ndarray | None, n: int, detail: bool = False):
        """フレームの先頭 (start) から n サンプルの出力 [V]。detail なら途中の値 (s、V_x) も返す。"""
        K, H = self.start, 2
        b0 = self.init_vals["b0"]
        w = np.concatenate([np.full(H, b0, dtype=np.int64), self.words(codes, K, n + 3)])
        nr = n + 3
        # 線形ブロック a
        va = np.zeros((nr, len(self.taps_a)))
        for i, (s, lag) in enumerate(self.taps_a):
            va[:, i] = V_LOGIC * ((w[H - lag : H - lag + nr] >> s) & 1)
        ya, _ = _run(self.sys_a, va, self.xA0)
        ya += self.off_a
        # クランプと線形ブロック x
        E, R = self.clamp_maps(w, H)
        V = np.empty((nr + 1, 3))
        V[0] = self.V0
        for k in range(nr):
            V[k + 1] = (1.0 - E[k]) * V[k] + R[k]
        yx, _ = _run(self.sys_x, np.hstack([V[1:], V[:-1]]), self.xX0)
        ya += yx
        # 変調器 (s' = s − Δ²s/12。先頭の前は s の定常値)
        J = self.mod_par[4]
        hs = J + 2
        sp = []
        for c in range(2):
            s = np.concatenate([np.full(hs, ya[0, c]), ya[:, c]])  # s(K − hs) ..
            spc = s.copy()
            spc[1:-1] = s[1:-1] - (s[2:] - 2 * s[1:-1] + s[:-2]) / 12.0
            sp.append(spc[:-1])  # s'(K − hs) .. s'(K + nr − 2)
        base = K - hs
        tot = self._mod_tot(sp, np.arange(K, K + n + 1), base)
        R_ = self.r_ext
        ce = tot[1:, :R_] + tot[:-1, R_ : R_ + 1] * self.Q0[None, :] - self.ext_const[None, :]
        # F 群への駆動 (論理入力の分 + 変調器の分)
        bt = V_LOGIC * np.stack([((w[H - lag : H - lag + n] >> s) & 1) for s, lag in self.taps_a], axis=1)
        if self.edge_P == 1:
            wl = -self._v_op_taps() @ self.BF_logic + bt @ self.BF_logic
        else:  # 行 k は相 k mod P の重み
            Bk = self.BF_logic_ph[np.arange(n) % self.edge_P]  # (n, タップ, |F|)
            wl = -self._v_op_taps() @ self.BF_logic + np.einsum("nt,ntf->nf", bt, Bk)
        kw = wl + ce @ self.WF_ext.T
        yb, _ = _run(self.lti_b.sys, ce, np.zeros(self.lti_b.sys.d))
        # F 群と線形ブロック n (固定点を毎サンプル厳密に)
        dk = self.model.out_dk
        F, oi = self.F, self.oi
        AdF, BN0F, BN1F, CvF = dk.Ad[np.ix_(F, F)], dk.BN0[F], dk.BN1[F], dk.Cv[:, F]
        CyF, DyN0, DyN1, DvN0 = dk.Cy[oi, F], dk.DyN0[oi], dk.DyN1[oi], dk.DvN0
        sn = self.lti_n.sys
        iv = self.init_vals
        z, xF, Nk = iv["zN"].copy(), iv["xF"].copy(), iv["N0"].copy()
        Np = Nk.copy()
        y = np.empty(n)
        for k in range(n):
            q = ya[k, 2:] + yb[k] + sn.C @ z + sn.D @ Nk
            y[k] = CyF @ xF + q[2] + self.y_op + DyN1 @ Nk + DyN0 @ Np
            xt = AdF @ xF + kw[k] + BN0F @ Nk
            p = CvF @ xt + q[:2] + DvN0 @ Nk
            Nn = self.tab.point(p)
            xF = xt + BN1F @ Nn
            z = sn.A @ z + sn.B @ Nk
            Np, Nk = Nk, Nn
        if detail:
            return y, {"s": ya[:n, :2], "vx": V[:n]}
        return y
