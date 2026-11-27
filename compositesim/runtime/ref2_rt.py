"""Ref-2 の生成側を本番のランタイムの形に分けたもの (`export.export_ref2` → `native/runtime/src/ref2.rs`)。

回路全体が 1 つの DK のブロック (`Ref2Model.dk`)。Ref-1 の出力段 (`Ref1Gpu`) と同じく、非線形ポートと強く結合した速い状態
(F 群) だけを区間ごとのカーネル (ウォームアップつき、解の表) で解き、残り (線形群) は線形ブロックで求める:

- a: ロジック出力のビット → [線形群の端子電圧への分 q0・q1 (次のサンプル)、出力への分 r (このサンプル)、
  F 群への駆動 kw (この区間)]。N によらない。
- n: 非線形部の出力 N → 線形群 (固定点。Ref-1 と同じ)。

区間内のエッジ: 半クロックは 2 サンプルに 3 つで、h = 3q + r の値は区間 2q + off_r の位置 τ_r に出る。区間の偶奇 φ ごとに、
中の半クロック (h = 3Q + a、a ∈ A_φ) とその数 (1 か 2) と位置が決まっている。区間の駆動は
g(τ1)·前の値 + (g(τ2) − g(τ1))·間の値 + (Γ − g(τ2))·終わりの値 (半クロックが 1 つなら間の値の項はない。g は区間内の
エッジの重み)。ビットの語を区間の偶奇で分けた信号にすると、タップ (信号, 遅れ) に対して時不変 (厳密) になる:

- E_0 (ビット 0..B−1): 偶数の区間の終わりの値 (奇数の行では 0)。E_1 (B..2B−1): 奇数の区間の終わりの値。
- M (2B..3B−1): 半クロックが 2 つある偶奇の区間の、間の値。
- 前の値は (E_{1−φ}, 遅れ 1)。端子電圧・出力の直達 (格子点の値) は区間の最初の値 = 前の区間の終わりの値。

ロジックの RC のモード (1 サンプルで |λ| ~ 1e-7 に減衰し、N に駆動されない) は状態にせず、タップ (遅れ +1) に畳む
(落とす項は |λ| × 状態。上限を `fold_tol` [V] で確かめる)。これで a は漸化式のブロック (状態 ≤ 8) になる。
"""

from __future__ import annotations

import numpy as np

from ..circuit.digital_ps import HALF, HC_PER_LINE, N_PHASE, PALETTE_SIZE
from ..circuit.ref1 import V_LOGIC
from ..circuit.ref2 import VCC
from .lti import TapSystem
from .ref1_gpu import Ref1Gpu


def _blocks(Ad: np.ndarray, idx: list[int]) -> list[list[int]]:
    return [b for b in Ref1Gpu._blocks(Ad) if b[0] in idx]


class Ref2Split:
    """`Ref2Model` を本番のランタイムの形 (F 群 + 線形ブロック a・n) に分けたもの。float64、CPU。

    n: 1 回の処理のサンプル数 (生成側のフレーム、既定は 1 フレーム)。フレームの先頭は絶対サンプル f·n。
    warm: F 群のウォームアップの行数 (F 群の選び方の基準)。passes: 固定点の回数 (本番のランタイム)。
    """

    def __init__(self, model, n: int | None = None, passes: int = 2, warm: int = 4, f_loop: float = 1e3, fold_rate: float = 1e-5,
                 fold_tol: float = 1e-8, n_tol: float = 1e-12, pix: np.ndarray | None = None):  # fmt: skip
        self.model = model
        gen = self.gen = model.gen
        cfg = gen.cfg
        dk = self.dk = model.dk
        T = model.T
        tm = gen.timing
        spf = tm.samples_per_line * tm.lines_per_frame
        self.n = n = int(n or spf)
        if n % spf or (3 * n) % (2 * gen.hc_per_frame):
            raise ValueError("n は生成側のフレームの倍数 (半クロックの周期 2 サンプルと、フレームの半クロックの数にそろう)")
        self.passes, self.warm = passes, warm
        self.B = B = int(cfg.dac_bits)
        if 3 * B > 32:
            raise NotImplementedError("ビットの語 (E_0、E_1、M) が u32 に入りません")

        # ---- 半クロックの格子: 区間の偶奇ごとの半クロック (h = 3Q + a) と位置 ----
        off, tr = gen.lattice(T)
        per = {0: [], 1: []}
        for r in range(3):
            for ph in (0, 1):
                if (off[r] - ph) % 2 == 0:
                    per[ph].append((-3 * ((off[r] - ph) // 2) + r, float(tr[r])))
        self.hc = {ph: sorted(v, key=lambda t: t[1]) for ph, v in per.items()}
        cnt = [len(self.hc[0]), len(self.hc[1])]
        if sorted(cnt) != [1, 2]:
            raise AssertionError(f"区間の中の半クロックの数 {cnt}")
        self.mpar = cnt.index(2)  # 半クロックが 2 つある区間の偶奇

        # ---- F 群と線形群 (`Ref1Gpu` と同じ選び方) ----
        a = dk.state_rates()
        bn = np.abs(dk.BN0).sum(1) + np.abs(dk.BN1).sum(1)
        cv = np.abs(dk.Cv).sum(0)
        score = bn * cv / np.maximum(1.0 - a, 1e-12)
        fast = a**warm < 1e-7
        F = []
        for idx in Ref1Gpu._blocks(dk.Ad):
            if all(fast[i] for i in idx) and max(score[i] for i in idx) > f_loop:
                F += idx
        F = sorted(F)
        L = [i for i in range(len(a)) if i not in F]
        Ad = dk.Ad
        if np.abs(Ad[np.ix_(F, L)]).max(initial=0) > 0 or np.abs(Ad[np.ix_(L, F)]).max(initial=0) > 0:
            raise ValueError("F 群と線形群が Ad で結合しています")
        if np.abs(dk.Bf1).max() > 0 or dk.foh.any():
            raise NotImplementedError("FOH の入力には未対応")
        self.F, self.L = F, L
        oi = self.oi = dk.nlc.output_names.index("out")
        names = dk.nlc.input_names
        self.logic = [names.index(f"vnd{b}") for b in range(B)]
        u_op = dk.model.op.u
        if np.abs(u_op[self.logic]).max() > 0 or names.index("vcc") < 0 or u_op[names.index("vcc")] != VCC:
            raise NotImplementedError("ロジック入力の動作点は 0 V、電源は動作点のまま (一定) を想定")

        # 線形群のうち N に駆動されるモード (n の状態) と、畳む速いモード。N の効き (N → 状態 → 端子電圧・出力、直流まで) が
        # 最大の n_tol 倍以下のモードは N に駆動されないとみなす (ロジックの RC・加算器の極は 1e-15 以下。モードの変換の丸め程度)
        sN = bn * (np.abs(dk.Cv).sum(0) + np.abs(dk.Cy).sum(0)) / np.maximum(1.0 - a, 1e-12)
        Ln, Lf = [], []
        for blk in _blocks(Ad, L):
            if max(sN[i] for i in blk) > n_tol * sN[L].max():
                Ln += blk
            elif max(a[i] for i in blk) < fold_rate:
                Lf += blk
        La = [i for i in L if i not in Lf]
        self.Ln, self.Lf, self.La = sorted(Ln), sorted(Lf), La

        # ---- 区間の駆動 (全状態、タップごと) ----
        Gam = dk.Bz + dk.Bf0
        g = {}
        for ph in (0, 1):
            for _, t in self.hc[ph]:
                g[t] = np.stack([dk._dm.state_to_real(dk._dm.edge_weight(np.array([t]), j)[:, 0]) for j in self.logic], axis=1)
        E = lambda ph, b: ph * B + b  # noqa: E731
        Msig = lambda b: 2 * B + b  # noqa: E731
        d = dk.d
        drive: dict[tuple[int, int], np.ndarray] = {}  # タップ → 全状態への駆動 (d,)
        dvq: dict[tuple[int, int], np.ndarray] = {}  # タップ → 次のサンプルの端子電圧の直達 (n_v,)
        dyr: dict[tuple[int, int], np.ndarray] = {}  # タップ → このサンプルの出力の直達 (スカラ)

        def add(dct, tap, v):
            dct[tap] = dct.get(tap, 0.0) + v

        for b, j in enumerate(self.logic):
            for ph in (0, 1):
                hs = self.hc[ph]
                t1, t2 = hs[0][1], hs[-1][1]
                add(drive, (E(ph, b), 0), Gam[:, j] - g[t2][:, b])
                add(drive, (E(1 - ph, b), 1), g[t1][:, b])
                if len(hs) == 2:
                    add(drive, (Msig(b), 0), g[t2][:, b] - g[t1][:, b])
                add(dvq, (E(ph, b), 0), dk.Dvu[:, j])
                add(dyr, (E(ph, b), 1), dk.Dyu[oi, j])
        self.drive = drive

        # ---- 線形ブロック a: 状態 La、F 群への駆動 kw、畳んだモードはタップに ----
        taps = sorted(set(drive) | set(dvq) | set(dyr) | {(s, l + 1) for (s, l) in drive})
        ti = {t: i for i, t in enumerate(taps)}
        nt = len(taps)
        Bfull = np.zeros((d, nt))
        for t, v in drive.items():
            Bfull[:, ti[t]] = v
        Bshift = np.zeros((d, nt))  # 遅れ +1 (畳んだモードの、このサンプルの状態 = 前の区間の駆動)
        for (s, l), v in drive.items():
            Bshift[:, ti[(s, l + 1)]] = v
        Cv, Cy = dk.Cv, dk.Cy[oi]
        nF = len(F)
        AdLa = Ad[np.ix_(La, La)]
        BLa = Bfull[La]
        Dq = Cv[:, La] @ BLa + Cv[:, Lf] @ Bfull[Lf]  # 次のサンプルの端子電圧 (畳んだモードは今の区間の駆動)
        Dr = Cy[Lf] @ Bshift[Lf]
        for t, v in dvq.items():
            Dq[:, ti[t]] += v
        for t, v in dyr.items():
            Dr[ti[t]] += v
        C_a = np.vstack([Cv[:, La] @ AdLa, Cy[La][None, :], np.zeros((nF, len(La)))])
        D_a = np.vstack([Dq, Dr[None, :], Bfull[F]])
        self.sys_a = TapSystem(AdLa, BLa, C_a, D_a, taps)
        self.taps_a = taps
        # 畳んだ誤差の上限: 落とした A_f x_f (x_f は 1 区間の駆動の最大) が端子電圧・出力へ
        if Lf:
            xf = np.abs(Bfull[Lf]).sum(axis=1) * V_LOGIC
            af = np.abs(np.diag(Ad)[Lf]) + np.abs(Ad[np.ix_(Lf, Lf)] - np.diag(np.diag(Ad)[Lf])).sum(axis=1)
            Cf = np.vstack([Cv[:, Lf], Cy[Lf][None, :]])
            self.fold_err = float((np.abs(Cf) @ (af * xf / np.maximum(1.0 - af, 1e-12))).max())
            if self.fold_err > fold_tol:
                raise ValueError(f"畳んだ速いモードの誤差 {self.fold_err:.2e} V が上限 {fold_tol:.1e} を超えます")
        else:
            self.fold_err = 0.0

        # ---- 線形ブロック n (N → 線形群。`Ref1Gpu` と同じ、z_k = x_k − BN1 N_k) ----
        AdN = Ad[np.ix_(Ln, Ln)]
        BN0N, BN1N = dk.BN0[Ln], dk.BN1[Ln]
        Bz = AdN @ BN1N + BN0N
        NN = dk.BN0.shape[1]
        CvN, CyN = Cv[:, Ln], Cy[Ln][None, :]
        self.sys_n = TapSystem(AdN, Bz, np.vstack([CvN @ AdN, CyN]), np.vstack([CvN @ Bz, CyN @ BN1N]), [(i, 0) for i in range(NN)])
        self.BN1N = BN1N
        self.NN = NN

        # ---- F 群の行列と表 ----
        self.Fm = {"Ad": Ad[np.ix_(F, F)], "BN0": dk.BN0[F], "BN1": dk.BN1[F], "Cv": Cv[:, F], "DvN0": dk.DvN0, "Cy": dk.Cy[oi, F][None, :],
                   "DyN0": dk.DyN0[oi][None, :], "DyN1": dk.DyN1[oi][None, :]}  # fmt: skip
        tab = model.table()
        if tab.n_v != 2 or tab.coef.shape[-1] != NN:
            raise NotImplementedError("出力段の表は 2 次元、N の数と同じ出力")
        self.tab = tab
        shp = tab.shape
        self.tab_par = (float(tab.lo[0]), float(1 / tab.step[0]), int(shp[0]), float(tab.lo[1]), float(1 / tab.step[1]), int(shp[1]))
        self.y_op = float(dk.model.op.y[oi])

        # ---- デジタル部の表: ラインごと (行 + 1、前半・後半の種類)、パレット (低 | 高 << 8) ----
        lt = np.zeros(tm.lines_per_frame + PALETTE_SIZE, dtype=np.int64)
        kind = gen._kind.astype(np.int64)
        for ln in range(tm.lines_per_frame):
            lt[ln] = (int(gen._row[ln]) + 1) | (int(kind[2 * ln]) << 16) | (int(kind[2 * ln + 1]) << 20)
        pc = gen.palette_codes()
        lt[tm.lines_per_frame :] = pc[:, 0] | (pc[:, 1] << 8)
        self.lt = lt

        self.set_initial(pix)

    # ---- ビットの語 ----
    def codes_at(self, s: np.ndarray, pix: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """絶対サンプル s の区間の (終わりのコード、間のコード (なければ終わりと同じ))。"""
        s = np.asarray(s, dtype=np.int64)
        ph = s & 1
        Q = (s - ph) // 2
        end = np.empty(s.shape, dtype=np.int64)
        mid = np.empty(s.shape, dtype=np.int64)
        for p in (0, 1):
            m = ph == p
            hs = self.hc[p]
            end[m] = self.gen.codes(3 * Q[m] + hs[-1][0], pix)
            mid[m] = self.gen.codes(3 * Q[m] + hs[0][0], pix) if len(hs) == 2 else end[m]
        return end, mid

    def word(self, s: np.ndarray, end: np.ndarray, mid: np.ndarray) -> np.ndarray:
        """区間 s の語 (コードの補数を E_φ と M に置く)。"""
        B, mask = self.B, (1 << self.B) - 1
        ph = np.asarray(s, dtype=np.int64) & 1
        w = ((mask - end) & mask) << (ph * B)
        return w | np.where(ph == self.mpar, ((mask - mid) & mask) << (2 * B), 0)

    def words(self, n0: int, n: int, pix: np.ndarray | None) -> np.ndarray:
        s = np.arange(n0, n0 + n)
        return self.word(s, *self.codes_at(s, pix))

    def taps_matrix(self, words: np.ndarray, hist: np.ndarray) -> np.ndarray:
        """語の列 (前に履歴 hist) → タップの値 (n, タップ数) [V]。"""
        w = np.concatenate([hist, words]).astype(np.int64)
        H = len(hist)
        out = np.zeros((len(words), len(self.taps_a)))
        for i, (s, lag) in enumerate(self.taps_a):
            out[:, i] = V_LOGIC * ((w[H - lag : H - lag + len(words)] >> s) & 1)
        return out

    # ---- 初期状態 ----
    def set_initial(self, pix: np.ndarray | None, start: int = 0, HB: int = 4) -> None:
        """フレームの先頭 start の前は、区間 start の終わりの値が一定 (直流の定常状態)。`Ref2Model.simulate` と同じ。"""
        if start % self.n:
            raise ValueError("先頭はフレームの境目")
        dk = self.dk
        c0 = int(self.codes_at(np.array([start]), pix)[0][0])
        s = np.arange(start - HB, start)
        hist = self.word(s, np.full(HB, c0), np.full(HB, c0))
        names = dk.nlc.input_names
        u = np.zeros(len(names))
        u[names.index("vcc")] = VCC
        for b, j in enumerate(self.logic):
            u[j] = V_LOGIC * (1 - ((c0 >> b) & 1))
        st = dk.initial_state(u)
        x_all, N0 = st.x[0], st.N[0]
        # 一定のコードでの、線形群のロジックの分 (偶奇で同じ駆動になる)
        d = dk.d
        drv = []
        for ph in (0, 1):
            v = self.taps_matrix(self.word(np.array([start + ph]), np.array([c0]), np.array([c0])), self.word(s[-2:] + ph, np.full(2, c0), np.full(2, c0)))[0]
            Bf = np.zeros((d, len(self.taps_a)))
            for t, w in self.drive.items():
                Bf[:, self.taps_a.index(t)] = w
            drv.append(Bf @ v)
        if np.abs(drv[0] - drv[1]).max() > 1e-12 * max(np.abs(drv[0]).max(), 1.0):
            raise AssertionError("一定のコードで区間の駆動が偶奇で違います")
        L = self.L
        xL = np.linalg.solve(np.eye(len(L)) - dk.Ad[np.ix_(L, L)], drv[0][L])
        xl = dict(zip(L, xL))
        rest = [i for i in L if i not in self.Ln]
        if np.abs(x_all[rest] - xL[[L.index(i) for i in rest]]).max(initial=0) > 1e-9 * max(np.abs(x_all).max(), 1.0):
            raise AssertionError("N に駆動されないモードの直流の状態が合いません")
        self.x_a0 = np.array([xl[i] for i in self.La])
        self.z0 = x_all[self.Ln] - np.array([xl[i] for i in self.Ln]) - self.BN1N @ N0
        self.N0 = N0
        self.xF0 = x_all[self.F]
        self.hist = hist
        self.start = start

    # ---- float64 の逐次の参照 (固定点を毎サンプル厳密に解く。本番の分け方の検算用) ----
    def simulate(self, pix: np.ndarray | None, n: int, n0: int | None = None) -> np.ndarray:
        """フレームの先頭 (set_initial の start) から n サンプルの出力 [V]。"""
        n0 = self.start if n0 is None else n0
        if n0 != self.start:
            raise ValueError("先頭は set_initial の start")
        v = self.taps_matrix(self.words(n0, n, pix), self.hist)
        sa, sn = self.sys_a, self.sys_n
        xa, z = self.x_a0.copy(), self.z0.copy()
        xF, Nk = self.xF0.copy(), self.N0.copy()
        Np = Nk.copy()
        m = self.Fm
        y = np.empty(n)
        nF = len(self.F)
        for k in range(n):
            ya = sa.C @ xa + sa.D @ v[k]
            qn = sn.C @ z + sn.D @ Nk
            q = ya[:3] + qn
            kw = ya[3 : 3 + nF]
            y[k] = m["Cy"][0] @ xF + q[2] + self.y_op + m["DyN1"][0] @ Nk + m["DyN0"][0] @ Np
            xt = m["Ad"] @ xF + kw + m["BN0"] @ Nk
            p = m["Cv"] @ xt + q[:2] + m["DvN0"] @ Nk
            Nn = self.tab.point(p)
            xF = xt + m["BN1"] @ Nn
            xa = sa.A @ xa + sa.B @ v[k]
            z = sn.A @ z + sn.B @ Nk
            Np, Nk = Nk, Nn
        return y


def half_clock_constants(split: Ref2Split) -> dict:
    """WGSL のビットのカーネルに焼き込むデジタル部の定数。"""
    cfg = split.gen.cfg
    tm = split.gen.timing
    return {
        "lines": tm.lines_per_frame, "hcl": HC_PER_LINE, "half": HALF, "nph": N_PHASE, "hcf": split.gen.hc_per_frame,
        "hsync": cfg.hsync, "eq": cfg.eq, "serr": cfg.serration, "bs": cfg.burst_start, "be": cfg.burst_start + cfg.burst_len,
        "pic0": cfg.pic_start, "pic1": cfg.pic_end, "dot": cfg.dot, "pw": cfg.width_px, "ph": tm.height,
        "sync": cfg.code_sync, "blank": cfg.code_blank, "blo": cfg.burst_codes[0], "bhi": cfg.burst_codes[1],
    }  # fmt: skip
