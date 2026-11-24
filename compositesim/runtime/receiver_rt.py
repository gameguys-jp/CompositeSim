"""受像機の実時間ランタイム: 固定長 n のブロックを 2 つの GPU の段と、その間の Rust の遅いパスで回す。

1 ブロック (生成側の 1 フレーム) の流れ:

1. GPU 段 1 (`stage1`): 結合・同期の路・色の路 (補償 FIR はタップとして畳み込み済み)、くし形、同期分離 (Triton)。
   hp と c をリングバッファ B1 に書き、ホストの固定メモリにも写す (遅いパス用)。同期のエッジも固定長のバッファで写す。
2. CPU (`slow`): エッジと hp / c を Rust の遅いパスに渡して、処理できるラインを全部処理する。ラインの記録から、
   速いパス 2 と表示が引く表 (副搬送波の位相、クランプ、描くラインの走査の時刻) を作り、固定メモリに詰める。
3. GPU 段 2 (`stage2`): 表を GPU に写し、速いパス 2 (クランプ、輝度・色、検波) を [S2, S2 + n) で計算して B2 に書く。
   S2 = (段 1 の先頭) − lag で、遅いパスより lag だけ遅れる。描けるラインを表示のバッファ (2H 行 × W × YUV) に書く。

段 1 と段 2 は形が固定なので、それぞれ CUDA Graph に取り込める (`capture()`)。遅いパスより後ろの時刻を段 2 が
読む場合 (lag が足りない) は `late` に数える (表の外挿になり、NumPy 版と少しずれる)。
"""

from __future__ import annotations

import numpy as np
import torch

from ..receiver.chroma import ChromaLine
from ..receiver.filters import COMP_LATENCY, foh_compensator, frac_delay_taps
from ..receiver.receiver import LineInfo, Receiver, ReceiverConfig
from ..timing import VOLTS_PER_IRE
from . import rx_kernels as rxk
from .lti import StreamLti, fold_fir, foh_system, stack
from .ops import Ring
from .slowpath import R, SlowPath
from .sync_gpu import SyncSeparatorTriton

HOST_HIST = 8192  # 遅いパスに渡す hp / c の、前のブロックからの履歴 (サンプル)


def comb_taps(d: float, half: int = 16) -> tuple[int, np.ndarray]:
    """d サンプルの遅延 (`StreamFracDelay` と同じ): c_d[k] = Σ_j f[j] c[k − off − j]。(off, f) を返す。"""
    n_int = int(np.floor(d))
    mu = d - n_int
    if mu == 0.0:
        return n_int, np.ones(1)
    if n_int < half:
        raise ValueError(f"遅延 {d} は窓の片側 {half} 以上にしてください")
    return n_int - half + 1, frac_delay_taps(mu, half)


class ReceiverRuntime(Receiver):
    def __init__(self, fs: float, config: ReceiverConfig | None, n: int, lag: int = 4 * 910, device="cuda",
                 max_lines: int = 1024, max_draw: int = 1024, max_edges: int = 1 << 13, collect: bool = False):  # fmt: skip
        super().__init__(fs, config)
        cfg = self.config
        if n % 70:
            raise ValueError("n はチャンク長 (70) の倍数")
        self.n, self.lag = n, int(lag)
        self.collect = collect
        self.slow = SlowPath.from_receiver(self)
        dev = self.device = torch.device(device)
        f32 = torch.float32
        x0 = cfg.dc_init
        # FOH の系の入力 [補償 FIR の出力, D 項用の入力] は、生の信号の遅れたタップとして系に畳み込む (FIR を別に回さない)
        h = foh_compensator()
        dl = np.zeros(COMP_LATENCY + 1)
        dl[-1] = 1.0
        one = np.ones(1)
        # ---- 段 1 ----
        fast1 = stack([foh_system(f.model, 0, 1) for f in (self.f_hp, self.f_sync, self.f_chroma)])
        self.fast1 = StreamLti(fold_fir(fast1, {0: (0, h), 1: (0, dl)}), n, device=dev, x0_signals=np.array([x0]))
        self.comb = cfg.yc == "comb"
        off, f = comb_taps(cfg.comb_delay * fs) if self.comb else (0, np.zeros(1))  # 1H (水晶の格子なら小数サンプル)
        self.comb_off, self.comb_f = off, torch.as_tensor(f, dtype=f32, device=dev)
        hc = off + len(f) - 1 if self.comb else 1
        self.comb_h1 = torch.zeros(hc, dtype=f32, device=dev)  # くし形の c の履歴 (段 1、段 2)
        self.comb_h2 = torch.zeros(hc, dtype=f32, device=dev)
        self.sep = SyncSeparatorTriton(cfg.sync_tip_tau * fs, cfg.sync_slice, cfg.sync_hyst, n_max=n, max_edges=max_edges, device=dev)
        self.cap = 2 * n + 2 * self.lag
        self.b1 = Ring(self.cap, 2, dev)  # hp, c
        self.hc_dev = torch.zeros((n, 2), dtype=f32, device=dev)  # ホストへ写す [hp, c]
        # ---- 段 2 ----
        fast2 = stack([foh_system(self.f_luma.model, 0, 1), foh_system(self.f_chroma2.model, 0, 1)])
        self.fast2 = StreamLti(fold_fir(fast2, {0: (0, h), 1: (0, dl)}), n, device=dev)
        demod = stack([foh_system(self.f_u.model, 0, 1), foh_system(self.f_v.model, 2, 3)])
        self.demod = StreamLti(fold_fir(demod, {0: (0, h), 1: (0, one), 2: (1, h), 3: (1, one)}), n, device=dev)
        self.ybuf = torch.zeros(self.n_y + n, dtype=f32, device=dev)  # 輝度 (先頭 n_y 個は前の呼び出しの最後: 検波と遅れを合わせる)
        self.b2 = Ring(self.cap, 3, dev)  # Y, U, V
        # ---- 表示 ----
        W = cfg.width
        self.H2 = 2 * cfg.height  # 行は半ライン単位の格子
        xf = (np.arange(W) + 0.5) / W
        self.th = torch.as_tensor((self.h_sample0 + xf * self.h_span) / self.P_nom, dtype=torch.float64, device=dev)
        self._th_last = float(self.th[-1])
        self.disp = torch.zeros((self.H2 + 1, W, 3), dtype=f32, device=dev)  # 最後の行は捨てる行
        # ---- 表 (ホストの固定メモリ → GPU) ----
        self.ML, self.MD = max_lines, max_draw
        n_tab = 1 + 5 * max_lines + 2 * max_lines + 3 * max_draw
        self.h_tab = torch.zeros(n_tab, dtype=torch.float64, pin_memory=True)
        self.d_tab = torch.zeros(n_tab, dtype=torch.float64, device=dev)
        self.h_hc = torch.zeros((HOST_HIST + n, 2), dtype=f32, pin_memory=True)
        self.h_edges = [torch.zeros(max_edges, dtype=t, pin_memory=True) for t in (torch.int32, f32, torch.int8)]
        self.h_count = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        # ---- 位置 ----
        self.k1 = 0  # 段 1 の先頭 (内部の番号)
        self.k1_dev = torch.zeros(1, dtype=torch.int64, device=dev)
        self._ar = torch.arange(n, dtype=torch.int64, device=dev)
        self._arf = self._ar.double()
        self.x_in = self.fast1.inbuf[:, 0]  # 段 1 の入力 (n,) (線形部の入力の配列にそのまま書く)
        self.late = 0
        self.graphs = None
        # ラインの表 (CPU): 副搬送波 [t, φ, ω, 利得, オン]、クランプ [t, v]、描くのを待つライン [走査の時刻, 周期, 行]
        ct = self.carrier
        self._ct = np.array([[ct.t[0], ct.phi[0], ct.omega[0], ct.gain[0], ct.on[0]]])
        self._cl = np.array([[self.clamp_t[0], self.clamp_v[0]]])
        self._pend = np.zeros((0, 3))
        self._n_ready = self._n_draw = 0
        self._a = self.fast2.inbuf[:, 0]
        self._ph = torch.empty(n, dtype=f32, device=dev)
        self._gon = torch.empty(n, dtype=f32, device=dev)
        self._rows = torch.zeros((max_draw if collect else 1, W, 3), dtype=f32, device=dev)

    # ------------------------------------------------------------------ GPU 段 1
    def stage1(self) -> None:
        """self.x_in (n,) を処理する (同期しない)。"""
        n = self.n
        y = self.fast1.step()  # [hp, vs, c]
        self.sep.run(y[:, 1])
        rxk.stage1_post(y, self.comb_h1, self.comb_f, self.comb_off, self.comb, self.k1_dev, self.b1.data, self.cap, self.hc_dev, n)
        if self.comb:
            self.comb_h1.copy_(y[n - self.comb_h1.shape[0] :, 2])
        self.h_hc[HOST_HIST:].copy_(self.hc_dev, non_blocking=True)
        self.h_count.copy_(self.sep.count, non_blocking=True)
        for h, d in zip(self.h_edges, (self.sep.ek, self.sep.ef, self.sep.el)):
            h.copy_(d, non_blocking=True)
        self.k1_dev += self.n

    # ------------------------------------------------------------------ CPU
    def slow_and_tables(self) -> None:
        """段 1 の後 (同期の後) に呼ぶ: 遅いパスを回し、段 2 の表を詰める。"""
        n, K = self.n, self.k1
        n_e = int(self.h_count[0])
        if n_e > self.sep.max_edges:
            raise RuntimeError(f"同期のエッジが多すぎます ({n_e})")
        k = self.h_edges[0][:n_e].numpy().astype(np.int64)
        o = np.argsort(k, kind="stable")
        t = K + k[o] - 1 + self.h_edges[1][:n_e].numpy().astype(np.float64)[o]
        self.slow.push_edges(t, self.h_edges[2][:n_e].numpy()[o])
        start = K - HOST_HIST
        rec = self.slow.run_ptr(self.h_hc.data_ptr(), np.float32, 2, 0, 1, start, HOST_HIST + n)
        self._records(rec)
        self.h_hc[:HOST_HIST].copy_(self.h_hc[n : n + HOST_HIST])
        self.k1 += n
        # 段 2 の範囲と、遅いパスが確定したところ
        S2 = self.k1 - n - self.lag
        st = self.slow.state()
        s_safe = int(np.floor(st["afc_t_ref"] - st["kick_max"])) - 2
        if S2 + n > s_safe:
            self.late += 1
        self._fill_tables(S2)
        self.s2 = S2 + n

    def _records(self, rec: np.ndarray) -> None:
        """遅いパスのラインの記録を、表の配列に足す (Python のループはフィールドの変わり目だけ)。"""
        if not len(rec):
            return
        f = rec[:, R["field"]].astype(np.int64)
        prev = np.concatenate([[self.field_index], f[:-1]])
        for i in np.nonzero(f != prev)[0]:
            self.field_index = int(f[i])
            self.field_start = float(rec[i, R["field_t_v"]])
            self._field_meta[self.field_index] = (self.field_start, bool(rec[i, R["field_synced"]]))
        self._ct = np.concatenate([self._ct, rec[:, [R[c] for c in ("ch_t", "ch_phi", "ch_omega", "ch_gain", "ch_on")]]])
        if self.config.clamp:
            self._cl = np.concatenate([self._cl, rec[:, [R["clamp_t"], R["clamp_v"]]]])
        self._pend = np.concatenate([self._pend, rec[:, [R["t_scan"], R["period"], R["row"]]]])
        self.line_index += len(rec)
        if self.collect:  # 検証用: NumPy 版と同じ `LineInfo` を作る
            for r in rec:
                cl = ChromaLine(r[R["ch_t"]], r[R["ch_phi"]], r[R["ch_omega"]], r[R["ch_gain"]], bool(r[R["ch_on"]]),
                                r[R["ch_error"]], r[R["ch_lock"]], r[R["ch_amp"]])  # fmt: skip
                info = LineInfo(int(r[R["index"]]), r[R["t_ref"]], r[R["t_scan"]], r[R["period"]], r[R["afc_error"]],
                                bool(r[R["afc_gated"]]), int(r[R["field"]]), r[R["y_pos"]], int(r[R["row"]]),
                                r[R["clamp_v"]], cl)  # fmt: skip
                self.lines.append(info)
                self.pending.append(info)

    def _fill_tables(self, S2: int) -> None:
        ML, MD = self.ML, self.MD
        tab = self.h_tab.numpy()
        tab[0] = S2
        # 副搬送波 (時刻は k − COMP_LATENCY で引く)。時刻 ≤ 先頭の最後の行より前は捨てる
        ct = self._ct
        j = int(np.searchsorted(ct[:, 0], S2 - COMP_LATENCY - 1, side="right")) - 1
        if j > 0:
            ct = self._ct = ct[j:]
        m = len(ct)
        if m > ML:
            raise RuntimeError("副搬送波の表があふれました")
        o = 1
        for c in range(5):
            tab[o : o + m] = ct[:, c]
            tab[o + m : o + ML] = np.inf if c == 0 else ct[-1, c]
            o += ML
        # クランプ
        if self.config.clamp:
            cl = self._cl
            j = int(np.searchsorted(cl[:, 0], S2 - 1, side="right")) - 1
            if j > 0:
                cl = self._cl = cl[j:]
            m = len(cl)
            if m > ML:
                raise RuntimeError("クランプの表があふれました")
            tab[o : o + m] = cl[:, 0]
            tab[o + m : o + ML] = np.inf
            tab[o + ML : o + ML + m] = cl[:, 1]
            tab[o + ML + m : o + 2 * ML] = cl[-1, 1]
        o += 2 * ML
        # 描くライン (段 2 の後に窓が全部そろうもの。そろわない最初の描くラインで止める)
        pd = self._pend
        row = pd[:, 2]
        wait = (row >= 0) & (np.ceil(pd[:, 0] + self._th_last * pd[:, 1] + self.d_out) + 3 > S2 + self.n)
        n_ready = int(np.argmax(wait)) if wait.any() else len(pd)
        rd = pd[:n_ready]
        dr = rd[rd[:, 2] >= 0]
        m = len(dr)
        if m > MD:
            raise RuntimeError("描くラインの表があふれました")
        tab[o : o + m] = dr[:, 0] + self.d_out
        tab[o + m : o + MD] = 0.0
        tab[o + MD : o + MD + m] = dr[:, 1]
        tab[o + MD + m : o + 2 * MD] = 0.0
        r = dr[:, 2]
        tab[o + 2 * MD : o + 2 * MD + m] = np.where((r >= 0) & (r < self.H2), r, self.H2)
        tab[o + 2 * MD + m : o + 3 * MD] = self.H2
        self._pend = pd[n_ready:]
        self._n_ready, self._n_draw = n_ready, m

    # ------------------------------------------------------------------ GPU 段 2
    def stage2(self) -> None:
        cfg = self.config
        ML, MD = self.ML, self.MD
        self.d_tab.copy_(self.h_tab, non_blocking=True)
        tab = self.d_tab
        n = self.n
        a, ph, gon = self._a, self._ph, self._gon
        rxk.lookup(tab, self.b1.data, self.cap, n, ML, COMP_LATENCY, self.tau_clamp, np.radians(cfg.hue_deg), cfg.clamp, a, ph, gon)
        y2 = self.fast2.step()  # [輝度, 色] (入力 a は表引きが書いた)
        rxk.stage2_mid(y2, self.comb_h2, self.comb_f, self.comb_off, self.comb, gon, ph, self.comb_gain, 2.0 * cfg.saturation,
                       self.ybuf, self.n_y, self.demod.inbuf, n)  # fmt: skip
        if self.comb:
            self.comb_h2.copy_(y2[n - self.comb_h2.shape[0] :, 1])
        d = self.demod.step()
        s = cfg.contrast / VOLTS_PER_IRE
        rxk.stage2_post(self.ybuf, d, tab, self.b2.data, self.cap, s, cfg.brightness, n)
        if self.n_y:
            self.ybuf[: self.n_y].copy_(self.ybuf[n:])
        # 表示 (描かない行の分は計算しない)
        rxk.render(tab, 1 + 7 * ML, self.th, self.b2.data, self.cap, self.disp, self._rows, cfg.width, self.H2, MD, self.collect)

    # ------------------------------------------------------------------ 1 ブロック
    def step(self, x: torch.Tensor | None = None) -> list:
        """1 ブロック (n サンプル) を処理する。collect=True なら、表示が済んだフィールド (`ReceivedField`) を返す。"""
        if x is not None:
            self.x_in.copy_(x)
        if self.graphs is None:
            self.stage1()
        else:
            self.graphs[0].replay()
        torch.cuda.current_stream().synchronize()
        self.slow_and_tables()
        if self.graphs is None:
            self.stage2()
        else:
            self.graphs[1].replay()
        return self._finish()

    def _finish(self) -> list:
        """collect=True なら、描いた行を CPU に写して NumPy 版と同じ形 (`ReceivedField`) にまとめる。"""
        if not self.collect:
            return []
        ready = self.pending[: self._n_ready]
        del self.pending[: self._n_ready]
        out = self._rows[: self._n_draw].permute(0, 2, 1).double().cpu().numpy() if self._n_draw else None
        i = 0
        for ln in ready:
            if ln.row >= 0:
                self._add_row(ln, out[i])
                i += 1
            else:
                self._add_row(ln, None)
        return self._emit_ready()

    def capture(self) -> None:
        """段 1 と段 2 を CUDA Graph に取り込む (少なくとも 1 回 step() を済ませてから呼ぶ。状態は進まない)。"""
        g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            self.stage1()
        with torch.cuda.graph(g2):
            self.stage2()
        self.graphs = (g1, g2)

    def frame(self) -> torch.Tensor:
        """表示のバッファ (2H, W, 3) の Y / U / V (GPU)。"""
        return self.disp[: self.H2]
