"""軽い受像機 (段 2 を 4fsc で回す。低性能な GPU 向けのランタイムの参照。PLAN §4.3)。

段 1・遅いパス・表示の走査は `Receiver` と同じで、段 2 (速いパス 2) と表示の補間だけが違う:

- 段 2 の線形ブロック (輝度の路、色の BPF) は 8fsc のまま厳密に回し、1 行 = 2 サンプルの偶数番 (色) と、輝度の遅延に合う相
  (`ph_y`) の値だけを使う (本番のランタイムでは 2 サンプルを 1 行にまとめた系 `lti.lift2` にする。結果は同じ)。
- くし形 (1H)・検波・検波の LPF は 4fsc (行 m = 内部の番号 2m)。LPF は 2T で FOH の離散化をし直し、補償の FIR も 4fsc で通す
  (遅れが COMP_LATENCY 行 = 2·COMP_LATENCY サンプルになるので、表示の遅れ d_out と輝度の遅延をそのぶん足す)。
- 表示: 輝度は奇数番の 8fsc の点を半サンプルの補間 (窓つき sinc、片側 `HB_HALF`) で作り、`Receiver` と同じ 8fsc の 3 次補間。
  色 (帯域 1 MHz ほど) は 4fsc の点の 3 次補間。

失うのは、8fsc の表示にある 7.2 MHz (4fsc のナイキスト) より上の成分 (くし形が輝度を打ち消せないときに色の BPF の裾から
輝度に入る分など。8fsc の表示でも画素の点で折り返している) と、検波の 2fsc の成分の形。Ref-1 の鎖で表示の差は
PSNR (Y) 42〜66 dB、U・V は 0.15 IRE 以下 (`test_receiver_light.py`)。
"""

from __future__ import annotations

import numpy as np

from ..timing import VOLTS_PER_IRE
from .filters import COMP_LATENCY, Delay, Fir, FohFilter, FracDelay, foh_compensator, frac_delay_taps
from .receiver import Receiver, ReceiverConfig, _Buffer, _cubic_weights

HB_HALF = 8  # 輝度の半サンプルの補間の片側のタップ数 (4 では Ref-1 の雑音の絵で PSNR 46 → 42 dB)


class LightReceiver(Receiver):
    """段 2 を 4fsc で回す受像機 (`Receiver` と同じ設定・較正)。"""

    def __init__(self, fs: float, config: ReceiverConfig | None = None):
        super().__init__(fs, config)
        cfg = self.config
        T2 = 2.0 / fs
        self.f_u4, self.f_v4 = FohFilter(self.ss_lpf, T2), FohFilter(self.ss_lpf, T2)
        h = foh_compensator()
        self.comp_u4, self.comp_v4 = Fir(h), Fir(h)
        ny8 = self.n_y + COMP_LATENCY  # 輝度を色にそろえる遅延 (8fsc のサンプル)
        self.ph_y = ny8 % 2  # 輝度を取る相
        self.ny_rows = (ny8 + self.ph_y) // 2  # 行 m の輝度 = 相 ph_y の行 m − ny_rows の値
        self.delay_y4 = Delay(self.ny_rows)
        if cfg.yc == "comb":
            self.comb4 = FracDelay(cfg.comb_delay * fs / 2)
            self.comb4y = FracDelay(cfg.comb_delay * fs / 2) if self.ph_y else None
        self.d_out4 = self.d_out + COMP_LATENCY
        self.hb = frac_delay_taps(0.5, HB_HALF)  # 位置 p − 1/2 の値 = Σ_j hb[j] x[p − j] (j = −HB_HALF+1 … HB_HALF)
        self.b4 = _Buffer(["Y", "U", "V"])  # 行 m = 内部の番号 2m

    def _stage2(self, s_end: int) -> None:
        cfg = self.config
        s0 = self.s2  # いつも偶数
        s_end -= s_end % 2
        if s_end <= s0:
            return
        k = np.arange(s0, s_end).astype(float)
        a = self.b1.get("hp", s0, s_end)
        if cfg.clamp:
            a = a + self._clamp_at(k)
        ac, ad = self.comp_a.process(a), self.delay_a.process(a)
        y8 = self.f_luma.process(ac, ad)
        c8 = self.f_chroma2.process(ac, ad)
        c = c8[0::2]
        y = y8[self.ph_y :: 2]
        if cfg.yc == "comb":
            c = 0.5 * (c - self.comb4.process(c))
            cy = c if self.ph_y == 0 else 0.5 * (c8[1::2] - self.comb4y.process(c8[1::2]))
            y = y - self.comb_gain * cy
        k4 = k[0::2]
        phi, g, on = self.carrier.lookup(k4 - COMP_LATENCY)
        cg = 2.0 * g * on * cfg.saturation * c
        hue = np.radians(cfg.hue_deg)
        pu = cg * np.sin(phi + hue)
        pv = cg * np.cos(phi + hue)
        u = self.f_u4.process(self.comp_u4.process(pu), pu)
        v = self.f_v4.process(self.comp_v4.process(pv), pv)
        y = self.delay_y4.process(y)
        if s0 == 0:
            self.b4.start = 0
        self.b4.append(Y=cfg.contrast * y / VOLTS_PER_IRE + cfg.brightness, U=cfg.contrast * u / VOLTS_PER_IRE,
                       V=cfg.contrast * v / VOLTS_PER_IRE)  # fmt: skip
        self.s2 = s_end

    def _luma8(self, d: np.ndarray, k: np.ndarray) -> np.ndarray:
        """8fsc の番号 k (整数) の輝度: 偶数はその行、奇数は半サンプルの補間。"""
        out = np.empty(len(k))
        e = (k % 2) == 0
        out[e] = d[k[e] // 2 - self.b4.start]
        p = (k[~e] + 1) // 2 - self.b4.start
        acc = np.zeros(len(p))
        for i, j in enumerate(range(-HB_HALF + 1, HB_HALF + 1)):
            acc = acc + self.hb[i] * d[p - j]
        out[~e] = acc
        return out

    def _render(self) -> None:
        cfg = self.config
        W = cfg.width
        xf = (np.arange(W) + 0.5) / W
        look = 2 * HB_HALF + 3
        while self.pending:
            ln = self.pending[0]
            if ln.row >= 0:
                th = (self.h_sample0 + xf * self.h_span) / self.P_nom
                t = ln.t_scan + th * ln.period + self.d_out4
                if np.ceil(t[-1]) + look > self.s2:
                    break
                if np.floor(t[0]) - 1 - 2 * HB_HALF < 0:  # 流れの先頭より前 (本番の表の gone と同じ)
                    self._add_row(ln, np.zeros((3, W)))
                    self.pending.pop(0)
                    continue
                i = np.floor(t).astype(np.int64)
                w = _cubic_weights(t - i)
                Y = sum(w[:, a] * self._luma8(self.b4.data["Y"], i - 1 + a) for a in range(4))
                u = t / 2
                j = np.floor(u).astype(np.int64)
                wc = _cubic_weights(u - j)
                base = j - 1 - self.b4.start
                U, V = (sum(wc[:, a] * self.b4.data[nm][base + a] for a in range(4)) for nm in ("U", "V"))
                self._add_row(ln, np.array([Y, U, V]))
            else:
                self._add_row(ln, None)
            self.pending.pop(0)

    def _trim(self) -> None:
        keep1 = min(self.s2, int(self.afc.win_start)) - 64
        self.b1.trim(max(keep1, self.b1.start))
        if self.pending:
            ln = self.pending[0]
            keep2 = int(ln.t_scan + self.h_sample0 * ln.period / self.P_nom + self.d_out4) - 64
        else:
            keep2 = self.s2 - 64
        keep = (min(keep2, self.s2 - 64) - 2 * HB_HALF) // 2
        self.b4.trim(max(keep, self.b4.start))
