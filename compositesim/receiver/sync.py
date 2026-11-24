"""受像機の同期系: 同期分離 (サンプル単位)、V 積分と V 発振、H-AFC (ライン単位)。

時刻はすべて受像機の内部のサンプル番号 (小数) で表す。

- `SyncSeparator` (速いパス): 同期先端の検出 (理想ダイオード + 放電の時定数) と、先端から一定の電圧上で切る
  ヒステリシスつきの比較器。出力は同期の立ち下がり・立ち上がりの時刻 (サンプル間は直線補間)。
- `VIntegrator` (遅いパス): 分離した同期 (0 / 1) を RC で積分し、しきい値を越えた時刻を返す (区間ごとに厳密)。
- `VOscillator` (遅いパス): 自走の周期 `T_V0` ののこぎり波。積分の出力がしきい値を越えたとき、
  位相が窓 (`window` 以上) にあれば帰線する (同期)。窓の外なら無視し、位相 1 で自走の帰線をする。
- `HAfc` (遅いパス、1 ラインに 1 回): のこぎり波 × 同期パルスの位相比較 (積分は解析的) と、
  比例 + 積分のループフィルタ (電荷のインパルス) で H 発振の位相と周期を更新する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class SyncSeparator:
    """同期分離 (ストリーム)。

    - 同期先端の保持: L_k = V_b + min(r (L_{k−1} − V_b), v_k − V_b)、r = e^{−1/τ} (理想ダイオードで充電、τ で放電)。
    - 比較器: v < L + slice − h/2 で同期 (1)、v > L + slice + h/2 で同期の終わり (0)。
    """

    def __init__(self, tip_tau: float, slice_v: float, hyst_v: float, bleed_v: float = 0.0):
        self.tau = float(tip_tau)  # サンプル
        self.slice = float(slice_v)
        self.hyst = float(hyst_v)
        self.bleed = float(bleed_v)
        self.M = 0.0  # L − V_b (直前のサンプル)
        self.low = False  # 比較器の状態 (True = 同期中)
        self.k_next = 0  # 次に来るサンプルの番号
        self.v_last = None
        self.thr_last = None
        self.edges_t: list[np.ndarray] = []
        self.edges_lvl: list[np.ndarray] = []
        self._t = np.zeros(0)
        self._lvl = np.zeros(0, dtype=np.int8)
        self.level0 = 0  # 保存している最初のエッジより前の値

    def process(self, v: np.ndarray) -> None:
        v = np.asarray(v, dtype=float)
        n = len(v)
        if n == 0:
            return
        L = np.empty(n)
        block = max(1, int(200 * self.tau))
        M = self.M
        for s in range(0, n, block):
            u = v[s : s + block] - self.bleed
            k = np.arange(1, len(u) + 1, dtype=float)
            g = np.exp(k / self.tau)  # r^{−k}
            m = np.minimum.accumulate(np.minimum(u * g, M))  # M_{s−1} を r^0 で始める
            Mb = m / g
            L[s : s + len(u)] = Mb + self.bleed
            M = Mb[-1]
        self.M = M
        thr = L + self.slice
        lo_thr, hi_thr = thr - 0.5 * self.hyst, thr + 0.5 * self.hyst
        ev = np.where(v < lo_thr, 1, np.where(v > hi_thr, 0, -1)).astype(np.int8)
        idx = np.where(ev >= 0, np.arange(n), -1)
        idx = np.maximum.accumulate(idx)
        state = np.where(idx >= 0, ev[np.maximum(idx, 0)], 1 if self.low else 0).astype(np.int8)
        prev_state = np.concatenate([[1 if self.low else 0], state[:-1]])
        k_ch = np.nonzero(state != prev_state)[0]
        if len(k_ch):
            v_prev = np.concatenate([[v[0] if self.v_last is None else self.v_last], v[:-1]])
            lo_prev = np.concatenate([[lo_thr[0] if self.thr_last is None else self.thr_last - 0.5 * self.hyst], lo_thr[:-1]])
            hi_prev = np.concatenate([[hi_thr[0] if self.thr_last is None else self.thr_last + 0.5 * self.hyst], hi_thr[:-1]])
            falling = state[k_ch] == 1
            e1 = np.where(falling, v[k_ch] - lo_thr[k_ch], v[k_ch] - hi_thr[k_ch])
            e0 = np.where(falling, v_prev[k_ch] - lo_prev[k_ch], v_prev[k_ch] - hi_prev[k_ch])
            den = e0 - e1
            frac = np.where(np.abs(den) > 1e-30, e0 / np.where(den == 0, 1.0, den), 1.0)
            t = self.k_next + k_ch - 1 + np.clip(frac, 0.0, 1.0)
            self._t = np.concatenate([self._t, t])
            self._lvl = np.concatenate([self._lvl, state[k_ch]])
        self.low = bool(state[-1])
        self.v_last = float(v[-1])
        self.thr_last = float(thr[-1])
        self.k_next += n

    @property
    def edge_times(self) -> np.ndarray:
        return self._t

    @property
    def edge_levels(self) -> np.ndarray:
        return self._lvl

    def level_at(self, t: float) -> int:
        i = int(np.searchsorted(self._t, t, side="right")) - 1
        return int(self._lvl[i]) if i >= 0 else self.level0

    def pulses(self, s: float, e: float) -> np.ndarray:
        """区間 [s, e] にかかる同期パルスを、区間で切った (開始, 終了) の配列 (形 (n, 2)) で返す。"""
        t, lv = self._t, self._lvl
        i0 = int(np.searchsorted(t, s, side="right"))
        i1 = int(np.searchsorted(t, e, side="right"))
        start = s if self.level_at(s) == 1 else None
        out = []
        for i in range(i0, i1):
            if lv[i] == 1:
                start = t[i]
            elif start is not None:
                out.append((start, t[i]))
                start = None
        if start is not None:
            out.append((start, e))
        return np.array(out, dtype=float).reshape(-1, 2)

    def trim(self, before: float) -> None:
        """時刻 before より前のエッジを捨てる (それ以前の値は `level0` に残す)。"""
        i = int(np.searchsorted(self._t, before, side="left"))
        if i > 0:
            self.level0 = int(self._lvl[i - 1])
            self._t = self._t[i:]
            self._lvl = self._lvl[i:]


class VIntegrator:
    """同期の積分 (RC、時定数 τ サンプル)。区間ごとに一定の入力なので厳密に解く。

    出力がしきい値 `thr` を上へ越えた時刻を返す。一度越えたら `rearm` を下回るまで次を出さない。
    """

    def __init__(self, tau: float, thr: float, rearm: float):
        self.tau, self.thr, self.rearm = float(tau), float(thr), float(rearm)
        self.t = 0.0
        self.v = 0.0
        self.armed = True
        self.vmax = 0.0  # 直近の `advance` の区間での最大値

    def advance(self, t_end: float, sep: SyncSeparator) -> list[float]:
        """時刻 t_end まで進め、しきい値を越えた時刻のリストを返す。"""
        out: list[float] = []
        t_e = sep.edge_times
        i = int(np.searchsorted(t_e, self.t, side="right"))
        level = sep.level_at(self.t)
        t = self.t
        v = self.v
        vmax = v
        while t < t_end:
            t_next = t_e[i] if i < len(t_e) and t_e[i] < t_end else t_end
            dt = t_next - t
            if level == 1:
                if self.armed and v < self.thr:
                    tc = self.tau * np.log((1.0 - v) / (1.0 - self.thr))
                    if tc <= dt:
                        out.append(t + tc)
                        self.armed = False
                v_new = 1.0 + (v - 1.0) * np.exp(-dt / self.tau)
                vmax = max(vmax, v_new)
            else:
                v_new = v * np.exp(-dt / self.tau)
                if not self.armed and v_new < self.rearm:
                    self.armed = True
            v, t = v_new, t_next
            if i < len(t_e) and t_next == t_e[i]:
                level = int(sep.edge_levels[i])
                i += 1
        self.t, self.v, self.vmax = t, v, vmax
        return out


class VOscillator:
    """V 発振 (トリガつきのこぎり波)。周期 `period` (サンプル)、トリガを受け付ける位相 `window`。"""

    def __init__(self, period: float, window: float, t_start: float = 0.0):
        self.period = float(period)
        self.window = float(window)
        self.t_start = float(t_start)  # 直近の帰線 (のこぎり波の始まり)
        self.retraces: list[tuple[float, bool]] = []  # (時刻, 同期による帰線か)

    def phase(self, t: float) -> float:
        return (t - self.t_start) / self.period

    def advance(self, t_end: float, triggers: list[float]) -> list[tuple[float, bool]]:
        """t_end まで進める。triggers (昇順) は積分の出力がしきい値を越えた時刻。新しい帰線を返す。"""
        new: list[tuple[float, bool]] = []
        trig = sorted(triggers)
        j = 0
        while True:
            t_free = self.t_start + self.period
            t_trig = trig[j] if j < len(trig) else np.inf
            if t_trig <= t_free and t_trig <= t_end:
                if self.phase(t_trig) >= self.window:
                    self.t_start = t_trig
                    new.append((t_trig, True))
                j += 1
                continue
            if t_free <= t_end:
                self.t_start = t_free
                new.append((t_free, False))
                continue
            break
        self.retraces.extend(new)
        return new


@dataclass
class AfcResult:
    t_ref: float  # このラインの基準 (同期パルスの中心が来るはずの時刻、キックの前)
    t_ref_new: float  # キックの後の基準 (このラインの走査の基準)
    period: float  # キックの後の周期
    error: float  # 位相比較の出力 (標準の同期パルスの中心のずれに換算、サンプル)
    gated: bool


class HAfc:
    """H-AFC。

    位相比較: 参照ののこぎり波 r(t) は、基準 t_ref の前後 ±W で −1 → +1 の急な部分、残り (前のラインの終わりから
    t_ref − W まで) で +1 → −1 の緩やかな部分 (帰線パルスを積分した波形)。比較の出力は
    q = ∫ s(t) r(t) dt (s = 分離した同期)。区間は前のラインの窓の終わりから t_ref + W まで (時間を重ならず覆う)。
    出力を標準の同期パルス (幅 w_nom) の中心のずれに換算する: ê = q W / w_nom。

    ループ: 電荷 ê を t_ref に置いたインパルスとみなすと、比例の路 (R2) は位相のキック a·ê、積分の路 (C1) は
    周期の変化 b·ê になる (区間で厳密)。a = 2ζω_nP、b = (ω_nP)² (P = 1 ラインの時間)。
    周期は発振器の可変範囲 [P_0/(1 + r), P_0/(1 − r)] に制限する。
    """

    def __init__(self, P0: float, W: float, w_nom: float, a: float, b: float, rng: float, t_ref0: float):
        self.P0 = float(P0)
        self.W = float(W)
        self.w_nom = float(w_nom)
        self.a, self.b = float(a), float(b)
        self.P_min, self.P_max = self.P0 / (1.0 + rng), self.P0 / (1.0 - rng)
        self.P = self.P0
        self.t_ref = float(t_ref0)
        self.win_start = self.t_ref - self.P + self.W

    @property
    def window_end(self) -> float:
        return self.t_ref + self.W

    def phase_detector(self, pulses: np.ndarray) -> float:
        """窓 [win_start, t_ref + W] の中のパルスに対する q W / w_nom。"""
        s0, tr, W = self.win_start, self.t_ref, self.W
        pieces = []
        if tr - W > s0:
            pieces.append((s0, tr - W, 1.0, -1.0))  # 緩やかな部分
            pieces.append((tr - W, tr + W, -1.0, 1.0))
        else:
            pieces.append((s0, tr + W, -1.0 + 2.0 * (s0 - (tr - W)) / (2 * W), 1.0))
        q = 0.0
        for a, b in pulses:
            for x0, x1, r0, r1 in pieces:
                lo, hi = max(a, x0), min(b, x1)
                if hi <= lo:
                    continue
                slope = (r1 - r0) / (x1 - x0)
                # ∫_lo^hi r0 + slope (t − x0) dt
                q += (r0 - slope * x0) * (hi - lo) + 0.5 * slope * (hi * hi - lo * lo)
        return q * W / self.w_nom

    def step(self, pulses: np.ndarray, gated: bool) -> AfcResult:
        e = 0.0 if gated else float(np.clip(self.phase_detector(pulses), -0.5 * self.P0, 0.5 * self.P0))
        t_ref = self.t_ref
        t_new = t_ref + self.a * e
        self.P = float(np.clip(self.P + self.b * e, self.P_min, self.P_max))
        self.win_start = self.window_end
        self.t_ref = t_new + self.P
        return AfcResult(t_ref, t_new, self.P, e, gated)
