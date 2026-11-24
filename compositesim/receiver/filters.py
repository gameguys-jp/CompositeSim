"""受像機の速いパス (サンプル単位) の道具: FOH のフィルタ、補償の FIR、分数遅延。

すべてストリーム処理 (チャンクごとに呼び、状態を持ち越す) で、因果的 (未来のサンプルを使わない)。
受像機の回路は連続時間で定義し (`circuit.Circuit`)、入力 (帯域制限された信号の格子点の値) を
サンプル間で直線とみなして厳密に離散化する (`DiscreteFoh`)。直線補間の通過域の減衰 sinc²(f/fs) は、
入力に補償の FIR (`foh_compensator`、因果的にするため `COMP_LATENCY` サンプル遅れる) をかけて打ち消す。
"""

from __future__ import annotations

import numpy as np
import scipy.signal

from ..circuit.discretize import DiscreteFoh, ModalSystem, advance
from ..circuit.mna import StateSpace

COMP_HALF = 3  # 補償の FIR の片側のタップ数
COMP_LATENCY = COMP_HALF  # 補償の FIR の遅れ (サンプル)


def foh_compensator(half: int = COMP_HALF, band: float = 0.27) -> np.ndarray:
    """直線補間の減衰 sinc²(f/fs) を、正規化周波数 f/fs ∈ [0, band] で打ち消す対称 FIR (長さ 2·half + 1)。

    最小二乗で求める。band = 0.27 は 8fsc の格子で 7.7 MHz (映像の帯域の外まで)。
    """
    f = np.linspace(0.0, band, 400)
    target = 1.0 / np.sinc(f) ** 2
    k = np.arange(half + 1)
    A = np.cos(2 * np.pi * f[:, None] * k[None, :]) * np.where(k == 0, 1.0, 2.0)[None, :]
    c, *_ = np.linalg.lstsq(A, target, rcond=None)
    return np.concatenate([c[:0:-1], c])


class Fir:
    """因果的な FIR のストリーム処理: y[n] = Σ_m h[m] x[n − m]。"""

    def __init__(self, h: np.ndarray, x_init: float = 0.0):
        self.h = np.asarray(h, dtype=float)
        self.hist = np.full(len(self.h) - 1, float(x_init))

    def process(self, x: np.ndarray) -> np.ndarray:
        xb = np.concatenate([self.hist, x])
        y = np.convolve(xb, self.h, mode="valid")
        if len(self.hist):
            self.hist = xb[-len(self.hist) :]
        return y


class Delay:
    """整数サンプルの遅延。"""

    def __init__(self, n: int, x_init: float = 0.0):
        self.n = int(n)
        self.hist = np.full(self.n, float(x_init))

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.n == 0:
            return np.asarray(x, dtype=float).copy()
        xb = np.concatenate([self.hist, x])
        self.hist = xb[-self.n :]
        return xb[: len(x)]


def frac_delay_taps(mu: float, half: int = 16, beta: float = 8.0) -> np.ndarray:
    """分数遅延 μ (0 ≤ μ < 1) の窓つき sinc (Kaiser)。h[m] は x[n − m − (base − half + 1)] の係数 (長さ 2·half)。

    帯域制限された信号の値を、格子の間の時刻で求める (通過域の誤差は 0.3 fs まで 1e-5 程度)。
    """
    j = np.arange(-half + 1, half + 1)  # 遅延の整数部からのずれ
    x = j - mu
    wv = np.i0(beta * np.sqrt(np.clip(1.0 - (x / half) ** 2, 0.0, 1.0))) / np.i0(beta)  # 連続の Kaiser 窓
    h = np.sinc(x) * wv
    return h / h.sum()


class FracDelay:
    """帯域制限された信号の固定の遅延 d サンプル (小数可) のストリーム処理。d ≥ half が必要 (因果的)。"""

    def __init__(self, d: float, half: int = 16, x_init: float = 0.0):
        n_int = int(np.floor(d))
        mu = d - n_int
        if n_int < half:
            raise ValueError(f"遅延 {d} は窓の片側 {half} 以上にしてください")
        self.d = d
        if mu == 0.0:  # 整数の遅延 (8fsc の格子の 1H = 1820 サンプルなど)
            self.delay, self.fir = Delay(n_int, x_init), None
            return
        # y[n] = Σ_j h_j x[n − n_int − j]、j = −half+1..half → 整数の遅延 n_int − half + 1 の後に 2·half タップの FIR
        self.delay = Delay(n_int - half + 1, x_init)
        self.fir = Fir(frac_delay_taps(mu, half), x_init)

    def process(self, x: np.ndarray) -> np.ndarray:
        y = self.delay.process(x)
        return y if self.fir is None else self.fir.process(y)


class FohFilter:
    """回路 (1 入力 1 出力) を FOH で離散化したストリームのフィルタ。

    `process(u_drive, u_out)`: u_drive は状態を駆動する入力 (補償の FIR を通した値)、u_out は D 項に使う入力
    (格子点の値そのもの)。補償を使わないときは同じものを渡す。

    計算はモーダル形の並列和: 共役対のモードは実係数の 2 次の IIR、実のモードは 1 次の IIR にして
    (z_k = a z_{k−1} + Γ0 u_{k−1} + Γ1 u_k、y = Re(c z) と同じ)、実数の lfilter で回す。
    重根のブロック (上三角) は複素の漸化式 (`DiscreteFoh.run`) で回す。
    """

    def __init__(self, ss: StateSpace, T: float, x_init: float = 0.0):
        ms = ModalSystem.from_state_space(ss)
        self.model: DiscreteFoh = ms.discretize_foh(T)
        self.cont = ms
        self.D = float(ms.D[0, 0])
        self.sections: list[tuple[np.ndarray, np.ndarray]] = []
        self.zi: list[np.ndarray] = []
        self.blocks: list[tuple[int, int]] = []
        m = self.model
        for s, k in ms.blocks:
            if k > 1:
                self.blocks.append((s, k))
                continue
            a, c, g0, g1 = m.Phi[s, s], m.c[0, s], m.Gam0[s, 0], m.Gam1[s, 0]
            if ms.weight[s] == 2.0:
                b = np.array([(c * g1).real, (c * (g0 - g1 * np.conj(a))).real, (-c * g0 * np.conj(a)).real])
                den = np.array([1.0, -2.0 * a.real, abs(a) ** 2])
            else:
                b = np.array([(c * g1).real, (c * g0).real])
                den = np.array([1.0, -a.real])
            self.sections.append((b, den))
            self.zi.append(scipy.signal.lfilter_zi(b, den) * float(x_init))
        self.u_prev = np.array([float(x_init)])
        if self.blocks:
            self.z = self.model.initial_state(self.u_prev)

    def process(self, u_drive: np.ndarray, u_out: np.ndarray | None = None) -> np.ndarray:
        u = np.asarray(u_drive, dtype=float)
        if len(u) == 0:
            return np.zeros(0)
        uo = u if u_out is None else np.asarray(u_out, dtype=float)
        y = self.D * uo
        for i, (b, den) in enumerate(self.sections):
            yi, self.zi[i] = scipy.signal.lfilter(b, den, u, zi=self.zi[i])
            y = y + yi
        if self.blocks:
            m = self.model
            prev = np.concatenate([self.u_prev, u[:-1]])
            for s, k in self.blocks:
                sl = slice(s, s + k)
                v = np.outer(m.Gam0[sl, 0], prev) + np.outer(m.Gam1[sl, 0], u)
                z = advance(m.Phi[sl, sl], [(0, k)], v, self.z[sl])
                y = y + (m.c[0, sl] @ z).real
                self.z[sl] = z[:, -1]
        self.u_prev = u[-1:].copy()
        return y

    def group_delay(self, f: float, df: float = 1e3) -> float:
        """周波数 f での群遅延 (秒)。"""
        h = self.cont.freq_response(np.array([f - df, f + df]))[:, 0, 0]
        dphi = np.angle(h[1] / h[0])
        return float(-dphi / (2 * np.pi * 2 * df))

    def gain(self, f: float) -> complex:
        return complex(self.cont.freq_response(np.array([f]))[0, 0, 0])


def lowpass_fir_response(h: np.ndarray, f: np.ndarray) -> np.ndarray:
    """FIR の周波数応答 (正規化周波数 f/fs)。"""
    _, H = scipy.signal.freqz(h, worN=2 * np.pi * np.asarray(f))
    return H
