"""伝送路 (Phase 5): 生成側の出力 → ケーブル → 受像機の端子。

入力は生成側の出力を 75 Ω で終端したときの電圧 v_term (= 出力抵抗 75 Ω の開放電圧の半分)。出力は受像機の端子の電圧。

- ケーブル: 無損失の伝送線路 (特性インピーダンス Z0、片道の遅延 τ = 長さ / (速度係数 · c))。
  両端は抵抗 (送り端の出力抵抗 R_s、受け端の終端 R_L) で、反射係数 Γ_s = (R_s − Z0)/(R_s + Z0)、
  Γ_L = (R_L − Z0)/(R_L + Z0)。特性曲線の方法 (Branin) で厳密に解くと、受け端の電圧は
      v_L(t) = (1 + Γ_L) Σ_n (Γ_s Γ_L)^n a(t − (2n+1)τ)、 a = 2 v_term Z0 / (R_s + Z0)
  (a は整合した線路に送り込む進行波)。両端とも整合していないと、2τ ごとに反射が戻ってゴーストになる。
  遅延は小数のサンプルなので、帯域制限の補間 (窓つき sinc) で求め、因果的にするため `latency` サンプル遅らせる。
  出力抵抗を変えても、生成側の開放電圧 (2 v_term) は変わらないとみなす。
- クロストーク (ジェイルバー): デジタル部のドットクロック (ラインに同期) の充放電の電流が電源網 (`supply_network`) を揺らし、
  その揺れが結合係数 `crosstalk` で映像に乗る (送り端で加わる、重ね合わせ)。
- 雑音: 白色ガウス雑音 (受け端で実効値 `noise_rms` V)。
- ハム: 電源周波数とその高調波 (グラウンドループ、受け端で加わる)。時刻は通しのサンプル番号で決める (フィールドをまたいで連続)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .circuit.digital import COUNTS_PER_LINE, DigitalConfig
from .circuit.discretize import DiscreteModal, ModalSystem
from .circuit.library import supply_network
from .circuit.mna import compile_circuit
from .receiver.filters import Fir, frac_delay_taps

C_LIGHT = 299_792_458.0
FIR_HALF = 16


@dataclass(frozen=True)
class ChannelConfig:
    length: float = 0.0  # ケーブルの長さ (m)
    velocity_factor: float = 0.66
    z0: float = 75.0
    r_source: float = 75.0  # 送り端の出力抵抗 (Ω)
    r_load: float = 75.0  # 受け端の終端 (Ω)。終端なし (高インピーダンス) なら 1e4 など
    max_echoes: int = 64
    noise_rms: float = 0.0  # V
    seed: int = 0
    hum_v: float = 0.0  # ハムの片振幅 (V)
    hum_freq: float = 60.0  # 電源周波数 (東日本 50 Hz、西日本 60 Hz)
    hum_phase: float = 0.0  # rad
    hum_harmonics: tuple[float, ...] = ()  # 2 次、3 次、… の相対振幅
    crosstalk: float = 0.0  # 電源の揺れ → 映像の結合係数
    counts_per_line: int = COUNTS_PER_LINE  # ドットクロックをラインに同期させる主クロックのカウント数

    @property
    def delay(self) -> float:
        """片道の遅延 (秒)。"""
        return self.length / (self.velocity_factor * C_LIGHT)

    @property
    def gamma_source(self) -> float:
        return (self.r_source - self.z0) / (self.r_source + self.z0)

    @property
    def gamma_load(self) -> float:
        return (self.r_load - self.z0) / (self.r_load + self.z0)

    def echoes(self) -> tuple[np.ndarray, np.ndarray]:
        """(遅延 [s], 利得) の列。直接の到達 (n = 0) と、往復ごとの反射。"""
        gs, gl = self.gamma_source, self.gamma_load
        a = 2.0 * self.z0 / (self.r_source + self.z0)
        r = gs * gl
        n_e = 1
        if r != 0.0:
            n_e = int(min(self.max_echoes, max(1, np.ceil(np.log(1e-6) / np.log(abs(r)))) + 1)) if abs(r) < 1 else self.max_echoes
        n = np.arange(n_e)
        return (2 * n + 1) * self.delay, (1.0 + gl) * a * r**n


def cable_response(cfg: ChannelConfig, t: np.ndarray, signal) -> np.ndarray:
    """連続時間の厳密解: 時刻 t の受け端の電圧 (signal は v_term(t) を返す関数)。比較用。"""
    d, g = cfg.echoes()
    return sum(gi * signal(t - di) for di, gi in zip(d, g))


class Channel:
    """伝送路のストリーム処理。`process(x)` を順に呼ぶ (x は生成側の出力 v_term の続き)。"""

    def __init__(self, fs: float, config: ChannelConfig | None = None, digital: DigitalConfig | None = None):
        cfg = self.config = config or ChannelConfig()
        self.fs = float(fs)
        self.n_in = 0  # 次の入力サンプルの通し番号
        self.chunk = 0
        d, g = cfg.echoes()
        ds = d * fs
        if cfg.length == 0.0:
            self.fir = None
            self.gain = float(g.sum())
            self.latency = 0
        else:
            L = FIR_HALF
            self.latency = L
            n_taps = int(np.floor(ds.max() + L)) + FIR_HALF + 1
            h = np.zeros(n_taps)
            for di, gi in zip(ds + L, g):
                n_int = int(np.floor(di))
                taps = frac_delay_taps(di - n_int, FIR_HALF)
                h[n_int - FIR_HALF + 1 : n_int + FIR_HALF + 1] += gi * taps
            self.fir = Fir(h)
        # クロストーク
        self.dig = digital or DigitalConfig()
        if cfg.crosstalk:
            ms = ModalSystem.from_state_space(compile_circuit(supply_network()))
            self.pdn: DiscreteModal = ms.discretize(1.0 / fs)
            self.pdn_z = self.pdn.initial_state(np.zeros(1))
            self.pdn_u = np.zeros(1)

    def dot_clock(self, n0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """ドットクロック (ラインに同期、主クロック 4fsc の dot_div 分周) の値 (0/1) と区間内のエッジ位置。

        主クロックの立ち上がりは偶数番のサンプル、出力は t_pd 遅れる (`TimingGenerator.signals` と同じ約束)。
        """
        cfg = self.dig
        T = 1.0 / self.fs
        d = cfg.t_pd / T
        off = int(np.floor(d))
        tau = d - off
        k = np.arange(n0, n0 + n) - off

        def level(c):
            pos = c % self.config.counts_per_line
            return (((pos - cfg.pic_start) % cfg.dot_div) < (cfg.dot_div + 1) // 2).astype(float)

        vals = level(np.floor_divide(k, 2))
        prev = level(np.floor_divide(k - 1, 2))
        edge = (k % 2 == 0) & (vals != prev)
        return vals, np.where(edge, tau, 0.0)

    def crosstalk_voltage(self, n0: int, n: int) -> np.ndarray:
        """電源の揺れ × 結合係数 (V)。"""
        vals, tau = self.dot_clock(n0, n)
        u = 5.0 * vals[None, :]
        y, self.pdn_z = self.pdn.simulate(u, tau=tau[None, :], z0=self.pdn_z, u_prev=self.pdn_u)
        self.pdn_u = u[:, -1].copy()
        return self.config.crosstalk * y[0]

    def process(self, x: np.ndarray) -> np.ndarray:
        cfg = self.config
        x = np.asarray(x, dtype=float)
        n = len(x)
        n0 = self.n_in
        if cfg.crosstalk:
            x = x + self.crosstalk_voltage(n0, n)
        y = self.gain * x if self.fir is None else self.fir.process(x)
        k = np.arange(n0, n0 + n)  # 出力の通し番号
        if cfg.hum_v:
            t = k / self.fs
            w = 2 * np.pi * cfg.hum_freq * t + cfg.hum_phase
            hum = np.sin(w)
            for i, a in enumerate(cfg.hum_harmonics):
                hum += a * np.sin((i + 2) * w)
            y = y + cfg.hum_v * hum
        if cfg.noise_rms:
            rng = np.random.default_rng([cfg.seed, self.chunk])
            y = y + cfg.noise_rms * rng.standard_normal(n)
        self.n_in += n
        self.chunk += 1
        return y
