"""伝送路の GPU 版 (`channel.Channel` と同じ式。固定長 n のブロックで回す)。

- ケーブル: 反射の和の小数遅延 FIR (`Channel` と同じタップ)。
- クロストーク: ドットクロック (ラインに同期) で駆動した電源の回路 (ZOH、区間内のエッジは一定の位置 τ) × 結合係数。
- ハム: 絶対サンプル番号から float64 で位相を作る。
- 雑音: (seed, 絶対サンプル番号) で決まる正規乱数 (Philox)。NumPy 版とは乱数の列が違う (統計は同じ)。
"""

from __future__ import annotations

import numpy as np
import torch

from ..channel import Channel, ChannelConfig
from ..circuit.digital import DigitalConfig
from .lti import StreamLti, zoh_edge_system
from .ops import StreamFir, add_noise_


class ChannelGpu:
    def __init__(self, fs: float, config: ChannelConfig | None, n: int, digital: DigitalConfig | None = None, device="cuda"):
        self.ref = Channel(fs, config, digital)  # 係数と遅れ
        cfg = self.config = self.ref.config
        self.fs, self.n = float(fs), n
        dev = self.device = torch.device(device)
        self.latency = self.ref.latency
        self.fir = None if self.ref.fir is None else StreamFir(self.ref.fir.h, 0.0, n, dev)
        self.gain = getattr(self.ref, "gain", 1.0)
        self.k_dev = torch.zeros(1, dtype=torch.int64, device=dev)  # 次の入力の通し番号
        self._ar = torch.arange(n, dtype=torch.int64, device=dev)
        if cfg.crosstalk:
            dg = self.ref.dig
            T = 1.0 / fs
            d = dg.t_pd / T
            self._off = int(np.floor(d))
            tau = d - self._off
            self.pdn = StreamLti(zoh_edge_system(self.ref.pdn, tau, [True], [0]), n, device=dev)

    def _dot_clock(self, k: torch.Tensor) -> torch.Tensor:
        """`Channel.dot_clock` の値 (0/1)。エッジは偶数番 (k − off) の区間の τ の位置にある。"""
        dg = self.ref.dig
        c = torch.div(k - self._off, 2, rounding_mode="floor")
        pos = torch.remainder(c, self.config.counts_per_line)
        return (torch.remainder(pos - dg.pic_start, dg.dot_div) < (dg.dot_div + 1) // 2).float()

    def process(self, x: torch.Tensor) -> torch.Tensor:
        """x (n,) float32 (生成側の 75 Ω 終端の電圧) → 受像機の端子の電圧 (n,)。"""
        cfg = self.config
        k = self.k_dev + self._ar
        if cfg.crosstalk:
            u = 5.0 * self._dot_clock(k)
            x = x + cfg.crosstalk * self.pdn.step(u[:, None])[:, 0]
        y = self.gain * x if self.fir is None else self.fir(x)
        if cfg.hum_v:
            w = torch.remainder(2 * np.pi * cfg.hum_freq / self.fs * k.double() + cfg.hum_phase, 2 * np.pi)
            hum = torch.sin(w)
            for i, a in enumerate(cfg.hum_harmonics):
                hum = hum + a * torch.sin(torch.remainder((i + 2) * w, 2 * np.pi))
            y = y + (cfg.hum_v * hum).float()
        if cfg.noise_rms:
            y = y.clone() if y is x else y
            add_noise_(y, self.k_dev, cfg.seed, cfg.noise_rms)
        self.k_dev += self.n
        return y
