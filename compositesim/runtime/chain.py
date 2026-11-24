"""信号源 → 伝送路 → 受像機の実時間ランタイム (1 ブロック = 生成側の 1 フレーム)。

1 ブロックの流れ (CUDA Graph を使うとき):

    G1 (GPU): 信号源 (Ref-1 の回路、または固定メモリから転送した L0) → 伝送路 → 受像機の段 1 → 遅いパスの入力をホストへ
    CPU:      Rust の遅いパス (ラインごとの同期・クランプ・バースト PLL) → 段 2 の表を固定メモリに詰める
    G2 (GPU): 表を転送 → 受像機の段 2 (輝度・色・検波) → 表示のバッファ

GPU の時間 (G1 + G2) と CPU の時間 (遅いパス + 表) を `timings` に残す。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..channel import ChannelConfig
from ..color import KB, KG, KR, U_SCALE, V_SCALE
from ..receiver import ReceiverConfig
from .channel_gpu import ChannelGpu
from .receiver_rt import ReceiverRuntime


class HostSource:
    """CPU のフレーム (NumPy) の列を順に渡す信号源。prepare() で固定メモリ経由で GPU に写す。"""

    def __init__(self, frames, n: int, device="cuda"):
        self.frames = iter(frames)
        self.n = n
        self.host = torch.zeros(n, dtype=torch.float32, pin_memory=True)
        self.x = torch.zeros(n, dtype=torch.float32, device=device)

    def prepare(self) -> None:
        x = next(self.frames)
        if len(x) != self.n:
            raise ValueError("フレームの長さがブロック長と違います")
        self.host.numpy()[:] = x
        self.x.copy_(self.host, non_blocking=True)

    def step(self) -> torch.Tensor:
        return self.x


class Ref1Source:
    """Ref-1 の回路 (`Ref1Gpu`) を信号源にする。出力は 2 サンプル遅れるので、start をそのぶん進めておく。"""

    def __init__(self, gen):
        self.gen = gen

    def prepare(self) -> None:
        pass

    def step(self) -> torch.Tensor:
        return self.gen.step()


@dataclass
class StepTiming:
    gpu1_ms: float
    cpu_ms: float
    gpu2_ms: float
    wall_ms: float


@dataclass
class ChainRuntime:
    source: object
    fs: float
    n: int
    channel: ChannelConfig | None = None
    receiver: ReceiverConfig | None = None
    collect: bool = False
    lag: int = 4 * 910
    device: str = "cuda"
    timings: list[StepTiming] = field(default_factory=list)

    def __post_init__(self):
        self.ch = ChannelGpu(self.fs, self.channel, self.n, device=self.device)
        self.rx = ReceiverRuntime(self.fs, self.receiver, self.n, lag=self.lag, device=self.device, collect=self.collect)
        self.graphs = None
        self._ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def _g1(self) -> None:
        x = self.source.step()
        self.rx.x_in.copy_(self.ch.process(x))
        self.rx.stage1()

    def step(self) -> list:
        ev = self._ev
        t0 = time.perf_counter()
        self.source.prepare()
        ev[0].record()
        if self.graphs is None:
            self._g1()
        else:
            self.graphs[0].replay()
        ev[1].record()
        ev[1].synchronize()
        tc = time.perf_counter()
        self.rx.slow_and_tables()
        tc = time.perf_counter() - tc
        ev[2].record()
        if self.graphs is None:
            self.rx.stage2()
        else:
            self.graphs[1].replay()
        ev[3].record()
        out = self.rx._finish()
        ev[3].synchronize()
        self.timings.append(StepTiming(ev[0].elapsed_time(ev[1]), tc * 1e3, ev[2].elapsed_time(ev[3]), (time.perf_counter() - t0) * 1e3))
        return out

    def capture(self) -> None:
        """G1 と G2 を CUDA Graph に取り込む (少なくとも 1 回 step() を済ませてから)。"""
        g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            self._g1()
        with torch.cuda.graph(g2):
            self.rx.stage2()
        self.graphs = (g1, g2)

    def rgb(self) -> torch.Tensor:
        """表示のバッファの RGB (2H, W, 3)、0..1 (GPU)。`color.yuv_to_rgb` と同じ。"""
        d = self.rx.frame() / 100.0
        y, u, v = d[..., 0], d[..., 1], d[..., 2]
        b = y + u / U_SCALE
        r = y + v / V_SCALE
        g = (y - KR * r - KB * b) / KG
        return torch.stack([r, g, b], dim=-1)


def summarize(timings: list[StepTiming], skip: int = 2) -> dict[str, float]:
    t = timings[skip:] or timings
    return {k: float(np.median([getattr(s, k) for s in t])) for k in ("gpu1_ms", "cpu_ms", "gpu2_ms", "wall_ms")}
