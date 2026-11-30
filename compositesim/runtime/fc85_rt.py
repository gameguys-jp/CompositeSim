"""fc85 のタイミングの Ref-3 を本番のランタイムの形にする部分 (PLAN §6.3)。

分け方は Ref-3 (`ref3_rt.Ref3Split`) と同じで、区間内のエッジの位置がサンプルの相 (処理の先頭からの番号 mod 16) で変わる分を、
相ごとの入力の行列 (`lti.TapSystem.Bph`)・クランプの係数 (`ClampModel.taps_phased`)・F 群への論理入力の重みにする。
ここには `DigitalGpu` と同じ口のデジタル部 (タイミングのビットと画素の番号) と、分けた形を作る関数を置く。
"""

from __future__ import annotations

import numpy as np
import torch

from .ref1_gpu import LATENCY


class Fc85Digital:
    """`ref1_gpu.DigitalGpu` と同じ口 (`static`・`pack`・`codes`・`cfg`) の fc85 のデジタル部 (CPU)。

    画素の番号はラスタの番号 (ライン · 342 + ドット、DAC がコードを読まないドットは −1)。コードはラスタ全体 (262, 342, 3)。
    """

    def __init__(self, gen, names: list[str], codes: np.ndarray | None, T: float):
        self.gen, self.cfg, self.T = gen, gen.cfg, T
        self.names = names
        c = gen.cfg
        self.codes = torch.zeros((c.lines, c.dots_per_line, 3), dtype=torch.int64)
        if codes is not None:
            self.codes.copy_(torch.as_tensor(np.asarray(codes, dtype=np.int64)))

    def static(self, k: torch.Tensor, const_bits: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """(タイミングのビット (同期 + const_bits)、画素の番号) (int32)。区間 k の終わりに出ているドットの値。"""
        g = self.gen
        d = g._dot_at(np.asarray(k, dtype=np.int64), self.T)
        fd = np.mod(d, g.dots_per_frame)
        bits = np.full(len(fd), const_bits, dtype=np.int64) | (g.sync_dots[fd].astype(np.int64) << self.names.index("sync"))
        pix = np.where(g.dac_on[fd], fd, -1)
        return torch.as_tensor(bits.astype(np.int32)), torch.as_tensor(pix.astype(np.int32))

    def pack(self, codes: np.ndarray) -> torch.Tensor:
        """ラスタのコード (262, 342, 3) → 画素ごとの論理出力のビット (int32)。"""
        codes = np.asarray(codes, dtype=np.int64)
        out = np.zeros(codes.shape[:2], dtype=np.int64)
        for ci, ch in enumerate("rgb"):
            for i in range(self.cfg.dac_bits):
                out |= ((codes[..., ci] >> i) & 1) << self.names.index(f"{ch}{i}")
        return torch.as_tensor(out.reshape(-1).astype(np.int32))


def fc85_split(model, codes: np.ndarray | None = None, passes: int = 2, chunk: int = 32, seg: int = 32, clamp_tol: float = 1e-13, **kw):
    """`Fc85Model` を本番のランタイムの形に分けたもの (`Ref3Split`)。処理の区切りは `Fc85Generator.block_start` + LATENCY。
    chunk (b・n のチャンク、モード A) と seg (出力段の F 群の区間) はフレーム 477,888 サンプルの約数。

    clamp_tol: クランプの DAC のロジックの RC を遅れ 2 までに畳んで落とす分の上限 [V / サンプル]。区間の遅い位置 (τ = 0.68) の
    画素のエッジは次のサンプルまでに減りきらず 1.9e-14 (Ref-3 は 1e-15 以下)。V_x の漏れ (クランプの外で 1 サンプル 7e-7) で
    溜まっても 2.7e-8 V 以下。"""
    from .ref3_rt import Ref3Split

    gen = model.gen
    return Ref3Split(model, gen.samples_per_frame, codes, start=gen.block_start + LATENCY, passes=passes, chunk=chunk, seg=seg,
                     clamp_tol=clamp_tol, **kw)  # fmt: skip
