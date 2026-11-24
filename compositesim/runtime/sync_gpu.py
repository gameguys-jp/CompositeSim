"""同期分離の GPU 実装 (Triton、`receiver.sync.SyncSeparator` と同じ式)。

逐次の式を、結合的な演算のスキャン (ブロック内は `tl.associative_scan`、ブロックをまたぐ部分は 1 ブロックのスキャン)
に直して並列に計算する。CPU との同期を挟まないので、CUDA Graph にそのまま載せられる。

- 先端の保持: M_k = min(r M_{k−1}, u_k) (u = v − V_b)。サンプル k の写像 x ↦ min(e^ℓ x, b) (ℓ = ln r、b = u_k) の合成
  (ℓ1, b1) の後に (ℓ2, b2) = (ℓ1 + ℓ2, min(e^{ℓ2} b1, b2)) は結合的。減衰を対数 ℓ の和で持つのは、r^j を掛け算の
  連鎖で作ると r の丸め δ が j 倍になり、しきい値が δ·τ/e (τ は数千サンプル) ずれてエッジが 1e-3 サンプル動くため
  (対数の和なら誤差は |ℓ| e^ℓ eps ≤ eps/e)。
- 比較器 (ヒステリシス): イベント e_k = 1 (v < 下のしきい値)、0 (v > 上のしきい値)、−1 (その間)。状態は最後のイベント
  (合成: 後のイベントが −1 でなければそれ)。
- エッジ: 状態の変わったサンプル k で、前後のサンプルのしきい値との差を直線補間した位置 (k − 1 + frac)。
  固定長のバッファに (k, frac, レベル) を書き (`tl.atomic_add` で場所を取るので順不同)、k で並べ直す。

状態 (先端の保持の M、比較器の状態、直前のサンプルの v としきい値、次のサンプルの番号) は GPU のテンソルで持ち、
呼び出しごとにその場で更新する。
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _decay_min(l1, b1, l2, b2):
    return l1 + l2, tl.minimum(tl.exp(l2) * b1, b2)


@triton.jit
def _last_event(e1, e2):
    return tl.where(e2 >= 0, e2, e1)


@triton.jit
def _tip_local(v_ptr, n, lnr, bleed, agg_a_ptr, agg_b_ptr, BLOCK: tl.constexpr):
    """ブロック内の (ℓ, b) の合成をブロックの集約として書く。"""
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    u = tl.load(v_ptr + i, mask=m, other=0.0) - bleed
    a = tl.where(m, lnr, 0.0)
    b = tl.where(m, u, 1e30)
    A, B = tl.associative_scan((a, b), 0, _decay_min)
    last = tl.arange(0, BLOCK) == BLOCK - 1
    tl.store(agg_a_ptr + pid + tl.arange(0, BLOCK) * 0, A, mask=last)
    tl.store(agg_b_ptr + pid + tl.arange(0, BLOCK) * 0, B, mask=last)


@triton.jit
def _tip_blocks(agg_a_ptr, agg_b_ptr, nb, m_state_ptr, mstart_ptr, NB: tl.constexpr):
    """ブロックの集約をスキャンし、各ブロックの先頭の M (直前の値) を書く。状態の M を最後の値に更新する。"""
    j = tl.arange(0, NB)
    m = j < nb
    a = tl.load(agg_a_ptr + j, mask=m, other=0.0)
    b = tl.load(agg_b_ptr + j, mask=m, other=1e30)
    A, B = tl.associative_scan((a, b), 0, _decay_min)
    M0 = tl.load(m_state_ptr)
    Mend = tl.minimum(tl.exp(A) * M0, B)  # ブロック j の終わりの M
    # 排他的: ブロック j の先頭の直前は、ブロック j − 1 の終わり
    tl.store(mstart_ptr + j + 1, Mend, mask=j + 1 < nb)
    tl.store(mstart_ptr + j * 0, M0 + 0.0 * Mend, mask=j == 0)
    tl.store(m_state_ptr + j * 0, Mend, mask=j == nb - 1)


@triton.jit
def _cmp_local(v_ptr, n, lnr, bleed, slice_v, hyst, mstart_ptr, thr_ptr, agg_e_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(v_ptr + i, mask=m, other=0.0)
    a = tl.where(m, lnr, 0.0)
    b = tl.where(m, v - bleed, 1e30)
    A, B = tl.associative_scan((a, b), 0, _decay_min)
    Ms = tl.load(mstart_ptr + pid)
    M = tl.minimum(tl.exp(A) * Ms, B)
    thr = M + bleed + slice_v
    tl.store(thr_ptr + i, thr, mask=m)
    ev = tl.where(v < thr - 0.5 * hyst, 1, tl.where(v > thr + 0.5 * hyst, 0, -1))
    ev = tl.where(m, ev, -1)
    E = tl.associative_scan(ev, 0, _last_event)
    last = tl.arange(0, BLOCK) == BLOCK - 1
    tl.store(agg_e_ptr + pid + tl.arange(0, BLOCK) * 0, E, mask=last)


@triton.jit
def _cmp_blocks(agg_e_ptr, nb, low_ptr, sstart_ptr, NB: tl.constexpr):
    j = tl.arange(0, NB)
    m = j < nb
    e = tl.load(agg_e_ptr + j, mask=m, other=-1)
    E = tl.associative_scan(e, 0, _last_event)
    low0 = tl.load(low_ptr)
    S = tl.where(E >= 0, E, low0)  # ブロック j の終わりの状態
    tl.store(sstart_ptr + j + 1, S, mask=j + 1 < nb)
    tl.store(sstart_ptr + j * 0, low0 + 0 * S, mask=j == 0)
    tl.store(low_ptr + j * 0, S, mask=j == nb - 1)


@triton.jit
def _edges(v_ptr, thr_ptr, n, hyst, sstart_ptr, prev_ptr, count_ptr, ek_ptr, ef_ptr, el_ptr, max_edges, BLOCK: tl.constexpr):
    """状態の変わったサンプルのエッジを書く。prev = [直前の v、直前のしきい値] (NaN なら最初のサンプルの値を使う)。"""
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(v_ptr + i, mask=m, other=0.0)
    thr = tl.load(thr_ptr + i, mask=m, other=0.0)
    ev = tl.where(v < thr - 0.5 * hyst, 1, tl.where(v > thr + 0.5 * hyst, 0, -1))
    ev = tl.where(m, ev, -1)
    E = tl.associative_scan(ev, 0, _last_event)
    S0 = tl.load(sstart_ptr + pid)
    state = tl.where(E >= 0, E, S0)
    # 直前のサンプルの状態: ブロック内で 1 つずらす (先頭はブロックの直前の状態)
    vp_last = tl.load(prev_ptr)
    tp_last = tl.load(prev_ptr + 1)
    v0 = tl.load(v_ptr)
    t0 = tl.load(thr_ptr)
    vp_last = tl.where(vp_last != vp_last, v0, vp_last)
    tp_last = tl.where(tp_last != tp_last, t0, tp_last)
    ip = i - 1
    vp = tl.load(v_ptr + ip, mask=m & (ip >= 0), other=0.0)
    tp = tl.load(thr_ptr + ip, mask=m & (ip >= 0), other=0.0)
    vp = tl.where(ip >= 0, vp, vp_last)
    tp = tl.where(ip >= 0, tp, tp_last)
    # 直前のサンプルの状態 = ブロック内で i − 1 までの最後のイベント (なければブロックの直前の状態 S0)。
    # i − 1 のイベントをずらした列の包含的スキャン (ブロックの先頭のずらした値はブロックの外なので −1)
    evp = tl.where(vp < tp - 0.5 * hyst, 1, tl.where(vp > tp + 0.5 * hyst, 0, -1))
    first = tl.arange(0, BLOCK) == 0
    Ep = tl.associative_scan(tl.where(m & ~first, evp, -1), 0, _last_event)
    prev_state = tl.where(Ep >= 0, Ep, S0)
    ch = m & (state != prev_state)
    hh = tl.where(state == 1, -0.5 * hyst, 0.5 * hyst)
    e1 = v - (thr + hh)
    e0 = vp - (tp + hh)
    den = e0 - e1
    frac = tl.where(tl.abs(den) > 1e-30, e0 / tl.where(den == 0.0, 1.0, den), 1.0)
    frac = tl.minimum(tl.maximum(frac, 0.0), 1.0)
    slot = tl.atomic_add(count_ptr + i * 0, 1, mask=ch)
    ok = ch & (slot < max_edges)
    tl.store(ek_ptr + slot, i, mask=ok)
    tl.store(ef_ptr + slot, frac, mask=ok)
    tl.store(el_ptr + slot, state.to(tl.int8), mask=ok)


class SyncSeparatorTriton:
    """`SyncSeparator` の GPU 版。process(v (n,) float32) の後、edges() で (時刻 (float64)、レベル) を返す。

    状態はすべて GPU のテンソル。run() は同期せずに、エッジを (ek, ef, el, count) のバッファに書く (CUDA Graph 用)。
    """

    def __init__(self, tip_tau: float, slice_v: float, hyst_v: float, bleed_v: float = 0.0, n_max: int = 1 << 20,
                 max_edges: int = 1 << 14, device="cuda", block: int = 2048):  # fmt: skip
        self.lnr = -1.0 / float(tip_tau)
        self.slice, self.hyst, self.bleed = float(slice_v), float(hyst_v), float(bleed_v)
        self.block = block
        self.nb_max = -(-n_max // block)
        self.NB = max(16, triton.next_power_of_2(self.nb_max))
        dev = self.device = torch.device(device)
        f32 = dict(dtype=torch.float32, device=dev)
        self.m_state = torch.zeros(1, **f32)  # M (直前のサンプル)
        self.low = torch.zeros(1, dtype=torch.int32, device=dev)
        self.prev = torch.full((2,), float("nan"), **f32)  # 直前のサンプルの v、しきい値
        self.k_next = 0  # Python 側で数える (呼び出しの長さは CPU が知っている)
        self.agg_a = torch.empty(self.NB, **f32)
        self.agg_b = torch.empty(self.NB, **f32)
        self.mstart = torch.empty(self.NB, **f32)
        self.agg_e = torch.empty(self.NB, dtype=torch.int32, device=dev)
        self.sstart = torch.empty(self.NB, dtype=torch.int32, device=dev)
        self.thr = torch.empty(n_max, **f32)
        self.max_edges = max_edges
        self.count = torch.zeros(1, dtype=torch.int32, device=dev)
        self.ek = torch.empty(max_edges, dtype=torch.int32, device=dev)
        self.ef = torch.empty(max_edges, **f32)
        self.el = torch.empty(max_edges, dtype=torch.int8, device=dev)

    def process(self, v: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """v を処理して、そのぶんのエッジ (絶対時刻 (float64)、レベル (int8)) を返す (CPU と同期する)。"""
        self.run(v)
        n_e = int(self.count.item())
        if n_e > self.max_edges:
            raise RuntimeError(f"エッジが多すぎます ({n_e} > {self.max_edges})")
        k = self.ek[:n_e].cpu().numpy().astype(np.int64)
        f = self.ef[:n_e].cpu().numpy().astype(np.float64)
        lv = self.el[:n_e].cpu().numpy()
        o = np.argsort(k)
        t = (self.k_next - v.shape[0]) + k[o] - 1 + f[o]
        return t, lv[o]

    def run(self, v: torch.Tensor) -> None:
        """エッジをバッファに書き、状態を進める (同期しない)。"""
        n = v.shape[0]
        if n == 0:
            return
        if n > self.thr.shape[0]:
            raise ValueError("n_max を超えています")
        v = v.contiguous()
        nb = -(-n // self.block)
        BL = self.block
        self.count.zero_()
        _tip_local[(nb,)](v, n, self.lnr, self.bleed, self.agg_a, self.agg_b, BLOCK=BL)
        _tip_blocks[(1,)](self.agg_a, self.agg_b, nb, self.m_state, self.mstart, NB=self.NB)
        _cmp_local[(nb,)](v, n, self.lnr, self.bleed, self.slice, self.hyst, self.mstart, self.thr, self.agg_e, BLOCK=BL)
        _cmp_blocks[(1,)](self.agg_e, nb, self.low, self.sstart, NB=self.NB)
        _edges[(nb,)](v, self.thr, n, self.hyst, self.sstart, self.prev, self.count, self.ek, self.ef, self.el,
                      self.max_edges, BLOCK=BL)  # fmt: skip
        self.prev[0] = v[n - 1]
        self.prev[1] = self.thr[n - 1]
        self.k_next += n
