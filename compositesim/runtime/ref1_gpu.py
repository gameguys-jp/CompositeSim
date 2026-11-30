"""Ref-1 生成側の GPU 実装 (フィールド単位のストリーム処理)。

NumPy の参照 (`Ref1Model.simulate(method="table")`) と同じ式を、並列に計算できる形に分けたもの:

1. デジタル部: 絶対サンプル番号から、カウンタ・ROM・画素のコードを引いて論理出力を作る (`counts` と同じ)。
   出力はどれも同じ t_pd で変わるので、区間内のエッジの位置 τ は一定。
2. 論理入力に対する線形部 (一つの線形系にまとめる): L1 (変調器へ行く U / V の信号) と、OUT の「線形群」
   (下の 4.) が端子電圧と出力に与える分。τ が一定なので、入力のタップ (今と前のサンプル) に対して厳密に線形。
3. 変調器 (位相別の表): 区間内の 16 点の値は、OUT の状態への駆動 (重み W) を通してだけ効く。W を出力への
   効き方で重みづけた SVD で数本の方向に縮め、16 点の表をその方向に線形結合した表 (と格子点の値の表) を引く。
4. OUT (出力段のトランジスタを含む DK の系): 非線形ポートと強く結合した速い状態 (F 群、寄生の節点) だけを
   区間ごとのカーネル (ウォームアップつき、R3 の表) で解き、残りの状態 (線形群: LC フィルタ、結合容量など) は
   入力と非線形部の出力 N で駆動される線形系として、チャンク化スキャンで厳密に求める。線形群が N から受ける分は
   前の回の N で計算し、数回まわす (1 回目は線形群の N による分を区間の先頭の値で止める。`R3Gpu` の遅い状態と同じ考え)。

線形系の入力のタップは、出力への効き方 (インパルス応答のエネルギーと直流の利得) で重みづけた SVD で、
効かない方向を落として本数を減らす (`compress_taps`、相対 tol 以下を落とす)。

時刻の並び: フィールド f (先頭の絶対番号 K) の呼び出しは、論理信号と線形部を [K, K + n)、変調器を [K − 1, K + n − 1)、
OUT を [K − 2, K + n − 2) で計算する (変調器の補正 s − Δ²s/12 と、区間の駆動が 1 サンプル先の値を使うため)。
出力は 2 サンプル遅れて出る (`latency`)。
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
import torch
import triton
import triton.language as tl

from ..backend.dk_runtime import _bw, _matvec, _pow2
from ..circuit.digital import COUNTS_PER_LINE, HALF
from ..circuit.ref1 import V_LOGIC
from ..timing import HalfLine
from .lti import StreamLti, TapSystem, stack, zoh_edge_system

LATENCY = 2


def compress_taps(sys: TapSystem, tol: float = 1e-9) -> tuple[np.ndarray, TapSystem]:
    """タップ v を v' = Qᵀ v (r 本) に縮めた系。出力への効き方で重みづけた行列の特異値が tol·最大 以下の方向を落とす。

    重み: インパルス応答のエネルギー (可観測性グラム行列) と直流の利得。返り値 (Q (m, r), 縮めた系 (タップは信号 0..r−1))。
    """
    A, B, C, D = sys.A, sys.B, sys.C, sys.D
    d = A.shape[0]
    rows = [D]
    if d:
        Wo = scipy.linalg.solve_discrete_lyapunov(A.T, C.T @ C)
        lam, V = np.linalg.eigh(0.5 * (Wo + Wo.T))
        rows.append(np.sqrt(np.clip(lam, 0.0, None))[:, None] * (V.T @ B))
        rows.append(C @ np.linalg.solve(np.eye(d) - A, B) + D)
    H = np.vstack(rows)
    _, s, Vt = np.linalg.svd(H, full_matrices=False)
    r = int(np.sum(s > tol * s[0])) if s[0] > 0 else 1
    Q = Vt[:r].T
    return Q, TapSystem(A, B @ Q, C, D @ Q, [(i, 0) for i in range(r)])


# ---- デジタル部 --------------------------------------------------------------------------------------------------


class DigitalGpu:
    """`TimingGenerator.counts` の GPU 版。signals → 名前の順の論理出力 (0 / 1) を (n, len(names)) で返す。"""

    def __init__(self, gen, names: list[str], codes: np.ndarray | None, device, edge_offset: int = 0):
        self.gen, self.cfg = gen, gen.cfg
        self.off = int(edge_offset)
        self.names = names
        dev = self.device = torch.device(device)
        self.kind = torch.as_tensor(gen._kind.astype(np.int64), device=dev)
        self.row = torch.as_tensor(gen._row, device=dev)
        self.cpf = gen.counts_per_frame
        self.codes = torch.zeros((gen.timing.height, self.cfg.width_px, 3), dtype=torch.int64, device=dev)
        if codes is not None:
            self.set_codes(codes)

    def set_codes(self, codes: np.ndarray) -> None:
        self.codes.copy_(torch.as_tensor(np.asarray(codes, dtype=np.int64)))

    def signals(self, k: torch.Tensor) -> torch.Tensor:
        """サンプル番号 k (int64) の区間の値 (エッジの後)。"""
        cfg = self.cfg
        c_abs = torch.div(k - self.off, 2, rounding_mode="floor")
        c = torch.remainder(c_abs, self.cpf)
        line, pos = torch.div(c, COUNTS_PER_LINE, rounding_mode="floor"), torch.remainder(c, COUNTS_PER_LINE)
        h, ph = torch.div(c, HALF, rounding_mode="floor"), torch.remainder(c, HALF)
        kind = self.kind[h]
        out = {}
        out["sync"] = (((kind == HalfLine.NORMAL) & (ph < cfg.hsync)) | ((kind == HalfLine.EQ) & (ph < cfg.eq))
                       | ((kind == HalfLine.BROAD) & (ph < HALF - cfg.serration)))  # fmt: skip
        has_burst = self.kind[2 * line] == HalfLine.NORMAL
        out["bgate"] = has_burst & (pos >= cfg.burst_start) & (pos < cfg.burst_start + cfg.burst_len)
        row = self.row[line]
        px = torch.div(pos - cfg.pic_start, cfg.dot_div, rounding_mode="floor")
        ok = (row >= 0) & (pos >= cfg.pic_start) & (pos < cfg.pic_end)
        pix = self.codes[row.clamp(min=0), px.clamp(0, cfg.width_px - 1)] * ok[:, None]
        for ci, ch in enumerate("rgb"):
            for i in range(cfg.dac_bits):
                out[f"{ch}{i}"] = ((pix[:, ci] >> i) & 1).bool()
        return torch.stack([out[nm] for nm in self.names], dim=1).float()

    def static(self, k: torch.Tensor, const_bits: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """画素によらない部分: (タイミングのビット (int32、同期・バーストゲート + const_bits)、画素の番号 (行·幅 + 列、なければ −1))。"""
        cfg = self.cfg
        c = torch.remainder(torch.div(k - self.off, 2, rounding_mode="floor"), self.cpf)
        line, pos = torch.div(c, COUNTS_PER_LINE, rounding_mode="floor"), torch.remainder(c, COUNTS_PER_LINE)
        ph = torch.remainder(c, HALF)
        kind = self.kind[torch.div(c, HALF, rounding_mode="floor")]
        sync = (((kind == HalfLine.NORMAL) & (ph < cfg.hsync)) | ((kind == HalfLine.EQ) & (ph < cfg.eq))
                | ((kind == HalfLine.BROAD) & (ph < HALF - cfg.serration)))  # fmt: skip
        bgate = (self.kind[2 * line] == HalfLine.NORMAL) & (pos >= cfg.burst_start) & (pos < cfg.burst_start + cfg.burst_len)
        bits = torch.full_like(c, const_bits, dtype=torch.int32)
        bits |= sync.int() << self.names.index("sync")
        if "bgate" in self.names:  # Ref-3 はバーストゲートを IC のワンショット (bf) で作り、映像チップの bgate を使わない
            bits |= bgate.int() << self.names.index("bgate")
        row = self.row[line]
        px = torch.div(pos - cfg.pic_start, cfg.dot_div, rounding_mode="floor")
        ok = (row >= 0) & (pos >= cfg.pic_start) & (pos < cfg.pic_end)
        pix = torch.where(ok, row.clamp(min=0) * cfg.width_px + px.clamp(0, cfg.width_px - 1), -1).int()
        return bits.int(), pix

    def pack(self, codes: np.ndarray) -> torch.Tensor:
        """画素コード (H, W, 3) → 画素ごとの論理出力のビット (int32、H·W)。"""
        codes = np.asarray(codes, dtype=np.int64)
        out = np.zeros(codes.shape[:2], dtype=np.int64)
        for ci, ch in enumerate("rgb"):
            for i in range(self.cfg.dac_bits):
                nm = f"{ch}{i}"
                if nm in self.names:
                    out |= ((codes[..., ci] >> i) & 1) << self.names.index(nm)
        return torch.as_tensor(out.reshape(-1).astype(np.int32), device=self.device)


@triton.jit
def _logic_kernel(tb_ptr, pix_ptr, cb_ptr, prev_in_ptr, prev_out_ptr, sel_ptr, lag_ptr, m_ptr, oa_ptr, ow_ptr, bias_ptr,
                  n, n_a, n_out, MT: tl.constexpr, NO: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """論理出力のビット (タイミング | 画素) から、タップ (今 / 前のサンプルの信号) × 行列 M を計算する。

    列 o < n_a は oa (n, n_a)、残りは bias を引いて ow (n, n_out − n_a) に書く (どちらも連続した配列)。
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    px = tl.load(pix_ptr + i, mask=m, other=-1)
    bits = tl.load(tb_ptr + i, mask=m, other=0) | tl.load(cb_ptr + tl.maximum(px, 0), mask=m & (px >= 0), other=0)
    ip = i - 1
    mp = m & (ip >= 0)
    pxp = tl.load(pix_ptr + ip, mask=mp, other=-1)
    bp = tl.load(tb_ptr + ip, mask=mp, other=0) | tl.load(cb_ptr + tl.maximum(pxp, 0), mask=mp & (pxp >= 0), other=0)
    bp = tl.where(ip >= 0, bp, tl.load(prev_in_ptr))
    tl.store(prev_out_ptr + i * 0, bits, mask=i == n - 1)
    j = tl.arange(0, MT)
    sel = tl.load(sel_ptr + j)
    lag = tl.load(lag_ptr + j)
    b = tl.where(lag[None, :] == 1, bp[:, None], bits[:, None])
    v = tl.where(sel[None, :] >= 0, (b >> tl.maximum(sel, 0)[None, :]) & 1, 0).to(tl.float32)
    o = tl.arange(0, NO)
    M = tl.load(m_ptr + j[:, None] * NO + o[None, :])
    y = tl.dot(v, M, input_precision="ieee")
    oa = o < n_a
    tl.store(oa_ptr + i[:, None] * n_a + o[None, :], y, mask=m[:, None] & oa[None, :])
    ow = (o >= n_a) & (o < n_out)
    ow_i = tl.where(ow, o - n_a, 0)
    bias = tl.load(bias_ptr + ow_i, mask=ow, other=0.0)
    tl.store(ow_ptr + i[:, None] * (n_out - n_a) + ow_i[None, :], y - bias[None, :], mask=m[:, None] & ow[None, :])


# ---- 変調器 (事前に結合した位相別の表) ----------------------------------------------------------------------------


@triton.jit
def _prefilter_kernel(y_ptr, stride_y, sh_ptr, out_ptr, n, SPH: tl.constexpr, BLOCK: tl.constexpr):
    """補正した s (サンプル K − 1 + i) = s − Δ²s/12 を out[w, SPH + i] に書く (変調器の信号は格子点の間を直線とみなすので)。

    s (サンプル K + j) は j ≥ 0 なら lti_a の出力 y[j, w]、j = −2, −1 は履歴 sh (2, 2)。out (2, SPH + n) の先頭 SPH 列は履歴。
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    for w in tl.static_range(2):
        a = tl.where(i >= 2, tl.load(y_ptr + tl.maximum(i - 2, 0) * stride_y + w, mask=m & (i >= 2), other=0.0),
                     tl.load(sh_ptr + tl.minimum(i, 1) * 2 + w, mask=m & (i < 2), other=0.0))  # fmt: skip
        b = tl.where(i >= 1, tl.load(y_ptr + tl.maximum(i - 1, 0) * stride_y + w, mask=m & (i >= 1), other=0.0),
                     tl.load(sh_ptr + 2 + w + i * 0, mask=m & (i < 1), other=0.0))  # fmt: skip
        c = tl.load(y_ptr + i * stride_y + w, mask=m, other=0.0)
        tl.store(out_ptr + w * (SPH + n) + SPH + i, b - (c - 2.0 * b + a) / 12.0, mask=m)


@triton.jit
def _mod_tables(s_ptr, coef_ptr, k, m, ph, lo, inv_step, t_lo, NS: tl.constexpr, J: tl.constexpr, NT: tl.constexpr,
                NTO: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """表 t_lo..t_lo + NTO − 1 の、サンプル K − 1 + k の値。s は補正した信号 (サンプル K − 1 + k が s[H + k])。(BLOCK, NTO)。

    y_t = F_t(s[k], s[k−1]) + Σ_{j=2..J} H_{t,j}(s[k], s[k−1]) (s[k−j] − s[k−1])。表は [φ, a, b, t, j]。
    """
    it = tl.arange(0, NTO)
    ij = tl.arange(0, J)
    s0 = tl.load(s_ptr + H + k, mask=m, other=0.0)
    s1 = tl.load(s_ptr + H + k - 1, mask=m, other=0.0)
    u0 = (s0 - lo) * inv_step
    i0 = tl.minimum(tl.maximum(tl.floor(u0).to(tl.int32), 1), NS - 3)
    t0 = tl.minimum(tl.maximum(u0 - i0.to(tl.float32), 0.0), 1.0)
    u1 = (s1 - lo) * inv_step
    i1 = tl.minimum(tl.maximum(tl.floor(u1).to(tl.int32), 1), NS - 3)
    t1 = tl.minimum(tl.maximum(u1 - i1.to(tl.float32), 0.0), 1.0)
    acc = tl.zeros([BLOCK, NTO, J], dtype=tl.float32)
    for a in tl.static_range(4):
        wa = _bw(t0, a)
        for b in tl.static_range(4):
            wab = wa * _bw(t1, b)
            base = (((ph * NS + i0 - 1 + a) * NS + i1 - 1 + b) * NT + t_lo) * J
            c = tl.load(coef_ptr + base[:, None, None] + it[None, :, None] * J + ij[None, None, :], mask=m[:, None, None], other=0.0)
            acc += wab[:, None, None] * c
    # 記憶の項の係数 (s[k−j] − s[k−1])、j = 2..J (チャンネル 0 は 1)
    fac = tl.zeros([BLOCK, J], dtype=tl.float32) + tl.where(ij[None, :] == 0, 1.0, 0.0)
    for j in tl.static_range(1, J):
        sj = tl.load(s_ptr + H + k - 1 - j, mask=m, other=0.0)
        fac += tl.where(ij[None, :] == j, 1.0, 0.0) * (sj - s1)[:, None]
    return tl.sum(acc * fac[:, None, :], axis=2)


@triton.jit
def _mod_kernel(sp_ptr, coef_ptr, ph0_ptr, lo, inv_step, q0_ptr, ec_ptr, wf_ptr, wl_ptr, ce_ptr, kw_ptr, z_ptr, n,
                NS: tl.constexpr, P: tl.constexpr, J: tl.constexpr, NT: tl.constexpr, R: tl.constexpr, NF: tl.constexpr,
                D: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """変調器 (表) → 線形群への入力 ce (n, R) と F 群への駆動 kw (n, D) (行 i = サンプル K − 2 + i)。

    表 t < R はサンプル K − 1 + i の区間の駆動 Pm、表 R は格子点の値 Zs。ce[i] = Pm(K − 1 + i) + Zs(K − 2 + i)·Q0 − 定数、
    kw[i] = wl[i] + WF ce[i] (wl は論理入力の分、2 サンプル遅れ。履歴を先頭に持つ配列の行 i)。
    sp は補正した s (2, H + n) (`_prefilter_kernel`、先頭 H 列は履歴)。

    前のサンプルの Zs は、ブロックを 1 行重ねて (先頭の行は前のブロックの最後の行と同じ計算) 作業用の z (n + 1) を
    通してブロックの中で受け渡す (同じ CTA の中なのでバリアの後に見える)。重なった行は両方のブロックが同じ値を書く。
    """
    # レーンは位相ごとにまとめる (k = 先頭 + P·(レーン mod B) + レーン div B): 同じ位相のレーンは近い s で
    # 同じ表の場所を引くので、キャッシュに乗る
    li = tl.arange(0, BLOCK)
    start = tl.program_id(0) * (BLOCK - 1) - 1
    k = start + (li % (BLOCK // P)) * P + li // (BLOCK // P)
    m = k < n
    ph0 = tl.load(ph0_ptr)
    it = tl.arange(0, NT)
    tot = tl.zeros([BLOCK, NT], dtype=tl.float32)
    for w in tl.static_range(2):
        tot += _mod_tables(sp_ptr + w * (H + n), coef_ptr, k, m, (k + ph0 + 2 * w + P) % P, lo, inv_step, 0, NS, J, NT, NT, H, BLOCK)
    tl.store(z_ptr + 1 + k, tl.sum(tl.where(it[None, :] == R, tot, 0.0), axis=1), mask=m)
    tl.debug_barrier()
    own = m & (k > start)
    zp = tl.load(z_ptr + k, mask=own, other=0.0)  # Zs(K − 2 + i)
    mr = it < R
    q0 = tl.load(q0_ptr + it, mask=mr, other=0.0)
    ec = tl.load(ec_ptr + it, mask=mr, other=0.0)
    ce = tl.where(mr[None, :], tot + zp[:, None] * q0[None, :] - ec[None, :], 0.0)
    m = own
    tl.store(ce_ptr + k[:, None] * R + it[None, :], ce, mask=m[:, None] & mr[None, :])
    iD = tl.arange(0, D)
    WF = tl.load(wf_ptr + iD[:, None] * NT + it[None, :])  # (D, NT)、R 列目以降と NF 行目以降は 0
    wl = tl.load(wl_ptr + k[:, None] * NF + iD[None, :], mask=m[:, None] & (iD < NF)[None, :], other=0.0)
    kw = wl + tl.sum(ce[:, None, :] * WF[None, :, :], axis=2)
    tl.store(kw_ptr + k[:, None] * D + iD[None, :], kw, mask=m[:, None])


@triton.jit
def _pass_input_kernel(y_ptr, stride_y, qh_ptr, off_ptr, yb_ptr, qn_ptr, stride_qn, yop, kp_ptr, ky_ptr, n,
                       LAT: tl.constexpr, NV: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """固定点の 1 回分の OUT の入力: [pu (端子電圧の 2 本), yu (出力)] = 論理入力の分 (LAT サンプル遅れ) + 変調器の分 + N の分。

    論理入力の分は lti_a の出力 y の列 2..4 (i < LAT は履歴 qh (LAT, 3))。N の分 qn は stride_qn = 0 なら一定の行。
    kp (n, NV)、ky (n, P) に書く (足りない列は 0)。出力の動作点 yop は yu に足しておく (OUT の出力にそのまま出る)。
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    c = tl.arange(0, 4)
    mc = c < 3
    mm = m[:, None] & mc[None, :]
    iy = tl.maximum(i - LAT, 0)
    vy = tl.load(y_ptr + iy[:, None] * stride_y + 2 + c[None, :], mask=mm & (i >= LAT)[:, None], other=0.0)
    vh = tl.load(qh_ptr + tl.minimum(i, LAT - 1)[:, None] * 3 + c[None, :], mask=mm & (i < LAT)[:, None], other=0.0)
    q = tl.where((i >= LAT)[:, None], vy, vh)
    q += tl.load(off_ptr + c, mask=mc, other=0.0)[None, :]
    q += tl.load(yb_ptr + i[:, None] * 3 + c[None, :], mask=mm, other=0.0)
    q += tl.load(qn_ptr + i[:, None] * stride_qn + c[None, :], mask=mm, other=0.0)
    v = tl.arange(0, NV)
    pu = tl.sum(tl.where(c[None, None, :] == v[None, :, None], q[:, None, :], 0.0), axis=2)
    tl.store(kp_ptr + i[:, None] * NV + v[None, :], pu, mask=m[:, None])
    o = tl.arange(0, P)
    yu = tl.sum(tl.where(c[None, :] == 2, q, 0.0), axis=1) + yop
    tl.store(ky_ptr + i[:, None] * P + o[None, :], tl.where(o[None, :] == 0, yu[:, None], 0.0), mask=m[:, None])


# ---- OUT の F 群のカーネル ---------------------------------------------------------------------------------------


@triton.jit
def _out_kernel(
    w_ptr, pu_ptr, yu_ptr, x0_ptr, n0_ptr,
    ad_ptr, bn0_ptr, bn1_ptr, cv_ptr, dvn0_ptr, cy_ptr, dyn0_ptr, dyn1_ptr,
    coef_ptr, lo0, inv0, n0, lo1, inv1, n1,
    y_ptr, nout_ptr, n_seg, seg_len, warm, base,
    D: tl.constexpr, NV: tl.constexpr, NN: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """`_dk_r3_kernel` (2 次元の表) と同じ漸化式。入力の配列は先頭に base 行の履歴を持つ (サンプル k は行 base + k)。"""
    pid = tl.program_id(0)
    s = pid * BLOCK + tl.arange(0, BLOCK)
    lane = s < n_seg
    iD = tl.arange(0, D)
    iV = tl.arange(0, NV)
    iN = tl.arange(0, NN)
    iP = tl.arange(0, P)
    Ad = tl.load(ad_ptr + iD[:, None] * D + iD[None, :])
    BN0 = tl.load(bn0_ptr + iD[:, None] * NN + iN[None, :])
    BN1 = tl.load(bn1_ptr + iD[:, None] * NN + iN[None, :])
    Cv = tl.load(cv_ptr + iV[:, None] * D + iD[None, :])
    DvN0 = tl.load(dvn0_ptr + iV[:, None] * NN + iN[None, :])
    Cy = tl.load(cy_ptr + iP[:, None] * D + iD[None, :])
    DyN0 = tl.load(dyn0_ptr + iP[:, None] * NN + iN[None, :])
    DyN1 = tl.load(dyn1_ptr + iP[:, None] * NN + iN[None, :])
    x = tl.load(x0_ptr + iD)[None, :] + tl.zeros([BLOCK, D], dtype=tl.float32)
    Nk = tl.load(n0_ptr + iN)[None, :] + tl.zeros([BLOCK, NN], dtype=tl.float32)
    Np = Nk
    start = s * seg_len - warm
    for i in range(0, warm + seg_len):
        k = start + i
        act = lane & (k + base >= 0)
        r = tl.maximum(k + base, 0)
        if i >= warm:
            yu = tl.load(yu_ptr + r[:, None] * P + iP[None, :], mask=act[:, None], other=0.0)
            y = _matvec(x, Cy) + yu + _matvec(Nk, DyN1) + _matvec(Np, DyN0)
            tl.store(y_ptr + k[:, None] + iP[None, :] * 0, y, mask=act[:, None] & (iP[None, :] == 0))  # 出力は列 0 だけ
            tl.store(nout_ptr + k[:, None] * NN + iN[None, :], Nk, mask=act[:, None])
        w = tl.load(w_ptr + r[:, None] * D + iD[None, :], mask=act[:, None], other=0.0)
        xt = _matvec(x, Ad) + w + _matvec(Nk, BN0)
        pu = tl.load(pu_ptr + r[:, None] * NV + iV[None, :], mask=act[:, None], other=0.0)
        p = _matvec(xt, Cv) + pu + _matvec(Nk, DvN0)
        p0 = tl.sum(tl.where(iV[None, :] == 0, p, 0.0), axis=1)
        p1 = tl.sum(tl.where(iV[None, :] == 1, p, 0.0), axis=1)
        u0 = (p0 - lo0) * inv0
        i0 = tl.minimum(tl.maximum(tl.floor(u0).to(tl.int32), 1), n0 - 3)
        t0 = tl.minimum(tl.maximum(u0 - i0.to(tl.float32), 0.0), 1.0)
        u1 = (p1 - lo1) * inv1
        i1 = tl.minimum(tl.maximum(tl.floor(u1).to(tl.int32), 1), n1 - 3)
        t1 = tl.minimum(tl.maximum(u1 - i1.to(tl.float32), 0.0), 1.0)
        acc = tl.zeros([BLOCK, NN], dtype=tl.float32)
        for a in tl.static_range(4):
            wa = _bw(t0, a)
            for b in tl.static_range(4):
                wb = _bw(t1, b)
                idx = ((i0 - 1 + a) * n1 + (i1 - 1 + b)) * NN
                c = tl.load(coef_ptr + idx[:, None] + iN[None, :], mask=lane[:, None], other=0.0)
                acc += (wa * wb)[:, None] * c
        xn = xt + _matvec(acc, BN1)
        x = tl.where(act[:, None], xn, x)
        Np = tl.where(act[:, None], Nk, Np)
        Nk = tl.where(act[:, None], acc, Nk)


def _pad(M: np.ndarray, rows: int, cols: int) -> np.ndarray:
    out = np.zeros((rows, cols))
    out[: M.shape[0], : M.shape[1]] = M
    return out


class Ref1Gpu:
    """Ref-1 の生成側 (コンポジット出力まで) の GPU 実装。`step()` で 1 フィールド (n サンプル) ずつ進める。

    start: 最初の呼び出しの先頭の絶対サンプル番号 (論理信号の位置)。出力は [start − 2, start + n − 2) から始まる。
    """

    def __init__(self, model, n: int, codes: np.ndarray | None = None, start: int = 0, passes: int = 3,
                 warm: int = 8, seg: int = 70, tol: float = 1e-9, device="cuda", f_loop: float = 1e3,
                 chunk: int = 35):  # fmt: skip
        if n % seg or n % chunk:
            raise ValueError("n は区間長とチャンク長 (70) の倍数")
        self.model = model
        self.n, self.seg, self.warm, self.passes = n, seg, warm, passes
        self.out_launch = (8, 1)  # OUT のカーネルの (レーン数, ワープ数)。占有率が上がり 16 レーンより 2 割速い
        self.logic_launch = (256, 4)
        dev = self.device = torch.device(device)
        f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
        self._f32 = f32
        gen = model.gen
        off, tau = gen.edge_offset(model.T)
        dk = model.out_dk
        names_out = dk.nlc.input_names  # vcc, vcu, vcv, vsync, vr0, …
        pix = gen.pixel_names
        self.sig_names = ["sync", "bgate", *pix, "cc"]  # 論理信号 + 電源 (一定)
        S = {nm: i for i, nm in enumerate(self.sig_names)}
        self.digital = DigitalGpu(gen, self.sig_names[:-1], codes, dev, off)
        self.k = int(start)

        # ---- OUT の状態の分け方 ----
        a = dk.state_rates()
        bn = np.abs(dk.BN0).sum(1) + np.abs(dk.BN1).sum(1)
        cv = np.abs(dk.Cv).sum(0)
        score = bn * cv / np.maximum(1.0 - a, 1e-12)
        fast = a**warm < 1e-7
        F = []
        for idx in self._blocks(dk.Ad):
            if all(fast[i] for i in idx) and max(score[i] for i in idx) > f_loop:
                F += idx
        F = sorted(F)
        L = [i for i in range(len(a)) if i not in F]
        self.F, self.L = F, L
        oi = dk.nlc.output_names.index("out")
        self.oi = oi
        Ad = dk.Ad
        if np.abs(Ad[np.ix_(F, L)]).max(initial=0) > 0 or np.abs(Ad[np.ix_(L, F)]).max(initial=0) > 0:
            raise ValueError("F 群と線形群が Ad で結合しています (ブロックの分け方が違う)")
        AdL, CvL, CyL = Ad[np.ix_(L, L)], dk.Cv[:, L], dk.Cy[oi : oi + 1, L]
        Bfull = dk.Bz + dk.Bf0
        if np.abs(dk.Bf1).max() > 0 or dk.foh.any():
            raise NotImplementedError("OUT の FOH の入力には未対応")
        logic_out = [j for j, nm in enumerate(names_out) if nm not in ("vcc", "vcu", "vcv")]
        G = np.zeros_like(Bfull)
        for j in logic_out:
            G[:, j] = dk._dm.state_to_real(dk._dm.edge_weight(np.array([tau]), j)[:, 0])
        Bnow, Bprev = Bfull - G, G
        u_op = dk.model.op.u
        sig_out = [S[names_out[j][1:]] for j in logic_out]

        # ---- 論理入力 → [L1 の s_u, s_v; 線形群の q (端子電圧へ), r (出力へ)] ----
        l1_edge = [nm != "cc" for nm in model.l1_inputs]
        sys_l1 = zoh_edge_system(model.l1, tau, l1_edge, [S[nm] for nm in model.l1_inputs])
        nl = len(logic_out)
        sys_ol = TapSystem(
            AdL,
            np.hstack([Bnow[np.ix_(L, logic_out)], Bprev[np.ix_(L, logic_out)]]),
            np.vstack([CvL @ AdL, CyL]),
            np.vstack([np.hstack([CvL @ Bnow[np.ix_(L, logic_out)] + dk.Dvu[:, logic_out], CvL @ Bprev[np.ix_(L, logic_out)]]),
                       np.hstack([np.zeros((1, nl)), dk.Dyu[oi : oi + 1, logic_out]])]),
            [(s, 0) for s in sig_out] + [(s, 1) for s in sig_out],
        )  # fmt: skip
        sys_a = stack([sys_l1, sys_ol])
        self.sys_a = sys_a  # 圧縮しない系 (本番のランタイムは論理出力のビットをそのまま入力にする)
        self.d_l1 = sys_l1.d
        self.taps_a = sys_a.taps
        self.QA, sys_ac = compress_taps(sys_a, tol)
        self.lti_a = StreamLti(sys_ac, n, chunk=chunk, device=dev)
        # OUT の入力は動作点からの偏差: 一定の入力 u_op に対する出力 (直流) を引く
        v_op = np.zeros(len(sys_a.taps))
        for i, (s, _) in enumerate(sys_a.taps):
            if s in sig_out:
                v_op[i] = u_op[logic_out[sig_out.index(s)]]
        A_, B_, C_, D_ = sys_ol.A, sys_ol.B, sys_ol.C, sys_ol.D
        vo = np.array([v_op[sys_a.taps.index(t)] for t in sys_ol.taps])
        dc_ol = C_ @ np.linalg.solve(np.eye(len(L)) - A_, B_ @ vo) + D_ @ vo
        self.off_a = np.concatenate([np.zeros(2), -dc_ol])  # 出力 [s_u, s_v, q0, q1, r] に足す
        # F 群への駆動 (論理入力の分、偏差)
        self.BF_logic = np.zeros((len(sys_a.taps), len(F)))
        for jj, j in enumerate(logic_out):
            self.BF_logic[sys_a.taps.index((sig_out[jj], 0))] += Bnow[F, j]
            self.BF_logic[sys_a.taps.index((sig_out[jj], 1))] += Bprev[F, j]
        self.wF_logic_op = (Bnow[np.ix_(F, logic_out)] + Bprev[np.ix_(F, logic_out)]) @ u_op[logic_out]

        # ---- 変調器 → 線形群・F 群 ----
        fd_u, fd_v = model.fd_u, model.fd_v
        if np.abs(fd_u.dv).max() > 0 or np.abs(fd_u.dy).max() > 0:
            raise NotImplementedError("変調器の出力の直達には未対応")
        W = fd_u.W  # (M + 1, d)
        M = W.shape[0] - 1
        sys_e = TapSystem(AdL, W[:, L].T, np.vstack([CvL @ AdL, CyL]), np.vstack([CvL @ W[:, L].T, np.zeros((1, M + 1))]),
                          [(i, 0) for i in range(M + 1)])  # fmt: skip
        # F 群への駆動 (そのまま端子電圧に効く) も出力として重みに含めて縮める
        sys_ew = TapSystem(AdL, sys_e.B, np.vstack([sys_e.C, np.zeros((2, len(L)))]),
                           np.vstack([sys_e.D, dk.Cv[:, F] @ W[:, F].T]), sys_e.taps)  # fmt: skip
        QE, _ = compress_taps(sys_ew, tol)
        self.QE = QE
        r = QE.shape[1]
        self.r_ext = r
        self.lti_b = StreamLti(TapSystem(sys_e.A, sys_e.B @ QE, sys_e.C, sys_e.D @ QE, [(i, 0) for i in range(r)]), n, chunk=chunk, device=dev)
        self.WF_ext = W[:, F].T @ QE  # (|F|, r)
        # 結合した表: t < r は Σ_i QE[i + 1, t] T_i、t = r は T_{M−1} (格子点の値)
        tabs = model.mod.fine
        t0 = tabs[0]
        P, J, NS = t0.period, t0.coef_f.shape[1], t0.n_s
        NT = _pow2(r + 1, 2)
        coef = np.zeros((P, NS, NS, NT, J))
        for i, tb in enumerate(tabs):
            cf = tb.coef_f.transpose(0, 2, 3, 1)  # (P, NS, NS, J)
            for t in range(r):
                coef[:, :, :, t, :] += QE[i + 1, t] * cf
        coef[:, :, :, r, :] = tabs[M - 1].coef_f.transpose(0, 2, 3, 1)
        self.mod_coef = f32(coef)
        self.mod_par = (float(t0.lo), float(1 / t0.step), NS, P, J, NT)
        self.Q0 = QE[0]
        self.ext_const = QE.sum(axis=0) * (fd_u.u_op + fd_v.u_op)

        # ---- N → 線形群 (z_k = x_k − BN1 N_k で因果的に) ----
        BN0L, BN1L = dk.BN0[L], dk.BN1[L]
        Bz = AdL @ BN1L + BN0L
        NN = dk.BN0.shape[1]
        sys_n = TapSystem(AdL, Bz, np.vstack([CvL @ AdL, CyL]), np.vstack([CvL @ Bz, CyL @ BN1L]), [(i, 0) for i in range(NN)])
        self.sys_n = sys_n
        self.lti_n = StreamLti(sys_n, n, chunk=chunk, device=dev)
        self.BN1L = BN1L
        self.CvL, self.CyL, self.AdL, self.BN0L = CvL, CyL, AdL, BN0L

        # ---- F 群のカーネル ----
        tab = model.out_table()
        if tab.n_v != 2:
            raise NotImplementedError("出力段の表は 2 次元を想定")
        self.Dk = _pow2(len(F))
        self.NV, self.NNp, self.P = _pow2(dk.nlc.n_v), _pow2(NN), 2
        Dk, NV, NNp, Pp = self.Dk, self.NV, self.NNp, self.P
        # _matvec(x, M) = x Mᵀ なので、行列は「出力 × 入力」で渡す
        self.kmats = [
            f32(_pad(Ad[np.ix_(F, F)], Dk, Dk)), f32(_pad(dk.BN0[F], Dk, NNp)), f32(_pad(dk.BN1[F], Dk, NNp)),
            f32(_pad(dk.Cv[:, F], NV, Dk)), f32(_pad(dk.DvN0, NV, NNp)), f32(_pad(dk.Cy[oi : oi + 1, F], Pp, Dk)),
            f32(_pad(dk.DyN0[oi : oi + 1], Pp, NNp)), f32(_pad(dk.DyN1[oi : oi + 1], Pp, NNp)),
        ]  # fmt: skip
        cf = tab.coef.astype(np.float32)
        cf = np.concatenate([cf, np.zeros(cf.shape[:-1] + (NNp - cf.shape[-1],), np.float32)], axis=-1)
        self.tab_coef = f32(cf)
        shp = tab.shape
        self.tab_par = (float(tab.lo[0]), float(1 / tab.step[0]), int(shp[0]), float(tab.lo[1]), float(1 / tab.step[1]), int(shp[1]))
        self.y_op = float(dk.model.op.y[oi])

        self._off_a, self._Q0, self._ext_const = f32(self.off_a), f32(self.Q0), f32(self.ext_const)
        self._WF_ext, self._BF_logic = f32(self.WF_ext), f32(self.BF_logic)
        self._CvL, self._CyL, self._AdL, self._BN0L, self._BN1L = f32(CvL), f32(CyL), f32(AdL), f32(BN0L), f32(BN1L)

        # ---- デジタル部: ブロックごとに同じタイミングの表 + 画素のビット ----
        dg = self.digital
        if n % (2 * dg.cpf):
            raise NotImplementedError("ブロック長は生成側のフレームの倍数")
        cc_bit = 1 << (len(self.sig_names) - 1)  # 電源 cc は常に 1 (× V_LOGIC = 5 V)
        if V_LOGIC != 5.0:
            raise NotImplementedError("電源 cc は V_LOGIC と同じとしている")
        self.tbits, self.pix = dg.static(torch.arange(self.k, self.k + n, device=dev), cc_bit)
        self.cbits = dg.pack(codes if codes is not None else np.zeros((gen.timing.height, gen.cfg.width_px, 3), int))
        MT = _pow2(len(self.taps_a), 16)
        self.n_c = self.QA.shape[1]
        n_out = self.n_c + len(F)
        NO = _pow2(n_out, 16)
        Mx = np.zeros((MT, NO))
        Mx[: len(self.taps_a), : self.n_c] = V_LOGIC * self.QA
        Mx[: len(self.taps_a), self.n_c : n_out] = V_LOGIC * self.BF_logic
        self.logic_M = f32(Mx)
        sel = np.full(MT, -1, np.int32)
        lag = np.zeros(MT, np.int32)
        for i, (sg, lg) in enumerate(self.taps_a):
            sel[i], lag[i] = sg, lg
        self.logic_sel = torch.as_tensor(sel, device=dev)
        self.logic_lag = torch.as_tensor(lag, device=dev)
        self.logic_par = (MT, NO, n_out)
        self.prev_bits = torch.zeros(2, dtype=torch.int32, device=dev)

        # ---- 初期状態 (最初の論理信号の一定入力での直流の定常状態) ----
        self._init_state(codes)

    @staticmethod
    def _blocks(Ad: np.ndarray) -> list[list[int]]:
        """Ad の非零の配置の連結成分 (互いに結合した状態のまとまり)。"""
        nz = (np.abs(Ad) > 0) | (np.abs(Ad.T) > 0)
        seen, out = set(), []
        for i in range(len(Ad)):
            if i in seen:
                continue
            comp, todo = [], [i]
            seen.add(i)
            while todo:
                j = todo.pop()
                comp.append(j)
                for q in np.nonzero(nz[j])[0]:
                    if int(q) not in seen:
                        seen.add(int(q))
                        todo.append(int(q))
            out.append(sorted(comp))
        return out

    def _init_state(self, codes) -> None:
        dev, n = self.device, self.n
        f32 = self._f32
        dk = self.model.out_dk
        k0 = torch.tensor([self.k], device=dev)
        sig0 = torch.cat([self.digital.signals(k0)[0] * V_LOGIC, torch.tensor([5.0], device=dev)]).double().cpu().numpy()
        # 論理入力の系: 一定入力の定常状態
        v0 = np.array([sig0[s] for s, _ in self.taps_a])
        c0 = v0 @ self.QA
        sysA = self.lti_a.sys
        xA = sysA.steady_state(c0)
        self.lti_a.set_state(xA, c0)
        yA0 = sysA.C @ xA + sysA.D @ c0 + self.off_a  # [s_u, s_v, q0, q1, r]
        # OUT の DK の直流解 (OUT の入力の並びで)
        names = dk.nlc.input_names
        u_prev = np.empty(len(names))
        for j, nm in enumerate(names):
            if nm == "vcc":
                u_prev[j] = 5.0
            elif nm in ("vcu", "vcv"):
                u_prev[j] = dk.model.op.u[j]
            else:
                u_prev[j] = sig0[self.sig_names.index(nm[1:])]
        st = dk.initial_state(u_prev)
        x_all, N0 = st.x[0], st.N[0]
        # 線形群の分け方: 論理入力の分 (lti_a の OUT の部分) + 変調器の分 (0) + N の分 (残り)
        xN = x_all[self.L] - xA[self.d_l1 :]
        z0 = xN - self.BN1L @ N0
        self.lti_n.set_state(z0)
        self.lti_b.set_state(np.zeros(self.lti_b.x.shape[0]), np.zeros(self.lti_b.prev.shape[0]))
        self.N_last = f32(N0)
        self.k_dev = torch.tensor([self.k], dtype=torch.int64, device=dev)
        self._ar = torch.arange(n, dtype=torch.int64, device=dev)
        self.ph_dev = torch.zeros(1, dtype=torch.int32, device=dev)
        self.xF0 = f32(_pad(x_all[self.F][None, :], 1, self.Dk)[0])
        # 履歴 (最初の呼び出しの前の値は、初期の一定値で埋める)。配列は呼び出しをまたいで使い回す (CUDA Graph でも同じ場所)
        J = self.mod_par[4]
        s0 = torch.tensor(yA0[:2], dtype=torch.float32, device=dev)
        self.s_hist = s0[None, :].repeat(2, 1).contiguous()  # s の前の 2 サンプル (補正 s − Δ²s/12 に要る)
        self.SPH = J + 1  # 補正した s の履歴 (表の記憶 J と、前のサンプルの Zs)
        self.sp_buf = s0[:, None].repeat(1, self.SPH + n).contiguous()  # (2, SPH + n)
        self.q_hist = torch.tensor(yA0[2:], dtype=torch.float32, device=dev)[None, :].repeat(LATENCY, 1).contiguous()
        v0t = torch.tensor(v0 - self._v_op_taps(), dtype=torch.float32, device=dev)
        self.wl_buf = torch.zeros((LATENCY + n, len(self.F)), dtype=torch.float32, device=dev)  # F 群への論理入力の駆動
        self.wl_buf[:LATENCY] = v0t @ f32(self.BF_logic)
        self.ce = torch.zeros((n, self.r_ext), dtype=torch.float32, device=dev)
        self.zbuf = torch.zeros(n + 1, dtype=torch.float32, device=dev)  # 変調器の作業用 (前のサンプルの Zs)
        w = self.warm  # OUT の入力 (先頭の warm 行は前の呼び出しの最後)
        self.kw = torch.zeros((w + n, self.Dk), dtype=torch.float32, device=dev)
        self.kp = torch.zeros((w + n, self.NV), dtype=torch.float32, device=dev)
        self.ky = torch.zeros((w + n, self.P), dtype=torch.float32, device=dev)
        self._first = True
        self._wl_op = f32(self._v_op_taps() @ self.BF_logic)
        NT = self.mod_par[5]
        self._WF_pad = f32(_pad(self.WF_ext, self.Dk, NT))
        if np.abs(self.off_a[:2]).max() > 0:
            raise NotImplementedError("s (L1 の出力) の動作点のずれは 0 を想定")
        self._off_q = f32(self.off_a[2:])
        # 最初のサンプルの前は、最初のサンプルと同じ値 (一定入力の定常状態から始める)
        b0 = int(self.tbits[0]) | (int(self.cbits[int(self.pix[0])]) if int(self.pix[0]) >= 0 else 0)
        self.prev_bits.fill_(b0)
        # 本番のランタイムへの書き出し用 (`export.export_ref1`)
        self.init_vals = {"v0": v0, "zN": z0, "N0": N0, "xF": x_all[self.F], "b0": b0}

    def _v_op_taps(self) -> np.ndarray:
        """タップの並び (taps_a) での OUT の動作点の入力 (F 群の駆動を偏差にするため)。"""
        dk = self.model.out_dk
        names = dk.nlc.input_names
        u_op = dk.model.op.u
        out = np.zeros(len(self.taps_a))
        for i, (s, _) in enumerate(self.taps_a):
            nm = "v" + self.sig_names[s]
            if nm in names and nm not in ("vcc", "vcu", "vcv"):
                out[i] = u_op[names.index(nm)]
        return out

    @classmethod
    def choose_passes(cls, model, n: int, codes: np.ndarray | None, budget: float = 1e-5, max_passes: int = 4,
                      **kw) -> tuple[int, list[float]]:  # fmt: skip
        """固定点の回数 (OUT の線形群が N から受ける分) を、誤差の予算 (出力の振れ幅比) で選ぶ (表現の自動選択)。

        回数 p の出力と p + 1 回の出力の差を、p 回の誤差の見積もりにする (反復は 1 回ごとに大きく縮むので、
        差が誤差の上からの目安になる)。予算を満たす最小の p と、各 p の見積もりを返す。
        """
        ys = []
        for p in range(1, max_passes + 2):
            g = cls(model, n, codes, passes=p, **kw)
            g.step()
            ys.append(g.step().double().cpu().numpy())
        scale = max(float(np.ptp(ys[-1])), 1e-12)
        est = [float(np.abs(ys[i] - ys[i + 1]).max()) / scale for i in range(max_passes)]
        for i, e in enumerate(est):
            if e <= budget:
                return i + 1, est
        return max_passes, est

    def set_codes(self, codes: np.ndarray) -> None:
        """画素コード (H, W, 3) を差し替える (次の step から)。"""
        self.digital.set_codes(codes)
        self.cbits.copy_(self.digital.pack(codes))

    def _logic(self) -> tuple[torch.Tensor, torch.Tensor]:
        """[圧縮したタップ (n, r)、F 群への駆動 (n, |F|)、動作点からの偏差] (論理出力から、1 つのカーネルで)。"""
        n = self.n
        MT, NO, n_out = self.logic_par
        ca = torch.empty((n, self.n_c), dtype=torch.float32, device=self.device)
        wl = self.wl_buf[LATENCY:]
        BLOCK, NW = self.logic_launch
        _logic_kernel[(triton.cdiv(n, BLOCK),)](self.tbits, self.pix, self.cbits, self.prev_bits[0:1], self.prev_bits[1:2],
                                                 self.logic_sel, self.logic_lag, self.logic_M, ca, wl, self._wl_op,
                                                 n, self.n_c, n_out, MT=MT, NO=NO, BLOCK=BLOCK, num_warps=NW)  # fmt: skip
        self.prev_bits[0:1].copy_(self.prev_bits[1:2])
        return ca, wl

    def step(self) -> torch.Tensor:
        """次のフィールドの出力 (n,) [V]。絶対番号 [k − 2, k + n − 2) のサンプル。"""
        n, w = self.n, self.warm
        cA, _ = self._logic()  # wl は wl_buf の後ろ
        yA = self.lti_a.step(cA)  # [s_u, s_v, q0, q1, r] (動作点のずれは q の分だけ。下で足す)
        # 変調器 → ce (線形群への入力、行 i = サンプル K − 2 + i) と F 群への駆動 (kw の後ろ)
        lo, inv, NS, P, J, NT = self.mod_par
        self.ph_dev.copy_(torch.remainder(self.k_dev - 1, P))
        _prefilter_kernel[(triton.cdiv(n, 512),)](yA, yA.stride(0), self.s_hist, self.sp_buf, n, SPH=self.SPH, BLOCK=512)
        BLK = 64  # 128 (4 ワープ) より 9 倍速い (レジスタの割り当て)
        _mod_kernel[(triton.cdiv(n, BLK - 1),)](self.sp_buf, self.mod_coef, self.ph_dev, lo, inv, self._Q0, self._ext_const,
                                               self._WF_pad, self.wl_buf, self.ce, self.kw[w:], self.zbuf, n, NS=NS, P=P, J=J, NT=NT,
                                           R=self.r_ext, NF=len(self.F), D=self.Dk, H=self.SPH, BLOCK=BLK, num_warps=4)  # fmt: skip
        yB = self.lti_b.step(self.ce)  # [q0, q1, r] の変調器の分
        if self._first:  # 最初の呼び出しの前は、最初の値で埋める
            self.kw[:w] = self.kw[w]
        # N の分: 1 回目は線形群の N による状態を区間の先頭の値で止める
        z0 = self.lti_n.x.clone()
        N0 = self.N_last
        xN0 = z0 + self._BN1L @ N0
        qN = torch.cat([self._CvL @ (self._AdL @ xN0 + self._BN0L @ N0), self._CyL @ xN0])
        y = Nk = None
        NN = self.model.out_dk.BN0.shape[1]
        for it in range(self.passes):
            BLOCK = 256
            _pass_input_kernel[(triton.cdiv(n, BLOCK),)](yA, yA.stride(0), self.q_hist, self._off_q, yB, qN, qN.stride(0) if qN.dim() == 2 else 0,
                                                         self.y_op, self.kp[w:], self.ky[w:], n, LAT=LATENCY, NV=self.NV, P=self.P,
                                                         BLOCK=BLOCK, num_warps=4)  # fmt: skip
            if self._first:
                self.kp[:w] = self.kp[w]
                self.ky[:w] = self.ky[w]
            y, Nk = self._kernel(self.kw, self.kp, self.ky)
            self.lti_n.x.copy_(z0)
            qN = self.lti_n.step(Nk[:, :NN])
        # 次の呼び出しへ (履歴)
        for b in (self.kw, self.kp, self.ky):
            b[:w].copy_(b[n:])
        self.wl_buf[:LATENCY].copy_(self.wl_buf[n:])
        self.s_hist.copy_(yA[n - 2 :, :2])
        self.sp_buf[:, : self.SPH].copy_(self.sp_buf[:, n:])
        self.q_hist.copy_(yA[n - LATENCY :, 2:])
        self.N_last.copy_(Nk[-1, :NN])
        self.k += n
        self.k_dev += n
        self._first = False
        return y

    def _kernel(self, kw, kp, ky):
        n, seg = self.n, self.seg
        S = n // seg
        y = torch.empty((n,), dtype=torch.float32, device=self.device)
        nout = torch.empty((n, self.NNp), dtype=torch.float32, device=self.device)
        n0 = torch.nn.functional.pad(self.N_last, (0, self.NNp - len(self.N_last)))
        lo0, inv0, n0s, lo1, inv1, n1s = self.tab_par
        BLOCK, NW = self.out_launch
        _out_kernel[(triton.cdiv(S, BLOCK),)](
            kw, kp, ky, self.xF0, n0, *self.kmats, self.tab_coef,
            lo0, inv0, n0s, lo1, inv1, n1s, y, nout, S, seg, self.warm, self.warm,
            D=self.Dk, NV=self.NV, NN=self.NNp, P=self.P, BLOCK=BLOCK, num_warps=NW,
        )  # fmt: skip
        return y, nout
