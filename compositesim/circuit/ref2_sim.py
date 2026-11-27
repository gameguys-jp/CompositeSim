"""Ref-2 (デジタル位相選択型) のコンパイル済みモデルと、ngspice・L0 との比較。

流れ:
1. デジタル部 (`PhaseSelectGenerator`) → ロジック出力 (DAC のコードの補数)。12fsc の格子のエッジなので、区間内のエッジは
   2 つまで (`LogicSignals.tau2`)。
2. 回路全体 (DK、M = 1): 1 つ目のエッジは `tau`、2 つ目は `DiscreteDK.second_edge_ext` の駆動で足す。非線形のポートは
   出力段のトランジスタ (2 次元) で、実行時の表現は解の表 (R3)。
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import spice
from .digital import LogicSignals
from .digital_ps import PhaseSelectConfig, PhaseSelectGenerator
from .dk_table import PortTable, build_table, simulate_table
from .nonlinear import DiscreteDK, NonlinearCircuit
from .ref1 import V_LOGIC, VCC
from .ref1_sim import LineLevels, fractional_shift
from .ref2 import Ref2, Ref2Params
from ..timing import VOLTS_PER_IRE

CACHE_DIR = Path("out/cache")
_CODE = ("nonlinear.py", "devices.py", "discretize.py", "dk_table.py", "digital.py", "digital_ps.py", "ref2.py", "ref2_sim.py")
TARGET_LEVELS = {"white": 0.714, "sync": -0.286}


def _hash(*objs) -> str:
    """キャッシュのキー。表を作るコードの中身も含める (コードを直したら作り直す)。"""
    here = Path(__file__).parent
    code = [(here / f).read_bytes() for f in _CODE]
    return hashlib.sha1(pickle.dumps((objs, code))).hexdigest()[:16]


@dataclass
class Ref2Result:
    y: np.ndarray  # コンポジット出力 (75 Ω 終端) [V]
    n0: int
    signals: LogicSignals
    extra: dict = field(default_factory=dict)  # 回路の他の出力 (base、emit、o_out)、表の範囲外の数など


class Ref2Model:
    """Ref-2 のコンパイル済みモデル。T は格子の間隔 (8fsc)。"""

    def __init__(self, timing, T: float, params: Ref2Params | None = None, digital: PhaseSelectConfig | None = None,
                 cache: bool = True, log=None):  # fmt: skip
        self.ref = Ref2(params)
        p = self.ref.p
        cfg = digital or PhaseSelectConfig(dac_bits=p.dac_bits, step_ire=p.step_ire, code_blank=p.code_blank)
        if (cfg.dac_bits, cfg.step_ire, cfg.code_blank) != (p.dac_bits, p.step_ire, p.code_blank):
            raise ValueError("DAC のビット数・刻み・ブランキングのコードがデジタル部と回路で違います")
        self.gen = PhaseSelectGenerator(timing, cfg)
        self.T = T
        self.cache = cache
        self.log = log or (lambda *_: None)
        c = self.ref.full()
        self.dk: DiscreteDK = NonlinearCircuit(c).linearize().discretize(T)
        self.inputs = [nm[1:] for nm in c.input_names]  # "v" を除いた名前 ("cc" は電源)
        self._table: PortTable | None = None

    # ---- 入力 ----
    def inputs_from(self, sig: LogicSignals) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ロジック出力 → 回路の入力 (u、tau、tau2、mid)。いずれも (入力数, n) で、電圧は絶対値。"""
        m, n = len(self.inputs), sig.n
        u, tau, tau2, mid = (np.zeros((m, n)) for _ in range(4))
        for j, nm in enumerate(self.inputs):
            if nm == "cc":
                u[j] = VCC
                continue
            i = sig.index(nm)
            u[j] = V_LOGIC * sig.values[i]
            tau[j] = sig.tau[i]
            tau2[j] = sig.tau2[i]
            mid[j] = V_LOGIC * sig.mid[i]
        return u, tau, tau2, mid

    # ---- シミュレーション ----
    def table(self) -> PortTable:
        """出力段のトランジスタ (2 次元のポート) の解の表 (R3)。

        範囲は、パレットの全色 (輝度 3 と 0 のラインを交互) と白のラインを DK 参照 (Newton 法) で通したときの予測値から決める。
        """
        if self._table is None:
            key = _hash(self.ref.full().to_spice(), self.T, self.gen.cfg, "ref2-tab-v1")
            path = CACHE_DIR / f"ref2_out_{key}.pkl"
            if self.cache and path.exists():
                self._table = pickle.loads(path.read_bytes())
            else:
                self.log("出力段の解の表を作成中…")
                tm = self.gen.timing
                w = self.gen.cfg.width_px
                hue = np.minimum(np.arange(w) * 16 // w, 15)
                pix = np.empty((tm.height, w), dtype=np.int64)
                pix[0::3] = 48 + hue  # 輝度 3
                pix[1::3] = hue  # 輝度 0
                pix[2::3] = 48 + 12  # 白
                r0 = tm.height // 2 - (tm.height // 2) % 3
                line = tm.active_lines[r0]
                spl = tm.samples_per_line
                r = self.simulate(line * spl - 40, 3 * spl + 80, pix, method="probe")
                self._table = build_table(self.dk, r.extra["ports"])
                if self.cache:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(pickle.dumps(self._table))
        return self._table

    def simulate(self, n0: int, n: int, pix: np.ndarray | None = None, method: str = "table") -> Ref2Result:
        """絶対サンプル番号 n0 から n サンプル。初期状態は最初の入力での直流の定常状態 (ngspice の .tran と同じ)。

        pix はパレットの番号 (H, width_px)。method: "table" は解の表 (R3、Newton なし)、"newton" は DK 参照
        (毎サンプル Newton 法)、"probe" は Newton 法で、表の範囲を決めるための予測値も返す。
        """
        sig = self.gen.signals(n0, n, self.T, pix)
        u, tau, tau2, mid = self.inputs_from(sig)
        tau[:, 0] = tau2[:, 0] = 0.0  # 最初のサンプルは定常状態から (ngspice のデッキと同じく、最初の区間のエッジは入れない)
        up = u[:, 0].copy()
        st = self.dk.initial_state(up)
        ext = self.dk.second_edge_ext(u, tau, tau2, mid)
        extra: dict = {}
        if method == "table":
            y, oor = simulate_table(self.dk, self.table(), u, u_prev=up, state=st, tau=tau, ext=ext)
            extra["out_of_range"] = oor
        elif method == "probe":
            y, _, _, ps = self.dk.simulate(u, tau=tau, u_prev=up, state=st, ext=ext, return_ports=True)
            extra["ports"] = ps.reshape(-1, ps.shape[-1])
        elif method == "newton":
            y, _ = self.dk.simulate(u, tau=tau, u_prev=up, state=st, ext=ext)
        else:
            raise ValueError(f"未知の method: {method}")
        names = self.dk.nlc.output_names
        for i, nm in enumerate(names):
            extra[nm] = y[i]
        return Ref2Result(y[names.index("out")], n0, sig, extra)

    # ---- ngspice ----
    def spice_deck(self, n0: int, n: int, pix: np.ndarray | None = None, tmax: float | None = None, ramp: float = 1e-10,
                   options: str = ".options reltol=1e-6 abstol=1e-12 vntol=1e-9") -> tuple[str, np.ndarray]:  # fmt: skip
        """回路全体の ngspice デッキ (ロジック出力は区分線形、エッジは幅 `ramp` の直線で、中心が (k + τ)T と (k + τ2)T)。"""
        sig = self.gen.signals(n0, n, self.T, pix)
        ckt = self.ref.full()
        T = self.T
        src = {}
        for name in ckt.input_names:
            s = name[1:]
            if s == "cc":
                continue
            i = sig.index(s)
            vals, tau, tau2, mid = V_LOGIC * sig.values[i], sig.tau[i], sig.tau2[i], V_LOGIC * sig.mid[i]
            t, v = [0.0], [vals[0]]

            def edge(te, a, b):
                t.extend([te - ramp / 2, te + ramp / 2])
                v.extend([a, b])

            for k in range(1, n):
                if tau[k] > 0:
                    if tau2[k] > 0:
                        edge((k + tau[k]) * T, vals[k - 1], mid[k])
                        edge((k + tau2[k]) * T, mid[k], vals[k])
                    else:
                        edge((k + tau[k]) * T, vals[k - 1], vals[k])
                elif vals[k] != vals[k - 1]:
                    edge(k * T, vals[k - 1], vals[k])
            t.append(n * T)
            v.append(vals[-1])
            src[name] = spice.pwl_spec(np.array(t), np.array(v))
        tmax = T / 64 if tmax is None else tmax
        deck = ckt.to_spice(src, f".tran {float(tmax)!r} {float((n - 1) * T)!r} 0 {float(tmax)!r}", options=options)
        return deck, np.arange(n) * T

    def run_spice(self, n0: int, n: int, pix: np.ndarray | None = None, **kw) -> dict[str, np.ndarray]:
        """ngspice で回路全体を計算し、出力 (out など) を格子点の値にして返す。"""
        deck, tk = self.spice_deck(n0, n, pix, **kw)
        vec = spice.run_deck(deck, timeout=3600)[-1].vectors
        t = vec["time"].real
        ckt = self.ref.full()
        ys = spice._output_vectors(ckt, vec)
        return {name: np.interp(tk, t, ys[i]) for i, name in enumerate(ckt.output_names)}


# ---- レベルの測定と調整 ----------------------------------------------------------------------------------------

WHITE = 48 + 12  # パレットの白 (輝度 3 の高いコード、100 IRE)
BLACK = 14


def measure_levels(model: Ref2Model, line: int | None = None, method: str = "newton") -> LineLevels:
    """黒のライン (同期、バースト、ブランキング) と白のライン (映像期間) を続けて流して、出力のレベルを測る。"""
    gen = model.gen
    tm = gen.timing
    cfg = gen.cfg
    spl = tm.samples_per_line
    rows = np.asarray(tm.active_lines)
    r0 = len(rows) // 2
    line = int(rows[r0]) if line is None else line
    r0 = int(np.nonzero(rows == line)[0][0])
    pix = np.full((tm.height, cfg.width_px), BLACK, dtype=np.int64)
    pix[r0 + 1] = WHITE
    pre = 40
    n0 = line * spl - pre
    r = model.simulate(n0, 2 * spl + pre, pix, method=method)
    y = r.y
    a = pre  # 黒のラインの先頭
    s = lambda hc: int(round(2 * hc / 3))  # noqa: E731  半クロック → サンプル
    pic = slice(a + s(cfg.pic_start) + 40, a + s(cfg.pic_end) - 40)
    blank = float(y[pic].mean())
    white = float(y[pic.start + spl : pic.stop + spl].mean()) - blank
    sync = float(y[a + 20 : a + s(cfg.hsync) - 20].mean()) - blank
    k = np.arange(a + s(cfg.burst_start) + 24, a + s(cfg.burst_start) + 48)  # バーストの中央 3 周期
    th = 2 * np.pi * (k + n0) / 8
    A = np.stack([np.ones_like(th), np.sin(th), np.cos(th)], axis=1)
    c0, cu, cv = np.linalg.lstsq(A, y[k], rcond=None)[0]
    return LineLevels(white, sync, 2 * float(np.hypot(cu, cv)), float(np.degrees(np.arctan2(cv, cu)) % 360), blank)


def calibrate(timing, T: float, params: Ref2Params | None = None, iterations: int = 3, log=None, **model_kw) -> tuple[Ref2Params, LineLevels]:
    """利得の調整 (trim) を、白 − ブランキングが 714 mV になるように決める (同期の深さは DAC のコードの比で決まる)。"""
    import dataclasses

    log = log or (lambda *_: None)
    p = params or Ref2Params()
    for it in range(iterations):
        lv = measure_levels(Ref2Model(timing, T, p, **model_kw))
        log(f"  {it}: 白 {lv.white * 1e3:.2f} mV、同期 {lv.sync * 1e3:.2f} mV、バースト {lv.burst_pp * 1e3:.2f} mV p-p (trim {p.trim:.5f})")
        p = dataclasses.replace(p, trim=p.trim * TARGET_LEVELS["white"] / lv.white)
    lv = measure_levels(Ref2Model(timing, T, p, **model_kw))
    log(f"  調整後: 白 {lv.white * 1e3:.2f} mV、同期 {lv.sync * 1e3:.2f} mV、バースト {lv.burst_pp * 1e3:.2f} mV p-p")
    return p, lv


# ---- L0 との比較 ----------------------------------------------------------------------------------------------


@dataclass
class Ref2Evaluation:
    image_ref2: np.ndarray  # Ref-2 の出力を復調した画像
    image_l0: np.ndarray  # パレットの理想の色 (方形波の直流と基本波) を L0 で符号化して復調した画像
    delay: float  # 同期の前縁で測った遅延 [サンプル]
    composite: np.ndarray  # Ref-2 の出力 (遅延を除いたもの) [V]
    composite_l0: np.ndarray
    demod_ref2: object
    demod_l0: object
    decoder: object
    psnr: float


def evaluate_frame(model: Ref2Model, pix: np.ndarray, frame_index: int = 0, yc: str = "comb", method: str = "table",
                   log=None) -> Ref2Evaluation:  # fmt: skip
    """1 フレームを Ref-2 で生成し、同じ理想受像機 (直流再生 + AGC) で L0 と比べる。同期の前縁の 50% 点でそろえる。

    Ref-1 の `evaluate_frame` と同じく、フレームの先頭 (同期の先端) の直流の定常状態から計算する。結合容量 (時定数 33 ms) は
    定常にならないので、明るい絵の後では同期が浅くなる (出力段の電流が同期の先端で減る)。AGC はその分だけ利得を上げる。
    """
    from ..decoder_ideal import DecoderConfig, IdealDecoder
    from ..encoder_ideal import EncoderConfig, IdealEncoder
    from ..measure import sync_pulses_measured

    log = log or (lambda *_: None)
    gen = model.gen
    fsc = 1.0 / (8 * model.T)
    vt = gen.video_timing(fsc)
    ps, pw = gen.picture_window(fsc)
    n0 = vt.frame_offset(frame_index)
    log("Ref-2 の 1 フレームを計算中…")
    r = model.simulate(n0, vt.samples_per_frame, pix, method=method)
    if method == "table" and r.extra["out_of_range"]:
        log(f"警告: 出力段の表の範囲外の点 {r.extra['out_of_range']}")
    yr = r.y
    dec = IdealDecoder(vt, DecoderConfig(yc_separation=yc, clamp=True, agc=True, picture_start=ps, picture_width=pw))
    x = dec.restore_levels(yr / VOLTS_PER_IRE) * VOLTS_PER_IRE
    pulses = sync_pulses_measured(x, vt)
    nominal = np.array(vt.sync_pulses())[:, 0]
    t0 = pulses[:, 0]
    idx = np.searchsorted(nominal, t0 - 0.5e-6)
    ok = idx < len(nominal)
    delay = float(np.median(t0[ok] - nominal[idx[ok]]) * vt.fs)
    y = fractional_shift(yr, delay)
    demod = dec.demodulate(y, frame_index)
    w = pix.shape[1]
    img = dec.to_image(demod, w)
    enc = IdealEncoder(vt, EncoderConfig(picture_start=ps, picture_width=pw))
    y0 = enc.encode(gen.index_image(pix), frame_index)
    demod0 = dec.demodulate(y0, frame_index)
    img0 = dec.to_image(demod0, w)
    h = img.shape[0]
    inner = (slice(h // 20, h - h // 20), slice(w // 20, w - w // 20))
    psnr = 10 * np.log10(1.0 / max(float(np.mean((img[inner] - img0[inner]) ** 2)), 1e-30))
    return Ref2Evaluation(img, img0, delay, y, y0, demod, demod0, dec, psnr)

