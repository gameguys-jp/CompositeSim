"""Ref-1 のブロック分割シミュレーション (オフラインでコンパイルし、実行時は表と線形の漸化式だけ) と ngspice との比較。

流れ (各ブロックは `Ref1` のネットリストのブロックから作る):
1. デジタル部 (`TimingGenerator`) → ロジック出力 (ZOH + 区間内のエッジ位置 τ)。
2. L1 (線形、厳密): 画素・バーストゲート → 変調器の信号 vsu、vsv (格子点の値)。
3. MOD (位相別の表): 信号 (格子点の値、区間内は直線) → 出力段のブロック OUT への「区間ごとの駆動」と格子点の値。
   U と V は同じ回路で、V のキャリアは 2 サンプル進んでいるので、同じ表を位相をずらして使う。
4. OUT (DK 法、M = 1): 画素・同期 (ZOH + τ) と、変調器からの駆動 (`ExtDrive`) → コンポジット出力。
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import spice
from .digital import DigitalConfig, LogicSignals, TimingGenerator
from .dk_table import PortTable, build_table, simulate_table
from .discretize import DiscreteModal, ModalSystem
from .mna import compile_circuit
from .nonlinear import DiscreteDK, ExtDrive, FineDrive, NonlinearCircuit
from .phase_table import PhaseTable, build_phase_tables
from ..timing import VOLTS_PER_IRE
from .ref1 import V_LOGIC, Ref1, Ref1Params

CACHE_DIR = Path("out/cache")


def wide_digital() -> DigitalConfig:
    """任意の映像向けの広い DAC (PLAN §13): 横 768 ドット (4fsc のドットクロック。放送の 4fsc の標本化の有効画素と同じ数)、
    各色 8 ビット (RGBA8 の値がそのまま DAC のコード)。映像の期間は今と同じ (カウント 128〜896)。Ref1Model・Ref3Model の
    `digital` に渡すと、回路の DAC も 8 ビットになる (満了は 1 V のままなので、加算器の調整値はそのまま使える)。"""
    return DigitalConfig(dot_div=1, width_px=768, dac_bits=8)


@dataclass
class ModTables:
    """変調器の表: 区間 [t_{k−1}, t_k] の細かい点 t_{k−1} + iT/M (i = 1..M) の出力の値 (絶対値)。

    最後の点 (i = M) は格子点 t_k の値。下流のブロックの状態への駆動は、実行時に `FineDrive` の重みを掛けて作る
    (表は下流の回路によらない。下流の定数を変えても表を作り直さなくてよい)。
    """

    fine: list[PhaseTable]  # M 個 (点 i = 1..M)
    s_lo: float
    s_hi: float

    @property
    def M(self) -> int:
        return len(self.fine)

    def __call__(self, s: np.ndarray, phase0: int) -> np.ndarray:
        """信号 s (N,) → 細かい点の値 (M, N)。"""
        return np.stack([t(s, phase0) for t in self.fine])


def drive_from_fine(fd: FineDrive, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """細かい点の値 V (M, N) (`ModTables` の出力) → (Δ (d, N)、格子点の値 e (N,))。Δ_0 は 0。

    Δ_k = W_0 (u(t_{k−1}) − u_op) + Σ_{i=1..M} W_i (u(t_{k−1} + iT/M) − u_op)。u(t_{k−1}) は前のサンプルの最後の点。
    """
    M = V.shape[0]
    if fd.M != M:
        raise ValueError(f"細かい点の数が違います (表 {M}、駆動の重み {fd.M})")
    dev = V - fd.u_op
    D = np.zeros((fd.W.shape[1], V.shape[1]))
    D[:, 1:] = fd.W[0][:, None] * dev[M - 1, :-1][None, :] + fd.W[1:].T @ dev[:, 1:]
    return D, V[M - 1]


@dataclass
class Ref1Result:
    y: np.ndarray  # (N,) コンポジット出力 [V] (75 Ω 終端)
    n0: int
    logic: LogicSignals
    vs: np.ndarray  # (2, N) 変調器の信号 (vsu, vsv)
    extra: dict = field(default_factory=dict)


def _hash(*objs) -> str:
    """キャッシュのキー。表を作るコード (下の各モジュール) の中身も含める (コードを直したら作り直す)。"""
    here = Path(__file__).parent
    code = [(here / f).read_bytes() for f in ("phase_table.py", "nonlinear.py", "devices.py", "discretize.py", "dk_table.py", "digital.py")]
    return hashlib.sha1(pickle.dumps((objs, code))).hexdigest()[:16]


def oscillator_grid(M: int = 64, cache: bool = True, log=None) -> tuple[float, float]:
    """主発振器 (水晶のピアス発振、`pierce_oscillator`) の周期定常解から格子の間隔を決める。

    返り値は (格子の間隔 T = 周期 / 2 (8fsc)、クロック出力が 2.5 V を上向きに横切る位相 [周期の割合])。
    格子のサンプル 2c をクロックの立ち上がり (デジタル部のカウント c) に合わせる。
    """
    from .library import pierce_oscillator
    from .oscillator import find_pss

    path = CACHE_DIR / f"osc_{_hash(M, 'pierce-v1')}.pkl"
    if cache and path.exists():
        return pickle.loads(path.read_bytes())
    (log or (lambda *_: None))("主発振器の周期定常解を計算中…")
    pss = find_pss(pierce_oscillator(), M=M, initial={"#il:lx1": 8e-3})
    res = (pss.period / 2, pss.crossing("clk", 2.5) / pss.period)
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(res))
    return res


class Ref1Model:
    """Ref-1 のコンパイル済みモデル。T は格子の間隔 (8fsc)。"""

    def __init__(
        self,
        timing,
        T: float,
        params: Ref1Params | None = None,
        digital: DigitalConfig | None = None,
        m_mod: int = 16,
        n_s: int = 33,
        memory: int = 4,
        s_range: tuple[float, float] = (1.25, 1.95),
        cache: bool = True,
        log=None,
    ):
        if params is None and digital is not None:  # 回路の DAC のビット数はデジタル部に合わせる (広い DAC、PLAN §13)
            params = Ref1Params(dac_bits=digital.dac_bits)
        self.ref = Ref1(params)
        self.T = T
        self.gen = TimingGenerator(timing, digital or DigitalConfig(dac_bits=self.ref.p.dac_bits))
        if self.gen.cfg.dac_bits != self.ref.p.dac_bits:
            raise ValueError("DAC のビット数がデジタル部と回路で違います")
        self.log = log or (lambda *_: None)
        # L1 (線形)
        c_l1 = self.ref.l1()
        self.l1 = ModalSystem.from_state_space(compile_circuit(c_l1)).discretize(T)
        self.l1_inputs = [n[1:] for n in c_l1.input_names]  # "v" を除いた信号名 ("cc" は電源)
        # OUT (DK、M = 1)
        c_out = self.ref.out()
        self.out_dk: DiscreteDK = NonlinearCircuit(c_out).linearize().discretize(T)
        self.out_inputs = [n[1:] for n in c_out.input_names]
        names = self.out_dk.nlc.input_names
        self.fd_u: FineDrive = self.out_dk.fine_drive_weights(names.index("vcu"), m_mod)
        self.fd_v: FineDrive = self.out_dk.fine_drive_weights(names.index("vcv"), m_mod)
        if not np.allclose(self.fd_u.W, self.fd_v.W, rtol=1e-9, atol=1e-12 * np.abs(self.fd_u.W).max()):
            raise ValueError("cu と cv の駆動の重みが違います (同じ表を使えない)")
        # MOD (位相別の表)
        self.m_mod = m_mod
        self.cache = cache
        self._out_table: PortTable | None = None
        car = self.gen.signals(8, 8, T)  # キャリアの 1 周期 (値と区間内のエッジ)
        key = _hash(self.ref.mod().to_spice(), T, m_mod, n_s, memory, s_range, car.values.tobytes(), car.tau.tobytes(), "mod-v3")
        path = CACHE_DIR / f"ref1_mod_{key}.pkl"
        if cache and path.exists():
            self.mod = pickle.loads(path.read_bytes())
        else:
            self.mod = self._build_mod(n_s, memory, s_range)
            if cache:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                path.write_bytes(pickle.dumps(self.mod))

    # ---- 変調器 ----
    def carrier(self, k: np.ndarray, which: str = "u") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """サンプル番号 k のキャリア (carp, carn) の値と τ。U は qb / nqb、V は qa / nqa。"""
        per = self.gen.signals(8, 8, self.T)  # 1 周期 (8 サンプル)。先頭の区間のエッジも正しく出るように 8 から
        p, n = ("qb", "nqb") if which == "u" else ("qa", "nqa")
        ip, inn = per.index(p), per.index(n)
        ph = np.asarray(k) % 8
        return per.values[ip, ph], per.values[inn, ph], per.tau[ip, ph], per.tau[inn, ph]

    def mod_drive(self, s: np.ndarray, k: np.ndarray):
        """MOD ブロックの入力 [vcc, vsig, vcarp, vcarn] と τ。"""
        s = np.atleast_2d(s)
        B, L = s.shape
        cp, cn, tp, tn = self.carrier(k, "u")
        u = np.empty((B, 4, L))
        u[:, 0] = 5.0
        u[:, 1] = s
        u[:, 2] = V_LOGIC * cp[None, :]
        u[:, 3] = V_LOGIC * cn[None, :]
        tau = np.zeros_like(u)
        tau[:, 2] = tp[None, :]
        tau[:, 3] = tn[None, :]
        return u, tau

    def _build_mod(self, n_s: int, memory: int, s_range: tuple[float, float]) -> ModTables:
        c_mod = self.ref.mod()
        nlc = NonlinearCircuit(c_mod)
        if nlc.input_names != ["vcc", "vsig", "vcarp", "vcarn"]:
            raise ValueError(f"MOD の入力の並びが想定と違います: {nlc.input_names}")
        M = self.m_mod
        dk = nlc.linearize().discretize(self.T, {"vsig": "foh"}, M)

        def observe(dk_, u, tau, u_prev, state):
            # サンプル k のチャンネル i − 1 = 区間 [k−1, k] の点 i の値。k = 0 の i < M は未定義 (先頭の値で埋める)
            yf, st = dk_.simulate(u, tau=tau, u_prev=u_prev, state=state, fine=True)
            y = yf[:, 0, :]
            B, LM = y.shape
            L = LM // M
            Y = np.concatenate([np.repeat(y[:, :1], M - 1, axis=1), y], axis=1)[:, : L * M]
            return Y.reshape(B, L, M).transpose(0, 2, 1), st

        self.log(f"変調器の表を作成中 (M = {M}、区間内の {M} 点)…")
        tabs = build_phase_tables(dk, self.mod_drive, *s_range, observe=observe, memory=memory, n_s=n_s)
        return ModTables(tabs, *s_range)

    # ---- 入力の並べ替え ----
    @staticmethod
    def _inputs(names: list[str], sig: LogicSignals, extra: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        u = np.empty((len(names), sig.n))
        tau = np.zeros_like(u)
        for j, nm in enumerate(names):
            if nm in extra:
                u[j] = extra[nm]
            else:
                i = sig.index(nm)
                u[j] = V_LOGIC * sig.values[i]
                tau[j] = sig.tau[i]
        return u, tau

    # ---- シミュレーション ----
    def out_table(self) -> PortTable:
        """OUT の非線形ポート (出力段のトランジスタ、2 次元) の解の表 (R3)。

        範囲は、100% カラーバーのラインと白のラインを DK 参照 (Newton 法) で通したときの予測値 p から決める。
        """
        if self._out_table is None:
            key = _hash(self.ref.p, self.T, self.gen.cfg, "outtab-v1")
            path = CACHE_DIR / f"ref1_out_{key}.pkl"
            if self.cache and path.exists():
                self._out_table = pickle.loads(path.read_bytes())
            else:
                from ..patterns import color_bars

                self.log("出力段の解の表を作成中…")
                tm = self.gen.timing
                codes = self.gen.quantize(color_bars(self.gen.cfg.width_px, tm.height, 1.0))
                codes[1::2] = (1 << self.gen.cfg.dac_bits) - 1  # 奇数行は白
                line = tm.active_lines[tm.height // 2]
                spl = tm.samples_per_line
                r = self.simulate(line * spl - 40, 2 * spl + 80, codes, method="probe")
                self._out_table = build_table(self.out_dk, r.extra["ports"])
                if self.cache:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(pickle.dumps(self._out_table))
        return self._out_table

    def simulate(self, n0: int, n: int, codes: np.ndarray | None = None, vs_prefilter: bool = True,
                 method: str = "newton") -> Ref1Result:  # fmt: skip
        """絶対サンプル番号 n0 から n サンプル。初期状態は最初の入力での直流の定常状態 (ngspice の .tran と同じ)。

        method: OUT (出力段を含む非線形ブロック) の解き方。"newton" は DK 参照 (毎サンプル Newton 法)、
        "table" は解の表 (R3、Newton なし)。"probe" は Newton 法で、表の範囲を決めるための予測値も返す。
        """
        sig = self.gen.signals(n0, n + 1, self.T, codes)
        # L1
        u1, t1 = self._inputs(self.l1_inputs, sig, {"cc": 5.0})
        vs, _ = self.l1.simulate(u1, t1, u_prev=u1[:, 0])
        s_u, s_v = vs[0], vs[1]
        if vs_prefilter:
            # 変調器の表は、信号を格子点の間で直線 (FOH) とみなして作ってある。信号の曲がり (2 MHz の低域通過の後でも
            # ナイキスト近くの成分が残る) を直線で近似した誤差は、クロマで 2e-3 になる。格子点の値を s − Δ²s/12 に
            # 置き換えて区間の平均を 4 次まで合わせると、連続の波形を入れた場合 (4e-4) と同じ程度まで縮む
            s_u, s_v = (_foh_prefilter(x) for x in (s_u, s_v))
        # MOD (U と V は同じ表。V のキャリア qa は U の qb より 2 サンプル進む)
        Du, eu = drive_from_fine(self.fd_u, self.mod(s_u, n0))
        Dv, ev = drive_from_fine(self.fd_v, self.mod(s_v, n0 + 2))
        ext = self.fd_u.ext(Du, eu - self.fd_u.u_op) + self.fd_v.ext(Dv, ev - self.fd_v.u_op)
        # OUT
        op = self.out_dk.model.op.u
        names = self.out_dk.nlc.input_names
        fixed = {"cc": 5.0, "cu": op[names.index("vcu")], "cv": op[names.index("vcv")]}
        u2, t2 = self._inputs(self.out_inputs, sig, fixed)
        u2, t2 = u2[:, :n], t2[:, :n]
        up = u2[:, 0].copy()
        st = self.out_dk.initial_state(up)
        extra = {"cu": eu[:n], "cv": ev[:n]}
        if method == "table":
            y, oor = simulate_table(self.out_dk, self.out_table(), u2, u_prev=up, state=st, tau=t2, ext=_cut(ext, n))
            extra["out_of_range"] = oor
        elif method == "probe":
            y, _, _, ps = self.out_dk.simulate(u2, tau=t2, u_prev=up, state=st, ext=_cut(ext, n), return_ports=True)
            extra["ports"] = ps.reshape(-1, ps.shape[-1])
        elif method == "newton":
            y, _ = self.out_dk.simulate(u2, tau=t2, u_prev=up, state=st, ext=_cut(ext, n))
        else:
            raise ValueError(f"未知の method: {method}")
        oi = self.out_dk.nlc.output_names.index("out")
        sig_n = LogicSignals(sig.names, sig.values[:, :n], sig.tau[:, :n], n0)
        extra["y_all"] = y
        return Ref1Result(y[oi], n0, sig_n, vs[:, :n], extra)

    # ---- ngspice ----
    def spice_deck(self, n0: int, n: int, codes: np.ndarray | None = None, tmax: float | None = None, ramp: float = 1e-10,
                   options: str = ".options reltol=1e-6 abstol=1e-12 vntol=1e-9") -> tuple[str, np.ndarray]:  # fmt: skip
        """回路全体の ngspice デッキ (ロジック出力は区分線形、エッジは幅 `ramp` の直線で中心が (k + τ)T)。"""
        sig = self.gen.signals(n0, n, self.T, codes)
        ckt = self.ref.full()
        T = self.T
        src = {}
        for name in ckt.input_names:
            s = name[1:]
            if s == "cc":
                continue
            i = sig.index(s)
            vals, tau = V_LOGIC * sig.values[i], sig.tau[i]
            t, v = [0.0], [vals[0]]
            for k in range(1, n):
                if vals[k] != vals[k - 1]:
                    te = (k + tau[k]) * T
                    t += [te - ramp / 2, te + ramp / 2]
                    v += [vals[k - 1], vals[k]]
            t.append(n * T)
            v.append(vals[-1])
            src[name] = spice.pwl_spec(np.array(t), np.array(v))
        tmax = T / 16 if tmax is None else tmax
        deck = ckt.to_spice(src, f".tran {float(tmax)!r} {float((n - 1) * T)!r} 0 {float(tmax)!r}", options=options)
        return deck, np.arange(n) * T

    def run_spice(self, n0: int, n: int, codes: np.ndarray | None = None, **kw) -> dict[str, np.ndarray]:
        """ngspice で回路全体を計算し、出力 (out など) を格子点の値にして返す。"""
        deck, tk = self.spice_deck(n0, n, codes, **kw)
        vec = spice.run_deck(deck, timeout=3600)[-1].vectors
        t = vec["time"].real
        ckt = self.ref.full()
        ys = spice._output_vectors(ckt, vec)
        return {name: np.interp(tk, t, ys[i]) for i, name in enumerate(ckt.output_names)}


def _cut(ext: ExtDrive, n: int) -> ExtDrive:
    return ExtDrive(ext.w[..., :n], ext.pu[..., :n], ext.yu[..., :n])


def _foh_prefilter(s: np.ndarray) -> np.ndarray:
    """直線で結んだ波形の区間平均が、滑らかな元の波形の区間平均と 4 次まで合うように補正したサンプル列。"""
    d2 = np.zeros_like(s)
    d2[1:-1] = s[2:] - 2 * s[1:-1] + s[:-2]
    return s - d2 / 12.0


# ---- レベルの測定と調整 ----------------------------------------------------------------------------------------


@dataclass
class LineLevels:
    """75 Ω 終端での電圧 [V]。ブランキング (黒) からの差。"""

    white: float  # 白 (全ビット 1) − ブランキング。規格は 714 mV
    sync: float  # 同期先端 − ブランキング。規格は −286 mV
    burst_pp: float  # バーストの p-p (中央 3 周期の正弦波の当てはめ)。規格は 40 IRE = 286 mV
    burst_phase_deg: float  # バーストの位相 (C = U sinθ + V cosθ の規約で、−U 軸が 180°)
    blank: float  # ブランキングの絶対値 (AC 結合の後なので、ほぼ 0)


def measure_levels(model: Ref1Model, line: int | None = None, method: str = "newton") -> LineLevels:
    """黒のライン (同期、バースト、ブランキング) と白のライン (映像期間) を続けて流して、出力のレベルを測る。"""
    gen = model.gen
    tm = gen.timing
    cfg = gen.cfg
    spl = tm.samples_per_line
    rows = np.asarray(tm.active_lines)
    r0 = len(rows) // 2
    line = int(rows[r0]) if line is None else line
    r0 = int(np.nonzero(rows == line)[0][0])
    codes = np.zeros((tm.height, cfg.width_px, 3), dtype=np.int64)
    codes[r0 + 1] = (1 << cfg.dac_bits) - 1
    pre = 40
    n0 = line * spl - pre
    r = model.simulate(n0, 2 * spl + pre, codes, method=method)
    y = r.y
    a = pre  # 黒のラインの先頭
    pic = slice(a + 2 * cfg.pic_start + 40, a + 2 * cfg.pic_end - 40)
    blank = float(y[pic].mean())
    white = float(y[pic.start + spl : pic.stop + spl].mean()) - blank
    sync = float(y[a + 20 : a + 2 * cfg.hsync - 20].mean()) - blank
    k = np.arange(a + 2 * cfg.burst_start + 24, a + 2 * cfg.burst_start + 48)  # バーストの中央 3 周期
    th = 2 * np.pi * (k + n0) / 8
    A = np.stack([np.ones_like(th), np.sin(th), np.cos(th)], axis=1)
    c0, cu, cv = np.linalg.lstsq(A, y[k], rcond=None)[0]
    return LineLevels(white, sync, 2 * float(np.hypot(cu, cv)), float(np.degrees(np.arctan2(cv, cu)) % 360), blank)


TARGET_LEVELS = {"white": 0.714, "sync": -0.286, "burst_pp": 0.4 * 0.714}


def calibrate(timing, T: float, params: Ref1Params | None = None, iterations: int = 3, log=None, **model_kw) -> tuple[Ref1Params, LineLevels]:
    """加算器の利得の調整 (trim_y、trim_sync、trim_c) を、出力のレベルが規格に合うように決める。

    出力段のトランジスタの曲がり (電流で vbe が変わる) があるので、測って直すのを繰り返す。
    変調器の表は下流の定数によらないので、作り直さない。
    """
    import dataclasses

    log = log or (lambda *_: None)
    p = params or Ref1Params()
    for it in range(iterations):
        lv = measure_levels(Ref1Model(timing, T, p, **model_kw))
        log(f"  {it}: 白 {lv.white * 1e3:.2f} mV、同期 {lv.sync * 1e3:.2f} mV、バースト {lv.burst_pp * 1e3:.2f} mV p-p"
            f" (trim_y {p.trim_y:.5f}、trim_sync {p.trim_sync:.5f}、trim_c {p.trim_c:.5f})")  # fmt: skip
        p = dataclasses.replace(
            p,
            trim_y=p.trim_y * TARGET_LEVELS["white"] / lv.white,
            trim_sync=p.trim_sync * TARGET_LEVELS["sync"] / lv.sync,
            trim_c=p.trim_c * TARGET_LEVELS["burst_pp"] / lv.burst_pp,
        )
    lv = measure_levels(Ref1Model(timing, T, p, **model_kw))
    log(f"  調整後: 白 {lv.white * 1e3:.2f} mV、同期 {lv.sync * 1e3:.2f} mV、バースト {lv.burst_pp * 1e3:.2f} mV p-p")
    return p, lv


# ---- L0 との比較 ----------------------------------------------------------------------------------------------


def fractional_shift(x: np.ndarray, d: float) -> np.ndarray:
    """周期的な信号 x を d サンプル早める (帯域制限の補間、FFT)。"""
    n = len(x)
    f = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(2j * np.pi * f * d), n)


@dataclass
class Ref1Evaluation:
    image_ref1: np.ndarray  # Ref-1 の出力を復調した画像
    image_l0: np.ndarray  # 同じコード (理想 DAC) を L0 で符号化して復調した画像
    delay: float  # 同期の前縁で測った遅延 [サンプル]
    composite: np.ndarray  # Ref-1 の出力 (遅延を除いたもの) [V]
    composite_l0: np.ndarray
    demod_ref1: object
    demod_l0: object
    decoder: object
    psnr: float  # 同期でそろえた復調画像の L0 との差 (輝度遅延線の分だけ映像が右にずれる)
    luma_delay: float  # 同期を基準にした輝度の遅延 [サンプル] (回路の群遅延、`path_delays`)
    chroma_delay: float  # 同じく色
    psnr_aligned: float  # 輝度の遅延の分だけ戻してから比べた PSNR


def evaluate_frame(model: Ref1Model, image: np.ndarray, frame_index: int = 0, yc: str = "comb", method: str = "table",
                   log=None) -> Ref1Evaluation:  # fmt: skip
    """1 フレームを Ref-1 で生成し、同じ理想受像機で L0 と比べる。

    - 理想受像機は直流再生と AGC をかける (出力段の AC 結合のため)。
    - Ref-1 の出力は回路の遅延の分だけ遅れるので、同期の前縁の 50% 点でそろえてから復調する。
    """
    from ..decoder_ideal import DecoderConfig, IdealDecoder
    from ..encoder_ideal import EncoderConfig, IdealEncoder
    from ..measure import sync_pulses_measured

    log = log or (lambda *_: None)
    gen = model.gen
    fsc = 1.0 / (8 * model.T)
    vt = gen.video_timing(fsc)
    ps, pw = gen.picture_window(fsc)
    codes = gen.quantize(image)
    n0 = vt.frame_offset(frame_index)
    log("1 フレームを計算中…")
    r = model.simulate(n0, vt.samples_per_frame, codes, method=method)
    if method == "table" and r.extra["out_of_range"]:
        log(f"警告: 出力段の表の範囲外の点 {r.extra['out_of_range']}")
    dec = IdealDecoder(vt, DecoderConfig(yc_separation=yc, clamp=True, agc=True, picture_start=ps, picture_width=pw))
    # 遅延: 直流再生してから、通常の水平同期の前縁を名目の位置と比べる
    x = dec.restore_levels(r.y / VOLTS_PER_IRE) * VOLTS_PER_IRE
    pulses = sync_pulses_measured(x, vt)
    nominal = np.array(vt.sync_pulses())[:, 0]
    t0 = pulses[:, 0]
    idx = np.searchsorted(nominal, t0 - 0.5e-6)
    ok = idx < len(nominal)
    delay = float(np.median(t0[ok] - nominal[idx[ok]]) * vt.fs)
    y = fractional_shift(r.y, delay)
    demod = dec.demodulate(y, frame_index)
    img = dec.to_image(demod, image.shape[1])
    enc = IdealEncoder(vt, EncoderConfig(picture_start=ps, picture_width=pw))
    y0 = enc.encode(gen.code_image(codes), frame_index)
    demod0 = dec.demodulate(y0, frame_index)
    img0 = dec.to_image(demod0, image.shape[1])
    h, w = img.shape[:2]
    inner = (slice(h // 20, h - h // 20), slice(w // 20, w - w // 20))

    def psnr(a, b):
        return 10 * np.log10(1.0 / max(float(np.mean((a[inner] - b[inner]) ** 2)), 1e-30))

    # 輝度の遅延 (同期を基準、回路の群遅延) の分だけ戻して比べる
    pd = path_delays(model.ref)
    luma_delay = (pd["luma"] - pd["sync"]) / model.T
    chroma_delay = (pd["chroma"] - pd["sync"]) / model.T
    demod_a = dec.demodulate(fractional_shift(y, luma_delay), frame_index)
    img_a = dec.to_image(demod_a, image.shape[1])
    return Ref1Evaluation(img, img0, delay, y, y0, demod, demod0, dec, psnr(img, img0), luma_delay, chroma_delay, psnr(img_a, img0))


def path_delays(ref: Ref1, f_low: float = 0.3e6) -> dict[str, float]:
    """各路の群遅延 [s] (小信号の線形モデルから)。

    - luma: 画素 (緑の最上位ビット) → out、f_low で。
    - sync: 同期 → out、f_low で。
    - chroma: 色差の信号段 (画素 → vsu、f_low) + クロマ BPF 以降 (cu → out、fsc)。変調器自体の遅延 (数 ns) は含まない。
    """
    from ..timing import FSC_NTSC

    def gd(H, f):
        return float(-np.gradient(np.unwrap(np.angle(H)), 2 * np.pi * f)[1])

    lm = NonlinearCircuit(ref.out()).linearize()
    ins, oi = lm.nlc.input_names, lm.nlc.output_names.index("out")
    f = f_low * np.array([0.99, 1.0, 1.01])
    H = lm.ss.freq_response(f)
    fc = ref.p.f_bpf * np.array([0.999, 1.0, 1.001]) if ref.p.f_bpf else FSC_NTSC * np.array([0.999, 1.0, 1.001])
    Hc = lm.ss.freq_response(fc)
    l1 = compile_circuit(ref.l1())
    H1 = l1.freq_response(f)
    t_sig = gd(H1[:, l1.output_names.index("vsu"), l1.input_names.index("vb3")], f)
    return {
        "luma": gd(H[:, oi, ins.index("vg3")], f),
        "sync": gd(H[:, oi, ins.index("vsync")], f),
        "chroma": t_sig + gd(Hc[:, oi, ins.index("vcu")], fc),
    }


def plot_spice_compare(t: np.ndarray, y_model: np.ndarray, y_spice: np.ndarray, path, title: str) -> None:
    """上: コンポジット出力の重ね描き、下: 差 (モデル − ngspice) [mV]。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .golden import MODEL_COLOR, SPICE_COLOR, _style

    fig, (a0, a1) = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    t_us = t * 1e6
    a0.plot(t_us, y_model, color=MODEL_COLOR, linewidth=1.2, label="model (blocks + tables)")
    a0.plot(t_us, y_spice, color=SPICE_COLOR, linewidth=0.8, linestyle=(0, (4, 3)), label="ngspice (full circuit)")
    a0.set_ylabel("composite [V]", fontsize=9)
    a0.legend(frameon=False, fontsize=8, loc="upper right")
    a0.set_title(title, fontsize=10, loc="left")
    a1.plot(t_us, (y_model - y_spice) * 1e3, color=MODEL_COLOR, linewidth=0.7)
    a1.set_ylabel("model − ngspice [mV]", fontsize=9)
    a1.set_xlabel("time [µs]", fontsize=9)
    for ax in (a0, a1):
        _style(ax)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)

