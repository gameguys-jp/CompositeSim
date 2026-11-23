"""非線形デバイス (ダイオード、BJT、MOSFET) のモデル。ngspice (dioload.c / bjtload.c / mos1load.c) と同じ式を使う。

- 温度は TNOM = 27 °C のまま (温度係数は扱わない)。
- 直流電流: ngspice と同じ。深い逆バイアスの 3 次近似、接合ごとと C–E 間の gmin (既定 1e-12 S) も含める。
- 電荷: 空乏容量 (FC による線形化を含む) と拡散電荷 (BJT は TF・XTF・VTF・ITF・TR、ダイオードは TT)。
- 寄生抵抗 (RS / RB / RC / RE) は一定値として、内部ノードと線形抵抗に展開する (`nonlinear.expand_devices`)。
- MOSFET は level 1 (Shichman–Hodges) の直流部分だけ: VTO KP GAMMA PHI LAMBDA LD と、基板接合の IS (+ gmin)。
  ゲート容量 (TOX・CGSO など) と接合容量は扱わない (必要な容量は回路側に線形の C で置く)。W・L は素子ごとの値。
- 未対応: ダイオードの降伏 (BV)、BJT の XCJC < 1・基板容量・超過位相・電流依存のベース抵抗 (IRB)。

関数は complex-step 微分に対応させてある (分岐の判定は実部で行い、解析的な演算だけを使う)。
導関数は `jacobian_complex_step` で機械精度で求める。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

# ngspice (const.h) の定数。熱電圧 Vt = k T / q (T = 300.15 K)
K_BOLTZ = 1.38064852e-23
Q_ELEC = 1.6021766208e-19
T_NOM = 300.15
VT = K_BOLTZ * T_NOM / Q_ELEC
GMIN = 1e-12

_INF = math.inf


@dataclass(frozen=True)
class DiodeModel:
    IS: float = 1e-14
    N: float = 1.0
    RS: float = 0.0
    CJO: float = 0.0
    VJ: float = 1.0
    M: float = 0.5
    FC: float = 0.5
    TT: float = 0.0
    BV: float = _INF

    kind = "d"

    def __post_init__(self):
        if math.isfinite(self.BV):
            raise NotImplementedError("ダイオードの降伏 (BV) は未対応です")

    @property
    def has_charge(self) -> bool:
        return self.CJO != 0.0 or self.TT != 0.0

    def spice_params(self) -> dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "BV"}


@dataclass(frozen=True)
class BJTModel:
    polarity: str = "npn"  # "npn" / "pnp"
    IS: float = 1e-16
    BF: float = 100.0
    BR: float = 1.0
    NF: float = 1.0
    NR: float = 1.0
    VAF: float = _INF
    VAR: float = _INF
    IKF: float = _INF
    IKR: float = _INF
    ISE: float = 0.0
    NE: float = 1.5
    ISC: float = 0.0
    NC: float = 2.0
    RB: float = 0.0
    RE: float = 0.0
    RC: float = 0.0
    CJE: float = 0.0
    VJE: float = 0.75
    MJE: float = 0.33
    CJC: float = 0.0
    VJC: float = 0.75
    MJC: float = 0.33
    FC: float = 0.5
    TF: float = 0.0
    XTF: float = 0.0
    VTF: float = _INF
    ITF: float = 0.0
    TR: float = 0.0

    kind = "q"

    def __post_init__(self):
        if self.polarity not in ("npn", "pnp"):
            raise ValueError(f"polarity は npn / pnp: {self.polarity!r}")

    @property
    def sign(self) -> float:
        return 1.0 if self.polarity == "npn" else -1.0

    @property
    def has_qbe(self) -> bool:
        return self.CJE != 0.0 or self.TF != 0.0

    @property
    def has_qbc(self) -> bool:
        return self.CJC != 0.0 or self.TR != 0.0

    def spice_params(self) -> dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "polarity"}


@dataclass(frozen=True)
class MOSModel:
    """MOSFET level 1 (ngspice mos1)。PMOS の VTO は負の値で書く (SPICE と同じ)。"""

    polarity: str = "nmos"  # "nmos" / "pmos"
    VTO: float = 0.0
    KP: float = 2e-5
    GAMMA: float = 0.0
    PHI: float = 0.6
    LAMBDA: float = 0.0
    IS: float = 1e-14
    LD: float = 0.0

    kind = "m"

    def __post_init__(self):
        if self.polarity not in ("nmos", "pmos"):
            raise ValueError(f"polarity は nmos / pmos: {self.polarity!r}")
        if self.PHI <= 0.0:
            raise ValueError("PHI は正の値")

    @property
    def sign(self) -> float:
        return 1.0 if self.polarity == "nmos" else -1.0

    def spice_params(self) -> dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "polarity"}

    def beta(self, w: float, l: float) -> float:
        """KP W / (L − 2 LD)。"""
        leff = l - 2.0 * self.LD
        if leff <= 0.0:
            raise ValueError("実効チャネル長 L − 2 LD が正でない")
        return self.KP * w / leff


DeviceModel = DiodeModel | BJTModel | MOSModel

# SPICE のパラメータ名の別名
_ALIASES = {"va": "VAF", "vb": "VAR", "ik": "IKF", "c2": "ISE", "c4": "ISC", "cjs": "CJS", "cj0": "CJO", "pb": "VJ"}
_KINDS = {"d": DiodeModel, "npn": BJTModel, "pnp": BJTModel, "nmos": MOSModel, "pmos": MOSModel}


def make_model(kind: str, **params) -> DeviceModel:
    """kind: "d" / "npn" / "pnp" / "nmos" / "pmos"。パラメータ名は大文字小文字を区別しない。未知の名前はエラー。

    MOSFET の LEVEL は 1 だけを受け付ける。
    """
    k = kind.lower()
    if k not in _KINDS:
        raise ValueError(f"未対応のモデルの種類: {kind!r}")
    cls = _KINDS[k]
    names = {f.name.upper(): f.name for f in fields(cls)}
    kw = {}
    for key, val in params.items():
        if cls is MOSModel and key.lower() == "level":
            if float(val) != 1.0:
                raise ValueError("MOSFET は LEVEL=1 だけに対応しています")
            continue
        up = _ALIASES.get(key.lower(), key).upper()
        if up not in names or up == "POLARITY":
            raise ValueError(f"{kind} モデルの未対応のパラメータ: {key}")
        kw[names[up]] = float(val)
    if cls is not DiodeModel:
        kw["polarity"] = k
    return cls(**kw)


def model_to_spice(name: str, model: DeviceModel) -> str:
    """ngspice の .model 行 (無限大・既定値の項目は省く)。"""
    default = type(model)() if isinstance(model, DiodeModel) else type(model)(polarity=model.polarity)
    items = ["LEVEL=1"] if isinstance(model, MOSModel) else []
    for key, val in model.spice_params().items():
        if val == getattr(default, key) or not math.isfinite(val):
            continue
        items.append(f"{key}={val!r}")
    kind = "D" if isinstance(model, DiodeModel) else model.polarity.upper()
    return f".model {name} {kind}(" + " ".join(items) + ")"


# ---- 接合の式 (配列に対してベクトル化。complex-step 対応) ------------------------------------------------------


def _junction(v, isat, vtn):
    """ngspice の接合電流 isat (e^{v/vtn} − 1)。v < −3 vtn では −isat (1 + (3 vtn / (v e))³)。"""
    if not np.any(isat):
        return np.zeros_like(v)
    fwd = v.real >= -3.0 * vtn
    if fwd.all():
        return isat * (np.exp(v / vtn) - 1.0)
    ex = np.exp(np.where(fwd, v, 0.0) / vtn)
    vr = np.where(fwd, -1.0, v)
    arg = (3.0 * vtn / (vr * math.e)) ** 3
    return np.where(fwd, isat * (ex - 1.0), -isat * (1.0 + arg))


@dataclass
class _Depl:
    """空乏電荷の定数 (FC による延長の係数を前計算)。"""

    cj0: np.ndarray
    vj: np.ndarray
    m: np.ndarray
    fcv: np.ndarray
    f1: np.ndarray
    f2: np.ndarray
    f3: np.ndarray
    zero: bool

    @classmethod
    def of(cls, cj0, vj, m, fc):
        return cls(
            cj0, vj, m, fc * vj, vj * (1.0 - (1.0 - fc) ** (1.0 - m)) / (1.0 - m), (1.0 - fc) ** (1.0 + m), 1.0 - fc * (1.0 + m), bool(np.all(cj0 == 0.0))
        )

    def __call__(self, v):
        """空乏電荷 (SPICE の式。v ≥ FC·VJ では容量を 1 次式で延長する)。"""
        if self.zero:
            return np.zeros_like(v)
        low = v.real < self.fcv
        q_high = None
        if not low.all():
            q_high = self.cj0 * self.f1 + self.cj0 / self.f2 * (self.f3 * (v - self.fcv) + self.m / (2.0 * self.vj) * (v * v - self.fcv * self.fcv))
            if not low.any():
                return q_high
        arg = 1.0 - np.where(low, v, 0.0) / self.vj
        q_low = self.vj * self.cj0 * (1.0 - arg ** (1.0 - self.m)) / (1.0 - self.m)
        return q_low if q_high is None else np.where(low, q_low, q_high)


def _inv(x):
    """1/x (x が無限大か 0 なら 0)。ngspice の「未指定は 0 (= 効果なし)」と同じ扱い。"""
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(np.isfinite(x) & (x != 0.0), 1.0 / np.where(x == 0.0, 1.0, x), 0.0)


class ParamArrays:
    """同じ種類のデバイスのパラメータを配列にまとめ、式で使う定数を前計算したもの。"""

    def __init__(self, p: dict[str, np.ndarray], kind: str):
        self.p = p
        for k, v in p.items():
            setattr(self, k, v)
        if kind == "d":
            self.vte = self.N * VT
            self.depl = _Depl.of(self.CJO, self.VJ, self.M, self.FC)
        elif kind == "m":
            self.sqphi = np.sqrt(self.PHI)
            self.vto_n = self.SIGN * self.VTO  # NMOS 換算のしきい値 (PMOS の VTO < 0 → 正)
            self.beta = np.ones_like(self.KP)  # 素子ごとの W / L で上書きする (`NonlinearCircuit`)
        else:
            self.vtf, self.vtr = self.NF * VT, self.NR * VT
            self.vte, self.vtc = self.NE * VT, self.NC * VT
            self.ivaf, self.ivar = _inv(self.VAF), _inv(self.VAR)
            self.iikf, self.iikr = _inv(self.IKF), _inv(self.IKR)
            self.ovtf = _inv(1.44 * self.VTF)
            self.has_itf = self.ITF != 0.0
            self.itf_safe = np.where(self.has_itf, self.ITF, 1.0)
            self.tf_on = self.TF != 0.0
            self.depl_be = _Depl.of(self.CJE, self.VJE, self.MJE, self.FC)
            self.depl_bc = _Depl.of(self.CJC, self.VJC, self.MJC, self.FC)

    @classmethod
    def of(cls, models: list[DeviceModel]) -> ParamArrays:
        keys = [f.name for f in fields(models[0]) if f.name != "polarity"]
        p = {k: np.array([getattr(m, k) for m in models], dtype=float) for k in keys}
        if models[0].kind == "m":
            p["SIGN"] = np.array([m.sign for m in models])
        return cls(p, models[0].kind)


def diode_eval(vd, P: ParamArrays, gmin: float = GMIN):
    """返り値: (電流 id, 電荷 qd)。形は vd と同じ (…, n_dev)。"""
    cdb = _junction(vd, P.IS, P.vte)
    cd = cdb + gmin * vd
    qd = P.TT * cdb + P.depl(vd)
    return cd, qd


def bjt_eval(vbe, vbc, P: ParamArrays, gmin: float = GMIN):
    """NPN 換算の端子電圧 (vbe, vbc) → (ic, ib, qbe, qbc)。ic・ib は端子に流れ込む向き。"""
    cbe = _junction(vbe, P.IS, P.vtf)
    cben = _junction(vbe, P.ISE, P.vte) + gmin * vbe
    cbc = _junction(vbc, P.IS, P.vtr)
    cbcn = _junction(vbc, P.ISC, P.vtc) + gmin * vbc
    q1 = 1.0 / (1.0 - P.ivaf * vbc - P.ivar * vbe)
    q2 = P.iikf * cbe + P.iikr * cbc
    qb = q1 * (1.0 + np.sqrt(1.0 + 4.0 * q2)) / 2.0
    ic = (cbe - cbc) / qb - cbc / P.BR - cbcn + gmin * (vbe - vbc)  # ngspice は C–E 間にも gmin を入れる
    ib = cbe / P.BF + cben + cbc / P.BR + cbcn
    # 拡散電荷 (vbe > 0 かつ TF ≠ 0 のときだけ XTF などの補正と qb で割る。ngspice と同じ分岐)
    argtf = P.XTF * np.exp(vbc * P.ovtf)
    temp = np.where(P.has_itf, cbe / (cbe + P.itf_safe), 1.0)
    argtf = argtf * temp * temp
    mod = P.tf_on & (vbe.real > 0.0)
    cbe_q = np.where(mod, cbe * (1.0 + argtf) / qb, cbe)
    qbe = P.TF * cbe_q + P.depl_be(vbe)
    qbc = P.TR * cbc + P.depl_bc(vbc)
    return ic, ib, qbe, qbc


def _mos_junction(v, isat, gmin):
    """mos1load の基板接合: v ≤ −3 Vt では gmin v − Is、それ以外は Is (e^{v/Vt} − 1) + gmin v。"""
    fwd = v.real > -3.0 * VT
    a = np.where(fwd, v, 0.0) / VT
    ex = np.exp(np.where(a.real > 709.0, 709.0, a))  # MAX_EXP_ARG
    return np.where(fwd, isat * (ex - 1.0), -isat) + gmin * v


def mos_eval(vgs, vds, vbs, P: ParamArrays, gmin: float = GMIN):
    """NMOS 換算の端子電圧 (vgs, vds, vbs) → (ids, ibd, ibs)。

    ids はチャネル電流 (d → s)、ibd・ibs は基板接合の電流 (b → d、b → s)。ドレイン端子の電流は ids − ibd。
    vds < 0 ではドレインとソースを入れ替える (mos1load の mode = −1)。遮断領域 (vgst ≤ 0) の電流は 0。
    """
    vbd = vbs - vds
    ibs = _mos_junction(vbs, P.IS, gmin)
    ibd = _mos_junction(vbd, P.IS, gmin)
    fwd = vds.real >= 0.0
    vdsm = np.where(fwd, vds, -vds)
    vgsm = np.where(fwd, vgs, vgs - vds)
    vbsm = np.where(fwd, vbs, vbd)
    neg = vbsm.real <= 0.0
    s_neg = np.sqrt(P.PHI - np.where(neg, vbsm, 0.0))
    s_pos = P.sqphi - np.where(neg, 0.0, vbsm) / (2.0 * P.sqphi)
    s_pos = np.where(s_pos.real > 0.0, s_pos, 0.0)
    sarg = np.where(neg, s_neg, s_pos)
    von = P.vto_n - P.GAMMA * P.sqphi + P.GAMMA * sarg
    vgst = vgsm - von
    on = vgst.real > 0.0
    vg = np.where(on, vgst, 0.0)
    betap = P.beta * (1.0 + P.LAMBDA * vdsm)
    sat = vg.real <= vdsm.real
    cd = np.where(sat, 0.5 * betap * vg * vg, betap * vdsm * (vg - 0.5 * vdsm))
    cd = np.where(on, cd, 0.0)
    ids = np.where(fwd, cd, -cd)
    return ids, ibd, ibs


def pn_vcrit(isat: np.ndarray, vtn: np.ndarray) -> np.ndarray:
    """SPICE の臨界電圧 (Newton の電圧制限に使う)。"""
    return vtn * np.log(vtn / (math.sqrt(2.0) * np.maximum(isat, 1e-300)))


def pnjlim(vnew: np.ndarray, vold: np.ndarray, vtn: np.ndarray, vcrit: np.ndarray) -> np.ndarray:
    """SPICE の pnjlim (順方向の大きな跳びを対数で抑える)。"""
    out = vnew.copy()
    big = (vnew > vcrit) & (np.abs(vnew - vold) > 2.0 * vtn)
    pos = big & (vold > 0.0)
    arg = 1.0 + (vnew - vold) / vtn
    out = np.where(pos & (arg > 0), vold + vtn * np.log(np.where(arg > 0, arg, 1.0)), out)
    out = np.where(pos & (arg <= 0), vcrit, out)
    neg = big & ~(vold > 0.0)
    out = np.where(neg, vtn * np.log(np.maximum(vnew / vtn, 1e-300)), out)
    return out
