//! 実行中に変えるパラメータ (PLAN §13。`csrt_chain_set_param`)。名前は設定の項目 (`ReceiverConfig`・`ChannelConfig`) に
//! "rx."・"ch." を付けたもの。
//!
//! 呼び出し側 (`Chain`) が値を持ち、変わったら次のブロックの仕事 (`Job`) に写しを付ける。作業のスレッドは、伝送路の分を
//! そのブロックの G1 の前に (`Channel::set_params`)、受像機の分をそのブロックの遅いパスの前に当てる (`Receiver::queue_params`。
//! G1 を 1 ブロック先に送っても、ブロックの順にそろう)。
//! - 受像機のピクチャ (色相・彩度・コントラスト・明るさ): 段 2 は線形なので、バンドルに焼き込んだ値からの差を表示の YUV に
//!   掛ける行列と足す値にする (表の頭の語 2〜7、`render`)。バンドルの値のままなら表示はビット単位で前と同じ。
//! - 受像機のループ (H・V の自走、VCXO の水晶、AFC・APC、ACC、キラー、クランプ): `Receiver` と同じ式で遅いパスの定数を
//!   作り直す (`compositesim_slow::Tune`)。状態 (位相、ループの積分) はそのまま。
//! - 伝送路 (雑音、ハム、クロストーク、ケーブル): 調整できる形で書き出したバンドル (`ch.rt`) だけ。ケーブルの FIR は
//!   `channel.py` と同じ式で Rust が作る。

/// パラメータの定義 (名前、範囲の既定)
pub struct Def {
    pub name: &'static str,
    pub lo: f64,
    pub hi: f64,
}

pub const RX_HUE: usize = 0;
pub const RX_SAT: usize = 1;
pub const RX_CONTRAST: usize = 2;
pub const RX_BRIGHT: usize = 3;
pub const RX_H_HOLD: usize = 4;
pub const RX_V_FREE: usize = 5;
pub const RX_XTAL: usize = 6;
pub const RX_AFC_FN: usize = 7;
pub const RX_AFC_ZETA: usize = 8;
pub const RX_APC_FN: usize = 9;
pub const RX_APC_ZETA: usize = 10;
pub const RX_ACC: usize = 11;
pub const RX_KILLER: usize = 12;
pub const RX_CLAMP: usize = 13;
pub const CH_NOISE: usize = 14;
pub const CH_HUM_V: usize = 15;
pub const CH_HUM_FREQ: usize = 16;
pub const CH_CROSSTALK: usize = 17;
pub const CH_LENGTH: usize = 18;
pub const CH_R_SOURCE: usize = 19;
pub const CH_R_LOAD: usize = 20;
pub const N: usize = 21;
/// 受像機の項目は 0..RX_N、伝送路は RX_N..N
pub const RX_N: usize = 14;

const fn d(name: &'static str, lo: f64, hi: f64) -> Def {
    Def { name, lo, hi }
}

/// 範囲: AFC の比例の利得 2ζω_n の上限は、位相のキック (最大 0.9 ライン) が段 2 の遅れ (4 ライン) に収まるように。
/// ケーブルの長さの上限は伝送路ごと (直接の到達が FIR の履歴に収まる長さ、`Channel::max_length`)。
pub const DEFS: [Def; N] = [
    d("rx.hue_deg", -180.0, 180.0),
    d("rx.saturation", 0.0, 4.0),
    d("rx.contrast", 0.0, 4.0),
    d("rx.brightness", -100.0, 100.0),
    d("rx.h_hold", -0.1, 0.1),
    d("rx.v_free", 30.0, 120.0),
    d("rx.xtal_ppm", -3000.0, 3000.0),
    d("rx.afc_fn", 20.0, 1500.0),
    d("rx.afc_zeta", 0.1, 1.5),
    d("rx.apc_fn", 10.0, 1000.0),
    d("rx.apc_zeta", 0.1, 2.0),
    d("rx.acc", 0.0, 1.0),
    d("rx.killer", 0.0, 1.0),
    d("rx.clamp", 0.0, 1.0),
    d("ch.noise_rms", 0.0, 0.2),
    d("ch.hum_v", 0.0, 0.3),
    d("ch.hum_freq", 1.0, 1000.0),
    d("ch.crosstalk", 0.0, 4.0),
    d("ch.length", 0.0, 0.0),
    d("ch.r_source", 1.0, 1e5),
    d("ch.r_load", 1.0, 1e5),
];

/// 真偽の項目 (0 か 1。0 でなければ 1 にする)
pub fn is_bool(i: usize) -> bool {
    matches!(i, RX_ACC | RX_KILLER | RX_CLAMP)
}

/// 鎖のパラメータ: 値、使えるか、範囲 (伝送路ごとに変わるものがある)
#[derive(Clone)]
pub struct Params {
    pub v: [f64; N],
    pub avail: [bool; N],
    pub lo: [f64; N],
    pub hi: [f64; N],
}

impl Params {
    pub fn new() -> Params {
        Params {
            v: [0.0; N],
            avail: [false; N],
            lo: std::array::from_fn(|i| DEFS[i].lo),
            hi: std::array::from_fn(|i| DEFS[i].hi),
        }
    }

    pub fn index(name: &str) -> Option<usize> {
        DEFS.iter().position(|d| d.name == name)
    }

    /// 名前の値を変える (範囲の外・使えない項目はエラー)。変わったら true。
    pub fn set(&mut self, name: &str, value: f64) -> Result<bool, String> {
        let i = Self::index(name).ok_or_else(|| format!("パラメータ {name} はありません"))?;
        if !self.avail[i] {
            return Err(if i >= RX_N {
                format!("{name} は伝送路を調整できる形で書き出したバンドル (export_chain(adjustable=True)) だけ")
            } else {
                format!("{name} はこのバンドルでは変えられません (バンドルが古いか、設定が対応していない)")
            });
        }
        let v = if is_bool(i) { (value != 0.0) as u32 as f64 } else { value };
        if !v.is_finite() || v < self.lo[i] || v > self.hi[i] {
            return Err(format!("{name} = {value} は範囲 [{}, {}] の外", self.lo[i], self.hi[i]));
        }
        let changed = self.v[i] != v;
        self.v[i] = v;
        Ok(changed)
    }

    /// 使える項目の i 番目 (名前、[下限, 上限, 今の値])
    pub fn info(&self, i: usize) -> Option<(&'static str, [f64; 3])> {
        let j = (0..N).filter(|&j| self.avail[j]).nth(i)?;
        Some((DEFS[j].name, [self.lo[j], self.hi[j], self.v[j]]))
    }
}

impl Default for Params {
    fn default() -> Self {
        Self::new()
    }
}

/// 受像機の設定 (バンドルの `rx.cfg.*`。焼き込んだ値と、ループの定数の式の元)
#[derive(Clone, Copy)]
pub struct RxCfg {
    pub fs: f64,
    pub f_h: f64,
    pub f_h_nom: f64,
    pub f_sc: f64,
    pub afc_range: f64,
    pub apc_kdc: f64,
    /// H 発振の初期位相 (ラインの比)
    pub h_phase0: f64,
    /// 焼き込んだ値 (パラメータの初期値): 受像機の項目の順
    pub base: [f64; RX_N],
}

impl RxCfg {
    /// 遅いパスの定数 (`Receiver.__init__` と同じ式・同じ演算の順。バンドルの値のままならビット単位で同じ)
    pub fn tune(&self, v: &[f64]) -> compositesim_slow::Tune {
        use std::f64::consts::PI;
        let p_std = self.fs / self.f_h_nom;
        let p0 = p_std * self.f_h_nom / (self.f_h * (1.0 + v[RX_H_HOLD]));
        let wn = 2.0 * PI * v[RX_AFC_FN] / self.f_h_nom;
        let a = 2.0 * v[RX_AFC_ZETA] * wn;
        let wc = 2.0 * PI * v[RX_APC_FN] / self.f_h_nom;
        let beta = wc * wc;
        compositesim_slow::Tune {
            v_period: self.fs / v[RX_V_FREE],
            afc_p0: p0,
            afc_a: a,
            afc_b: wn * wn,
            afc_p_min: p0 / (1.0 + self.afc_range),
            afc_p_max: p0 / (1.0 - self.afc_range),
            kick_max: a * 0.5 * p_std,
            afc_t_ref0: self.h_phase0 * p0,
            clamp_on: v[RX_CLAMP] != 0.0,
            omega0: 2.0 * PI * self.f_sc * (1.0 + v[RX_XTAL] * 1e-6) / self.fs,
            alpha: 2.0 * v[RX_APC_ZETA] * wc,
            beta: beta / p_std,
            lam: 1.0 - beta / (2.0 * PI * self.apc_kdc / self.f_h_nom),
            acc: v[RX_ACC] != 0.0,
            killer: v[RX_KILLER] != 0.0,
        }
    }

    /// 表示の YUV に掛けるもの [輝度の利得, 輝度に足す値 (IRE), 色の行列 m00, m01, m10, m11] (焼き込んだ値からの差)。
    /// 輝度 = コントラスト · 信号 + 明るさ、色 = コントラスト · 彩度 · 回転 (色相を増やすと、検波の位相を進めたのと同じく
    /// (U, V) を時計回りに: U′ = U cos δ + V sin δ、V′ = −U sin δ + V cos δ)。
    pub fn picture(&self, v: &[f64]) -> [f32; 6] {
        let b = &self.base;
        let g = v[RX_CONTRAST] / b[RX_CONTRAST];
        let off = v[RX_BRIGHT] - g * b[RX_BRIGHT];
        let k = (v[RX_CONTRAST] * v[RX_SAT]) / (b[RX_CONTRAST] * b[RX_SAT]);
        let (s, c) = (v[RX_HUE] - b[RX_HUE]).to_radians().sin_cos();
        [g as f32, off as f32, (k * c) as f32, (k * s) as f32, (-k * s) as f32, (k * c) as f32]
    }
}

/// ケーブル (`channel.ChannelConfig` の反射の項目)
#[derive(Clone, Copy, PartialEq)]
pub struct Cable {
    pub fs: f64,
    pub z0: f64,
    pub vf: f64,
    pub max_echoes: u32,
    pub length: f64,
    pub r_source: f64,
    pub r_load: f64,
}

const C_LIGHT: f64 = 299_792_458.0;
/// 小数遅延の FIR の片側 (`channel.FIR_HALF`)。ケーブルの FIR はこれだけ遅れる
pub const FIR_HALF: i64 = 16;

/// 0 次の第 1 種変形ベッセル関数 (べき級数。引数 ≤ 8 で丸めの程度)
fn i0(x: f64) -> f64 {
    let q = 0.25 * x * x;
    let (mut s, mut t) = (1.0, 1.0);
    for k in 1..200 {
        t *= q / (k * k) as f64;
        s += t;
        if t < 1e-17 * s {
            break;
        }
    }
    s
}

/// 分数遅延 μ の窓つき sinc (Kaiser、β = 8、和が 1。`receiver.filters.frac_delay_taps`)。μ = 0 は 1 タップ (0 番目が 1)。
fn frac_delay_taps(mu: f64) -> Vec<f64> {
    let half = FIR_HALF;
    if mu == 0.0 {
        return (-half + 1..=half).map(|j| if j == 0 { 1.0 } else { 0.0 }).collect();
    }
    let beta = 8.0;
    let ib = i0(beta);
    let h: Vec<f64> = (-half + 1..=half)
        .map(|j| {
            let x = j as f64 - mu;
            let r = x / half as f64;
            let wv = i0(beta * (1.0 - r * r).clamp(0.0, 1.0).sqrt()) / ib;
            let y = std::f64::consts::PI * x;
            y.sin() / y * wv
        })
        .collect();
    // 和は numpy の sum と同じ順 (8 本の累積を対ごとに。長さ 32 は 8 の倍数)
    let mut r = [0.0f64; 8];
    for c in h.chunks(8) {
        for (a, v) in r.iter_mut().zip(c) {
            *a += v;
        }
    }
    let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    h.into_iter().map(|v| v / s).collect()
}

impl Cable {
    /// (遅延 [サンプル]、利得) の列 (`ChannelConfig.echoes`)
    fn echoes(&self) -> Vec<(f64, f64)> {
        let gs = (self.r_source - self.z0) / (self.r_source + self.z0);
        let gl = (self.r_load - self.z0) / (self.r_load + self.z0);
        let a = 2.0 * self.z0 / (self.r_source + self.z0);
        let r = gs * gl;
        let mut n_e = 1;
        if r != 0.0 {
            n_e = if r.abs() < 1.0 {
                (self.max_echoes as f64).min((1e-6f64.ln() / r.abs().ln()).ceil().max(1.0) + 1.0) as u32
            } else {
                self.max_echoes
            };
        }
        let delay = self.length / (self.vf * C_LIGHT);
        (0..n_e).map(|n| ((2 * n + 1) as f64 * delay * self.fs, (1.0 + gl) * a * r.powf(n as f64))).collect()
    }

    /// 0 でないタップ (遅れ, 係数) を遅れの順に。遅れが h_max を超える反射は落とす (直接の到達が入らなければ None)。
    pub fn fir(&self, h_max: u32) -> Option<Vec<(u32, f32)>> {
        let mut h: Vec<f64> = Vec::new();
        for (k, (ds, g)) in self.echoes().into_iter().enumerate() {
            let di = ds + FIR_HALF as f64;
            let n_int = di.floor();
            let hi = n_int as i64 + FIR_HALF;
            if hi > h_max as i64 {
                if k == 0 {
                    return None;
                }
                break;
            }
            if h.len() <= hi as usize {
                h.resize(hi as usize + 1, 0.0);
            }
            for (m, t) in frac_delay_taps(di - n_int).into_iter().enumerate() {
                h[(n_int as i64 - FIR_HALF + 1) as usize + m] += g * t;
            }
        }
        Some(h.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, v)| (i as u32, *v as f32)).collect())
    }

    /// 反射 max_echoes 個 (最後の遅れ (2 max_echoes − 1) L/v) がすべて履歴 h_max に収まる最大の長さ (m)。終端の抵抗によらず、
    /// この長さまでは焼き込んだ FIR (`channel.py`) と同じ反射を持つ
    pub fn max_length(&self, h_max: u32) -> f64 {
        let n = (2 * self.max_echoes.max(1) - 1) as f64;
        ((h_max as i64 - 2 * FIR_HALF - 1) as f64 / n / self.fs * self.vf * C_LIGHT).max(0.0)
    }
}
