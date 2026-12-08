//! 受像機の遅いパス (ライン単位の逐次処理) の実行時実装。
//!
//! `compositesim/receiver/receiver.py` の `Receiver._slow_step` と、そこから呼ばれる
//! `VIntegrator`・`VOscillator`・`HAfc`・クランプ・`BurstPll` を同じ式で移したもの (float64)。
//! 1 ラインの処理は数十サンプルの積和と分岐だけなので、1 フィールド (262 ライン) で数十 µs になる。
//!
//! 入力:
//! - 同期分離のエッジ (時刻、レベル)。GPU の速いパス 1 で求めたもの。
//! - 速いパス 1 の信号 (結合の後の信号 hp と、色の路の信号 c)。クランプの窓とバーストゲートの中だけを読む。
//!
//! 出力: ラインごとの記録 (`REC` 個の f64)。速いパス 2 (GPU) はこれを引いて復調・表示する。
//!
//! C ABI: `sp_new` → (`sp_push_edges` → `sp_run_f32` / `sp_run_f64`)* → `sp_free`。
//!
//! 速さ (1 ラインは 1 µs 未満。式は Python と同じで、違いは丸めの程度):
//! - 信号は面ごと (hp の面と c の面) でも交互でも読める。クランプは hp、バーストは c だけを読むので、面ごとなら触る
//!   キャッシュの行が半分になる。次のラインの窓 (今の H-AFC の予測の位置) を先読みする (DRAM の待ちを隠す)。
//! - バーストの位相の検出は回転の漸化式を偶数番・奇数番の 2 本にする (依存の連鎖が半分)。sin ω・cos ω は ω0 の値と ν の
//!   展開で。VCXO の位相 φ は 1 ラインごとに 2π で畳む (三角関数の引数を小さく保つ。表は φ / 2π の端数しか使わない)。
//! - エッジの探索は、前のラインの窓の終わりの位置から進める (二分探索はエッジを足した後と切った後だけ)。

use std::cell::Cell;
use std::f64::consts::TAU;
use std::slice;

/// パラメータの数 (Python 側と順番をそろえる。`compositesim/runtime/slowpath.py` の `PARAMS`)。
pub const N_PARAMS: usize = 63;
/// 1 ラインの記録の f64 の数 (`compositesim/runtime/slowpath.py` の `RECORD`)。
pub const REC: usize = 21;
/// `sp_state` の f64 の数。
pub const N_STATE: usize = 9;

#[derive(Clone, Copy)]
struct Pll {
    omega0: f64,
    alpha: f64,
    beta: f64,
    lam: f64,
    nu_max: f64,
    b_target: f64,
    acc: bool,
    acc_rate: f64,
    acc_lo: f64,
    acc_hi: f64,
    acc_min: f64,
    killer: bool,
    kill_rate: f64,
    kill_on: f64,
    kill_off: f64,
    phi: f64,
    t: f64,
    nu: f64,
    gain: f64,
    lock: f64,
    color_on: bool,
    /// sin ω0、cos ω0
    sw0: f64,
    cw0: f64,
}

struct ChromaLine {
    t: f64,
    phi: f64,
    omega: f64,
    gain: f64,
    color_on: bool,
    error: f64,
    lock: f64,
    amp: f64,
}

impl Pll {
    fn omega(&self) -> f64 {
        self.omega0 + self.nu
    }

    /// sin ω、cos ω (ω = ω0 + ν)。|ν| が小さければ ω0 の値と ν の展開で (打ち切りの誤差は丸めより小さい)。
    fn omega_sin_cos(&self) -> (f64, f64) {
        let nu = self.nu;
        if nu.abs() < 1e-3 {
            let n2 = nu * nu;
            let sn = nu * (1.0 - n2 / 6.0 * (1.0 - n2 / 20.0));
            let cn = 1.0 - 0.5 * n2 * (1.0 - n2 / 12.0);
            (self.sw0 * cn + self.cw0 * sn, self.cw0 * cn - self.sw0 * sn)
        } else {
            self.omega().sin_cos()
        }
    }

    /// `BurstPll.step` (present = true)。ゲートの中の色信号 (ボルト、ACC の前) は sig.c(k0 + i) (i < n)。
    /// hann はゲートの長さのハン窓の重み (和が 1)、inv_v は 1 / (ボルト / IRE)。
    fn step<S: Signal>(&mut self, sig: &S, k0: i64, n: usize, hann: &[f64], inv_v: f64, t_end: f64) -> ChromaLine {
        let omega = self.omega();
        let mut err = 0.0;
        let mut amp = 0.0;
        let lock_now;
        if n >= 4 {
            let g = self.gain;
            // sin φ_i、cos φ_i (φ_i = φ_0 + ω i) は回転の漸化式で (三角関数は 1 組だけ)。偶数番 (a) と奇数番 (b) の 2 本を 2ω ずつ回す
            let (s0, c0) = (self.phi + omega * (k0 as f64 - self.t)).sin_cos();
            let (ds, dc) = self.omega_sin_cos();
            let (ds2, dc2) = (2.0 * ds * dc, dc * dc - ds * ds);
            let (mut sa, mut ca) = (s0, c0);
            let (mut sb, mut cb) = (s0 * dc + c0 * ds, c0 * dc - s0 * ds);
            let (mut ssa, mut sca, mut ssb, mut scb) = (0.0, 0.0, 0.0, 0.0);
            let hann = &hann[..n];
            let mut i = 0;
            while i + 1 < n {
                let k = k0 + i as i64;
                let wa = hann[i] * sig.c(k);
                let wb = hann[i + 1] * sig.c(k + 1);
                ssa += wa * sa;
                sca += wa * ca;
                ssb += wb * sb;
                scb += wb * cb;
                (sa, ca) = (sa * dc2 + ca * ds2, ca * dc2 - sa * ds2);
                (sb, cb) = (sb * dc2 + cb * ds2, cb * dc2 - sb * ds2);
                i += 2;
            }
            if i < n {
                let wa = hann[i] * sig.c(k0 + i as i64);
                ssa += wa * sa;
                sca += wa * ca;
            }
            let a_s = 2.0 * g * ((ssa + ssb) * inv_v);
            let a_c = 2.0 * g * ((sca + scb) * inv_v);
            amp = a_s.hypot(a_c);
            err = -a_c / self.b_target;
            if self.acc && amp > self.acc_min * self.b_target {
                self.gain = (g * (self.b_target / amp).powf(self.acc_rate)).clamp(self.acc_lo, self.acc_hi);
            }
            lock_now = -a_s / self.b_target;
        } else {
            lock_now = 0.0;
        }
        let phi_end = self.phi + omega * (t_end - self.t);
        self.nu = (self.lam * self.nu + self.beta * err).clamp(-self.nu_max, self.nu_max);
        let phi = phi_end + self.alpha * err;
        self.phi = phi - TAU * (phi / TAU).floor();
        self.t = t_end;
        if self.killer {
            self.lock += self.kill_rate * (lock_now - self.lock);
            if self.color_on && self.lock < self.kill_off {
                self.color_on = false;
            } else if !self.color_on && self.lock > self.kill_on {
                self.color_on = true;
            }
        }
        ChromaLine {
            t: self.t,
            phi: self.phi,
            omega: self.omega(),
            gain: self.gain,
            color_on: self.color_on,
            error: err,
            lock: self.lock,
            amp,
        }
    }
}

/// 速いパス 1 の信号。絶対番号 k の結合の後の信号 hp と色の路の信号 c。
trait Signal {
    fn hp(&self, k: i64) -> f64;
    fn c(&self, k: i64) -> f64;
    /// [k0, k1) の hp / c をキャッシュに先読みする (範囲の外は無視)。
    fn prefetch(&self, k0: i64, k1: i64, c: bool);
}

/// 要素 i (絶対番号 start + i) の hp が d[i·stride + hp_off]、c が d[i·stride + c_off] の配列
/// (交互: stride 2、オフセット 0 と 1。面ごと: stride 1、オフセット 0 と長さ)。
struct Strided<'a, T> {
    d: &'a [T],
    start: i64,
    len: usize,
    stride: usize,
    hp_off: usize,
    c_off: usize,
}

impl<T: Copy + Into<f64>> Signal for Strided<'_, T> {
    #[inline(always)]
    fn hp(&self, k: i64) -> f64 {
        self.d[(k - self.start) as usize * self.stride + self.hp_off].into()
    }

    #[inline(always)]
    fn c(&self, k: i64) -> f64 {
        self.d[(k - self.start) as usize * self.stride + self.c_off].into()
    }

    fn prefetch(&self, k0: i64, k1: i64, c: bool) {
        let i0 = (k0 - self.start).clamp(0, self.len as i64) as usize;
        let i1 = (k1 - self.start).clamp(0, self.len as i64) as usize;
        if i0 >= i1 {
            return;
        }
        let off = if c { self.c_off } else { self.hp_off };
        let step = (64 / (std::mem::size_of::<T>() * self.stride)).max(1);
        let mut i = i0;
        loop {
            prefetch_read(&self.d[i * self.stride + off]);
            if i + 1 >= i1 {
                break;
            }
            i = (i + step).min(i1 - 1);
        }
    }
}

#[inline(always)]
fn prefetch_read<T>(p: &T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const T as *const i8, core::arch::x86_64::_MM_HINT_T0)
    };
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p as *const T, options(nostack, readonly, preserves_flags))
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

/// 同期分離のエッジの列 (`SyncSeparator` のエッジの部分)。
struct Edges {
    t: Vec<f64>,
    lvl: Vec<i8>,
    level0: i8,
    /// 前の探索 (x, upper(x))。x 以上の探索はそこから進める (エッジを足すか切ったら NaN)
    hint: Cell<(f64, usize)>,
}

impl Edges {
    /// searchsorted(t, x, side="right")
    fn upper(&self, x: f64) -> usize {
        let (hx, hi) = self.hint.get();
        let i = if hx <= x {
            let mut i = hi;
            while i < self.t.len() && self.t[i] <= x {
                i += 1;
            }
            i
        } else {
            self.t.partition_point(|&v| v <= x)
        };
        self.hint.set((x, i));
        i
    }

    /// upper(x) = i のときの x でのレベル
    fn level_before(&self, i: usize) -> i8 {
        if i > 0 {
            self.lvl[i - 1]
        } else {
            self.level0
        }
    }

    /// 区間 [s, e] にかかる同期パルス (区間で切った (開始, 終了))。
    fn pulses(&self, s: f64, e: f64, out: &mut Vec<(f64, f64)>) {
        out.clear();
        let i0 = self.upper(s);
        let i1 = self.upper(e);
        let mut start = if self.level_before(i0) == 1 { Some(s) } else { None };
        for i in i0..i1 {
            if self.lvl[i] == 1 {
                start = Some(self.t[i]);
            } else if let Some(a) = start {
                out.push((a, self.t[i]));
                start = None;
            }
        }
        if let Some(a) = start {
            out.push((a, e));
        }
    }

    fn trim(&mut self, before: f64) {
        let i = self.t.partition_point(|&v| v < before);
        if i > 0 {
            self.level0 = self.lvl[i - 1];
            self.t.drain(..i);
            self.lvl.drain(..i);
            self.hint.set((f64::NAN, 0));
        }
    }
}

/// 実行中に変える定数 (PLAN §13。本番のランタイムの `csrt_chain_set_param` の受像機の項目から、`Receiver` と同じ式で作る)。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tune {
    /// V 発振の自走の周期 (サンプル)
    pub v_period: f64,
    /// H-AFC: 自走の周期、比例と積分の利得、周期の範囲、位相のキックの上限 (段 2 の遅れの見積もり)
    pub afc_p0: f64,
    pub afc_a: f64,
    pub afc_b: f64,
    pub afc_p_min: f64,
    pub afc_p_max: f64,
    pub kick_max: f64,
    /// H 発振の初期の基準の時刻 (h_phase0 · 自走の周期。まだ 1 ラインも回していないときだけ使う)
    pub afc_t_ref0: f64,
    pub clamp_on: bool,
    /// バースト PLL: VCXO の自走の角周波数 (rad / サンプル)、ループの係数
    pub omega0: f64,
    pub alpha: f64,
    pub beta: f64,
    pub lam: f64,
    pub acc: bool,
    pub killer: bool,
}

pub struct SlowPath {
    /// 表示の 1 ラインの周期 (`Receiver.P_v` = fs / f_h。縦の行の間隔)
    p_nom: f64,
    // V 積分
    v_tau: f64,
    v_thr: f64,
    v_rearm: f64,
    vint_t: f64,
    vint_v: f64,
    vint_armed: bool,
    // V 発振
    v_period: f64,
    v_window: f64,
    v_t_start: f64,
    // H-AFC
    afc_p0: f64,
    afc_w: f64,
    afc_w_nom: f64,
    afc_a: f64,
    afc_b: f64,
    afc_p_min: f64,
    afc_p_max: f64,
    afc_t_ref: f64,
    afc_win_start: f64,
    afc_p: f64,
    vgate: bool,
    vgate_lo: f64,
    vgate_hi: f64,
    sync_half: f64,
    d_sync: f64,
    kick_max: f64,
    need_o: f64,
    // クランプ
    clamp_on: bool,
    clamp_tau: f64,
    clamp_gain: f64,
    clamp_w0: f64,
    clamp_w1: f64,
    clamp_t: Vec<f64>,
    clamp_v: Vec<f64>,
    /// exp(−1 / clamp_tau)
    clamp_r: f64,
    // 色
    d_c1: f64,
    bg0: f64,
    bg1: f64,
    /// 1 / (ボルト / IRE)
    inv_v: f64,
    pll: Pll,
    // 表示の位置
    v_top: f64,
    height: i64,
    field_start: f64,
    line_index: i64,
    field_index: i64,
    field_synced: bool,
    retraces: Vec<(f64, bool)>,
    edges: Edges,
    // 作業用
    pulses: Vec<(f64, f64)>,
    hann: Vec<Vec<f64>>, // ゲートの長さ n ごとのハン窓の重み (hann[n])
}

impl SlowPath {
    fn from_params(p: &[f64]) -> SlowPath {
        SlowPath {
            p_nom: p[0],
            v_tau: p[1],
            v_thr: p[2],
            v_rearm: p[3],
            v_period: p[4],
            v_window: p[5],
            v_t_start: p[6],
            afc_p0: p[7],
            afc_w: p[8],
            afc_w_nom: p[9],
            afc_a: p[10],
            afc_b: p[11],
            afc_p_min: p[12],
            afc_p_max: p[13],
            afc_t_ref: p[14],
            afc_win_start: p[15],
            afc_p: p[16],
            vgate: p[17] != 0.0,
            vgate_lo: p[18],
            vgate_hi: p[19],
            sync_half: p[20],
            d_sync: p[21],
            kick_max: p[22],
            need_o: p[23],
            clamp_on: p[24] != 0.0,
            clamp_tau: p[25],
            clamp_gain: p[26],
            clamp_w0: p[27],
            clamp_w1: p[28],
            clamp_t: vec![0.0],
            clamp_v: vec![0.0],
            clamp_r: (-1.0 / p[25]).exp(),
            d_c1: p[29],
            bg0: p[30],
            bg1: p[31],
            inv_v: 1.0 / p[32],
            pll: Pll {
                omega0: p[33],
                alpha: p[34],
                beta: p[35],
                lam: p[36],
                nu_max: p[37],
                b_target: p[38],
                acc: p[39] != 0.0,
                acc_rate: p[40],
                acc_lo: p[41],
                acc_hi: p[42],
                acc_min: p[43],
                killer: p[44] != 0.0,
                kill_rate: p[45],
                kill_on: p[46],
                kill_off: p[47],
                phi: p[48],
                t: p[49],
                nu: p[50],
                gain: p[51],
                lock: p[52],
                color_on: p[53] != 0.0,
                sw0: p[33].sin(),
                cw0: p[33].cos(),
            },
            v_top: p[54],
            height: p[55] as i64,
            field_start: p[56],
            edges: Edges { t: Vec::new(), lvl: Vec::new(), level0: p[57] as i8, hint: Cell::new((f64::NAN, 0)) },
            line_index: p[58] as i64,
            field_index: p[59] as i64,
            field_synced: false,
            vint_t: p[60],
            vint_v: p[61],
            vint_armed: p[62] != 0.0,
            retraces: Vec::new(),
            pulses: Vec::new(),
            hann: Vec::new(),
        }
    }

    /// 実行中に変える定数を置き換える (状態: 位相、ループの積分、利得、ラインの番号はそのまま)。同じ値なら何も変わらない。
    /// - H 発振の自走の周期 afc_p0 が変わったら、今の周期 (ループの積分) を同じ周波数だけずらす (自走の周期にいたら新しい
    ///   自走の周期)。可変範囲で切る。
    /// - キラーを外したら色を出す (キラーで消えたままにしない)。ACC を外したら今の利得のまま。
    /// - クランプを止めると、最後の補正が時定数で減っていく (入力の結合コンデンサだけの形に戻る)。
    pub fn set_tune(&mut self, t: &Tune) {
        if t.afc_p0 != self.afc_p0 && self.line_index == 0 {
            // まだ 1 ラインも回していなければ、H 発振の初期の状態も新しい自走の周期で作り直す (`HAfc.__init__` と同じ式。
            // その設定で書き出したバンドルと同じになる)
            self.afc_t_ref = t.afc_t_ref0;
            self.afc_win_start = t.afc_t_ref0 - t.afc_p0 + self.afc_w;
        }
        if t.afc_p0 != self.afc_p0 {
            self.afc_p = if self.afc_p == self.afc_p0 {
                t.afc_p0
            } else {
                1.0 / (1.0 / self.afc_p + 1.0 / t.afc_p0 - 1.0 / self.afc_p0)
            };
        }
        self.afc_p = self.afc_p.clamp(t.afc_p_min, t.afc_p_max);
        self.v_period = t.v_period;
        self.afc_p0 = t.afc_p0;
        self.afc_a = t.afc_a;
        self.afc_b = t.afc_b;
        self.afc_p_min = t.afc_p_min;
        self.afc_p_max = t.afc_p_max;
        self.kick_max = t.kick_max;
        self.clamp_on = t.clamp_on;
        if t.omega0 != self.pll.omega0 {
            self.pll.omega0 = t.omega0;
            self.pll.sw0 = t.omega0.sin();
            self.pll.cw0 = t.omega0.cos();
        }
        self.pll.alpha = t.alpha;
        self.pll.beta = t.beta;
        self.pll.lam = t.lam;
        self.pll.acc = t.acc;
        if self.pll.killer && !t.killer {
            self.pll.color_on = true;
        }
        self.pll.killer = t.killer;
    }

    fn window_end(&self) -> f64 {
        self.afc_t_ref + self.afc_w
    }

    /// 次のラインを処理するのに要る速いパス 1 の終わり (`Receiver._line_need`)。
    fn line_need(&self) -> f64 {
        self.window_end().max(self.afc_t_ref + self.kick_max + self.need_o) + 8.0
    }

    /// `VIntegrator.advance`: t_end まで進め、しきい値を越えた時刻を triggers に入れる。
    fn vint_advance(&mut self, t_end: f64, triggers: &mut Vec<f64>) {
        triggers.clear();
        let e = &self.edges;
        let mut i = e.upper(self.vint_t);
        let mut level = e.level_before(i);
        let (mut t, mut v) = (self.vint_t, self.vint_v);
        while t < t_end {
            let t_next = if i < e.t.len() && e.t[i] < t_end { e.t[i] } else { t_end };
            let dt = t_next - t;
            let v_new;
            if level == 1 {
                if self.vint_armed && v < self.v_thr {
                    let tc = self.v_tau * ((1.0 - v) / (1.0 - self.v_thr)).ln();
                    if tc <= dt {
                        triggers.push(t + tc);
                        self.vint_armed = false;
                    }
                }
                v_new = 1.0 + (v - 1.0) * (-dt / self.v_tau).exp();
            } else {
                v_new = v * (-dt / self.v_tau).exp();
                if !self.vint_armed && v_new < self.v_rearm {
                    self.vint_armed = true;
                }
            }
            v = v_new;
            t = t_next;
            if i < e.t.len() && t_next == e.t[i] {
                level = e.lvl[i];
                i += 1;
            }
        }
        self.vint_t = t;
        self.vint_v = v;
    }

    /// `VOscillator.advance`: 新しい帰線を retraces に足す。
    fn vosc_advance(&mut self, t_end: f64, triggers: &[f64]) {
        let mut j = 0;
        loop {
            let t_free = self.v_t_start + self.v_period;
            let t_trig = if j < triggers.len() { triggers[j] } else { f64::INFINITY };
            if t_trig <= t_free && t_trig <= t_end {
                if (t_trig - self.v_t_start) / self.v_period >= self.v_window {
                    self.v_t_start = t_trig;
                    self.retraces.push((t_trig, true));
                }
                j += 1;
                continue;
            }
            if t_free <= t_end {
                self.v_t_start = t_free;
                self.retraces.push((t_free, false));
                continue;
            }
            break;
        }
    }

    /// `HAfc.phase_detector`
    fn phase_detector(&self) -> f64 {
        let (s0, tr, w) = (self.afc_win_start, self.afc_t_ref, self.afc_w);
        let mut pieces = [(0.0, 0.0, 0.0, 0.0); 2];
        let np = if tr - w > s0 {
            pieces[0] = (s0, tr - w, 1.0, -1.0);
            pieces[1] = (tr - w, tr + w, -1.0, 1.0);
            2
        } else {
            pieces[0] = (s0, tr + w, -1.0 + 2.0 * (s0 - (tr - w)) / (2.0 * w), 1.0);
            1
        };
        let mut q = 0.0;
        for &(a, b) in &self.pulses {
            for &(x0, x1, r0, r1) in &pieces[..np] {
                let lo = a.max(x0);
                let hi = b.min(x1);
                if hi <= lo {
                    continue;
                }
                let slope = (r1 - r0) / (x1 - x0);
                q += (r0 - slope * x0) * (hi - lo) + 0.5 * slope * (hi * hi - lo * lo);
            }
        }
        q * w / self.afc_w_nom
    }

    fn clamp_at(&self, t: f64) -> f64 {
        let n = self.clamp_t.len();
        let j = self.clamp_t.partition_point(|&v| v <= t);
        let j = if j == 0 { 0 } else { (j - 1).min(n - 1) };
        self.clamp_v[j] * (-(t - self.clamp_t[j]) / self.clamp_tau).exp()
    }

    /// 1 ライン (`Receiver._slow_step`)。
    fn step<S: Signal>(&mut self, sig: &S, buf_start: i64, rec: &mut [f64]) {
        let mut triggers = Vec::new();
        let we = self.window_end();
        self.vint_advance(we, &mut triggers);
        self.vosc_advance(we, &triggers);
        let mut pulses = std::mem::take(&mut self.pulses);
        self.edges.pulses(self.afc_win_start, we, &mut pulses);
        self.pulses = pulses;
        let mut gated = false;
        if self.vgate {
            for &(a, b) in &self.pulses {
                if self.afc_win_start < a && b < we {
                    let w = b - a;
                    if !(self.vgate_lo < w && w < self.vgate_hi) {
                        gated = true;
                    }
                }
            }
        }
        // H-AFC
        let e = if gated { 0.0 } else { self.phase_detector().clamp(-0.5 * self.afc_p0, 0.5 * self.afc_p0) };
        let t_ref = self.afc_t_ref;
        let t_new = t_ref + self.afc_a * e;
        self.afc_p = (self.afc_p + self.afc_b * e).clamp(self.afc_p_min, self.afc_p_max);
        self.afc_win_start = we;
        self.afc_t_ref = t_new + self.afc_p;
        let t_le = t_new - self.sync_half - self.d_sync;
        // クランプ
        if self.clamp_on {
            let k0 = ((t_le + self.clamp_w0).ceil() as i64).max(buf_start);
            let k1 = ((t_le + self.clamp_w1).floor() as i64 + 1).max(buf_start + 1);
            // 窓は直前の補正の時刻 (前のラインの窓の終わり) より後なので、補正は 1 つの指数関数 (等比の漸化式で)
            let mut s = 0.0;
            let mut cl = self.clamp_at(k0 as f64);
            let r = self.clamp_r;
            let j0 = self.clamp_t.partition_point(|&v| v <= k0 as f64);
            let j1 = self.clamp_t.partition_point(|&v| v <= (k1 - 1) as f64);
            let single = j0 == j1 && j0 > 0;
            for k in k0..k1 {
                s += sig.hp(k) + if single { cl } else { self.clamp_at(k as f64) };
                cl *= r;
            }
            let m = s / (k1 - k0) as f64;
            let t_c = k1 as f64;
            let v = self.clamp_at(t_c) - self.clamp_gain * m;
            self.clamp_v.push(v);
            self.clamp_t.push(t_c);
            if self.clamp_t.len() > 8 {
                self.clamp_t.drain(..4);
                self.clamp_v.drain(..4);
            }
        }
        // バースト
        let g0 = t_le + self.d_c1 + self.bg0;
        let g1 = t_le + self.d_c1 + self.bg1;
        let k0 = (g0.ceil() as i64).max(buf_start);
        let k1 = (g1.floor() as i64 + 1).max(buf_start);
        let n = (k1 - k0).max(0) as usize;
        if self.hann.len() <= n {
            self.hann.resize(n + 1, Vec::new());
        }
        if self.hann[n].len() != n {
            let mut w: Vec<f64> = (0..n).map(|i| (std::f64::consts::PI * (i as f64 + 0.5) / n as f64).sin().powi(2)).collect();
            let sum: f64 = w.iter().sum();
            w.iter_mut().for_each(|x| *x /= sum);
            self.hann[n] = w;
        }
        let cl = self.pll.step(sig, k0, n, &self.hann[n], self.inv_v, k1 as f64);
        // 表示の位置
        let mut t_v = self.v_t_start;
        let mut synced = false;
        let mut found = None;
        for (i, &(t_r, s)) in self.retraces.iter().enumerate().rev() {
            if t_r <= t_new {
                t_v = t_r;
                synced = s;
                found = Some(i);
                break;
            }
        }
        if let Some(i) = found {
            self.retraces.drain(..i);
        }
        if t_v != self.field_start {
            self.field_index += 1;
            self.field_start = t_v;
            self.field_synced = synced;
        }
        let y_pos = (t_new - t_v) / self.p_nom;
        let mut r2 = (2.0 * (y_pos - self.v_top) + 0.5).floor() as i64;
        if !(0 <= r2 && r2 < 2 * self.height) {
            r2 = -1;
        }
        let r = [
            self.line_index as f64,
            t_ref,
            t_new,
            self.afc_p,
            e,
            gated as i64 as f64,
            self.field_index as f64,
            y_pos,
            r2 as f64,
            *self.clamp_t.last().unwrap(),
            *self.clamp_v.last().unwrap(),
            self.field_start,
            self.field_synced as i64 as f64,
            cl.t,
            cl.phi,
            cl.omega,
            cl.gain,
            cl.color_on as i64 as f64,
            cl.error,
            cl.lock,
            cl.amp,
        ];
        rec.copy_from_slice(&r);
        self.line_index += 1;
        // 次のラインの窓を先読みする (同期の位置は今の H-AFC の予測)
        let t_le = self.afc_t_ref - self.sync_half - self.d_sync;
        sig.prefetch((t_le + self.clamp_w0).floor() as i64, (t_le + self.clamp_w1).ceil() as i64 + 1, false);
        let g = t_le + self.d_c1;
        sig.prefetch((g + self.bg0).floor() as i64, (g + self.bg1).ceil() as i64 + 1, true);
    }

    /// 速いパス 1 の終わり (end) までに処理できるラインを全部処理する。返り値は記録したラインの数。
    fn run<S: Signal>(&mut self, sig: &S, start: i64, end: i64, out: &mut [f64]) -> usize {
        let max_out = out.len() / REC;
        let mut n = 0;
        while n < max_out && self.line_need() < end as f64 {
            self.step(sig, start, &mut out[n * REC..(n + 1) * REC]);
            n += 1;
        }
        self.edges.trim(self.vint_t.min(self.afc_win_start) - 8.0);
        n
    }
}

// ---- C ABI ---------------------------------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn sp_n_params() -> usize {
    N_PARAMS
}

#[no_mangle]
pub extern "C" fn sp_n_record() -> usize {
    REC
}

#[no_mangle]
pub extern "C" fn sp_n_state() -> usize {
    N_STATE
}

/// # Safety
/// p は n 個の f64 を指すこと。
#[no_mangle]
pub unsafe extern "C" fn sp_new(p: *const f64, n: usize) -> *mut SlowPath {
    if p.is_null() || n != N_PARAMS {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(SlowPath::from_params(slice::from_raw_parts(p, n))))
}

/// # Safety
/// sp は `sp_new` の返り値で、まだ解放していないこと。
#[no_mangle]
pub unsafe extern "C" fn sp_free(sp: *mut SlowPath) {
    if !sp.is_null() {
        drop(Box::from_raw(sp));
    }
}

/// エッジを足す (時刻は前に足したものより後)。
///
/// # Safety
/// t、lvl は n 個の要素を指すこと。
#[no_mangle]
pub unsafe extern "C" fn sp_push_edges(sp: *mut SlowPath, t: *const f64, lvl: *const i8, n: usize) {
    if n == 0 {
        return;
    }
    let s = &mut *sp;
    s.edges.t.extend_from_slice(slice::from_raw_parts(t, n));
    s.edges.lvl.extend_from_slice(slice::from_raw_parts(lvl, n));
    s.edges.hint.set((f64::NAN, 0));
}

/// 配列の要素の数 (最後の要素の hp と c まで)
fn span(len: usize, stride: usize, hp_off: usize, c_off: usize) -> usize {
    if len == 0 {
        0
    } else {
        (len - 1) * stride + hp_off.max(c_off) + 1
    }
}

/// 信号 (float32) を渡してラインを処理する。要素 i (絶対番号 start + i) の hp は data[i·stride + hp_off]、
/// c は data[i·stride + c_off] (交互なら stride 2、オフセット 0 と 1。面ごとなら stride 1、オフセット 0 と len)。
///
/// # Safety
/// data は (len − 1)·stride + max(hp_off, c_off) + 1 個の f32 を、out は max_out·REC 個の f64 を指すこと。
#[no_mangle]
pub unsafe extern "C" fn sp_run_f32(sp: *mut SlowPath, data: *const f32, stride: usize, hp_off: usize, c_off: usize,
                                    start: i64, len: usize, out: *mut f64, max_out: usize) -> usize {
    let s = &mut *sp;
    let d = slice::from_raw_parts(data, span(len, stride, hp_off, c_off));
    let o = slice::from_raw_parts_mut(out, max_out * REC);
    s.run(&Strided { d, start, len, stride, hp_off, c_off }, start, start + len as i64, o)
}

/// `sp_run_f32` の float64 版 (NumPy の参照実装との突き合わせ用)。
///
/// # Safety
/// `sp_run_f32` と同じ。
#[no_mangle]
pub unsafe extern "C" fn sp_run_f64(sp: *mut SlowPath, data: *const f64, stride: usize, hp_off: usize, c_off: usize,
                                    start: i64, len: usize, out: *mut f64, max_out: usize) -> usize {
    let s = &mut *sp;
    let d = slice::from_raw_parts(data, span(len, stride, hp_off, c_off));
    let o = slice::from_raw_parts_mut(out, max_out * REC);
    s.run(&Strided { d, start, len, stride, hp_off, c_off }, start, start + len as i64, o)
}

/// 状態: [afc の t_ref、win_start、window_end、V 積分の時刻、V 発振の t_start、line_need、フィールドの番号、
/// フィールドの始まり、kick_max]
///
/// # Safety
/// out は N_STATE 個の f64 を指すこと。
#[no_mangle]
pub unsafe extern "C" fn sp_state(sp: *const SlowPath, out: *mut f64) {
    let s = &*sp;
    let o = slice::from_raw_parts_mut(out, N_STATE);
    o.copy_from_slice(&[
        s.afc_t_ref,
        s.afc_win_start,
        s.window_end(),
        s.vint_t,
        s.v_t_start,
        s.line_need(),
        s.field_index as f64,
        s.field_start,
        s.kick_max,
    ]);
}
