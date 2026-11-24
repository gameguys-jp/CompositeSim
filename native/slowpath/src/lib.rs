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

    /// `BurstPll.step` (present = true)。c はゲートの中の色信号 (IRE、ACC の前)、k0 はその最初の番号。
    /// hann はゲートの長さのハン窓の重み (和が 1)。
    fn step(&mut self, k0: i64, c: &[f64], hann: &[f64], t_end: f64) -> ChromaLine {
        let omega = self.omega();
        let mut err = 0.0;
        let mut amp = 0.0;
        let lock_now;
        let n = c.len();
        if n >= 4 {
            let g = self.gain;
            // sin φ_i、cos φ_i (φ_i = φ_0 + ω i) は回転の漸化式で (三角関数は 2 組だけ)
            let (mut s, mut co) = (self.phi + omega * (k0 as f64 - self.t)).sin_cos();
            let (ds, dc) = omega.sin_cos();
            let mut ss = 0.0;
            let mut sc = 0.0;
            for (&ci, &w) in c.iter().zip(hann) {
                ss += w * ci * s;
                sc += w * ci * co;
                (s, co) = (s * dc + co * ds, co * dc - s * ds);
            }
            let a_s = 2.0 * g * ss;
            let a_c = 2.0 * g * sc;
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
        self.phi = phi_end + self.alpha * err;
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

/// 同期分離のエッジの列 (`SyncSeparator` のエッジの部分)。
struct Edges {
    t: Vec<f64>,
    lvl: Vec<i8>,
    level0: i8,
}

impl Edges {
    /// searchsorted(t, x, side="right")
    fn upper(&self, x: f64) -> usize {
        self.t.partition_point(|&v| v <= x)
    }

    fn level_at(&self, x: f64) -> i8 {
        let i = self.upper(x);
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
        let mut start = if self.level_at(s) == 1 { Some(s) } else { None };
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
        }
    }
}

pub struct SlowPath {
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
    // 色
    d_c1: f64,
    bg0: f64,
    bg1: f64,
    volts_per_ire: f64,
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
    cbuf: Vec<f64>,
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
            d_c1: p[29],
            bg0: p[30],
            bg1: p[31],
            volts_per_ire: p[32],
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
            },
            v_top: p[54],
            height: p[55] as i64,
            field_start: p[56],
            edges: Edges { t: Vec::new(), lvl: Vec::new(), level0: p[57] as i8 },
            line_index: p[58] as i64,
            field_index: p[59] as i64,
            field_synced: false,
            vint_t: p[60],
            vint_v: p[61],
            vint_armed: p[62] != 0.0,
            retraces: Vec::new(),
            pulses: Vec::new(),
            cbuf: Vec::new(),
            hann: Vec::new(),
        }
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
        let mut level = e.level_at(self.vint_t);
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

    /// 1 ライン (`Receiver._slow_step`)。data(k) は絶対番号 k の (hp, c)。
    fn step<F: Fn(i64) -> (f64, f64)>(&mut self, data: &F, buf_start: i64, rec: &mut [f64]) {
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
            let r = (-1.0 / self.clamp_tau).exp();
            let j0 = self.clamp_t.partition_point(|&v| v <= k0 as f64);
            let j1 = self.clamp_t.partition_point(|&v| v <= (k1 - 1) as f64);
            let single = j0 == j1 && j0 > 0;
            for k in k0..k1 {
                s += data(k).0 + if single { cl } else { self.clamp_at(k as f64) };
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
        let mut cbuf = std::mem::take(&mut self.cbuf);
        cbuf.clear();
        for k in k0..k1 {
            cbuf.push(data(k).1 / self.volts_per_ire);
        }
        let n = cbuf.len();
        if self.hann.len() <= n {
            self.hann.resize(n + 1, Vec::new());
        }
        if self.hann[n].len() != n {
            let mut w: Vec<f64> = (0..n).map(|i| (std::f64::consts::PI * (i as f64 + 0.5) / n as f64).sin().powi(2)).collect();
            let sum: f64 = w.iter().sum();
            w.iter_mut().for_each(|x| *x /= sum);
            self.hann[n] = w;
        }
        let cl = self.pll.step(k0, &cbuf, &self.hann[n], k1 as f64);
        self.cbuf = cbuf;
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
    }

    /// 速いパス 1 の終わり (end) までに処理できるラインを全部処理する。返り値は記録したラインの数。
    fn run<F: Fn(i64) -> (f64, f64)>(&mut self, data: F, start: i64, end: i64, out: &mut [f64]) -> usize {
        let max_out = out.len() / REC;
        let mut n = 0;
        while n < max_out && self.line_need() < end as f64 {
            self.step(&data, start, &mut out[n * REC..(n + 1) * REC]);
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
}

/// 信号 (float32、交互に並んだ配列でもよい) を渡してラインを処理する。
/// 要素 i (絶対番号 start + i) の hp は data[i·stride + hp_off]、c は data[i·stride + c_off]。
///
/// # Safety
/// data は len·stride 個の f32 を、out は max_out·REC 個の f64 を指すこと。
#[no_mangle]
pub unsafe extern "C" fn sp_run_f32(sp: *mut SlowPath, data: *const f32, stride: usize, hp_off: usize, c_off: usize,
                                    start: i64, len: usize, out: *mut f64, max_out: usize) -> usize {
    let s = &mut *sp;
    let d = slice::from_raw_parts(data, len * stride);
    let o = slice::from_raw_parts_mut(out, max_out * REC);
    let get = |k: i64| {
        let i = (k - start) as usize * stride;
        (d[i + hp_off] as f64, d[i + c_off] as f64)
    };
    s.run(get, start, start + len as i64, o)
}

/// `sp_run_f32` の float64 版 (NumPy の参照実装との突き合わせ用)。
///
/// # Safety
/// `sp_run_f32` と同じ。
#[no_mangle]
pub unsafe extern "C" fn sp_run_f64(sp: *mut SlowPath, data: *const f64, stride: usize, hp_off: usize, c_off: usize,
                                    start: i64, len: usize, out: *mut f64, max_out: usize) -> usize {
    let s = &mut *sp;
    let d = slice::from_raw_parts(data, len * stride);
    let o = slice::from_raw_parts_mut(out, max_out * REC);
    let get = |k: i64| {
        let i = (k - start) as usize * stride;
        (d[i + hp_off], d[i + c_off])
    };
    s.run(get, start, start + len as i64, o)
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
