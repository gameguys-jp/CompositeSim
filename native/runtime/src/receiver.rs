//! 受像機 (`compositesim/runtime/receiver_rt.py` の WGSL 版)。係数はバンドル (`export.export_receiver`) から読む。
//!
//! 1 ブロック (生成側の 1 フレーム、受像機の内部の番号 [K, K + n)) の流れ:
//! 1. 段 1 (GPU): 線形ブロック r1 → [hp, vs, c]、同期分離 (ブロックのスキャン)、くし形、リング B1、読み戻し用の hp・c (面ごと) とエッジ。
//! 2. CPU: エッジと [hp, c] を遅いパス (`compositesim_slow`) に渡し、ラインの記録から段 2 の表を作る。
//!    表の時刻は段 2 の先頭 S2 からの相対 (整数部 + 端数)、副搬送波の位相は周期の単位の u32 の固定小数点にする
//!    (シェーダで float64 を使わない。PLAN §4.3)。
//! 3. 段 2 (GPU): 表引き (クランプ、VCXO の位相) → 線形ブロック r2 → くし形・検波の入力 → 線形ブロック rd → リング B2 → 表示。

use std::collections::VecDeque;

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res, Sub};
use crate::linear::{copy_within, LinearBlock, RingOut};
use crate::params::{self, RxCfg};
use crate::ref1::lit;

const REC: usize = compositesim_slow::REC;
// ラインの記録の列 (`compositesim/runtime/slowpath.py` の RECORD)
const R_T_SCAN: usize = 2;
const R_PERIOD: usize = 3;
const R_ROW: usize = 8;
const R_CLAMP_T: usize = 9;
const R_CLAMP_V: usize = 10;
const R_CH_T: usize = 13;
const TWO32: f64 = 4294967296.0;
const SYNC_BLOCK: u32 = 2048;
/// 表の頭の語数
const TAB_HEAD: u32 = 8;

struct Consts {
    n: u32,
    lag: u32,
    cap: u32,
    hh: u32,
    cl: u32,
    comb: bool,
    off: u32,
    hc: u32,
    comb_gain: f32,
    sat2: f32,
    s: f32,
    br: f32,
    hue: f32,
    clamp: bool,
    inv_tau: f32,
    ny: u32,
    d_out: f64,
    /// 表示の 1 ラインの周期 (`Receiver.P_v` = fs / f_h。走査の位相 th の基準)
    p_nom: f64,
    w: u32,
    h2: u32,
    lnr: f64,
    slice: f32,
    hyst: f32,
    ml: u32,
    md: u32,
    me: u32,
    /// 段 2 の間引き (1: 8fsc、2: 軽い受像機の 4fsc)。段 2 の行 m = 内部の番号 S2 + dec·m
    dec: u32,
    /// 段 2 の行の数 n / dec、表示のリングの行の数 cap / dec
    n2: u32,
    cap2: u32,
    /// 段 2 のくし形 (dec の格子の 1H): Σ_j f2[j] c[m − off2 − j]、履歴 hc2 行
    off2: u32,
    hc2: u32,
}

pub struct Receiver {
    k: Consts,
    pub r1: LinearBlock,
    pub r2: LinearBlock,
    pub rd: LinearBlock,
    comb_f: Vec<f32>,
    /// 段 2 のくし形の係数 (dec の格子)
    comb2_f: Vec<f32>,
    /// 軽い受像機の表示: 輝度の半サンプルの補間 (位置 p − 1/2 の値 = Σ_j hb[j] x[p − j]、j = −H+1 … H)
    hb: Vec<f32>,
    th: Vec<f64>,
    // 段 1
    pub r1in: wgpu::Buffer,
    y1: wgpu::Buffer,
    /// 同期の路の信号 vin を詰めたもの (sync1 が書き、sync2・sync3 が読む)
    vb: wgpu::Buffer,
    /// ブロックの最後のサンプルのしきい値
    thr: wgpu::Buffer,
    agg: wgpu::Buffer,
    age: wgpu::Buffer,
    st: wgpu::Buffer,
    cnt: wgpu::Buffer,
    ek: wgpu::Buffer,
    b1: wgpu::Buffer,
    hc: wgpu::Buffer,
    fp: wgpu::Buffer,
    /// 遅いパスへの読み戻し (ブロックの偶奇で 2 枚。次のブロックの G1 を、前のブロックの遅いパスの前に送れるように)
    rb_hc: [wgpu::Buffer; 2],
    rb_e: [wgpu::Buffer; 2],
    // 段 2
    tab: wgpu::Buffer,
    r2in: wgpu::Buffer,
    y2: wgpu::Buffer,
    rdin: wgpu::Buffer,
    d: wgpu::Buffer,
    b2: wgpu::Buffer,
    thb: wgpu::Buffer,
    pub disp: wgpu::Buffer,
    /// 検証用: 描いた順の行 (MD, W, 3)。`stage2(collect = true)` のときだけ書く
    pub rows: wgpu::Buffer,
    // CPU
    sp: *mut compositesim_slow::SlowPath,
    recs: Vec<f64>,
    ct: Vec<[f64; 5]>,
    clt: Vec<[f64; 2]>,
    pend: Vec<[f64; 3]>,
    tabv: Vec<u32>,
    /// 遅いパスが次に処理するブロックの先頭のサンプル番号
    pub k1: i64,
    /// 次に G1 を出すブロックの先頭のサンプル番号 (`begin` が進める。G1 を先に送ると k1 より 1 ブロック先)
    kg: i64,
    pub late: u32,
    pub lines: u64,
    /// 生成側の表の範囲外の数 (`rb_e` の後ろの 2 語を、遅いパスが読む)
    pub oor: OutOfRange,
    pub n_draw: u32,
    /// 描いた行の番号 (表と同じ順。2H 以上は描かない)
    pub draw_rows: Vec<u32>,
    /// CPU の時間 [読み戻しの待ち, 遅いパス, 表] (µs、最後のブロック)
    pub cpu_us: [f64; 3],
    /// 実行中に変えるパラメータ (PLAN §13): 設定 (古いバンドルは None)、当てるのを待つ値 (G1 を出したブロックの先頭, 値)、
    /// 表示の YUV に掛けるもの (表の頭の語 2〜7、`RxCfg::picture`)
    cfg: Option<RxCfg>,
    pending: VecDeque<(i64, Box<[f64; params::N]>)>,
    pic: [f32; 6],
}

// 遅いパスの状態 (sp) は受像機だけが持ち、同時に 2 つのスレッドから触らない (鎖の作業のスレッドへ受像機ごと渡す)
unsafe impl Send for Receiver {}

impl Drop for Receiver {
    fn drop(&mut self) {
        unsafe { compositesim_slow::sp_free(self.sp) };
    }
}

impl Receiver {
    pub fn load(gpu: &Gpu, bd: &Bundle) -> Res<Receiver> {
        let s = |nm: &str| bd.scalar(&format!("rx.{nm}"));
        let u = |nm: &str| bd.uint(&format!("rx.{nm}"));
        let k = Consts {
            n: u("n")?,
            lag: u("lag")?,
            cap: u("cap")?,
            hh: u("host_hist")?,
            cl: u("comp_lat")?,
            comb: u("comb")? != 0,
            off: u("comb_off")?,
            hc: u("hc")?,
            comb_gain: s("comb_gain")? as f32,
            sat2: s("sat2")? as f32,
            s: s("s")? as f32,
            br: s("br")? as f32,
            hue: s("hue")? as f32,
            clamp: u("clamp")? != 0,
            inv_tau: s("inv_tau_clamp")? as f32,
            ny: u("n_y")?,
            d_out: s("d_out")?,
            p_nom: s("P_nom")?,
            w: u("W")?,
            h2: u("H2")?,
            lnr: s("lnr")?,
            slice: s("slice")? as f32,
            hyst: s("hyst")? as f32,
            ml: u("ML")?,
            md: u("MD")?,
            me: u("max_edges")?,
            dec: bd.uint("rx.dec").unwrap_or(1),
            n2: 0,
            cap2: 0,
            off2: 0,
            hc2: 0,
        };
        let mut k = k;
        let old = !bd.has("rx.comb2_f"); // 前の版のバンドル (段 2 のくし形は段 1 と同じ)
        k.n2 = k.n / k.dec;
        k.cap2 = k.cap / k.dec;
        k.off2 = if old { k.off } else { u("comb2_off")? };
        k.hc2 = if old { k.hc } else { u("hc2")? };
        if k.dec != 1 && k.dec != 2 || k.n % (2 * k.dec) != 0 || k.cap % (2 * k.dec) != 0 {
            return Err("rx: 段 2 の間引きが合いません".into());
        }
        let r1 = LinearBlock::load(gpu, bd, "r1")?;
        let r2 = LinearBlock::load(gpu, bd, "r2")?;
        let rd = LinearBlock::load(gpu, bd, "rd")?;
        let n = k.n as u64;
        if r1.n() != k.n || r2.n() != k.n2 || rd.n() != k.n2 || r1.p != 3 || !(r2.p == 2 || k.dec == 2 && r2.p == 3) || rd.p != 2
            || r1.n_sig != 1 || r2.n_sig != k.dec || rd.n_sig != 2 || r1.bits || !k.ml.is_power_of_two()
        {
            return Err("rx: 線形ブロックの次元が合いません".into());
        }
        let params = bd.f64("rx.sp_params")?;
        let sp = unsafe { compositesim_slow::sp_new(params.as_ptr(), params.len()) };
        if sp.is_null() {
            return Err("rx: 遅いパスのパラメータの数が違います".into());
        }
        let f32b = |nm: &str, rows: u64, cols: u64| gpu.storage(nm, 4 * rows * cols);
        let r1in = f32b("r1in", r1.h as u64 + n, 1);
        gpu.write(&r1in, 0, &bd.f32("r1.hist")?);
        let nb = k.n.div_ceil(SYNC_BLOCK) as u64;
        let st = gpu.storage("sync_state", 64);
        gpu.write(&st, 0, &[0u32; 16]); // 2 組 (フレームの偶奇): M = 0、比較器 = 0、前のサンプルなし
        let ct0 = bd.f64("rx.ct0")?;
        let cl0 = bd.f64("rx.cl0")?;
        let rx = Receiver {
            r1in,
            y1: f32b("y1", k.hc as u64 + n, 3),
            vb: f32b("vb", n, 1),
            thr: f32b("thr", nb, 1),
            agg: f32b("agg", nb, 2),
            age: f32b("age", nb, 1),
            st,
            cnt: gpu.storage("cnt", 4),
            ek: f32b("ek", k.me as u64, 3),
            b1: f32b("b1", k.cap as u64, 1),
            hc: f32b("hc", k.hh as u64 + n, 2),
            fp: gpu.storage("fp", 16),
            rb_hc: [gpu.readback("rb_hc0", 8 * (k.hh as u64 + n))?, gpu.readback("rb_hc1", 8 * (k.hh as u64 + n))?],
            // エッジの数、エッジ (3 語ずつ)、生成側の表の範囲外の数 (2 語、`copy_oor`)
            rb_e: [gpu.readback("rb_e0", 4 * (1 + 3 * k.me as u64 + 2))?, gpu.readback("rb_e1", 4 * (1 + 3 * k.me as u64 + 2))?],
            tab: gpu.storage("tab", 4 * (TAB_HEAD + 11 * k.ml + 5 * k.md) as u64),
            r2in: f32b("r2in", r2.h as u64 * r2.n_sig as u64 + n, 1),
            y2: f32b("y2", k.hc2 as u64 + k.n2 as u64, r2.p as u64),
            rdin: f32b("rdin", rd.h as u64 + k.n2 as u64, 2),
            d: f32b("d", k.n2 as u64, 2),
            // 表示のリング: 面ごと (Y、U、V の順に cap2 行ずつ)。輝度は stage2_mid、色は rd が書く
            b2: f32b("b2", 3 * k.cap2 as u64, 1),
            thb: gpu.upload("th", &th_words(&bd.f64("rx.th")?, s("P_nom")?)),
            disp: f32b("disp", (k.h2 as u64 + 1) * k.w as u64, 3),
            rows: f32b("rows", k.md as u64 * k.w as u64, 3),
            sp,
            recs: vec![0.0; 1024 * REC],
            ct: vec![[ct0[0], ct0[1], ct0[2], ct0[3], ct0[4]]],
            clt: vec![[cl0[0], cl0[1]]],
            pend: Vec::new(),
            tabv: vec![0; (TAB_HEAD + 11 * k.ml + 5 * k.md) as usize],
            k1: 0,
            kg: 0,
            late: 0,
            lines: 0,
            oor: OutOfRange::default(),
            n_draw: 0,
            draw_rows: Vec::new(),
            cpu_us: [0.0; 3],
            comb_f: bd.f32("rx.comb_f")?,
            comb2_f: if bd.has("rx.comb2_f") { bd.f32("rx.comb2_f")? } else { bd.f32("rx.comb_f")? },
            hb: if k.dec == 2 { bd.f32("rx.hb")? } else { Vec::new() },
            th: bd.f64("rx.th")?,
            r1,
            r2,
            rd,
            k,
            cfg: Self::load_cfg(bd)?,
            pending: VecDeque::new(),
            pic: [1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        };
        Ok(rx)
    }

    /// バンドルの設定 (`rx.cfg.*`。なければ None: 実行中にパラメータを変えられない)
    fn load_cfg(bd: &Bundle) -> Res<Option<RxCfg>> {
        if !bd.has_scalar("rx.cfg.fs") {
            return Ok(None);
        }
        let c = |nm: &str| bd.scalar(&format!("rx.cfg.{nm}"));
        let mut base = [0.0; params::RX_N];
        for (i, b) in base.iter_mut().enumerate() {
            *b = c(&params::DEFS[i].name[3..])?;
        }
        Ok(Some(RxCfg {
            fs: c("fs")?,
            f_h: c("f_h")?,
            f_h_nom: c("f_h_nom")?,
            f_sc: c("f_sc")?,
            afc_range: c("afc_range")?,
            apc_kdc: c("apc_kdc")?,
            h_phase0: c("h_phase0")?,
            base,
        }))
    }

    /// 実行中に変えるパラメータ: (受像機の項目の初期値、使えるか)。ピクチャは焼き込んだコントラストと彩度が 0 でないとき、
    /// クランプの切り替えはバンドルでクランプがあるとき (段 2 がクランプの表を引く)。
    pub fn params(&self) -> Option<([f64; params::RX_N], [bool; params::RX_N])> {
        let c = self.cfg.as_ref()?;
        let pic = c.base[params::RX_CONTRAST] > 0.0 && c.base[params::RX_SAT] > 0.0;
        let avail = std::array::from_fn(|i| match i {
            params::RX_HUE | params::RX_SAT | params::RX_CONTRAST | params::RX_BRIGHT => pic,
            params::RX_CLAMP => self.k.clamp,
            _ => true,
        });
        Some((c.base, avail))
    }

    /// パラメータの値 (`params::Params::v` 全体) を、G1 を次に出すブロックの遅いパスの前に当てる (`begin` の前に呼ぶ)。
    pub fn queue_params(&mut self, v: Box<[f64; params::N]>) {
        self.pending.push_back((self.kg, v));
    }

    /// ブロック k1 までに当てる値を当てる (遅いパスの定数と表示の YUV に掛けるもの)
    fn apply_params(&mut self) {
        while self.pending.front().is_some_and(|p| p.0 <= self.k1) {
            let (_, v) = self.pending.pop_front().unwrap();
            if let Some(c) = &self.cfg {
                let t = c.tune(&v[..]);
                unsafe { (*self.sp).set_tune(&t) };
                self.pic = c.picture(&v[..]);
            }
        }
    }

    pub fn n(&self) -> u32 {
        self.k.n
    }

    pub fn shape(&self) -> (u32, u32) {
        (self.k.h2, self.k.w)
    }

    /// 1 ブロックのライン数 (n / 公称のライン周期)
    pub fn lines(&self) -> u32 {
        (self.k.n as f64 / self.k.p_nom).round() as u32
    }

    /// G1 を 1 ブロック先に送れるか (次のブロックの段 1 が B1 に書いても、前のブロックの段 2 が読む範囲
    /// [S2, S2 + n) (S2 = k1 − lag) を上書きしない: cap ≥ 2n + lag)。
    pub fn lookahead(&self) -> bool {
        self.k.cap >= 2 * self.k.n + self.k.lag
    }

    /// 段 1 (入力は r1in の行 H 以降に書いてあること)。読み戻し用のバッファ (ブロックの偶奇 slot の方) へのコピーを含む。
    pub fn stage1(&self, gpu: &Gpu, pipes: &mut Pipelines, slot: usize) -> Res<Program> {
        let k = &self.k;
        let n = k.n;
        let mut prog = self.r1.program(gpu, pipes, &self.r1in, self.r1.h, &self.y1, k.hc, None)?;
        // 同期分離 (3 本)。1 本目に段 1 の後処理 (くし形・リング・読み戻し用) を融合する
        let nb = n.div_ceil(SYNC_BLOCK);
        let hdr = sync_header(k);
        let p = pipes.get(gpu, "rx.sync1", &format!("{hdr}{}", self.sync1_src()))?;
        prog.dispatch(gpu, "rx.sync1", &p, &[&self.y1, &self.agg, &self.fp, &self.b1, &self.hc, &self.cnt, &self.vb], [nb, 1, 1]);
        let p = pipes.get(gpu, "rx.sync2", &format!("{hdr}{SYNC_M}{SYNC2}"))?;
        prog.dispatch(gpu, "rx.sync2", &p, &[&self.vb, &self.agg, &self.fp, &self.st, &self.thr, &self.age], [nb, 1, 1]);
        let p = pipes.get(gpu, "rx.sync3", &format!("{hdr}{SYNC_M}{SYNC3}"))?;
        prog.dispatch(gpu, "rx.sync3", &p, &[&self.vb, &self.agg, &self.thr, &self.age, &self.fp, &self.st, &self.cnt, &self.ek],
                      [nb, 1, 1]);
        prog.copy(&self.hc, 0, &self.rb_hc[slot], 0, 8 * (k.hh + n) as u64);
        prog.copy(&self.cnt, 0, &self.rb_e[slot], 0, 4);
        prog.copy(&self.ek, 0, &self.rb_e[slot], 4, 12 * k.me as u64);
        // 履歴
        copy_within(&mut prog, &self.r1in, n, 0, self.r1.h)?;
        if k.comb {
            copy_within(&mut prog, &self.y1, 3 * n, 0, 3 * k.hc)?;
        }
        // hp と c の面 (それぞれ hh + n)
        let l = k.hh + n;
        copy_within(&mut prog, &self.hc, n, 0, k.hh)?;
        copy_within(&mut prog, &self.hc, l + n, l, k.hh)?;
        Ok(prog)
    }

    /// 段 2 (表は `slow` が書いたもの)。rgba: 表示の RGBA8 (h2 × w の u32) と色の定数 [KR, KB, U_SCALE, V_SCALE]。
    /// render が描いた行の YUV (disp) と RGBA8 を両方書く (表示の全体を変換し直すパスはない)。
    pub fn stage2(&self, gpu: &Gpu, pipes: &mut Pipelines, collect: bool, rgba: &wgpu::Buffer, kc: [f64; 4]) -> Res<Program> {
        let k = &self.k;
        let n = k.n;
        let mut prog = Program::default();
        let p = pipes.get(gpu, "rx.lookup", &self.lookup_src())?;
        prog.dispatch(gpu, "rx.lookup", &p, &[&self.tab, &self.b1, &self.r2in], [n.div_ceil(256), 1, 1]);
        prog.append(self.r2.program(gpu, pipes, &self.r2in, self.r2.h, &self.y2, k.hc2, None)?);
        let p = pipes.get(gpu, "rx.stage2_mid", &self.stage2_mid_src())?;
        prog.dispatch(gpu, "rx.stage2_mid", &p, &[&self.y2, &self.tab, &self.b2, &self.rdin], [k.n2.div_ceil(256), 1, 1]);
        // 色 (検波の後の LPF): 最後の書き手 (rec_free) が倍率 S をかけて表示のリングの面 1・2 に書く (行の位置は表の語 1)
        let ring = RingOut { buf: &self.b2, pos: &self.tab, word: 1, cap: k.cap2, plane0: 1, scale: k.s };
        prog.append(self.rd.program_ring(gpu, pipes, &self.rdin, self.rd.h, &self.d, &ring)?);
        let p = pipes.get(gpu, if collect { "rx.render_c" } else { "rx.render" }, &self.render_src(collect, kc))?;
        let mut bufs = vec![&self.tab, &self.thb, &self.b2, &self.disp, rgba];
        if collect {
            bufs.push(&self.rows);
        }
        prog.dispatch(gpu, "rx.render", &p, &bufs, [k.w.div_ceil(64), k.md, 1]);
        copy_within(&mut prog, &self.r2in, n, 0, self.r2.h * self.r2.n_sig)?;
        if k.comb {
            let p2 = self.r2.p;
            copy_within(&mut prog, &self.y2, p2 * k.n2, 0, p2 * k.hc2)?;
        }
        copy_within(&mut prog, &self.rdin, 2 * k.n2, 0, 2 * self.rd.h)?;
        Ok(prog)
    }

    /// G1 の最後: 生成側の表の範囲外の数の累計 (u32 × 2) を、遅いパスが読む読み戻しのバッファの後ろに写す。
    pub fn copy_oor(&self, prog: &mut Program, src: &wgpu::Buffer, slot: usize) {
        prog.copy(src, 0, &self.rb_e[slot], 4 * (1 + 3 * self.k.me as u64), 8);
    }

    /// 段 1 を出す前に 1 回呼ぶ (フレームの定数。G1 を出すブロックを 1 つ進める)。
    pub fn begin(&mut self, gpu: &Gpu) {
        let km = self.kg.rem_euclid(self.k.cap as i64) as u32;
        let parity = (self.kg.div_euclid(self.k.n as i64) & 1) as u32;
        gpu.write(&self.fp, 0, &[km, parity, 0, 0]);
        self.kg += self.k.n as i64;
    }

    /// 段 1 の後: 段 1 の送信 g1 (None: すべての送信) の完了を待って読み戻し (ブロックの偶奇 slot の方) を読み、遅いパスを回し、
    /// 段 2 の表を書く。次のブロックの G1 が送ってあっても、その完了は待たない。
    pub fn slow(&mut self, gpu: &Gpu, slot: usize, g1: Option<&Sub>) -> Res<()> {
        let (n, lag) = (self.k.n as usize, self.k.lag as i64);
        if self.k1.div_euclid(n as i64) & 1 != slot as i64 {
            return Err("rx: 遅いパスのブロックの偶奇が合いません".into());
        }
        self.apply_params();
        let t0 = std::time::Instant::now();
        gpu.map_wait(&[&self.rb_hc[slot], &self.rb_e[slot]], g1)?;
        let t1 = std::time::Instant::now();
        let res = self.slow_mapped(slot);
        gpu.unmap(&self.rb_hc[slot]);
        gpu.unmap(&self.rb_e[slot]);
        res?;
        self.k1 += n as i64;
        let s2 = self.k1 - n as i64 - lag;
        let mut st = [0.0f64; compositesim_slow::N_STATE];
        unsafe { compositesim_slow::sp_state(self.sp, st.as_mut_ptr()) };
        let s_safe = (st[0] - st[8]).floor() as i64 - 2;
        if s2 + n as i64 > s_safe {
            self.late += 1;
        }
        let t2 = std::time::Instant::now();
        self.fill_tables(s2)?;
        gpu.write(&self.tab, 0, &self.tabv);
        let t3 = std::time::Instant::now();
        let us = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e6;
        self.cpu_us = [us(t0, t1), us(t1, t2), us(t2, t3)];
        Ok(())
    }

    /// 読み戻しのバッファを写像している間: エッジを渡し、遅いパスを回して表の配列に足す。
    fn slow_mapped(&mut self, slot: usize) -> Res<()> {
        let k = &self.k;
        let (n, hh) = (k.n as usize, k.hh as usize);
        let ve = self.rb_e[slot].get_mapped_range(..).map_err(|e| format!("{e:?}"))?;
        let ew: &[u32] = bytemuck::cast_slice(&ve);
        let ne = ew[0] as usize;
        if ne > k.me as usize {
            return Err(format!("同期のエッジが多すぎます ({ne})"));
        }
        let tail = 1 + 3 * k.me as usize;
        self.oor.update([ew[tail], ew[tail + 1]]);
        let mut e: Vec<(u32, f32, i8)> = (0..ne).map(|i| (ew[1 + 3 * i], f32::from_bits(ew[2 + 3 * i]), ew[3 + 3 * i] as i8)).collect();
        drop(ve);
        e.sort_by_key(|x| x.0);
        let kk = self.k1;
        let t: Vec<f64> = e.iter().map(|x| (kk + x.0 as i64 - 1) as f64 + x.1 as f64).collect();
        let lv: Vec<i8> = e.iter().map(|x| x.2).collect();
        unsafe { compositesim_slow::sp_push_edges(self.sp, t.as_ptr(), lv.as_ptr(), t.len()) };
        let start = kk - hh as i64;
        let max = self.recs.len() / REC;
        let vh = self.rb_hc[slot].get_mapped_range(..).map_err(|e| format!("{e:?}"))?;
        let hc: &[f32] = bytemuck::cast_slice(&vh);
        loop {
            // 面ごと: hp は [0, hh + n)、c は [hh + n, 2 (hh + n))
            let m = unsafe { compositesim_slow::sp_run_f32(self.sp, hc.as_ptr(), 1, 0, hh + n, start, hh + n, self.recs.as_mut_ptr(), max) };
            for r in self.recs[..m * REC].chunks(REC) {
                self.ct.push([r[R_CH_T], r[R_CH_T + 1], r[R_CH_T + 2], r[R_CH_T + 3], r[R_CH_T + 4]]);
                if k.clamp {
                    self.clt.push([r[R_CLAMP_T], r[R_CLAMP_V]]);
                }
                self.pend.push([r[R_T_SCAN], r[R_PERIOD], r[R_ROW]]);
            }
            self.lines += m as u64;
            if m < max {
                break;
            }
        }
        Ok(())
    }

    fn fill_tables(&mut self, s2: i64) -> Res<()> {
        let (ml, md) = (self.k.ml as usize, self.k.md as usize);
        let n = self.k.n as i64;
        let s2f = s2 as f64;
        let tab = &mut self.tabv;
        tab.fill(0);
        tab[0] = s2.rem_euclid(self.k.cap as i64) as u32;
        // 段 2 の行 0 の表示のリングの位置 (S2 と cap は dec の倍数)
        tab[1] = tab[0] / self.k.dec;
        // 表示の YUV に掛けるもの (実行中に変えるピクチャ。バンドルの値のままなら [1, 0, 1, 0, 0, 1])
        for (i, v) in self.pic.iter().enumerate() {
            tab[2 + i] = v.to_bits();
        }
        let rel = |t: f64| -> (i32, f32, i32) {
            let r = t - s2f;
            let fl = r.floor();
            (fl as i32, (r - fl) as f32, r.ceil().clamp(-2e9, 2e9) as i32)
        };
        // 副搬送波: 時刻 ≤ S2 − CL − 1 の最後の行から
        let lim = (s2 - self.k.cl as i64 - 1) as f64;
        let j = self.ct.partition_point(|r| r[0] <= lim);
        if j > 1 {
            self.ct.drain(..j - 1);
        }
        let m = self.ct.len();
        if m > ml {
            return Err("副搬送波の表があふれました".into());
        }
        let o = TAB_HEAD as usize;
        for i in 0..ml {
            let (ceil, tint, tfrac, phi, ffix, ff, g) = if i < m {
                let r = self.ct[i];
                let (ti, tf, tc) = rel(r[0]);
                let c = r[1] / std::f64::consts::TAU;
                let f = r[2] / std::f64::consts::TAU;
                let phi = ((c - c.floor()) * TWO32).round() as u64 as u32;
                let ffix = ((f - f.floor()) * TWO32).round() as u64 as u32;
                (tc, ti, tf, phi, ffix, f as f32, (r[3] * r[4]) as f32)
            } else {
                (i32::MAX, 0, 0.0, 0, 0, 0.0, 0.0)
            };
            tab[o + i] = ceil as u32;
            tab[o + ml + i] = tint as u32;
            tab[o + 2 * ml + i] = tfrac.to_bits();
            tab[o + 3 * ml + i] = phi;
            tab[o + 4 * ml + i] = ffix;
            tab[o + 5 * ml + i] = ff.to_bits();
            tab[o + 6 * ml + i] = g.to_bits();
        }
        // クランプ
        let o = o + 7 * ml;
        if self.k.clamp {
            let j = self.clt.partition_point(|r| r[0] <= (s2 - 1) as f64);
            if j > 1 {
                self.clt.drain(..j - 1);
            }
            let m = self.clt.len();
            if m > ml {
                return Err("クランプの表があふれました".into());
            }
            for i in 0..ml {
                let (ceil, tint, tfrac, v) = if i < m {
                    let (ti, tf, tc) = rel(self.clt[i][0]);
                    (tc, ti, tf, self.clt[i][1] as f32)
                } else {
                    (i32::MAX, 0, 0.0, 0.0)
                };
                tab[o + i] = ceil as u32;
                tab[o + ml + i] = tint as u32;
                tab[o + 2 * ml + i] = tfrac.to_bits();
                tab[o + 3 * ml + i] = v.to_bits();
            }
        }
        // 描くライン (段 2 の後に窓が全部そろうもの。そろわない最初の描くラインで止める)
        let o = o + 4 * ml;
        let th_last = *self.th.last().unwrap();
        let d_out = self.k.d_out;
        // 表示の補間が読む範囲 (8fsc のサンプル): 3 次補間の後ろ 2 点 (+ 軽い受像機は輝度の半サンプルの補間の窓)
        let margin = self.hb.len() as f64;
        let n_ready = self
            .pend
            .iter()
            .position(|p| p[2] >= 0.0 && (p[0] + th_last * p[1] + d_out).ceil() + 3.0 + margin > (s2 + n) as f64)
            .unwrap_or(self.pend.len());
        let mut m = 0;
        for p in self.pend.drain(..n_ready) {
            if p[2] < 0.0 {
                continue;
            }
            if m >= md {
                return Err("描くラインの表があふれました".into());
            }
            let ts = p[0] + d_out;
            let (ti, tf, _) = rel(ts);
            let gone = (ts + self.th[0] * p[1]).floor() - 1.0 - margin < 0.0;
            let row = if p[2] < self.k.h2 as f64 { p[2] as u32 } else { self.k.h2 };
            tab[o + m] = ti as u32;
            tab[o + md + m] = tf.to_bits();
            tab[o + 2 * md + m] = ((p[1] - self.k.p_nom) as f32).to_bits();
            tab[o + 3 * md + m] = row;
            tab[o + 4 * md + m] = gone as u32;
            m += 1;
        }
        for i in m..md {
            tab[o + 3 * md + i] = self.k.h2;
        }
        self.draw_rows = tab[o + 3 * md..o + 3 * md + m].to_vec();
        self.n_draw = m as u32;
        Ok(())
    }

    // ---- WGSL ----

    fn comb_expr(&self, buf: &str, stride: u32, col: u32) -> String {
        comb_terms(&self.comb_f, self.k.hc, self.k.off, buf, stride, col)
    }

    /// 同期分離の 1 本目: ブロックの先端の保持の集約と、段 1 の後処理 (くし形 → リング B1 と読み戻し用の hp・c)。
    /// 読み戻し用は面ごと (hp の面と c の面、それぞれ hh + n。遅いパスはクランプで hp、バーストで c だけを読む)。
    fn sync1_src(&self) -> String {
        let k = &self.k;
        let comb = if k.comb { format!("      c = 0.5 * (c - ({}));\n", self.comb_expr("Y1", 3, 2)) } else { String::new() };
        format!(
            r#"@group(0) @binding(0) var<storage, read> Y1: array<f32>;
@group(0) @binding(1) var<storage, read_write> AGG: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> FP: array<u32>;
@group(0) @binding(3) var<storage, read_write> B1: array<f32>;
@group(0) @binding(4) var<storage, read_write> HCB: array<f32>;
@group(0) @binding(5) var<storage, read_write> CNT: atomic<u32>;
@group(0) @binding(6) var<storage, read_write> VB: array<f32>;
fn vin(i: u32) -> f32 {{ return Y1[(HC + i) * 3u + 1u]; }}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let t = lid.x;
  if (wid.x == 0u && t == 0u) {{ atomicStore(&CNT, 0u); }}
  // 後処理 (サンプルを連続に並べて読む)
  for (var q = 0u; q < 8u; q = q + 1u) {{
    let i = wid.x * 2048u + q * 256u + t;
    if (i < N) {{
      let hp = Y1[(HC + i) * 3u];
      VB[i] = Y1[(HC + i) * 3u + 1u];
      var c = Y1[(HC + i) * 3u + 2u];
{comb}      let r = (FP[0] + i) % {cap}u;
      B1[r] = hp;
      HCB[{hh}u + i] = hp;
      HCB[{l}u + i] = c;
    }}
  }}
  // 先端の保持: スレッドの 8 サンプルの合成をブロックでスキャンし、ブロックの集約を書く
  let base = wid.x * 2048u + t * 8u;
  var acc = vec2<f32>(0.0, BIG);
  for (var q = 0u; q < 8u; q = q + 1u) {{
    let i = base + q;
    if (i < N) {{ acc = vec2<f32>(acc.x + LNR, min(RDEC * acc.y, vin(i))); }}
  }}
  let s = scan_a(t, acc);
  if (t == 255u) {{ AGG[wid.x] = s; }}
}}
"#,
            cap = k.cap,
            hh = k.hh,
            l = 2 * k.hh + k.n
        )
    }

    fn lookup_src(&self) -> String {
        let k = &self.k;
        let ml = k.ml;
        let o_cl = TAB_HEAD + 7 * ml;
        let clamp = if k.clamp {
            format!(
                r#"  {{
    let q = last_le({o_cl}u, ii);
    let dt = f32(ii - bitcast<i32>(TAB[{o_cl}u + {ml}u + q])) - bitcast<f32>(TAB[{o_cl}u + {}u + q]);
    a = a + bitcast<f32>(TAB[{o_cl}u + {}u + q]) * exp(-dt * {inv});
  }}
"#,
                2 * ml,
                3 * ml,
                inv = lit(k.inv_tau)
            )
        } else {
            String::new()
        };
        format!(
            r#"@group(0) @binding(0) var<storage, read> TAB: array<u32>;
@group(0) @binding(1) var<storage, read> B1: array<f32>;
@group(0) @binding(2) var<storage, read_write> A: array<f32>;
{last_le}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = g.x;
  if (i >= {n}u) {{ return; }}
  let ii = i32(i);
  var a = B1[(TAB[0] + i) % {cap}u];
{clamp}  A[{h2in}u + i] = a;
}}
"#,
            n = k.n,
            cap = k.cap,
            last_le = self.last_le_src(),
            h2in = self.r2.h * self.r2.n_sig
        )
    }

    /// 段 2 の表 (昇順の時刻、ML 行) の二分探索。
    fn last_le_src(&self) -> String {
        let ml = self.k.ml;
        format!(
            r#"// 昇順の表 (先頭 o、ML 行、時刻は ceil の i32) で t[j] ≤ x となる最後の j (なければ 0)
fn last_le(o: u32, x: i32) -> u32 {{
  var j = 0u;
  for (var b = {log2}u; b > 0u; b = b - 1u) {{
    let c = j + (1u << (b - 1u));
    if (c < {ml}u && bitcast<i32>(TAB[o + c]) <= x) {{ j = c; }}
  }}
  return j;
}}"#,
            log2 = ml.trailing_zeros()
        )
    }

    fn stage2_mid_src(&self) -> String {
        let k = &self.k;
        let p2 = self.r2.p;
        let cterm = |col: u32| comb_terms(&self.comb2_f, k.hc2, k.off2, "Y2", p2, col);
        let comb = if !k.comb {
            String::new()
        } else if p2 == 3 {
            // 輝度は奇数の相: 引く色もその相 (列 2) のくし形の出力
            format!(
                "  c = 0.5 * (c - ({}));\n  let cy = 0.5 * (Y2[({}u + i) * 3u + 2u] - ({}));\n  y = y - {} * cy;\n",
                cterm(1),
                k.hc2,
                cterm(2),
                lit(k.comb_gain)
            )
        } else {
            format!("  c = 0.5 * (c - ({}));\n  y = y - {} * c;\n", cterm(1), lit(k.comb_gain))
        };
        let xc = if k.dec == 1 { "i32(i)".to_string() } else { format!("i32(i * {}u)", k.dec) };
        let ml = k.ml;
        format!(
            r#"@group(0) @binding(0) var<storage, read> Y2: array<f32>;
@group(0) @binding(1) var<storage, read> TAB: array<u32>;
@group(0) @binding(2) var<storage, read_write> B2: array<f32>;
@group(0) @binding(3) var<storage, read_write> DIN: array<f32>;
{last_le}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = g.x;
  if (i >= {n}u) {{ return; }}
  // 副搬送波の位相とキラーの利得 (時刻 k − CL の表の行、k = dec·i)
  let xc = {xc} - {cl};
  let j = last_le({h}u, xc);
  let m = xc - bitcast<i32>(TAB[{h}u + {ml}u + j]);
  let cyc = TAB[{h}u + {o3}u + j] + TAB[{h}u + {o4}u + j] * bitcast<u32>(m);
  let fr = f32(cyc >> 8u) * 5.9604644775390625e-8 - bitcast<f32>(TAB[{h}u + {o5}u + j]) * bitcast<f32>(TAB[{h}u + {o2}u + j]);
  let ph = 6.283185307179586 * fr + {hue};
  let gon = bitcast<f32>(TAB[{h}u + {o6}u + j]);
  var y = Y2[({hc}u + i) * {p2}u];
  var c = Y2[({hc}u + i) * {p2}u + 1u];
{comb}  // 輝度の遅延線 (NY 行): 表示のリングの面 0 の i + NY に書く (次のブロックの先頭の NY 行はこのブロックが書く)
  B2[(TAB[1] + i + {ny}u) % {cap}u] = {s} * y + {br};
  let cg = {sat2} * gon * c;
  DIN[({hd}u + i) * 2u] = cg * sin(ph);
  DIN[({hd}u + i) * 2u + 1u] = cg * cos(ph);
}}
"#,
            n = k.n2,
            hc = k.hc2,
            ny = k.ny,
            sat2 = lit(k.sat2),
            hd = self.rd.h,
            cap = k.cap2,
            s = lit(k.s),
            br = lit(k.br),
            last_le = self.last_le_src(),
            cl = k.cl,
            h = TAB_HEAD,
            o2 = 2 * ml,
            o3 = 3 * ml,
            o4 = 4 * ml,
            o5 = 5 * ml,
            o6 = 6 * ml,
            hue = lit(k.hue)
        )
    }

    fn render_src(&self, collect: bool, kc: [f64; 4]) -> String {
        if self.k.dec == 2 {
            return self.render_light_src(collect, kc);
        }
        let k = &self.k;
        let o = TAB_HEAD + 11 * k.ml;
        let md = k.md;
        format!(
            r#"@group(0) @binding(0) var<storage, read> TAB: array<u32>;
@group(0) @binding(1) var<storage, read> TH: array<u32>;
@group(0) @binding(2) var<storage, read> B2: array<f32>;
@group(0) @binding(3) var<storage, read_write> DISP: array<f32>;
@group(0) @binding(4) var<storage, read_write> RGBA: array<u32>;
{rows_decl}{rgb}
fn pos(r: i32) -> u32 {{
  var p = (i32(TAB[0]) + r) % {cap};
  if (p < 0) {{ p = p + {cap}; }}
  return u32(p);
}}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let ln = wid.y;
  let row = TAB[{o}u + {o3}u + ln];
  let x = g.x;
  if (row >= {h2}u || x >= {w}u) {{ return; }}
  // 時刻 (S2 からの相対) = 整数部 (ラインの整数部 + 画素の整数部) + 端数 (f32 は 1 サンプル程度の大きさだけ)
  let th = bitcast<f32>(TH[x * 3u + 2u]);
  let fs = bitcast<f32>(TAB[{o}u + {md}u + ln]) + bitcast<f32>(TH[x * 3u + 1u]) + th * bitcast<f32>(TAB[{o}u + {o2}u + ln]);
  let fl = floor(fs);
  let mu = fs - fl;
  let i0 = bitcast<i32>(TAB[{o}u + ln]) + bitcast<i32>(TH[x * 3u]) + i32(fl) - 1;
  let w0 = ((-0.5 * mu + 1.0) * mu - 0.5) * mu;
  let w1 = (1.5 * mu - 2.5) * mu * mu + 1.0;
  let w2 = ((-1.5 * mu + 2.0) * mu + 0.5) * mu;
  let w3 = (0.5 * mu - 0.5) * mu * mu;
  let p0 = pos(i0);
  let p1 = pos(i0 + 1);
  let p2 = pos(i0 + 2);
  let p3 = pos(i0 + 3);
  let gone = TAB[{o}u + {o4}u + ln] != 0u;
  let base = (row * {w}u + x) * 3u;
  var yuv: array<f32, 3>;
  for (var c = 0u; c < 3u; c = c + 1u) {{
    let pl = c * {cap}u;
    yuv[c] = w0 * B2[pl + p0] + w1 * B2[pl + p1] + w2 * B2[pl + p2] + w3 * B2[pl + p3];
  }}
{pic}  for (var c = 0u; c < 3u; c = c + 1u) {{
    var acc = yuv[c];
    if (gone) {{ acc = 0.0; }}
    DISP[base + c] = acc;
    yuv[c] = acc;
{rows_store}  }}
  RGBA[row * {w}u + x] = rgb8(yuv[0], yuv[1], yuv[2]);
}}
"#,
            pic = PICTURE,
            rgb = rgb8_src(kc),
            rows_decl = if collect { "@group(0) @binding(5) var<storage, read_write> ROWS: array<f32>;
" } else { "" },
            rows_store = if collect { "    ROWS[(ln * {w}u + x) * 3u + c] = acc;
".replace("{w}", &k.w.to_string()) } else { String::new() },
            cap = k.cap,
            o2 = 2 * md,
            o3 = 3 * md,
            o4 = 4 * md,
            h2 = k.h2,
            w = k.w
        )
    }
}

impl Receiver {
    /// 軽い受像機 (dec = 2) の表示: 輝度は 8fsc の 4 点 (奇数は半サンプルの補間) の 3 次補間、色は 4fsc の行の 3 次補間
    /// (`receiver/light.py` の `LightReceiver._render` と同じ式)。
    fn render_light_src(&self, collect: bool, kc: [f64; 4]) -> String {
        let k = &self.k;
        let o = TAB_HEAD + 11 * k.ml;
        let md = k.md;
        // 輝度: t = I + mu、I = 2a + od。行 b = a − H + od から 2H+1 行 v0 … v2H を読む。奇数の点 (位置 p − 1/2) の値は
        // S(c) = Σ_j hb[j] v[c − j] (c = p − b、j = −H+1 … H) で、2 つの奇数の点は c = H と H + 1。
        // I が偶数: 点 I−1 … I+2 = S(H)、v[H]、S(H+1)、v[H+1]。奇数: v[H−1]、S(H)、v[H]、S(H+1)
        let hh = (self.hb.len() / 2) as i32;
        let loads: String = (0..=2 * hh).map(|t| format!("  let v{t} = B2[wr(qy + {t}u)];\n")).collect();
        let ssum = |c: i32| -> String {
            (-hh + 1..=hh).zip(&self.hb).map(|(j, h)| format!("{} * v{}", lit(*h), c - j)).collect::<Vec<_>>().join(" + ")
        };
        let (s_lo, s_hi) = (ssum(hh), ssum(hh + 1));
        let (vm, v0, vp) = (format!("v{}", hh - 1), format!("v{hh}"), format!("v{}", hh + 1));
        format!(
            r#"@group(0) @binding(0) var<storage, read> TAB: array<u32>;
@group(0) @binding(1) var<storage, read> TH: array<u32>;
@group(0) @binding(2) var<storage, read> B2: array<f32>;
@group(0) @binding(3) var<storage, read_write> DISP: array<f32>;
@group(0) @binding(4) var<storage, read_write> RGBA: array<u32>;
{rows_decl}{rgb}
// 段 2 の行 r (S2 からの相対) の表示のリングの位置
fn pos(r: i32) -> u32 {{
  var p = (i32(TAB[1]) + r) % {cap};
  if (p < 0) {{ p = p + {cap}; }}
  return u32(p);
}}
// リングの位置 q (< 2·cap) を折り返す
fn wr(q: u32) -> u32 {{ return select(q, q - {cap}u, q >= {cap}u); }}
fn keys(mu: f32) -> vec4<f32> {{
  return vec4<f32>(((-0.5 * mu + 1.0) * mu - 0.5) * mu, (1.5 * mu - 2.5) * mu * mu + 1.0, ((-1.5 * mu + 2.0) * mu + 0.5) * mu,
                   (0.5 * mu - 0.5) * mu * mu);
}}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let ln = wid.y;
  let row = TAB[{o}u + {o3}u + ln];
  let x = g.x;
  if (row >= {h2}u || x >= {w}u) {{ return; }}
  let th = bitcast<f32>(TH[x * 3u + 2u]);
  let fs = bitcast<f32>(TAB[{o}u + {md}u + ln]) + bitcast<f32>(TH[x * 3u + 1u]) + th * bitcast<f32>(TAB[{o}u + {o2}u + ln]);
  let fl = floor(fs);
  let mu = fs - fl;
  // 時刻 t = I + mu (8fsc、S2 からの相対)
  let ii = bitcast<i32>(TAB[{o}u + ln]) + bitcast<i32>(TH[x * 3u]) + i32(fl);
  let wy = keys(mu);
  let od = ii & 1;
  let jj = (ii - od) >> 1u;
  var yuv: array<f32, 3>;
  let qy = pos(jj - {hh} + od);
{loads}  let s0 = {s_lo};
  let s1 = {s_hi};
  if (od == 0) {{
    yuv[0] = wy.x * s0 + wy.y * {v0} + wy.z * s1 + wy.w * {vp};
  }} else {{
    yuv[0] = wy.x * {vm} + wy.y * s0 + wy.z * {v0} + wy.w * s1;
  }}
  // 色: t / 2 = J + mu2 (段 2 の行)
  let wc = keys(0.5 * (f32(od) + mu));
  let q0 = pos(jj - 1);
  let q1 = wr(q0 + 1u);
  let q2 = wr(q0 + 2u);
  let q3 = wr(q0 + 3u);
  for (var c = 1u; c < 3u; c = c + 1u) {{
    let pl = c * {cap}u;
    yuv[c] = wc.x * B2[pl + q0] + wc.y * B2[pl + q1] + wc.z * B2[pl + q2] + wc.w * B2[pl + q3];
  }}
{pic}  let gone = TAB[{o}u + {o4}u + ln] != 0u;
  let base = (row * {w}u + x) * 3u;
  for (var c = 0u; c < 3u; c = c + 1u) {{
    if (gone) {{ yuv[c] = 0.0; }}
    let acc = yuv[c];
    DISP[base + c] = acc;
{rows_store}  }}
  RGBA[row * {w}u + x] = rgb8(yuv[0], yuv[1], yuv[2]);
}}
"#,
            pic = PICTURE,
            rgb = rgb8_src(kc),
            rows_decl = if collect { "@group(0) @binding(5) var<storage, read_write> ROWS: array<f32>;\n" } else { "" },
            rows_store = if collect { format!("    ROWS[(ln * {}u + x) * 3u + c] = acc;\n", k.w) } else { String::new() },
            cap = k.cap2,
            o2 = 2 * md,
            o3 = 3 * md,
            o4 = 4 * md,
            h2 = k.h2,
            w = k.w
        )
    }
}

/// 表示の YUV に、実行中に変えるピクチャ (表の頭の語 2〜7: 輝度の利得と足す値、色の 2 × 2 の行列。`params::RxCfg::picture`) を
/// 掛ける。バンドルの値のまま ([1, 0, 1, 0, 0, 1]) なら値は変わらない。
const PICTURE: &str = "  {
    let y0 = yuv[0];
    let u0 = yuv[1];
    let v0 = yuv[2];
    yuv[0] = bitcast<f32>(TAB[2]) * y0 + bitcast<f32>(TAB[3]);
    yuv[1] = bitcast<f32>(TAB[4]) * u0 + bitcast<f32>(TAB[5]) * v0;
    yuv[2] = bitcast<f32>(TAB[6]) * u0 + bitcast<f32>(TAB[7]) * v0;
  }
";

/// 表示の YUV (IRE) → R′G′B′ (0..1 で切る) → RGBA8 の WGSL の関数 rgb8 (`chain.ChainRuntime.rgb` と同じ式)。
pub fn rgb8_src(k: [f64; 4]) -> String {
    let (kr, kb, us, vs) = (k[0], k[1], k[2], k[3]);
    let kg = 1.0 - kr - kb;
    format!(
        r#"fn rgb8(y0: f32, u0: f32, v0: f32) -> u32 {{
  let y = 0.01 * y0;
  let u = 0.01 * u0;
  let v = 0.01 * v0;
  let b = y + u * {iu};
  let r = y + v * {iv};
  let gg = (y - {kr} * r - {kb} * b) * {ikg};
  let c = clamp(vec3<f32>(r, gg, b), vec3<f32>(0.0), vec3<f32>(1.0));
  return pack4x8unorm(vec4<f32>(c, 1.0));
}}"#,
        iu = lit((1.0 / us) as f32),
        iv = lit((1.0 / vs) as f32),
        kr = lit(kr as f32),
        kb = lit(kb as f32),
        ikg = lit((1.0 / kg) as f32)
    )
}

/// 表示の画素の [floor(th·P_nom) (i32), 端数 (f32), th (f32)] (u32 の語)。走査の時刻は t_scan + th·P_nom + th·(周期 − P_nom)。
fn th_words(th: &[f64], p_nom: f64) -> Vec<u32> {
    let mut w = Vec::with_capacity(3 * th.len());
    for &t in th {
        let v = t * p_nom;
        let fl = v.floor();
        w.extend_from_slice(&[(fl as i32) as u32, ((v - fl) as f32).to_bits(), (t as f32).to_bits()]);
    }
    w
}

/// 1H 遅らせた c: Σ_j f[j] c[i − OFF − j] (c[i] = buf[(HC + i)·stride + col])
fn comb_terms(f: &[f32], hc: u32, off: u32, buf: &str, stride: u32, col: u32) -> String {
    let t: Vec<String> = f
        .iter()
        .enumerate()
        .filter(|(_, f)| **f != 0.0)
        .map(|(j, f)| format!("{} * {buf}[(i + {}u) * {stride}u + {col}u]", lit(*f), hc - off - j as u32))
        .collect();
    if t.is_empty() { "0.0".into() } else { t.join(" + ") }
}

// ---- 同期分離 (`compositesim/runtime/sync_gpu.py` と同じ式。ブロック 2048 = 256 スレッド × 8) ----

fn sync_header(k: &Consts) -> String {
    format!(
        r#"const N: u32 = {n}u;
const HC: u32 = {hc}u;
const NB: u32 = {nb}u;
const LNR: f32 = {lnr};
const RDEC: f32 = {rdec};
const SL: f32 = {sl};
const HY: f32 = {hy};
const BIG: f32 = 1e30;
const ME: u32 = {me}u;
fn comp(a1: vec2<f32>, a2: vec2<f32>) -> vec2<f32> {{ return vec2<f32>(a1.x + a2.x, min(exp(a2.x) * a1.y, a2.y)); }}
fn last_ev(e1: i32, e2: i32) -> i32 {{ return select(e1, e2, e2 >= 0); }}
fn event(v: f32, thr: f32) -> i32 {{ return select(select(-1, 0, v > thr + 0.5 * HY), 1, v < thr - 0.5 * HY); }}
var<workgroup> SA: array<vec2<f32>, 256>;
var<workgroup> SE: array<i32, 256>;
fn scan_a(t: u32, v0: vec2<f32>) -> vec2<f32> {{
  SA[t] = v0;
  workgroupBarrier();
  for (var o = 1u; o < 256u; o = o * 2u) {{
    var v = SA[t];
    if (t >= o) {{ v = comp(SA[t - o], v); }}
    workgroupBarrier();
    SA[t] = v;
    workgroupBarrier();
  }}
  return SA[t];
}}
fn scan_e(t: u32, e0: i32) -> i32 {{
  SE[t] = e0;
  workgroupBarrier();
  for (var o = 1u; o < 256u; o = o * 2u) {{
    var v = SE[t];
    if (t >= o) {{ v = last_ev(SE[t - o], v); }}
    workgroupBarrier();
    SE[t] = v;
    workgroupBarrier();
  }}
  return SE[t];
}}
"#,
        n = k.n,
        hc = k.hc,
        nb = k.n.div_ceil(SYNC_BLOCK),
        lnr = lit(k.lnr as f32),
        rdec = lit(k.lnr.exp() as f32),
        sl = lit(k.slice),
        hy = lit(k.hyst),
        me = k.me
    )
}

/// しきい値の路の状態 M (2 本目と 3 本目が同じ式で作る)。ブロック b の先頭の M を、前のブロックの集約 AGG[0..b) の合成から
/// 作り直し (ワークグループごとに 256 本のスキャン)、ブロックの中のスキャンでスレッドの 8 サンプルの前の M にする。
/// 返り値: (スレッドの先頭の M、ブロックの先頭の M)。
/// スレッドが AGG を畳むループの回数はスレッドによらない形 (select で選ぶ) にする: 回数がスレッドで違うループの後の
/// バリアは、Adreno (A32) ではウェーブをまたいで効かず、スキャンがほかのウェーブの書く前の値を読む (PLAN §9)。
const SYNC_M: &str = r#"fn vin(i: u32) -> f32 { return VB[i]; }
fn m_start(t: u32, b: u32, base: u32, m0: f32) -> vec2<f32> {
  let per = (NB + 255u) / 256u;
  var pa = vec2<f32>(0.0, BIG);
  for (var j = 0u; j < per; j = j + 1u) {
    let q = t * per + j;
    pa = select(pa, comp(pa, AGG[min(q, NB - 1u)]), q < b);
  }
  _ = scan_a(t, pa);
  let pre = SA[255];
  let mst = min(exp(pre.x) * m0, pre.y);
  workgroupBarrier();
  var acc = vec2<f32>(0.0, BIG);
  for (var q = 0u; q < 8u; q = q + 1u) {
    let i = base + q;
    if (i < N) { acc = vec2<f32>(acc.x + LNR, min(RDEC * acc.y, vin(i))); }
  }
  _ = scan_a(t, acc);
  var ex = vec2<f32>(0.0, BIG);
  if (t > 0u) { ex = SA[t - 1u]; }
  return vec2<f32>(min(exp(ex.x) * mst, ex.y), mst);
}
"#;

/// 2 本目: ブロックの最後のイベント (AGE) と、ブロックの最後のサンプルのしきい値 (THR、3 本目がブロックの先頭のエッジに使う) を書く。
/// 最後のブロックは次のフレームの M を、反対の組 (1 − 偶奇) に書く。
const SYNC2: &str = r#"@group(0) @binding(0) var<storage, read> VB: array<f32>;
@group(0) @binding(1) var<storage, read> AGG: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> FP: array<u32>;
@group(0) @binding(3) var<storage, read_write> ST: array<u32>;
@group(0) @binding(4) var<storage, read_write> THR: array<f32>;
@group(0) @binding(5) var<storage, read_write> AGE: array<i32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = lid.x;
  let b = wid.x;
  let p = FP[1];
  let base = b * 2048u + t * 8u;
  let ms = m_start(t, b, base, bitcast<f32>(ST[p * 8u]));
  var m = ms.x;
  var e = -1;
  var lt = 0.0;
  for (var q = 0u; q < 8u; q = q + 1u) {
    let i = base + q;
    if (i < N) {
      let v = vin(i);
      m = min(RDEC * m, v);
      let thr = m + SL;
      lt = thr;
      e = last_ev(e, event(v, thr));
    }
  }
  let s = scan_e(t, e);
  if (t == 255u) {
    AGE[b] = s;
    THR[b] = lt;
    if (b + 1u == NB) {
      let ag = AGG[b];
      ST[(1u - p) * 8u] = bitcast<u32>(min(exp(ag.x) * ms.y, ag.y));
    }
  }
}
"#;

/// 3 本目: ブロックの先頭の比較器の状態を AGE[0..b) から作り直し、しきい値を 2 本目と同じ式で作り直して、状態の変わったサンプルの
/// エッジを書く。前のサンプルのしきい値は、スレッドの中は手元、前のスレッドはワークグループのメモリ (LT)、前のブロックは THR。
/// 最後のブロックは次のフレームの比較器の状態と、最後のサンプルの v としきい値を反対の組に書く。
const SYNC3: &str = r#"@group(0) @binding(0) var<storage, read> VB: array<f32>;
@group(0) @binding(1) var<storage, read> AGG: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> THR: array<f32>;
@group(0) @binding(3) var<storage, read> AGE: array<i32>;
@group(0) @binding(4) var<storage, read> FP: array<u32>;
@group(0) @binding(5) var<storage, read_write> ST: array<u32>;
@group(0) @binding(6) var<storage, read_write> CNT: atomic<u32>;
@group(0) @binding(7) var<storage, read_write> EK: array<u32>;
var<workgroup> LT: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let t = lid.x;
  let b = wid.x;
  let p = FP[1];
  let low0 = bitcast<i32>(ST[p * 8u + 1u]);
  let per = (NB + 255u) / 256u;
  var pe = -1;
  for (var j = 0u; j < per; j = j + 1u) {
    let q = t * per + j;
    pe = select(pe, last_ev(pe, AGE[min(q, NB - 1u)]), q < b);
  }
  _ = scan_e(t, pe);
  let pre = SE[255];
  let sb = select(low0, pre, pre >= 0);
  workgroupBarrier();
  let base = b * 2048u + t * 8u;
  let ms = m_start(t, b, base, bitcast<f32>(ST[p * 8u]));
  var m = ms.x;
  var vv: array<f32, 8>;
  var tt: array<f32, 8>;
  var e = -1;
  var lt = 0.0;
  for (var q = 0u; q < 8u; q = q + 1u) {
    let i = base + q;
    if (i < N) {
      let v = vin(i);
      m = min(RDEC * m, v);
      let thr = m + SL;
      vv[q] = v;
      tt[q] = thr;
      lt = thr;
      e = last_ev(e, event(v, thr));
    }
  }
  LT[t] = lt;
  _ = scan_e(t, e);
  var sp = sb;
  if (t > 0u && SE[t - 1u] >= 0) { sp = SE[t - 1u]; }
  for (var q = 0u; q < 8u; q = q + 1u) {
    let i = base + q;
    if (i < N) {
      let v = vv[q];
      let thr = tt[q];
      let ev = event(v, thr);
      let st = select(sp, ev, ev >= 0);
      if (st != sp) {
        var vp = v;
        var tp = thr;
        if (q > 0u) {
          vp = vv[q - 1u];
          tp = tt[q - 1u];
        } else if (t > 0u) {
          vp = vin(i - 1u);
          tp = LT[t - 1u];
        } else if (i > 0u) {
          vp = vin(i - 1u);
          tp = THR[b - 1u];
        } else if (ST[p * 8u + 4u] == 1u) {
          vp = bitcast<f32>(ST[p * 8u + 2u]);
          tp = bitcast<f32>(ST[p * 8u + 3u]);
        }
        let hh = select(0.5 * HY, -0.5 * HY, st == 1);
        let e1 = v - (thr + hh);
        let e0 = vp - (tp + hh);
        let den = e0 - e1;
        var frac = 1.0;
        if (abs(den) > 1e-30) { frac = e0 / den; }
        frac = clamp(frac, 0.0, 1.0);
        let slot = atomicAdd(&CNT, 1u);
        if (slot < ME) {
          EK[slot * 3u] = i;
          EK[slot * 3u + 1u] = bitcast<u32>(frac);
          EK[slot * 3u + 2u] = bitcast<u32>(st);
        }
      }
      sp = st;
    }
  }
  if (b + 1u == NB && t == 255u) {
    let ae = AGE[b];
    let q = (1u - p) * 8u;
    ST[q + 1u] = bitcast<u32>(select(sb, ae, ae >= 0));
    ST[q + 2u] = bitcast<u32>(vin(N - 1u));
    ST[q + 3u] = bitcast<u32>(LT[((N - 1u) % 2048u) / 8u]);
    ST[q + 4u] = 1u;
  }
}
"#;

/// 生成側の表の範囲外の数 (変調器のサンプル、出力段の行)。表の外の入力は端の値で打ち切られる (結果が回路からずれる)。
/// GPU のカウンタは累計の u32 (0 に戻さない) で、前の値との差 (wrap を考えた引き算) を 1 ブロックの数にする。
#[derive(Clone, Copy, Debug, Default)]
pub struct OutOfRange {
    /// 最後のブロックの数
    pub last: [u32; 2],
    /// 作ってからの合計
    pub total: [u64; 2],
    raw: [u32; 2],
}

impl OutOfRange {
    pub fn update(&mut self, raw: [u32; 2]) {
        for i in 0..2 {
            let d = raw[i].wrapping_sub(self.raw[i]);
            self.last[i] = d;
            self.total[i] += d as u64;
        }
        self.raw = raw;
    }
}
