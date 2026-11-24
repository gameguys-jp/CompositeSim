//! 伝送路 (`compositesim/runtime/channel_gpu.py` の WGSL 版)。係数はバンドル (`export.export_channel`) から読む。
//!
//! 1 つのカーネルに融合する: クロストーク (電源の回路の出力 × 結合係数) を足し、ケーブルの FIR (0 でないタップだけ、
//! ワークグループの共有メモリに窓を読む)、ハム (周期の単位の u32 の固定小数点の位相)、雑音 (Triton の `tl.randn` と同じ
//! Philox4x32-10 と Box–Muller。鍵は seed、カウンタは通し番号の下位 32 ビット) を足して、受像機の入力に書く。
//! クロストークの電源の回路は、ドットクロックのビットを入力にする線形ブロック chx (カーネルの前に流す)。

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res};
use crate::linear::{copy_within, LinearBlock};
use crate::ref1::lit;

const TWO32: f64 = 4294967296.0;
/// FIR のカーネル: 1 スレッドあたりの出力の数 (ワークグループ 256 スレッド)
const FIR_Q: u32 = 4;
const FIR_TILE: u32 = 256 * FIR_Q;

pub struct Channel {
    pub n: u32,
    /// FIR の履歴の行 (最大の遅れ)
    pub h: u32,
    pub latency: u32,
    fir: Vec<(u32, f32)>,
    harm: Vec<f32>,
    hum_v: f32,
    hum_f: f64,
    hum_ph0: f64,
    noise_rms: f32,
    seed: u32,
    crosstalk: f32,
    cpl: u32,
    pic_start: i32,
    dot_div: i32,
    dot_off: i64,
    /// 入力 (行 H がサンプル 0。前に H 行の履歴)
    pub xin: wgpu::Buffer,
    xt: Option<LinearBlock>,
    dbits: wgpu::Buffer,
    xto: wgpu::Buffer,
    fp: wgpu::Buffer,
    /// 次の入力の通し番号
    pub k0: i64,
}

impl Channel {
    pub fn load(gpu: &Gpu, bd: &Bundle) -> Res<Channel> {
        let s = |nm: &str| bd.scalar(&format!("ch.{nm}"));
        let u = |nm: &str| bd.uint(&format!("ch.{nm}"));
        let n = u("n")?;
        let h = u("H")?;
        if h > 4096 - FIR_TILE {
            return Err(format!("ch: FIR が長すぎます (遅れ {h})"));
        }
        let lags = bd.u32("ch.fir_lag")?;
        let taps = bd.f32("ch.fir_h")?;
        let n_harm = u("n_harm")? as usize;
        let harm = bd.f32("ch.hum_harm")?[..n_harm].to_vec();
        let crosstalk = s("crosstalk")? as f32;
        let xt = if crosstalk != 0.0 { Some(LinearBlock::load(gpu, bd, "chx")?) } else { None };
        if let Some(b) = &xt {
            if b.n() != n || !b.bits || b.p != 1 || b.n_sig != 1 {
                return Err("ch: chx の次元が合いません".into());
            }
        }
        let hx = xt.as_ref().map_or(0, |b| b.h);
        let dbits = gpu.storage("ch.dbits", 4 * (hx + n) as u64);
        if let Some(b) = &xt {
            gpu.write(&dbits, 0, &bd.u32("chx.hist")?[..b.h as usize]);
        }
        Ok(Channel {
            n,
            h,
            latency: u("latency")?,
            fir: lags.into_iter().zip(taps).collect(),
            harm,
            hum_v: s("hum_v")? as f32,
            hum_f: s("hum_f")?,
            hum_ph0: s("hum_ph0")?,
            noise_rms: s("noise_rms")? as f32,
            seed: u("seed")?,
            crosstalk,
            cpl: u("cpl")?,
            pic_start: bd.int("ch.pic_start")? as i32,
            dot_div: bd.int("ch.dot_div")? as i32,
            dot_off: bd.int("ch.dot_off")?,
            xin: gpu.storage("ch.xin", 4 * (h + n) as u64),
            xto: gpu.storage("ch.xto", 4 * (if xt.is_some() { h + n } else { 1 }) as u64),
            dbits,
            xt,
            fp: gpu.storage("ch.fp", 16),
            k0: 0,
        })
    }

    /// 何もしない伝送路 (利得 1、ハム・雑音・クロストークなし) か。
    pub fn identity(&self) -> bool {
        self.fir == [(0, 1.0)] && self.hum_v == 0.0 && self.noise_rms == 0.0 && self.crosstalk == 0.0
    }

    /// 1 ブロック: xin (行 H 以降に書いてあること) → out の行 out_row0 から n 行。
    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, out: &wgpu::Buffer, out_row0: u32) -> Res<Program> {
        let n = self.n;
        let mut prog = Program::default();
        if let Some(b) = &self.xt {
            let p = pipes.get(gpu, "ch.dot", &self.dot_src(b.h))?;
            prog.dispatch(gpu, "ch.dot", &p, &[&self.fp, &self.dbits], [n.div_ceil(256), 1, 1]);
            prog.append(b.program(gpu, pipes, &self.dbits, b.h, &self.xto, self.h, None)?);
        }
        let p = pipes.get(gpu, &format!("ch.main{out_row0}"), &self.main_src(out_row0))?;
        prog.dispatch(gpu, "ch.main", &p, &[&self.fp, &self.xin, &self.xto, out], [n.div_ceil(FIR_TILE), 1, 1]);
        copy_within(&mut prog, &self.xin, n, 0, self.h)?;
        if let Some(b) = &self.xt {
            copy_within(&mut prog, &self.xto, n, 0, self.h)?;
            copy_within(&mut prog, &self.dbits, n, 0, b.h)?;
        }
        Ok(prog)
    }

    /// ブロックを出す前に呼ぶ (フレームの定数)。呼んだあと通し番号を進める。
    pub fn begin(&mut self, gpu: &Gpu) {
        let k0 = self.k0;
        let ph = self.hum_f * k0 as f64 + self.hum_ph0;
        let ph_fix = (((ph - ph.floor()) * TWO32).round() as u64) as u32;
        let b = k0 - self.dot_off;
        let c0 = b.div_euclid(2).rem_euclid(self.cpl as i64) as u32;
        let p0 = b.rem_euclid(2) as u32;
        gpu.write(&self.fp, 0, &[ph_fix, c0, p0, k0 as u32]);
        self.k0 += self.n as i64;
    }

    fn dot_src(&self, hx: u32) -> String {
        format!(
            r#"@group(0) @binding(0) var<storage, read> FP: array<u32>;
@group(0) @binding(1) var<storage, read_write> DB: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = g.x;
  if (i >= {n}u) {{ return; }}
  let t = FP[2] + i;
  let pos = i32((FP[1] + t / 2u) % {cpl}u);
  var r = (pos - {ps}) % {dd};
  if (r < 0) {{ r = r + {dd}; }}
  DB[{hx}u + i] = select(0u, 1u, r < {half});
}}
"#,
            n = self.n,
            cpl = self.cpl,
            ps = self.pic_start,
            dd = self.dot_div,
            half = (self.dot_div + 1) / 2
        )
    }

    fn main_src(&self, out_row0: u32) -> String {
        let h = self.h;
        let xt = self.xt.is_some();
        // x'[j] = x[j] + crosstalk·p[j] を共有メモリに (行 j は窓の先頭 base − H から)
        let load = if xt {
            format!("XIN[g] + {} * XTO[g]", lit(self.crosstalk))
        } else {
            "XIN[g]".to_string()
        };
        let mut fir = String::new();
        for &(lag, v) in &self.fir {
            fir += &format!("    acc = fma({}, S[l + {}u], acc);\n", lit(v), h - lag);
        }
        let hum = if self.hum_v != 0.0 {
            let ffix = (((self.hum_f - self.hum_f.floor()) * TWO32).round() as u64) as u32;
            let dfix = (self.hum_f - self.hum_f.floor()) - ffix as f64 / TWO32;
            let mut s = format!(
                "    {{\n      let cyc = FP[0] + {ffix}u * i;\n      let fr = f32(cyc >> 8u) * 5.9604644775390625e-8 + {} * f32(i);\n      var hm = sin(6.283185307179586 * fr);\n",
                lit(dfix as f32)
            );
            for (m, a) in self.harm.iter().enumerate() {
                s += &format!("      hm = hm + {} * sin(6.283185307179586 * fract({}.0 * fr));\n", lit(*a), m + 2);
            }
            s += &format!("      acc = acc + {} * hm;\n    }}\n", lit(self.hum_v));
            s
        } else {
            String::new()
        };
        let noise = if self.noise_rms != 0.0 {
            format!("    acc = acc + {} * randn({}u, FP[3] + i);\n", lit(self.noise_rms), self.seed)
        } else {
            String::new()
        };
        format!(
            r#"@group(0) @binding(0) var<storage, read> FP: array<u32>;
@group(0) @binding(1) var<storage, read> XIN: array<f32>;
@group(0) @binding(2) var<storage, read> XTO: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
const N: u32 = {n}u;
const H: u32 = {h}u;
const TILE: u32 = {tile}u;
var<workgroup> S: array<f32, {sm}>;
fn mulhi(a: u32, b: u32) -> u32 {{
  let a0 = a & 0xffffu;
  let a1 = a >> 16u;
  let b0 = b & 0xffffu;
  let b1 = b >> 16u;
  let p01 = a0 * b1;
  let p10 = a1 * b0;
  let mid = ((a0 * b0) >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  return a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
}}
// Triton の tl.randn(seed, offset) (Philox4x32-10、カウンタ (offset, 0, 0, 0)、鍵 (seed, 0)) と同じ
fn randn(seed: u32, offset: u32) -> f32 {{
  var c0 = offset;
  var c1 = 0u;
  var c2 = 0u;
  var c3 = 0u;
  var k0 = seed;
  var k1 = 0u;
  for (var r = 0u; r < 10u; r = r + 1u) {{
    let a0 = c0;
    let a2 = c2;
    c0 = mulhi(0xCD9E8D57u, a2) ^ c1 ^ k0;
    c2 = mulhi(0xD2511F53u, a0) ^ c3 ^ k1;
    c1 = 0xCD9E8D57u * a2;
    c3 = 0xD2511F53u * a0;
    k0 = k0 + 0x9E3779B9u;
    k1 = k1 + 0xBB67AE85u;
  }}
  var x1 = bitcast<i32>(c0);
  var x2 = bitcast<i32>(c1);
  if (x1 < 0) {{ x1 = -x1 - 1; }}
  if (x2 < 0) {{ x2 = -x2 - 1; }}
  let u1 = max(1.0e-7, f32(x1) * 4.6566127342e-10);
  let u2 = f32(x2) * 4.6566127342e-10;
  return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  _ = &XTO;
  _ = &FP;
  let t = lid.x;
  let base = wid.x * TILE;
  for (var j = t; j < TILE + H; j = j + 256u) {{
    let g = base + j;
    var v = 0.0;
    if (g < N + H) {{ v = {load}; }}
    S[j] = v;
  }}
  workgroupBarrier();
  for (var q = 0u; q < {fq}u; q = q + 1u) {{
    let l = t + 256u * q;
    let i = base + l;
    if (i >= N) {{ break; }}
    var acc = 0.0;
{fir}{hum}{noise}    OUT[{out_row0}u + i] = acc;
  }}
}}
"#,
            n = self.n,
            tile = FIR_TILE,
            sm = FIR_TILE + h,
            fq = FIR_Q,
        )
    }
}
