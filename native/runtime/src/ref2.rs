//! Ref-2 の生成側 (デジタル位相選択型、`compositesim/runtime/ref2_rt.py` の `Ref2Split`)。係数はバンドル (`export.export_ref2`) から読む。
//!
//! 1 フレーム (n サンプル、絶対番号 [K, K + n)、K はフレームの長さの倍数) の流れ:
//! 1. bits: 区間 i の中の半クロックの DAC のコード (同期・バースト・画素 (回路のパレットの番号) の方形波) から、ビットの語
//!    (E_0 | E_1 << B | M << 2B。区間の偶奇で分けた終わりの値と、半クロックが 2 つある区間の間の値の補数) を履歴 HB 行の後ろに書く。
//! 2. 線形ブロック a (語の窓 → [q0, q1, r, kw…]、前に HY 行の履歴)。区間内のエッジの位置は偶奇ごとに一定で、係数に入っている。
//! 3. 固定点 (passes 回): 出力段の F 群のカーネル (Ref-1 と同じ。入力は a の出力と qN) → N → 線形ブロック n → qN。
//!    n が漸化式のブロックでチャンク = 区間なら F 群のカーネルに融合する。
//! 4. 履歴 (語、a の出力、入力の和の最後の warm 行、N の最後の値) を次のフレームへ。
//!
//! 出力 y はサンプル [K, K + n) のコンポジット電圧 [V] (Ref-1 と違い遅れはない)。
//! 副搬送波の 12 相は絶対の半クロックで決まる。処理の先頭の相 (3K/2 mod 12) は、毎回 G1 を送る前に `FramePhase::begin` が書く
//! (240p はフレームの半クロックの数が 12 の倍数で、常に 0。480i はフレームごとに 0 と 6)。

use std::fmt::Write as _;

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res, Tex};
use crate::linear::{copy_within, LinearBlock};
use crate::ref1::{out_kernels, out_nout, out_table, qconst_src, Consts, OutIn, Pixels, PIX_CODE16, PIX_INDEX8};

pub struct Ref2 {
    pub n: u32,
    pub passes: u32,
    k: Consts,
    /// 線形ブロック a の出力の数 (q0, q1, r, kw…)
    p: u32,
    a: LinearBlock,
    nb: LinearBlock,
    lt: wgpu::Buffer,
    pub pix_in: Pixels,
    bits: wgpu::Buffer,
    ya: wgpu::Buffer,
    qn: wgpu::Buffer,
    qc: wgpu::Buffer,
    qh: wgpu::Buffer,
    qt: wgpu::Buffer,
    tab: Option<wgpu::Buffer>,
    tab_tex: Option<Tex>,
    nl: wgpu::Buffer,
    gz: wgpu::Buffer,
    gn: wgpu::Buffer,
    pub y: wgpu::Buffer,
    /// 表の範囲外の数の累計 (u32 × 4: 0 (変調器はない)、出力段の行 (固定点の最後の回)、空き 2)
    pub oor: wgpu::Buffer,
    nout: wgpu::Buffer,
    fp: FramePhase,
    src_bits: String,
    src_out: [String; 4],
    pub out_wg: u32,
    /// 線形ブロック n を F 群のカーネルに融合したか
    pub fused: bool,
}

impl Ref2 {
    pub fn load(gpu: &Gpu, bd: &Bundle) -> Res<Ref2> {
        let s = |nm: &str| bd.scalar(&format!("ref2.{nm}"));
        let u = |nm: &str| bd.uint(&format!("ref2.{nm}"));
        let f = |nm: &str| bd.f32(&format!("ref2.{nm}"));
        let k = Consts {
            n: u("n")?,
            hb: u("HB")?,
            hy: u("HY")?,
            warm: u("warm")?,
            seg: u("seg")?,
            passes: u("passes")?,
            nf: u("F")?,
            y_op: s("y_op")? as f32,
            lo0: s("lo0")? as f32,
            inv0: s("inv0")? as f32,
            n0: u("n0")?,
            lo1: s("lo1")? as f32,
            inv1: s("inv1")? as f32,
            n1: u("n1")?,
            dac_bits: u("dac_bits")?,
            ..Default::default()
        };
        let p = u("P")?;
        if u("NN")? != 4 || k.nf > 4 || p != 3 + k.nf || k.hb < 3 || k.hy < k.warm || k.passes == 0 || !k.n.is_multiple_of(k.seg)
            || !k.n.is_multiple_of(2) || 3 * k.dac_bits > 32 || u("latency")? != 0
        {
            return Err("ref2: 想定していない次元".into());
        }
        let a = LinearBlock::load(gpu, bd, "a")?;
        let nb = LinearBlock::load(gpu, bd, "n")?;
        if a.n() != k.n || nb.n() != k.n || !a.bits || a.p != p || a.h + 1 > k.hb || nb.p != 3 || nb.n_sig != 4 || nb.bits {
            return Err("ref2: 線形ブロックの次元が合いません".into());
        }
        let n = k.n as u64;
        let bits = gpu.storage("bits", 4 * (k.hb as u64 + n));
        gpu.write(&bits, 0, &bd.u32("ref2.bits_hist")?);
        let ya = gpu.storage("ya", 4 * p as u64 * (k.hy as u64 + n));
        gpu.write(&ya, 0, &f("ya_hist")?);
        let src_bits = bits_src(bd, &k)?;
        let fp = FramePhase::new(gpu, (3 * k.n / 2) % 12, 12);
        let (src_out, out_wg, fused) = out_kernels(&k, bd, "ref2", OutIn::Ya { p }, &nb, gpu.tex_tables, gpu.adreno)?;
        let (tab, tab_tex) = out_table(gpu, &k, &f("tab")?)?;
        Ok(Ref2 {
            n: k.n,
            passes: k.passes,
            p,
            lt: gpu.upload("lt", &bd.u32("ref2.lt")?),
            pix_in: Pixels::load_with(gpu, bd, "ref2", PIX_INDEX8, 0)?,
            bits,
            ya,
            qn: gpu.storage("qn", if fused { 16 } else { 12 * n }),
            qc: gpu.storage("qc", 16),
            qh: gpu.storage("qh", 12 * k.warm as u64),
            qt: gpu.storage("qt", 12 * k.warm as u64),
            tab,
            tab_tex,
            nl: gpu.upload("nl", &f("N0")?),
            gz: gpu.upload("gz", &f("Gz")?),
            gn: gpu.upload("gn", &f("Gn")?),
            y: gpu.storage("y", 4 * n),
            oor: gpu.storage("oor", 16),
            nout: out_nout(gpu, &k, &nb, fused),
            fp,
            src_bits,
            src_out,
            out_wg,
            fused,
            a,
            nb,
            k,
        })
    }

    /// 画素の形式を確かめる (Ref-2 の画素は回路のパレットの番号: PIX_INDEX8、または PIX_CODE16 の下位 6 ビット)。
    pub fn check_format(format: u32) -> Res<()> {
        if format == PIX_INDEX8 || format == PIX_CODE16 {
            Ok(())
        } else {
            Err("Ref-2 の画素は回路のパレットの番号 (CSRT_PIX_INDEX8、または CSRT_PIX_CODE16 の下位 6 ビット)".into())
        }
    }

    /// 処理の先頭の副搬送波の相を書くもの (G1 を送る側が持ち、毎回 `begin` を呼ぶ)。
    pub fn frame_phase(&self) -> FramePhase {
        self.fp.clone()
    }

    /// 1 フレームの操作の並び。first: 最初のフレーム (前の履歴がないので、先頭の値で埋める)。
    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, first: bool) -> Res<Program> {
        let k = &self.k;
        let n = k.n;
        let mut prog = Program::default();
        // 1. ビットの語
        let pi = &self.pix_in;
        let p = pipes.get(gpu, "ref2.bits", &self.src_bits)?;
        prog.dispatch(gpu, "ref2.bits", &p, &[&self.lt, &pi.raw, &pi.fmt, &self.fp.buf, &self.bits], [n.div_ceil(256), 1, 1]);
        // 2. 線形ブロック a
        prog.append(self.a.program(gpu, pipes, &self.bits, k.hb, &self.ya, k.hy, None)?);
        // 3. 固定点 (Ref-1 と同じ)
        let p = pipes.get(gpu, "ref2.qconst", &qconst_src(self.nb.c))?;
        prog.dispatch(gpu, "ref2.qconst", &p, &[&self.nb.z0, &self.gz, &self.gn, &self.nl, &self.qc], [1, 1, 1]);
        let nseg = n / k.seg;
        for it in 0..k.passes {
            let later = it > 0;
            let p = pipes.get(gpu, "ref2.out", &self.src_out[(first as usize) | ((later as usize) << 1)])?;
            let q = match (later, self.fused) {
                (false, _) => &self.qc,
                (true, false) => &self.qn,
                (true, true) => &self.nb.w,
            };
            let pc = if self.fused { self.nb.pc() } else { &self.qc };
            let mut bufs = vec![&self.ya, q, &self.qh];
            bufs.extend(self.tab.iter());
            bufs.extend([&self.nl, &self.y, &self.nout, &self.qt, pc, &self.oor]);
            let tex: Vec<&Tex> = self.tab_tex.iter().collect();
            prog.dispatch_tex(gpu, "ref2.out", &p, &bufs, &tex, [nseg.div_ceil(self.out_wg), 1, 1]);
            let last = it + 1 == k.passes;
            if self.fused {
                prog.append(self.nb.program_scan(gpu, pipes, &self.nout, last)?);
            } else {
                prog.append(self.nb.program_opt(gpu, pipes, &self.nout, 0, &self.qn, 0, None, last)?);
            }
        }
        // 4. 履歴
        copy_within(&mut prog, &self.bits, n, 0, k.hb)?;
        copy_within(&mut prog, &self.ya, self.p * n, 0, self.p * k.hy)?;
        prog.defer(&self.qt, 0, &self.qh, 0, 3 * k.warm);
        let nl_off = if self.fused { nseg * self.nb.c } else { 4 * (n - 1) };
        prog.defer(&self.nout, nl_off, &self.nl, 0, 4);
        Ok(prog)
    }
}

/// 処理の先頭の副搬送波の相 (Ref-2: 絶対の半クロック 3K/2 mod 12、Ref-1: 絶対のサンプル番号の分 n·処理の数 mod 8) を、
/// カーネルが読む語に書く。
#[derive(Clone)]
pub struct FramePhase {
    pub(crate) buf: wgpu::Buffer,
    /// 1 回の処理で進む相 (Ref-2: 3n/2 mod 12、Ref-1: n mod 8)。0 (240p) なら書かない (作ったときの 0 のまま)
    inc: u32,
    /// 相の法 (Ref-2: 12、Ref-1: 8)
    modulus: u32,
    /// これまでに始めた処理の数
    k: u64,
}

impl FramePhase {
    pub(crate) fn new(gpu: &Gpu, inc: u32, modulus: u32) -> FramePhase {
        FramePhase { buf: gpu.storage("frame_phase", 16), inc: inc % modulus, modulus, k: 0 }
    }

    /// 1 回の処理で相が進むか (進まなければ、カーネルは相を読まなくてよい)
    pub fn moves(&self) -> bool {
        self.inc != 0
    }

    /// 次の処理の G1 を送る前に 1 回呼ぶ (画素の書き込みと同じところ)。
    pub fn begin(&mut self, gpu: &Gpu) {
        if self.inc != 0 {
            let m = self.modulus as u64;
            gpu.write(&self.buf, 0, &[((self.k % m) * self.inc as u64 % m) as u32, 0, 0, 0]);
        }
        self.k += 1;
    }
}

/// ビットの語: 区間 i (絶対番号 K + i、K は偶数でフレームの半クロックの数にそろう) の中の半クロック h = 3·(i / 2) + a_φ (+ 1) の
/// DAC のコード (`PhaseSelectGenerator.codes` と同じ) の補数を、E_φ (終わりの値) と M (半クロックが 2 つある区間の間の値) に置く。
/// LT: ラインごとの (行 + 1) | 前半の種類 << 16 | 後半の種類 << 20 の後ろに、パレットの (低 | 高 << 8) が 64 個。
fn bits_src(bd: &Bundle, k: &Consts) -> Res<String> {
    let h = |nm: &str| bd.uint(&format!("ref2.hc_{nm}"));
    let i = |nm: &str| bd.int(&format!("ref2.{nm}"));
    let (lines, hcl, half, nph, hcf) = (h("lines")?, h("hcl")?, h("half")?, h("nph")?, h("hcf")?);
    let (b, mpar) = (k.dac_bits, bd.uint("ref2.mpar")?);
    let par = [(i("a0")?, bd.uint("ref2.c0")?), (i("a1")?, bd.uint("ref2.c1")?)];
    // 1 回の処理 (n サンプル = 3n/2 半クロック) はフレームの倍数 (副搬送波の相は処理の先頭の値 FP[0] から)
    if nph != 12 || hcl != 2 * half || hcf != lines * hcl || !(3 * k.n / 2).is_multiple_of(hcf) || hcf > i32::MAX as u32 || mpar > 1
        || par.iter().map(|p| p.1).sum::<u32>() != 3 || par[mpar as usize].1 != 2
        || par.iter().any(|p| !(1..=2).contains(&p.1) || p.0.abs() > 3) || bd.u32("ref2.lt")?.len() != (lines + 64) as usize
    {
        return Err("ref2: デジタル部の定数が想定外".into());
    }
    let mask = (1u32 << b) - 1;
    let mut body = String::new();
    for (ph, &(a, c)) in par.iter().enumerate() {
        let _ = write!(body, "  {} {{\n", if ph == 0 { "if ((i & 1u) == 0u)" } else { "else" });
        if c == 1 {
            let _ = writeln!(body, "    let e = code(q + ({a}));\n    w = ((~e) & {mask}u) << {}u;", ph as u32 * b);
        } else {
            let _ = writeln!(
                body,
                "    let m = code(q + ({a}));\n    let e = code(q + ({}));\n    w = (((~e) & {mask}u) << {}u) | (((~m) & {mask}u) << {}u);",
                a + 1,
                ph as u32 * b,
                2 * b
            );
        }
        body.push_str("  }\n");
    }
    Ok(format!(
        r#"@group(0) @binding(0) var<storage, read> LT: array<u32>;
@group(0) @binding(1) var<storage, read> RAW: array<u32>;
@group(0) @binding(2) var<storage, read> PF: array<u32>;
@group(0) @binding(3) var<storage, read> FP: array<u32>;
@group(0) @binding(4) var<storage, read_write> BITS: array<u32>;
const HCF: i32 = {hcf};
const HCL: u32 = {hcl}u;
const HALF: u32 = {half}u;
const LINES: u32 = {lines}u;
// パレットの番号 (PIX_CODE16 なら u16 の下位 6 ビット)
fn pix(p: u32) -> u32 {{
  if (PF[0] == 1u) {{ return (RAW[p >> 1u] >> ((p & 1u) * 16u)) & 63u; }}
  return (RAW[p >> 2u] >> ((p & 3u) * 8u)) & 63u;
}}
// 半クロック h (処理の先頭から。負なら前の処理) の DAC のコード。優先は同期 > バースト > 画素 > ブランキング
fn code(hs: i32) -> u32 {{
  var hh = hs % HCF;
  if (hh < 0) {{ hh = hh + HCF; }}
  var r = hs % 12;
  if (r < 0) {{ r = r + 12; }}
  let phase = (u32(r) + FP[0]) % 12u;
  let hu = u32(hh);
  let line = hu / HCL;
  let pos = hu - line * HCL;
  let e = LT[line];
  let hl = select(0u, 1u, pos >= HALF);
  let ph = pos - hl * HALF;
  let kind = (e >> (16u + 4u * hl)) & 15u;
  if ((kind == 0u && ph < {hsync}u) || (kind == 2u && ph < {eq}u) || (kind == 3u && ph < {broad}u)) {{ return {sync}u; }}
  if (((e >> 16u) & 15u) == 0u && pos >= {bs}u && pos < {be}u) {{ return select({blo}u, {bhi}u, (phase + 6u) % 12u < 6u); }}
  let row = e & 0xffffu;
  if (row > 0u && pos >= {pic0}u && pos < {pic1}u) {{
    let idx = pix((row - 1u) * {pw}u + (pos - {pic0}u) / {dot}u);
    let lh = LT[LINES + idx];
    return select(lh & 255u, (lh >> 8u) & 255u, (phase + (idx & 15u)) % 12u < 6u);
  }}
  return {blank}u;
}}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = g.x;
  if (i >= {n}u) {{ return; }}
  let q = 3 * i32(i >> 1u);
  var w = 0u;
{body}  BITS[{hb}u + i] = w;
}}
"#,
        hsync = h("hsync")?,
        eq = h("eq")?,
        broad = half - h("serr")?,
        sync = h("sync")?,
        bs = h("bs")?,
        be = h("be")?,
        blo = h("blo")?,
        bhi = h("bhi")?,
        pic0 = h("pic0")?,
        pic1 = h("pic1")?,
        pw = h("pw")?,
        dot = h("dot")?,
        blank = h("blank")?,
        n = k.n,
        hb = k.hb,
    ))
}
