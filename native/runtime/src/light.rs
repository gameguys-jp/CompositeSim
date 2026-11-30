//! Ref-1 の軽い版 (モード L、`compositesim/circuit/ref1_light.py`、PLAN §4.3): 低性能な GPU 向けの生成側。
//!
//! 灰色の絵の周期定常の出力 W0 (非線形の鎖そのもの) に、画素の偏差 δv の線形の応答を足す:
//! y[i] = W0[i] + Σ_p h_{φ_p}[i − t_p] · δv_p (速い部分、FIR) + C x[i] (遅いモード、x_{k+1} = A x_k + 注入)。
//! 画素 p は行 r_p = t_p + LF − 1 で遅いモードに G_{φ_p} δv_p を注入する。遅いモードはチャンク (長さ L) に分け、
//! 線形ブロック `lt` の繰り上がり (`LinearBlock::program_scan`) でチャンクの先頭の状態 w[s] (列の座標) を作る:
//! - `ref1l.ends` (1 スレッド = 1 チャンク): チャンクの中の注入だけによる終端の値 b[s] = x_end X0 = Σ δv · ET[φ, q]。
//!   最初のフレームでなければ、ワークグループ 0 が前のフレームの w[S] から次の z0 = w[S] · MM を書く (scan_fix より前)。
//! - `lt.tile_scan`・`lt.scan_fix`: w[s]。
//! - `ref1l.out` (1 スレッド = 1 サンプル、ワークグループはチャンクの倍数): 窓の画素 (t_p ∈ [sL − LF + 1, i]) の応答
//!   HT[φ, i − t_p] (k < LF は速い部分、k ≥ LF は同じチャンクの中で注入した分の C A^{k−LF} G) と、自由応答 w[s] · Pc[j]。
//!   書くのは y だけ (DRAM の読み書きは W0 と y の 1 語ずつ)。
//!
//! 画素の受け口 (`Pixels`、形式・パレット) は Ref-1 と同じ。画素の t_p (応答の起点) = A0 + SPL·r + DOT·j、
//! 種類 φ = ((A8 + t_p) mod 8) / 2 (A8 = (a0 + k0) mod 8: 画素の先頭の絶対サンプル番号の位相)。
//! シェーダの束縛は 8 つまで (携帯機の GPU の下限): δv の表 TV は HTV・ETV の後ろにつなぐ。
//!
//! Ref-3 の軽い版 (バンドルの `ref3l.*`) は、出力を書いた後に結合コンデンサの電圧の偏差 δV の分を足す (`ref3l.rs`)。

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res};
use crate::linear::LinearBlock;
use crate::ref1::{code_src, Pixels};
use crate::ref3l::ClampL;

/// ends のワークグループのスレッド数
const WG_E: u32 = 64;

struct LConsts {
    n: u32,
    lf: u32,
    le: u32,
    a0: i32,
    spl: u32,
    dot: u32,
    a8: u32,
    tvn: u32,
    /// 遅いモードのチャンク長、チャンクの数、列の数 (`lt`)
    l: u32,
    s: u32,
    c: u32,
    /// out のワークグループのサンプル数 (L の倍数)
    wg: u32,
}

pub struct Ref1Light {
    pub n: u32,
    k: LConsts,
    pub pix_in: Pixels,
    w0: wgpu::Buffer,
    htv: wgpu::Buffer,
    etv: wgpu::Buffer,
    bs: wgpu::Buffer,
    lt: LinearBlock,
    /// Ref-3 の軽い版の δV の分
    clamp: Option<ClampL>,
    pub y: wgpu::Buffer,
}

impl Ref1Light {
    pub fn load(gpu: &Gpu, bd: &Bundle) -> Res<Ref1Light> {
        let u = |nm: &str| bd.uint(&format!("ref1.{nm}"));
        if u("light")? != 2 {
            return Err("ref1 (軽い版): バンドルの版が違います (書き出し直してください)".into());
        }
        let pix_in = Pixels::load(gpu, bd)?;
        let lt = LinearBlock::load(gpu, bd, "lt")?;
        let ds = u("DS")?;
        let k = LConsts {
            n: u("n")?,
            lf: u("LF")?,
            le: u("LE")?,
            a0: bd.int("ref1.A0")? as i32,
            spl: u("SPL")?,
            dot: u("DOT")?,
            a8: u("A8")?,
            tvn: 1u32 << pix_in.dac_bits,
            l: lt.l,
            s: lt.s,
            c: lt.c,
            wg: lt.l * (256 / lt.l.max(1)),
        };
        let (w, h) = (pix_in.pw, pix_in.ph);
        let last = k.a0 as i64 + (k.spl * (h - 1) + k.dot * (w - 1)) as i64;
        // 1 つのワークグループの窓 (t_p ∈ [i0 − LF + 1, i0 + WG)) にかかる行は 2 つまで。注入はフレームの中
        if k.lf == 0 || k.dot == 0 || k.a8 >= 8 || k.l == 0 || k.l > 256 || k.le != k.lf + k.l - 1 || k.c == 0 || k.c > 64
            || (h > 1 && k.lf + k.wg + k.dot * (w - 1) > 2 * k.spl) || (h > 1 && k.l + k.dot * (w - 1) > 2 * k.spl)
            || k.a0 < 0 || last + k.lf as i64 > k.n as i64
        {
            return Err("ref1 (軽い版): 想定していない次元".into());
        }
        if lt.n() != k.n || k.s * k.l != k.n || lt.p != 1 || lt.n_sig != 1 + ds || lt.h != 0 {
            return Err("ref1 (軽い版): 遅いモードのブロックの次元が合いません".into());
        }
        let htv = bd.f32("ref1.HTV")?;
        let etv = bd.f32("ref1.ETV")?;
        let ntv = (3 * k.tvn) as usize;
        if htv.len() != (16 * k.le) as usize + ntv.div_ceil(4) * 4 || etv.len() != (12 * k.l * k.c) as usize + ntv {
            return Err("ref1 (軽い版): 表の大きさが合いません".into());
        }
        let w0 = bd.f32("ref1.w0")?;
        if w0.len() != k.n as usize {
            return Err("ref1 (軽い版): W0 の長さ".into());
        }
        let clamp = if bd.has("ref3l.E") { Some(ClampL::load(gpu, bd, k.n, &pix_in)?) } else { None };
        Ok(Ref1Light {
            clamp,
            n: k.n,
            w0: gpu.upload("w0", &w0),
            htv: gpu.upload("htv", &htv),
            etv: gpu.upload("etv", &etv),
            bs: gpu.storage("lt_b", 4 * (k.s * k.c) as u64),
            y: gpu.storage("y", 4 * k.n as u64),
            lt,
            pix_in,
            k,
        })
    }

    /// 1 フレームの操作の並び。first: 最初のフレーム (z0 はバンドルの初期状態のまま)。
    /// dst: 出力を書くバッファと先頭の位置 (語。鎖では伝送路・受像機の入力に直接書いて写しをなくす)。None なら `y`。
    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, first: bool, dst: Option<(&wgpu::Buffer, u32)>) -> Res<Program> {
        let (k, px) = (&self.k, &self.pix_in);
        let mut prog = Program::default();
        let nm = if first { "ref1l.ends0" } else { "ref1l.ends" };
        let pe = pipes.get(gpu, nm, &ends_src(k, px, !first))?;
        prog.dispatch(gpu, "ref1l.ends", &pe, &[&px.raw, &px.pal, &px.fmt, &self.etv, &self.bs, &self.lt.w, self.lt.mm(), &self.lt.z0],
                      [k.s.div_ceil(WG_E), 1, 1]);
        prog.append(self.lt.program_scan(gpu, pipes, &self.bs, false)?);
        let (yb, off) = dst.unwrap_or((&self.y, 0));
        let po = pipes.get(gpu, &format!("ref1l.out@{off}"), &out_src(k, px, off))?;
        prog.dispatch(gpu, "ref1l.out", &po, &[&px.raw, &px.pal, &px.fmt, &self.w0, &self.htv, &self.lt.w, self.lt.pc(), yb],
                      [k.n.div_ceil(k.wg), 1, 1]);
        if let Some(cl) = &self.clamp {
            prog.append(cl.program(gpu, pipes, px, yb, off)?);
        }
        Ok(prog)
    }
}

/// 行 r の画素で t_p ∈ [lo, hi] のもの (j の範囲) を探す WGSL の関数 (fdiv は床の除算)。
fn rows_src(k: &LConsts, px: &Pixels) -> String {
    format!(
        r#"fn fdiv(a: i32, b: i32) -> i32 {{ return select(a / b, -((-a + b - 1) / b), a < 0); }}
// 窓 t_p ∈ [lo, hi] にかかる最初の行 (最後の画素 A0 + SPL r + DW ≥ lo)
fn row0(lo: i32) -> i32 {{ return max(fdiv(lo - {a0}i - {dw}i + {spl}i - 1, {spl}i), 0); }}
// 行 r の窓の画素 j の範囲 (jl, jh)。jh < jl なら空
fn jrange(r: i32, lo: i32, hi: i32) -> vec2<i32> {{
  if (r >= {h}i) {{ return vec2<i32>(1, 0); }}
  let b = {a0}i + {spl}i * r;
  return vec2<i32>(max(fdiv(lo - b + {dot}i - 1, {dot}i), 0), min(fdiv(hi - b, {dot}i), {wm1}i));
}}
"#,
        a0 = k.a0,
        spl = k.spl,
        dot = k.dot,
        dw = k.dot * (px.pw - 1),
        h = px.ph,
        wm1 = px.pw - 1,
    )
}

/// チャンクの終端の値 b[s] = Σ_p δv_p · ET[φ_p, r_p − sL] (チャンクの中で注入する画素: r_p ∈ [sL, sL + L))。
/// commit: ワークグループ 0 が前のフレームの w[S] から z0 = w[S] · MM を書く。
fn ends_src(k: &LConsts, px: &Pixels, commit: bool) -> String {
    let bb = px.dac_bits;
    let commit_s = if commit {
        format!(
            "  if (wid.x == 0u) {{\n    for (var col = lid.x; col < C; col = col + {WG_E}u) {{\n      var a = 0.0;\n      for (var i = 0u; i < C; i = i + 1u) {{ a = fma(WST[{s}u * C + i], MM[i * C + col], a); }}\n      Z0[col] = a;\n    }}\n  }}\n",
            s = k.s
        )
    } else {
        "  _ = &WST;\n  _ = &MM;\n  _ = &Z0;\n".into()
    };
    format!(
        r#"@group(0) @binding(0) var<storage, read> RAW: array<u32>;
@group(0) @binding(1) var<storage, read> PAL: array<u32>;
@group(0) @binding(2) var<storage, read> PF: array<u32>;
@group(0) @binding(3) var<storage, read> ETV: array<f32>;
@group(0) @binding(4) var<storage, read_write> BS: array<f32>;
@group(0) @binding(5) var<storage, read> WST: array<f32>;
@group(0) @binding(6) var<storage, read> MM: array<f32>;
@group(0) @binding(7) var<storage, read_write> Z0: array<f32>;
{code}
{rows}
const C: u32 = {c}u;
const TVO: u32 = {tvo}u;
fn dv(p: u32) -> vec3<f32> {{
  let c = code(p);
  return vec3<f32>(ETV[TVO + (c & {mk}u)], ETV[TVO + {tvn}u + ((c >> {bb}u) & {mk}u)], ETV[TVO + {tvn2}u + ((c >> {bb2}u) & {mk}u)]);
}}
@compute @workgroup_size({wge})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
{commit_s}  let s = wid.x * {wge}u + lid.x;
  if (s >= {ns}u) {{ return; }}
  var acc: array<f32, {c}>;
  let lo = i32(s * {l}u) - {lf}i + 1;
  let hi = lo + {l}i - 1;
  var r = row0(lo);
  for (var q = 0; q < 2; q = q + 1) {{
    let jr = jrange(r, lo, hi);
    for (var j = jr.x; j <= jr.y; j = j + 1) {{
      let t = {a0}i + {spl}i * r + {dot}i * j;
      let d = dv(u32(r * {w}i + j));
      let ph = u32((t + {a8}i) & 7) >> 1u;
      let base = ((ph * {l}u + u32(t - lo)) * 3u) * C;
      for (var col = 0u; col < C; col = col + 1u) {{
        acc[col] = acc[col] + ETV[base + col] * d.x + ETV[base + C + col] * d.y + ETV[base + 2u * C + col] * d.z;
      }}
    }}
    r = r + 1;
  }}
  for (var col = 0u; col < C; col = col + 1u) {{ BS[s * C + col] = acc[col]; }}
}}
"#,
        code = code_src(bb),
        rows = rows_src(k, px),
        c = k.c,
        tvo = 12 * k.l * k.c,
        tvn = k.tvn,
        tvn2 = 2 * k.tvn,
        mk = k.tvn - 1,
        bb2 = 2 * bb,
        wge = WG_E,
        ns = k.s,
        l = k.l,
        lf = k.lf,
        a0 = k.a0,
        spl = k.spl,
        dot = k.dot,
        a8 = k.a8,
        w = px.pw,
    )
}

/// 出力: y[i] = W0[i] + Σ_{t_p ∈ [sL − LF + 1, i]} HT[φ_p, i − t_p] · δv_p + w[s] · Pc[j] (s = i / L、j = i mod L)。
/// ワークグループ (L の倍数のサンプル) の窓の画素を 1 回だけ読んで δv にする (ワークグループのメモリ)。
/// 応答の表 HT はバッファから直接読む (ワークグループのメモリに写すと、Adreno で 2.7 倍遅かった。RTX 3090 Ti でも 1 割遅い。
/// PLAN §9)。off: Y の先頭の位置 (語)。
fn out_src(k: &LConsts, px: &Pixels, off: u32) -> String {
    let (lf, le, dot, wg) = (k.lf, k.le, k.dot, k.wg);
    let bb = px.dac_bits;
    let np = (lf + wg - 1) / dot + 2;
    format!(
        r#"@group(0) @binding(0) var<storage, read> RAW: array<u32>;
@group(0) @binding(1) var<storage, read> PAL: array<u32>;
@group(0) @binding(2) var<storage, read> PF: array<u32>;
@group(0) @binding(3) var<storage, read> W0: array<f32>;
@group(0) @binding(4) var<storage, read> HTV: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> WST: array<f32>;
@group(0) @binding(6) var<storage, read> PCT: array<f32>;
@group(0) @binding(7) var<storage, read_write> Y: array<f32>;
{code}
{rows}
// 窓の画素: δv と表の起点 φ·LE − t_p (サンプル i の項は HT[i + 起点])
struct Px {{ d: vec3<f32>, base: i32 }}
var<workgroup> DV: array<Px, {np}>;
// 行の部分 (2 つまで): 最初の画素の t_p、数、DV の位置
var<workgroup> PT: array<i32, 2>;
var<workgroup> PN: array<i32, 2>;
var<workgroup> PO: array<i32, 2>;
var<workgroup> PP: array<u32, 2>;
const C: u32 = {c}u;
const TVO: u32 = {tvo}u;
fn tv(t: u32) -> f32 {{ return HTV[TVO + (t >> 2u)][t & 3u]; }}
fn dv(p: u32) -> vec4<f32> {{
  let c = code(p);
  return vec4<f32>(tv(c & {mk}u), tv({tvn}u + ((c >> {bb}u) & {mk}u)), tv({tvn2}u + ((c >> {bb2}u) & {mk}u)), 0.0);
}}
@compute @workgroup_size({wg})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
  let i0 = i32(wid.x * {wg}u);
  if (li == 0u) {{
    let lo = i0 - {lf}i + 1;
    let hi = i0 + {wg}i - 1;
    var r = row0(lo);
    var o = 0;
    for (var q = 0; q < 2; q = q + 1) {{
      let jr = jrange(r, lo, hi);
      PN[q] = max(jr.y - jr.x + 1, 0);
      PT[q] = {a0}i + {spl}i * r + {dot}i * jr.x;
      PO[q] = o;
      PP[q] = u32(max(r * {w}i + jr.x, 0));
      o = o + PN[q];
      r = r + 1;
    }}
  }}
  workgroupBarrier();
  let ii = i32(li);
  for (var q = 0; q < 2; q = q + 1) {{
    if (ii < PN[q]) {{
      let t = PT[q] + {dot}i * ii;
      let ph = i32(u32((t + {a8}i) & 7) >> 1u);
      DV[u32(PO[q] + ii)] = Px(dv(PP[q] + u32(ii)).xyz, ph * {le}i - t);
    }}
  }}
  workgroupBarrier();
  let i = i0 + ii;
  if (i >= {n}i) {{ return; }}
  let s = u32(i) / {l}u;
  let j = u32(i) % {l}u;
  let lo = i32(s * {l}u) - {lf}i + 1;
  // 窓の画素 (t_p ∈ [lo, i]) は DV の中で続いている: [ma, mb]
  var ma = 1 << 30;
  var mb = -1;
  for (var q = 0; q < 2; q = q + 1) {{
    let tb = PT[q];
    let cnt = PN[q];
    if (cnt > 0 && i >= tb) {{
      let ml = max(fdiv(lo - tb + {dot}i - 1, {dot}i), 0);
      let mh = min((i - tb) / {dot}i, cnt - 1);
      if (ml <= mh) {{
        ma = min(ma, PO[q] + ml);
        mb = max(mb, PO[q] + mh);
      }}
    }}
  }}
  var acc = W0[i];
  var acc2 = 0.0;
  var m = ma;
  for (; m + 1 <= mb; m = m + 2) {{
    let d0 = DV[u32(m)];
    let d1 = DV[u32(m + 1)];
    acc = acc + dot(HTV[u32(i + d0.base)].xyz, d0.d);
    acc2 = acc2 + dot(HTV[u32(i + d1.base)].xyz, d1.d);
  }}
  if (m <= mb) {{
    let d0 = DV[u32(m)];
    acc = acc + dot(HTV[u32(i + d0.base)].xyz, d0.d);
  }}
  acc = acc + acc2;
  // 自由応答 (チャンクの先頭の状態 w[s])
  for (var col = 0u; col < C; col = col + 1u) {{
    acc = fma(WST[s * C + col], PCT[col * {l}u + j], acc);
  }}
  Y[{off}u + u32(i)] = acc;
}}
"#,
        code = code_src(bb),
        rows = rows_src(k, px),
        c = k.c,
        tvo = 4 * k.le,
        tvn = k.tvn,
        tvn2 = 2 * k.tvn,
        mk = k.tvn - 1,
        bb2 = 2 * bb,
        a0 = k.a0,
        spl = k.spl,
        dot = k.dot,
        a8 = k.a8,
        n = k.n,
        l = k.l,
        w = px.pw,
    )
}
