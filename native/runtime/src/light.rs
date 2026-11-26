//! Ref-1 の軽い版 (モード L、`compositesim/circuit/ref1_light.py`、PLAN §4.3): 低性能な GPU 向けの生成側。
//!
//! 灰色の絵の周期定常の出力 W0 (非線形の鎖そのもの) に、画素の偏差 δv の線形の応答を足す:
//! y[i] = W0[i] + Σ_p h_{φ_p}[i − t_p] · δv_p (速い部分、FIR) + C_s x_s[i] (遅いモード、漸化式のブロック `lt`)。
//! - `ref1l.fir` (1 起動): ワークグループの 256 サンプルに効く画素 (t_p ∈ (i0 − LF, i0 + 256)) を 1 回だけ読んで δv に
//!   直し (ワークグループのメモリ)、各サンプルが窓の画素の応答を足す。遅いモードへの注入 G_φ δv を t_p + LF − 1 の行に書く。
//! - `lt`: 入力の行 [W0 + FIR, 注入 (DS)]、x_{k+1} = A x_k + 注入、y = C x + (W0 + FIR)。フレームをまたぐ状態も持つ。
//!
//! 画素の受け口 (`Pixels`、形式・パレット) は Ref-1 と同じ。画素の t_p (応答の起点) = s0 − k0 + SPL·r + DOT·j、
//! 種類 φ = ((A8 + t_p) mod 8) / 2 (A8 = (a0 + k0) mod 8: 画素の先頭の絶対サンプル番号の位相)。

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res};
use crate::linear::LinearBlock;
use crate::ref1::{code_src, Pixels};

/// FIR のカーネルのワークグループのサンプル数
const WG: u32 = 256;

struct LConsts {
    n: u32,
    lf: u32,
    ds: u32,
    a0: i32,
    spl: u32,
    dot: u32,
    a8: u32,
    tvn: u32,
}

pub struct Ref1Light {
    pub n: u32,
    k: LConsts,
    pub pix_in: Pixels,
    w0: wgpu::Buffer,
    ht: wgpu::Buffer,
    gt: wgpu::Buffer,
    u: wgpu::Buffer,
    lt: LinearBlock,
    pub y: wgpu::Buffer,
}

impl Ref1Light {
    pub fn load(gpu: &Gpu, bd: &Bundle) -> Res<Ref1Light> {
        let u = |nm: &str| bd.uint(&format!("ref1.{nm}"));
        let pix_in = Pixels::load(gpu, bd)?;
        let k = LConsts {
            n: u("n")?,
            lf: u("LF")?,
            ds: u("DS")?,
            a0: bd.int("ref1.A0")? as i32,
            spl: u("SPL")?,
            dot: u("DOT")?,
            a8: u("A8")?,
            tvn: 1u32 << pix_in.dac_bits,
        };
        let (w, h) = (pix_in.pw, pix_in.ph);
        let last = k.a0 as i64 + (k.spl * (h - 1) + k.dot * (w - 1)) as i64;
        // 1 つのワークグループの窓 (t_p ∈ (i0 − LF, i0 + WG)) にかかる行は 2 つまで。応答はフレームの中に収まる
        if k.lf == 0 || k.ds == 0 || k.ds > 8 || k.dot == 0 || k.a8 >= 8 || (h > 1 && k.lf + WG + k.dot * (w - 1) > 2 * k.spl)
            || k.a0 < 0 || last + k.lf as i64 > k.n as i64
        {
            return Err("ref1 (軽い版): 想定していない次元".into());
        }
        let lt = LinearBlock::load(gpu, bd, "lt")?;
        if lt.n() != k.n || lt.p != 1 || lt.n_sig != 1 + k.ds || lt.h != 0 {
            return Err("ref1 (軽い版): 遅いモードのブロックの次元が合いません".into());
        }
        let ht = bd.f32("ref1.HT")?;
        let gt = bd.f32("ref1.GT")?;
        if ht.len() != (16 * k.lf) as usize || gt.len() != (12 * k.ds + 3 * k.tvn) as usize {
            return Err("ref1 (軽い版): 表の大きさが合いません".into());
        }
        let w0 = bd.f32("ref1.w0")?;
        if w0.len() != k.n as usize {
            return Err("ref1 (軽い版): W0 の長さ".into());
        }
        Ok(Ref1Light {
            n: k.n,
            w0: gpu.upload("w0", &w0),
            ht: gpu.upload("ht", &ht),
            gt: gpu.upload("gt", &gt),
            u: gpu.storage("lt_in", 4 * (k.n * (1 + k.ds)) as u64),
            y: gpu.storage("y", 4 * k.n as u64),
            lt,
            pix_in,
            k,
        })
    }

    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines) -> Res<Program> {
        let mut prog = Program::default();
        let p = pipes.get(gpu, "ref1l.fir", &fir_src(&self.k, &self.pix_in))?;
        prog.dispatch(gpu, "ref1l.fir", &p, &[&self.pix_in.raw, &self.pix_in.pal, &self.pix_in.fmt, &self.w0, &self.ht, &self.gt, &self.u],
                      [self.k.n.div_ceil(WG), 1, 1]);
        prog.append(self.lt.program(gpu, pipes, &self.u, 0, &self.y, 0, None)?);
        Ok(prog)
    }
}

/// 速い部分 (FIR) と遅いモードへの注入。GT = [G (種類 4 · チャンネル 3 · DS)、TV (チャンネル 3 · 2^B)]。
fn fir_src(k: &LConsts, px: &Pixels) -> String {
    let (lf, ds, dot, nw) = (k.lf, k.ds, k.dot, 1 + k.ds);
    let bb = px.dac_bits;
    let np = (lf + WG - 1) / dot + 2;
    let mut inj = String::new();
    for m in 0..ds {
        inj += &format!(
            "        UO[o + {}u] = dot(vec3<f32>(GT[gb + {m}u], GT[gb + {}u], GT[gb + {}u]), d.xyz);\n",
            1 + m,
            ds + m,
            2 * ds + m
        );
    }
    let mut zero = String::new();
    for m in 0..ds {
        zero += &format!("  UO[o + {}u] = 0.0;\n", 1 + m);
    }
    format!(
        r#"@group(0) @binding(0) var<storage, read> RAW: array<u32>;
@group(0) @binding(1) var<storage, read> PAL: array<u32>;
@group(0) @binding(2) var<storage, read> PF: array<u32>;
@group(0) @binding(3) var<storage, read> W0: array<f32>;
@group(0) @binding(4) var<storage, read> HT: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> GT: array<f32>;
@group(0) @binding(6) var<storage, read_write> U: array<f32>;
{code}
var<workgroup> DV: array<vec4<f32>, {np}>;
var<workgroup> UO: array<f32, {uo}>;
// 行の部分 (2 つまで): 最初の画素の t_p、数、DV の位置
var<workgroup> PT: array<i32, 2>;
var<workgroup> PC: array<i32, 2>;
var<workgroup> PO: array<i32, 2>;
var<workgroup> PP: array<u32, 2>;
const TVO: u32 = {tvo}u;
fn dv(p: u32) -> vec4<f32> {{
  let c = code(p);
  return vec4<f32>(GT[TVO + (c & {mk}u)], GT[TVO + {tvn}u + ((c >> {bb}u) & {mk}u)], GT[TVO + {tvn2}u + ((c >> {bb2}u) & {mk}u)], 0.0);
}}
fn fdiv(a: i32, b: i32) -> i32 {{ return select(a / b, -((-a + b - 1) / b), a < 0); }}
@compute @workgroup_size({wg})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
  let i0 = i32(wid.x * {wg}u);
  // 窓の t_p ∈ [i0 − LF + 1, i0 + WG − 1] にかかる行 (t_p = A0 + SPL r + DOT j)
  if (li == 0u) {{
    var r = max(fdiv(i0 - {lf}i + 1 - {a0}i - {dw}i + {spl}i - 1, {spl}i), 0);
    var o = 0;
    for (var q = 0; q < 2; q = q + 1) {{
      PC[q] = 0;
      PT[q] = 0;
      PO[q] = o;
      PP[q] = 0u;
      if (r < {h}i) {{
        let b = {a0}i + {spl}i * r;
        let jl = max(fdiv(i0 - {lf}i + 1 - b + {dot}i - 1, {dot}i), 0);
        let jh = min(fdiv(i0 + {wg}i - 1 - b, {dot}i), {wm1}i);
        if (jh >= jl) {{
          PT[q] = b + {dot}i * jl;
          PC[q] = jh - jl + 1;
          PO[q] = o;
          PP[q] = u32(r * {w}i + jl);
          o = o + PC[q];
        }}
      }}
      r = r + 1;
    }}
  }}
  workgroupBarrier();
  let ii = i32(li);
  for (var q = 0; q < 2; q = q + 1) {{
    if (ii < PC[q]) {{
      DV[u32(PO[q] + ii)] = dv(PP[q] + u32(ii));
    }}
  }}
  workgroupBarrier();
  let i = i0 + ii;
  let o = li * {nw}u;
{zero}  var acc = 0.0;
  if (i < {n}i) {{ acc = W0[i]; }}
  for (var q = 0; q < 2; q = q + 1) {{
    let tb = PT[q];
    let cnt = PC[q];
    if (cnt > 0 && i >= tb && i < {n}i) {{
      let ml = max(fdiv(i - {lf}i + 1 - tb + {dot}i - 1, {dot}i), 0);
      let mh = min((i - tb) / {dot}i, cnt - 1);
      for (var m = ml; m <= mh; m = m + 1) {{
        let t = tb + {dot}i * m;
        let ph = u32((t + {a8}i) & 7) >> 1u;
        acc = acc + dot(HT[ph * {lf}u + u32(i - t)], DV[u32(PO[q] + m)]);
      }}
      // 遅いモードへの注入: t_p = i + 1 − LF の画素
      let tj = i + 1 - {lf}i - tb;
      if (tj >= 0 && tj % {dot}i == 0 && tj / {dot}i < cnt) {{
        let m = tj / {dot}i;
        let d = DV[u32(PO[q] + m)];
        let ph = u32((tb + tj + {a8}i) & 7) >> 1u;
        let gb = ph * {g3}u;
{inj}      }}
    }}
  }}
  UO[o] = acc;
  workgroupBarrier();
  // 行 i0..i0+WG の NW 語は U の中で続いている: まとめて書く
  let base = u32(i0) * {nw}u;
  for (var c = 0u; c < {nw}u; c = c + 1u) {{
    let e = li + c * {wg}u;
    if (base + e < {n}u * {nw}u) {{ U[base + e] = UO[e]; }}
  }}
}}
"#,
        code = code_src(bb),
        tvo = 12 * ds,
        tvn = k.tvn,
        tvn2 = 2 * k.tvn,
        mk = k.tvn - 1,
        bb2 = 2 * bb,
        wg = WG,
        a0 = k.a0,
        spl = k.spl,
        a8 = k.a8,
        n = k.n,
        dw = dot * (px.pw - 1),
        h = px.ph,
        w = px.pw,
        wm1 = px.pw - 1,
        g3 = 3 * ds,
        uo = WG * nw,
    )
}
