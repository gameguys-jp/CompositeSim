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

/// 画素の並び (`ref1_light.PixelLayout`)。画素は組 (行 r、列 j、先頭 A0 + SPL·r + DOT·j) にまとめ、組の中の画素 g の
/// コードは組の先頭から offs[g] サンプルの区間で出る。入力の番号は pb + ps·r + grp·j + g。組の中の位置 x = grp·j + g が
/// xm より前の画素は DAC が 0。基準は rect (行 [r0, r1)、位置 [x0, x1)) の中が灰色、外は黒 (δv = tv(コード) − tv(0))。
/// 応答の種類は 位相 · grp + g (位相は nph = 4 なら ((t + A8) mod 8) / 2、nph = 1 なら 0)。
/// Ref-1 の形 (`general` が偽: 1 組 1 画素、入力は組の並びそのもの、すべて灰色) は前と同じシェーダにする。
#[derive(Clone)]
pub struct Layout {
    pub grp: u32,
    pub nph: u32,
    pub lw: u32,
    pub lh: u32,
    pub pb: u32,
    pub ps: u32,
    pub xm: u32,
    pub rect: [u32; 4],
    pub offs: [u32; 4],
    pub general: bool,
}

impl Layout {
    pub fn load(bd: &Bundle, px: &Pixels) -> Res<Layout> {
        if !bd.has_scalar("ref1.GRP") {
            return Ok(Layout { grp: 1, nph: 4, lw: px.pw, lh: px.ph, pb: 0, ps: px.pw, xm: 0, rect: [0, px.ph, 0, px.pw], offs: [0; 4], general: false });
        }
        let u = |nm: &str| bd.uint(&format!("ref1.{nm}"));
        let o = bd.u32("ref1.OFFS")?;
        let lay = Layout {
            grp: u("GRP")?,
            nph: u("NPH")?,
            lw: u("LW")?,
            lh: u("LH")?,
            pb: u("PB")?,
            ps: u("PS")?,
            xm: u("XM")?,
            rect: [u("R0")?, u("R1")?, u("X0")?, u("X1")?],
            offs: if o.len() == 4 { [o[0], o[1], o[2], o[3]] } else { [u32::MAX; 4] },
            general: true,
        };
        let g = lay.grp;
        let last = lay.pb as u64 + lay.ps as u64 * (lay.lh.max(1) - 1) as u64 + (g * lay.lw.max(1) - 1) as u64;
        if g == 0 || g > 4 || !(lay.nph == 1 || lay.nph == 4) || lay.lw == 0 || lay.lh == 0 || last >= (px.pw * px.ph) as u64
            || lay.offs[0] != 0 || (1..g as usize).any(|i| lay.offs[i] <= lay.offs[i - 1]) || lay.rect[0] > lay.rect[1] || lay.rect[2] > lay.rect[3]
        {
            return Err("ref1 (軽い版): 画素の並びが想定外".into());
        }
        Ok(lay)
    }

    /// 組の中の位置 x の画素の基準が黒か (WGSL の式。r・x は i32)
    fn outside(&self) -> String {
        let [r0, r1, x0, x1] = self.rect;
        format!("(r < {r0}i || r >= {r1}i || x < {x0}i || x >= {x1}i)")
    }

    /// WGSL: 組 (r, j) の画素 g の δv (DAC が 0 の画素は 0、基準が黒の画素は tv(コード) − tv(0))。
    /// dv(p) (画素の番号 p → δv) と tv0 (tv(0) の vec3 の式) を使う。
    fn pdv_src(&self, tv0: &str) -> String {
        format!(
            r#"fn pdv(r: i32, j: i32, g: i32) -> vec3<f32> {{
  let x = {grp}i * j + g;
  if (x < {xm}i) {{ return vec3<f32>(0.0); }}
  var d = dv(u32({pb}i + {ps}i * r + x)).xyz;
  if {out} {{ d = d - {tv0}; }}
  return d;
}}
"#,
            grp = self.grp,
            xm = self.xm,
            pb = self.pb,
            ps = self.ps,
            out = self.outside()
        )
    }

    /// WGSL: 組の先頭 t の位相の種類 (i32)
    fn ph_expr(&self, t: &str, a8: u32) -> String {
        if self.nph == 4 {
            format!("i32(u32(({t} + {a8}i) & 7) >> 1u)")
        } else {
            "0".into()
        }
    }
}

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
    lay: Layout,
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
        let lay = Layout::load(bd, &pix_in)?;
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
            lay,
        };
        let (w, h) = (k.lay.lw, k.lay.lh);
        let nk = k.lay.nph * k.lay.grp; // 応答の種類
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
        if htv.len() != (4 * nk * k.le) as usize + ntv.div_ceil(4) * 4 || etv.len() != (3 * nk * k.l * k.c) as usize + ntv {
            return Err("ref1 (軽い版): 表の大きさが合いません".into());
        }
        let w0 = bd.f32("ref1.w0")?;
        if w0.len() != k.n as usize {
            return Err("ref1 (軽い版): W0 の長さ".into());
        }
        let clamp = if bd.has("ref3l.E") { Some(ClampL::load(gpu, bd, k.n, &pix_in, &k.lay)?) } else { None };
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
                      [(k.s * if k.lay.general { k.c.div_ceil(4) } else { 1 }).div_ceil(WG_E), 1, 1]);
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

/// 行 r の組で t_p ∈ [lo, hi] のもの (j の範囲) を探す WGSL の関数 (fdiv は床の除算)。
fn rows_src(k: &LConsts) -> String {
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
        dw = k.dot * (k.lay.lw - 1),
        h = k.lay.lh,
        wm1 = k.lay.lw - 1,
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
    let lay = &k.lay;
    // 組の画素の注入 (Ref-1 の形は前と同じ式)。組の並びでは 1 スレッド = チャンク s の列 c4..c4 + 3 (和は vec4):
    // 1 スレッドで全部の列を回すと、Adreno で Ref-1 の形 (画素の数あたり) の 10 倍あまり遅かった (組の中の画素の
    // ループを展開しても同じ)。Ref-1 の形は 1 スレッド 1 チャンクのほうが速い (4 列ずつにすると 1〜2 割遅い。PLAN §9)
    let (pdv, inner, head, tail) = if lay.general {
        (
            lay.pdv_src(&format!("vec3<f32>(ETV[TVO], ETV[TVO + {tvn}u], ETV[TVO + {tvn2}u])", tvn = k.tvn, tvn2 = 2 * k.tvn))
                // 列 b..b + 3 (最後の組の C 以降は次の行か δv の表を読むが、書かない)
                + "fn et4(b: u32) -> vec4<f32> { return vec4<f32>(ETV[b], ETV[b + 1u], ETV[b + 2u], ETV[b + 3u]); }\n",
            format!(
                "      let t = {a0}i + {spl}i * r + {dot}i * j;
      let ph = {ph};
      for (var g = 0; g < {grp}; g = g + 1) {{
        let d = pdv(r, j, g);
        let b = ((u32(ph * {grp} + g) * {l}u + u32(t - lo)) * 3u) * C + c4;
        acc = acc + et4(b) * d.x + et4(b + C) * d.y + et4(b + 2u * C) * d.z;
      }}
",
                a0 = k.a0,
                spl = k.spl,
                dot = k.dot,
                ph = lay.ph_expr("t", k.a8),
                grp = lay.grp,
                l = k.l
            ),
            format!(
                "  let gi = wid.x * {wge}u + lid.x;
  let s = gi / {ng}u;
  let c4 = (gi - s * {ng}u) * 4u;
  if (s >= {ns}u) {{ return; }}
  var acc = vec4<f32>(0.0);
",
                wge = WG_E,
                ng = k.c.div_ceil(4),
                ns = k.s
            ),
            "  for (var e = 0u; e < 4u; e = e + 1u) {
    if (c4 + e < C) { BS[s * C + c4 + e] = acc[e]; }
  }
"
            .to_string(),
        )
    } else {
        (
            String::new(),
            format!(
                "      let t = {a0}i + {spl}i * r + {dot}i * j;
      let d = dv(u32(r * {w}i + j));
      let ph = u32((t + {a8}i) & 7) >> 1u;
      let base = ((ph * {l}u + u32(t - lo)) * 3u) * C;
      for (var col = 0u; col < C; col = col + 1u) {{
        acc[col] = acc[col] + ETV[base + col] * d.x + ETV[base + C + col] * d.y + ETV[base + 2u * C + col] * d.z;
      }}
",
                a0 = k.a0,
                spl = k.spl,
                dot = k.dot,
                w = px.pw,
                a8 = k.a8,
                l = k.l
            ),
            format!(
                "  let s = wid.x * {wge}u + lid.x;
  if (s >= {ns}u) {{ return; }}
  var acc: array<f32, {c}>;
",
                wge = WG_E,
                ns = k.s,
                c = k.c
            ),
            "  for (var col = 0u; col < C; col = col + 1u) { BS[s * C + col] = acc[col]; }\n".to_string(),
        )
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
{pdv}@compute @workgroup_size({wge})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
{commit_s}{head}  let lo = i32(s * {l}u) - {lf}i + 1;
  let hi = lo + {l}i - 1;
  var r = row0(lo);
  for (var q = 0; q < 2; q = q + 1) {{
    let jr = jrange(r, lo, hi);
    for (var j = jr.x; j <= jr.y; j = j + 1) {{
{inner}    }}
    r = r + 1;
  }}
{tail}}}
"#,
        code = code_src(bb),
        rows = rows_src(k),
        c = k.c,
        tvo = 3 * k.lay.nph * k.lay.grp * k.l * k.c,
        tvn = k.tvn,
        tvn2 = 2 * k.tvn,
        mk = k.tvn - 1,
        bb2 = 2 * bb,
        wge = WG_E,
        l = k.l,
        lf = k.lf,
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
    let lay = &k.lay;
    // 窓の組の画素を DV に置く (Ref-1 の形は前と同じ式。組の並びでは 1 つの組が DV の grp 個)
    let (ndv, decl_pp, set_pp, pdv, fill, widen) = if lay.general {
        let g = lay.grp;
        (
            np * g,
            "var<workgroup> PR: array<i32, 2>;\nvar<workgroup> PJ: array<i32, 2>;".to_string(),
            "      PR[q] = r;\n      PJ[q] = jr.x;\n".to_string(),
            lay.pdv_src(&format!("vec3<f32>(tv(0u), tv({}u), tv({}u))", k.tvn, 2 * k.tvn)),
            // 回数はスレッドによらない (バリアの前のループ)
            format!(
                "  for (var q = 0; q < 2; q = q + 1) {{
    let cnt = PN[q] * {g};
    for (var it = 0; it < {nit}; it = it + 1) {{
      let e = ii + it * {wg}i;
      if (e < cnt) {{
        let jj = e / {g};
        let gg = e - jj * {g};
        let t = PT[q] + {dot}i * jj;
        let ph = {ph};
        DV[u32(PO[q] * {g} + e)] = Px(pdv(PR[q], PJ[q] + jj, gg), (ph * {g} + gg) * {le}i - t);
      }}
    }}
  }}
",
                nit = (np * g).div_ceil(wg),
                ph = lay.ph_expr("t", k.a8)
            ),
            // (空の窓 (ma = 2^30) は広げない。掛けると i32 があふれる)
            format!("  if (ma <= mb) {{\n    ma = ma * {g};\n    mb = mb * {g} + {g} - 1;\n  }}\n"),
        )
    } else {
        (
            np,
            "var<workgroup> PP: array<u32, 2>;".to_string(),
            format!("      PP[q] = u32(max(r * {w}i + jr.x, 0));\n", w = px.pw),
            String::new(),
            format!(
                "  for (var q = 0; q < 2; q = q + 1) {{
    if (ii < PN[q]) {{
      let t = PT[q] + {dot}i * ii;
      let ph = i32(u32((t + {a8}i) & 7) >> 1u);
      DV[u32(PO[q] + ii)] = Px(dv(PP[q] + u32(ii)).xyz, ph * {le}i - t);
    }}
  }}
",
                a8 = k.a8
            ),
            String::new(),
        )
    };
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
var<workgroup> DV: array<Px, {ndv}>;
// 行の部分 (2 つまで): 最初の画素の t_p、数、DV の位置
var<workgroup> PT: array<i32, 2>;
var<workgroup> PN: array<i32, 2>;
var<workgroup> PO: array<i32, 2>;
{decl_pp}
const C: u32 = {c}u;
const TVO: u32 = {tvo}u;
fn tv(t: u32) -> f32 {{ return HTV[TVO + (t >> 2u)][t & 3u]; }}
fn dv(p: u32) -> vec4<f32> {{
  let c = code(p);
  return vec4<f32>(tv(c & {mk}u), tv({tvn}u + ((c >> {bb}u) & {mk}u)), tv({tvn2}u + ((c >> {bb2}u) & {mk}u)), 0.0);
}}
{pdv}@compute @workgroup_size({wg})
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
{set_pp}      o = o + PN[q];
      r = r + 1;
    }}
  }}
  workgroupBarrier();
  let ii = i32(li);
{fill}  workgroupBarrier();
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
{widen}  var acc = W0[i];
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
        rows = rows_src(k),
        c = k.c,
        tvo = k.lay.nph * k.lay.grp * k.le,
        tvn = k.tvn,
        tvn2 = 2 * k.tvn,
        mk = k.tvn - 1,
        bb2 = 2 * bb,
        a0 = k.a0,
        spl = k.spl,
        dot = k.dot,
        n = k.n,
        l = k.l,
    )
}
