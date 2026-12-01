//! Ref-3 (エンコーダ IC 型) の生成側の追加分 (`compositesim/runtime/ref3_rt.py` の `Ref3Split`、`export.export_ref3`)。
//!
//! Ref-1 の鎖 (`ref1.rs`) に、RGB の入力の結合コンデンサとクランプ (CL) と、その出力 V_x を a の出力に足す線形ブロック x
//! を足す。変調器の表が U と V の 2 組になるのは `ref1.rs` の側 (`Consts::uv`)。
//!
//! クランプ: チャンネルごとに V_{k+1} = (1 − E_p) V_k + R_k。パターン p (0 外、1 中、2 入り、3 出) は語の bf・bfr・bff、
//! R_k は遅れ 0..2 の語の DAC のコードのビットの線形結合 (係数はパターンごと、3 チャンネルで同じ)。写像 (E, R) の合成
//! (先に a、後に b) は E = E_a + E_b − E_a E_b、R = R_a (1 − E_b) + R_b。
//! 1. ビットのカーネル (`ref1.bits` に融合): 256 サンプルのワークグループの中の合成 → CA[チャンク]
//! 2. `ref3.cl2` (1 ワークグループ): CA を処理の先頭の V_x (VC) から走査し、チャンクの先頭の V_x (VS) と次の処理の VC を書く
//! 3. `ref3.cl3` (チャンクごと): 写像を作り直してワークグループの中で走査し、V_x[K + i + 1] を VXB の行 HV + i に書く
//!    (チャンクの終わりの値は 2 の次のチャンクの先頭とビット単位で同じ式)。
//!    モード C (`Ref3Split.x_reduced`) は行 HV + i に ΔV = V_x[K + i + 1] − V_x[K + i] を書き (前の値は 1 つ前のスレッドと
//!    同じ式、ワークグループの先頭は VS)、ΔV の面の後ろのチャンクの先頭の面 (S × 3、チャンク s が V_x[K + s·L]) に
//!    x のチャンク (長さ L) の先頭の V_x を書く。V_x の分 G(1) V_k はチャンクの先頭の V から gemm_y の累積の初期値で足し
//!    (`linear::DirEpi`)、チャンクの中の変化はテプリッツに畳んである (`export.linear_block(cum=…)`)。

use std::fmt::Write as _;

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res};
use crate::linear::{copy_within, LinearBlock};
use crate::ref1::lit;

/// クランプの走査のワークグループの大きさ (ビットのカーネルと同じ)
pub const CL_WG: u32 = 256;

pub struct Clamp {
    /// V_x の列の履歴の行数
    pub hv: u32,
    n: u32,
    nc: u32,
    hb: u32,
    src_map: String,
    /// 相で変わるクランプの係数の表 (`map_src_phased`。None なら係数はシェーダに焼き込む)
    clc: Option<wgpu::Buffer>,
    /// 線形ブロック x (V_x → a の出力に足す)
    pub x: LinearBlock,
    /// モード C (x の入力は ΔV で、チャンクの先頭の V_x を直達で足す)
    dc: bool,
    /// チャンクの写像の合成 (vec4: E, R0, R1, R2)
    pub ca: wgpu::Buffer,
    /// チャンクの先頭の V_x (vec4)
    vs: wgpu::Buffer,
    /// 処理の先頭の V_x (vec4)。cl2 が次の処理の分に書き換える
    vc: wgpu::Buffer,
    /// V_x の列 ((HV + n) × 3、行 HV + i が V_x[K + i + 1])。モード C は ΔV と、後ろにチャンクの先頭の V_x の面 (S × 3)
    pub vxb: wgpu::Buffer,
}

impl Clamp {
    /// hb: ビットの列の履歴の行数、dac_bits・pix_shift: 画素のビット (`ref1.*`)。
    pub fn load(gpu: &Gpu, bd: &Bundle, n: u32, hb: u32, dac_bits: u32, pix_shift: u32) -> Res<Clamp> {
        let u = |nm: &str| bd.uint(&format!("ref3.{nm}"));
        let f = |nm: &str| bd.f32(&format!("ref3.{nm}"));
        let (hv, lags) = (u("HV")?, u("lags")?);
        let e = f("E")?;
        let c = f("C")?;
        let (bf, bfr, bff) = (u("bf")?, u("bfr")?, u("bff")?);
        // 相で変わるクランプ (fc85): パターン = 4 · 相 + 種類、相は処理の先頭からのサンプル mod ph
        let ph = if bd.has_scalar("ref3.ph") { u("ph")? } else { 1 };
        if ph == 0 || !n.is_multiple_of(ph) || (ph > 1 && dac_bits != 4) {
            return Err("ref3: クランプの相の周期が想定外 (n の約数、DAC は 4 ビット)".into());
        }
        let np = 4 * ph as usize;
        if e.len() != np || lags != 3 || c.len() != np * (lags * dac_bits) as usize || hb < lags || bf.max(bfr).max(bff) >= 32 {
            return Err("ref3: クランプの係数の大きさが合いません".into());
        }
        // 相の表 CLC: パターンごとに vec4 が 4 つ [遅れ 0・1・2 の C (ビット 0..3)、(E, 0, 0, 0)] (`map_src_phased`)
        let clc = (ph > 1).then(|| {
            let mut v = vec![0.0f32; np * 16];
            for p in 0..np {
                v[p * 16..p * 16 + 12].copy_from_slice(&c[p * 12..p * 12 + 12]);
                v[p * 16 + 12] = e[p];
            }
            gpu.upload("ref3.clc", &v)
        });
        let mut x = LinearBlock::load(gpu, bd, "x")?;
        let dc = x.n_dir() == 3;
        if x.n() != n || x.p != 5 || x.n_sig != 3 || !(x.n_dir() == 0 || (dc && x.h == 0)) || x.bits || !x.acc || x.h > hv {
            return Err("ref3: 線形ブロック x の次元が合いません".into());
        }
        let nc = n.div_ceil(CL_WG);
        let vc = gpu.storage("ref3.vc", 16);
        gpu.write(&vc, 0, &f("vc")?);
        // モード C はチャンクの先頭の V_x の面を後ろに足す
        x.dir_off = 3 * (hv + n);
        let vxb = gpu.storage("ref3.vxb", 4 * (3 * (hv + n) + if dc { 3 * x.s } else { 0 }) as u64);
        if !dc {
            let hist = f("vx_hist")?;
            if hist.len() != 3 * hv as usize {
                return Err("ref3: V_x の履歴の大きさ".into());
            }
            gpu.write(&vxb, 0, &hist);
        }
        Ok(Clamp {
            hv,
            n,
            nc,
            hb,
            src_map: if ph > 1 { map_src_phased(ph, pix_shift, (bf, bfr, bff), None) } else { map_src(&e, &c, dac_bits, pix_shift, (bf, bfr, bff), None) },
            clc,
            x,
            dc,
            ca: gpu.storage("ref3.ca", 16 * nc as u64),
            vs: gpu.storage("ref3.vs", 16 * nc as u64),
            vc,
            vxb,
        })
    }

    /// WGSL: 写像 cl_map (語の遅れ 0..2 とサンプルの番号 → (E, R))、合成 cl_comb、ワークグループの走査 cl_scan (CLS を使う)。
    /// 相で変わるクランプなら、係数の表 CLC の束縛 (番号 binding) も宣言する (束縛は `extra` をバッファの後ろに)。
    pub fn map_src(&self, binding: u32) -> String {
        match self.clc {
            Some(_) => format!("@group(0) @binding({binding}) var<storage, read> CLC: array<vec4<f32>>;\n{}", self.src_map),
            None => self.src_map.clone(),
        }
    }

    /// cl_map を使うカーネルの束縛の後ろに足すバッファ (相の表)。
    pub fn extra(&self) -> Option<&wgpu::Buffer> {
        self.clc.as_ref()
    }

    /// cl2 → cl3 → 線形ブロック x (a の出力 ya の行 hy に足す)。ビットのカーネル (CA を書く) と a の後に置く。
    /// (cl2・cl3 を a の起動の間に入れてバリアを減らしても、3090 Ti の全体の時間は変わらなかった。PLAN §9)
    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, bits: &wgpu::Buffer, ya: &wgpu::Buffer, hy: u32) -> Res<Program> {
        let mut prog = Program::default();
        let p = pipes.get(gpu, "ref3.cl2", &self.cl2_src())?;
        prog.dispatch(gpu, "ref3.cl2", &p, &[&self.ca, &self.vs, &self.vc], [1, 1, 1]);
        let p = pipes.get(gpu, "ref3.cl3", &self.cl3_src())?;
        let mut bufs = vec![bits, &self.vs, &self.vxb];
        bufs.extend(self.extra());
        prog.dispatch(gpu, "ref3.cl3", &p, &bufs, [self.nc, 1, 1]);
        prog.append(self.x.program(gpu, pipes, &self.vxb, self.hv, ya, hy, None)?);
        Ok(prog)
    }

    /// 処理の終わりの履歴の写し (V_x の列の最後の HV 行 → 先頭。モード C は履歴を読まない)
    pub fn history(&self, prog: &mut Program) -> Res<()> {
        if self.x.h == 0 {
            return Ok(());
        }
        copy_within(prog, &self.vxb, 3 * self.n, 0, 3 * self.hv)
    }

    fn cl2_src(&self) -> String {
        if self.clc.is_some() {
            cl2_src(self.nc, &comb_src()) // (cl_map は使わない。相の表を束縛しない)
        } else {
            cl2_src(self.nc, &self.src_map)
        }
    }

    fn cl3_src(&self) -> String {
        format!(
            r#"@group(0) @binding(0) var<storage, read> BITS: array<u32>;
@group(0) @binding(1) var<storage, read> VS: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> VXB: array<f32>;
{map}
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let i = g.x;
  let valid = i < {n}u;
  var m = vec4<f32>(0.0);
  if (valid) {{ m = cl_map(BITS[{hb}u + i], BITS[{hb}u + i - 1u], BITS[{hb}u + i - 2u], i); }}
  let a = cl_scan(lid.x, m);
{prev}  if (valid) {{
    let v = VS[wid.x].xyz * (1.0 - a.x) + a.yzw;
    let o = ({hv}u + i) * 3u;
{store}  }}
}}
"#,
            map = self.map_src(3),
            wg = CL_WG,
            n = self.n,
            hb = self.hb,
            hv = self.hv,
            prev = if self.dc { CL_PREV } else { "" },
            store = if self.dc {
                // ΔV と、x のチャンクの先頭なら V_x[K + i]
                format!(
                    "    let d = v - vp;
    VXB[o] = d.x;
    VXB[o + 1u] = d.y;
    VXB[o + 2u] = d.z;
    if (i % {l}u == 0u) {{
      let ov = {dv}u + (i / {l}u) * 3u;
      VXB[ov] = vp.x;
      VXB[ov + 1u] = vp.y;
      VXB[ov + 2u] = vp.z;
    }}
",
                    dv = self.x.dir_off,
                    l = self.x.l
                )
            } else {
                "    VXB[o] = v.x;
    VXB[o + 1u] = v.y;
    VXB[o + 2u] = v.z;
"
                .to_string()
            }
        )
    }
}

/// 前のサンプルの V_x (`vp`): 1 つ前のスレッドの包含的な走査と同じ式 (先頭のスレッドは VS)。cl_scan の後に置く
const CL_PREV: &str ="  workgroupBarrier();
  var vp = VS[wid.x].xyz;
  if (lid.x > 0u) {
    let b = CLS[lid.x - 1u];
    vp = VS[wid.x].xyz * (1.0 - b.x) + b.yzw;
  }
";

/// cl2 (1 ワークグループ): nc 個のチャンクの写像の合成 CA を処理の先頭の値 (VC) から走査し、チャンクの先頭の値 VS と
/// 次の処理の VC を書く。map: `map_src` (cl_comb・cl_scan)。
pub fn cl2_src(nc: u32, map: &str) -> String {
    let per = nc.div_ceil(CL_WG);
    format!(
        r#"@group(0) @binding(0) var<storage, read> CA: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> VS: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> VC: array<vec4<f32>>;
var<workgroup> V0: vec4<f32>;
{map}
@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {{
  let l = lid.x;
  if (l == 0u) {{ V0 = VC[0]; }}
  // スレッド l はチャンク l·PER .. の PER 個 (回数はスレッドによらない。範囲の外は恒等写像)
  var m = vec4<f32>(0.0);
  for (var j = 0u; j < {per}u; j = j + 1u) {{
    let c = l * {per}u + j;
    var a = vec4<f32>(0.0);
    if (c < {nc}u) {{ a = CA[c]; }}
    m = cl_comb(m, a);
  }}
  _ = cl_scan(l, m);
  workgroupBarrier();
  var ex = vec4<f32>(0.0);
  if (l > 0u) {{ ex = CLS[l - 1u]; }}
  var v = V0.xyz * (1.0 - ex.x) + ex.yzw;
  for (var j = 0u; j < {per}u; j = j + 1u) {{
    let c = l * {per}u + j;
    if (c < {nc}u) {{
      VS[c] = vec4<f32>(v, 0.0);
      let a = CA[c];
      v = v * (1.0 - a.x) + a.yzw;
    }}
  }}
  if (l == {last}u) {{ VC[0] = vec4<f32>(v, 0.0); }}
}}
"#,
        wg = CL_WG,
        last = CL_WG - 1
    )
}

/// 写像の合成 cl_comb とワークグループの走査 cl_scan (CLS を使う)。
pub fn comb_src() -> String {
    format!(
        r#"var<workgroup> CLS: array<vec4<f32>, {wg}>;
// 写像の合成: 先に a、後に b
fn cl_comb(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {{
  return vec4<f32>(a.x + b.x - a.x * b.x, a.yzw * (1.0 - b.x) + b.yzw);
}}
// ワークグループの包含的な走査 (l までの写像の合成)。全スレッドが呼ぶ
fn cl_scan(l: u32, m: vec4<f32>) -> vec4<f32> {{
  var v = m;
  CLS[l] = v;
  for (var o = 1u; o < {wg}u; o = o * 2u) {{
    workgroupBarrier();
    var u = v;
    if (l >= o) {{ u = cl_comb(CLS[l - o], v); }}
    workgroupBarrier();
    CLS[l] = u;
    v = u;
  }}
  return v;
}}
"#,
        wg = CL_WG
    )
}

/// 相で変わるクランプ (fc85) の写像 cl_map (+ cl_comb・cl_scan)。係数は表 CLC (束縛はカーネルごとに `Clamp::decl`):
/// パターン p = 4 (i mod ph) + 種類 (0 外、1 中、2 入り、3 出) ごとに vec4 が 4 つ [遅れ 0・1・2 の C (ビット 0..3)、(E, 0, 0, 0)]。
/// i は処理の先頭からのサンプルの番号 (相 0 が処理の先頭)。DAC は 4 ビット。
/// dev: Some(pv) なら偏差の写像 (Ref-3 の軽い版、`map_src` の dev): 語のビット pv が立つサンプルの遅れの項から、基準の
/// コードの分を引く (表の 4 つ目の vec4 が (E, 遅れ 0・1・2 の rref))。
pub fn map_src_phased(ph: u32, sh: u32, (bf, bfr, bff): (u32, u32, u32), dev: Option<u32>) -> String {
    let mut s = comb_src();
    let _ = write!(
        s,
        r#"// サンプル i の写像 (E, R): w0・w1・w2 は語の遅れ 0・1・2
fn cl_bits(w: u32, sh: u32) -> vec4<f32> {{
  let c = w >> sh;
  return vec4<f32>(f32(c & 1u), f32((c >> 1u) & 1u), f32((c >> 2u) & 1u), f32((c >> 3u) & 1u));
}}
fn cl_map(w0: u32, w1: u32, w2: u32, i: u32) -> vec4<f32> {{
  let p = select(select(select(0u, 1u, ((w0 >> {bf}u) & 1u) != 0u), 3u, ((w0 >> {bff}u) & 1u) != 0u), 2u, ((w0 >> {bfr}u) & 1u) != 0u);
  let b = ((i % {ph}u) * 4u + p) * 4u;
  let c0 = CLC[b];
  let c1 = CLC[b + 1u];
  let c2 = CLC[b + 2u];
  let e = CLC[b + 3u].x;
  var r = vec3<f32>(0.0);
"#
    );
    for ch in 0..3u32 {
        let o = sh + 4 * ch;
        let _ = writeln!(s, "  r[{ch}] = dot(c0, cl_bits(w0, {o}u)) + dot(c1, cl_bits(w1, {o}u)) + dot(c2, cl_bits(w2, {o}u));");
    }
    if let Some(pv) = dev {
        let _ = writeln!(
            s,
            "  let rr = CLC[b + 3u].yzw;\n  r = r - vec3<f32>(f32((w0 >> {pv}u) & 1u) * rr.x + f32((w1 >> {pv}u) & 1u) * rr.y + f32((w2 >> {pv}u) & 1u) * rr.z);"
        );
    }
    let _ = writeln!(s, "  return vec4<f32>(e, r);\n}}");
    s
}

/// e: パターンごとの E (4)、c: (パターン 4、遅れ 3、ビット B) の R の係数 (論理の電圧を掛けたもの)。
/// dev: Some((pv, rref)) なら偏差の写像 (Ref-3 の軽い版): 語のビット pv が立つ (画素がある) サンプルの遅れの項から、
/// 基準のコードの分 rref[(パターン, 遅れ)] を引く (画素のないサンプルは語のコードが 0 で、項は 0)。
/// cl_map の i (サンプルの番号) は使わない (相で変わる形 `map_src_phased` とそろえた)。
pub fn map_src(e: &[f32], c: &[f32], bb: u32, sh: u32, (bf, bfr, bff): (u32, u32, u32), dev: Option<(u32, &[f32])>) -> String {
    let mut s = comb_src();
    let _ = write!(
        s,
        r#"// サンプル k の写像 (E, R): w0・w1・w2 は語の遅れ 0・1・2
fn cl_map(w0: u32, w1: u32, w2: u32, i: u32) -> vec4<f32> {{
  let p = select(select(select(0u, 1u, ((w0 >> {bf}u) & 1u) != 0u), 3u, ((w0 >> {bff}u) & 1u) != 0u), 2u, ((w0 >> {bfr}u) & 1u) != 0u);
  let ph = vec4<f32>(f32(p == 0u), f32(p == 1u), f32(p == 2u), f32(p == 3u));
  let e = dot(ph, vec4<f32>({e0}, {e1}, {e2}, {e3}));
"#,
        e0 = lit(e[0]),
        e1 = lit(e[1]),
        e2 = lit(e[2]),
        e3 = lit(e[3])
    );
    let mask = (1u32 << bb) - 1;
    for ch in 0..3 {
        let _ = writeln!(s, "  var a{ch} = vec4<f32>(0.0);");
        for lag in 0..3u32 {
            let _ = writeln!(s, "  {{\n    let c = (w{lag} >> {}u) & {mask}u;", sh + ch * bb);
            for b in 0..bb {
                let v: Vec<String> = (0..4u32).map(|p| lit(c[((p * 3 + lag) * bb + b) as usize])).collect();
                let _ = writeln!(s, "    a{ch} = a{ch} + f32((c >> {b}u) & 1u) * vec4<f32>({});", v.join(", "));
            }
            if let Some((pv, rref)) = dev {
                let v: Vec<String> = (0..4u32).map(|p| lit(rref[(p * 3 + lag) as usize])).collect();
                let _ = writeln!(s, "    a{ch} = a{ch} - f32((w{lag} >> {pv}u) & 1u) * vec4<f32>({});", v.join(", "));
            }
            let _ = writeln!(s, "  }}");
        }
    }
    let _ = writeln!(s, "  return vec4<f32>(e, dot(ph, a0), dot(ph, a1), dot(ph, a2));\n}}");
    s
}

/// ビットのカーネル (クランプあり): 語を書き、ワークグループの 256 サンプルの写像の合成を CA に書く。
/// 束縛は Ref-1 のビットのカーネルの後ろに CA (と相の表、`Clamp::map_src(7)`)。code: 画素のコードの関数 (`ref1::code_src`)。
pub fn bits_clamp_src(n: u32, hb: u32, bb: u32, sh: u32, code: &str, map: &str) -> String {
    format!(
        r#"@group(0) @binding(0) var<storage, read> TB: array<u32>;
@group(0) @binding(1) var<storage, read> PIX: array<i32>;
@group(0) @binding(2) var<storage, read> RAW: array<u32>;
@group(0) @binding(3) var<storage, read> PAL: array<u32>;
@group(0) @binding(4) var<storage, read> PF: array<u32>;
@group(0) @binding(5) var<storage, read_write> BITS: array<u32>;
@group(0) @binding(6) var<storage, read_write> CA: array<vec4<f32>>;
var<workgroup> WS: array<u32, {ws}>;
{code}
{map}
// サンプル i の語 (負なら前の処理の履歴)
fn word(i: i32) -> u32 {{
  if (i < 0) {{ return BITS[u32({hb} + i)]; }}
  let ii = u32(i);
  var b = TB[ii];
  let p = PIX[ii];
  if (p >= 0) {{ b = b | ((code(u32(p)) & {mask}u) << {sh}u); }}
  return b;
}}
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let i = g.x;
  let l = lid.x;
  let valid = i < {n}u;
  var b = 0u;
  if (valid) {{
    b = word(i32(i));
    BITS[{hb}u + i] = b;
  }}
  WS[l + 2u] = b;
  if (l < 2u) {{ WS[l] = word(i32(i) - 2); }}
  workgroupBarrier();
  var m = vec4<f32>(0.0);
  if (valid) {{ m = cl_map(WS[l + 2u], WS[l + 1u], WS[l], i); }}
  let a = cl_scan(l, m);
  if (l == {last}u) {{ CA[wid.x] = a; }}
}}
"#,
        ws = CL_WG + 2,
        wg = CL_WG,
        last = CL_WG - 1,
        mask = (1u32 << (3 * bb)) - 1
    )
}
