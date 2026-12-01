//! Ref-3 の軽い版 (モード L、`compositesim/circuit/ref3_light.py`、PLAN §4.3・§6.2) の追加分。
//!
//! Ref-1 の軽い版 (`light.rs`。V_x は灰色の絵の値に止めた画素の応答) に、RGB の入力の結合コンデンサの電圧 V_x の
//! 灰色の絵からの偏差 δV の分を足す:
//! - δV は厳密: δV_{k+1} = (1 − E_p) δV_k + δR_k。パターン p は bf の表 (BFW、1 サンプル 1 ビット、フレームの周期) の
//!   値とその前の値、δR は遅れ 0..2 の画素のコードの、基準のコードからの偏差の分 (`ref3::map_src` の偏差の形)。
//!   走査は Ref-3 のクランプと同じ 3 段 (cl1: 1024 サンプルの合成 CA と、その中の行の終わりまでの合成 RP、
//!   `ref3::cl2_src`: チャンクの先頭 VS と次の VC、cl3: 行の差 Δ_k = δV[8k + 8] − δV[8k] と、xl のチャンクの先頭の δV)。
//! - δV → y は 8 サンプルを 1 行にまとめた時不変の系を、行の中で δV を直線とみなして Δ で駆動する形にして縮めた
//!   線形ブロック `xl` (入力 3、出力 8。`ref3_light.dv_rowsystem`、直線とみなした誤差は書き出しの上限 bound_row)。
//!   一定の δV の分 G δV[8k] はチャンクの先頭の δV から gemm_y で足し (`linear::DirEpi`)、チャンクの中の変化は
//!   テプリッツに畳んである (`export.linear_block(cum=…)`)。出力は生成側の出力 (`ref1l.out` が書いた後) に足す。
//!
//! 語 (サンプル i): ビット 0 bf、1 bfr (立ち上がり)、2 bff (立ち下がり)、3 画素あり (基準が灰色の画素。基準が黒の画素
//! (fc85 の既定の表示の外) は 0 で、基準の分を引かない)、4.. 画素のコード (3B ビット)。
//! 区間内のエッジの位置が相で変わる回路 (fc85) は、写像の係数をパターン = 4 · (i mod ph) + 種類 の表 CLC から引く
//! (`ref3::map_src_phased`、i はフレームの中のサンプル)。

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res};
use crate::light::Layout;
use crate::linear::LinearBlock;
use crate::ref1::{code_src, Pixels};
use crate::ref3::{cl2_src, comb_src, map_src, map_src_phased, CL_WG};

/// 語の中の画素のコードの位置
const SH: u32 = 4;
/// cl1 の 1 スレッドのサンプル数 (続いたサンプルの写像をスレッドの中で合成してから、ワークグループで走査する。
/// 1 サンプル 1 スレッドより速い。1 行 (8 サンプル) は 2 スレッドで、奇数のスレッドが行の終わりまでの合成を書く)
const CL_P: u32 = 4;
const _: () = assert!(CL_P * 2 == 8 && CL_WG.is_multiple_of(2));
/// cl3 のワークグループのスレッド数 (1 スレッド 1 行)
const CL3_WG: u32 = 128;

pub struct ClampL {
    n: u32,
    nc: u32,
    s0: u32,
    spl: u32,
    dot: u32,
    lay: Layout,
    src_map: String,
    /// 相で変わるクランプの係数の表 (パターンごとに vec4 が 4 つ。`ref3::map_src_phased`)
    clc: Option<wgpu::Buffer>,
    /// 線形ブロック xl (行 = 8 サンプル)
    pub xl: LinearBlock,
    bfw: wgpu::Buffer,
    ca: wgpu::Buffer,
    vs: wgpu::Buffer,
    vc: wgpu::Buffer,
    /// 行ごとの、ワークグループの先頭から行の終わりまでの写像の合成 (n / 8)
    rp: wgpu::Buffer,
    /// 行の差 Δ の面 (n / 8 × 3) と、後ろ (`xl.dir_off`、4 の倍数) に xl のチャンクの先頭の δV の面 (S × 4、4 つ目は 0)
    xe: wgpu::Buffer,
}

impl ClampL {
    pub fn load(gpu: &Gpu, bd: &Bundle, n: u32, px: &Pixels, lay: &Layout) -> Res<ClampL> {
        let u = |nm: &str| bd.uint(&format!("ref3l.{nm}"));
        let f = |nm: &str| bd.f32(&format!("ref3l.{nm}"));
        let bb = px.dac_bits;
        let e = f("E")?;
        let c = f("C")?;
        let rref = f("rref")?;
        let bfw = bd.u32("ref3l.bfw")?;
        let (s0, spl, dot) = (u("S0")?, u("SPL")?, u("DOT")?);
        let ph = if bd.has_scalar("ref3l.ph") { u("ph")? } else { 1 };
        let np = 4 * ph as usize;
        if ph == 0 || !n.is_multiple_of(ph) || (ph > 1 && bb != 4) || e.len() != np || c.len() != np * (3 * bb) as usize || rref.len() != 3 * np
            || bfw.len() != n.div_ceil(32) as usize || SH + 3 * bb > 32 || dot == 0 || spl < dot * lay.lw  // fmt: skip
        {
            return Err("ref3 (軽い版): クランプの係数の大きさが合いません".into());
        }
        // 相の表: パターンごとに [遅れ 0・1・2 の C (ビット 0..3)、(E, 遅れ 0・1・2 の rref)]
        let clc = (ph > 1).then(|| {
            let mut v = vec![0.0f32; np * 16];
            for p in 0..np {
                v[p * 16..p * 16 + 12].copy_from_slice(&c[p * 12..p * 12 + 12]);
                v[p * 16 + 12] = e[p];
                v[p * 16 + 13..p * 16 + 16].copy_from_slice(&rref[p * 3..p * 3 + 3]);
            }
            gpu.upload("ref3l.clc", &v)
        });
        let mut xl = LinearBlock::load(gpu, bd, "xl")?;
        if !n.is_multiple_of(8) || xl.n() * 8 != n || xl.p != 8 || xl.n_sig != 3 || xl.h != 0 || xl.n_dir() != 3 || xl.bits || !xl.acc {
            return Err("ref3 (軽い版): 線形ブロック xl の次元が合いません".into());
        }
        // Δ の面 (3n/8 要素) の後ろ (16 B にそろえる) に、チャンクの先頭の δV を 4 要素ずつ
        xl.dir_off = (3 * (n / 8)).next_multiple_of(4);
        xl.dir_stride = 4;
        let nc = n.div_ceil(CL_WG * CL_P);
        let vc = gpu.storage("ref3l.vc", 16);
        gpu.write(&vc, 0, &f("vc")?);
        Ok(ClampL {
            n,
            nc,
            s0,
            spl,
            dot,
            lay: lay.clone(),
            src_map: if ph > 1 { map_src_phased(ph, SH, (0, 1, 2), Some(3)) } else { map_src(&e, &c, bb, SH, (0, 1, 2), Some((3, &rref))) },
            clc,
            bfw: gpu.upload("ref3l.bfw", &bfw),
            ca: gpu.storage("ref3l.ca", 16 * nc as u64),
            vs: gpu.storage("ref3l.vs", 16 * nc as u64),
            vc,
            rp: gpu.storage("ref3l.rp", 16 * (n / 8) as u64),
            xe: gpu.storage("ref3l.xe", 4 * (xl.dir_off + 4 * xl.s) as u64),
            xl,
        })
    }

    /// cl1 → cl2 → cl3 → xl (出力 dst の位置 off (語) に足す)。生成側の出力を書いた後に置く。
    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, px: &Pixels, dst: &wgpu::Buffer, off: u32) -> Res<Program> {
        let mut prog = Program::default();
        let p = pipes.get(gpu, "ref3l.cl1", &self.cl1_src(px))?;
        let mut bufs = vec![&px.raw, &px.pal, &px.fmt, &self.bfw, &self.ca, &self.rp];
        bufs.extend(self.clc.as_ref());
        prog.dispatch(gpu, "ref3l.cl1", &p, &bufs, [self.nc, 1, 1]);
        // (相の表を使うときは、cl2 は cl_map を使わないので合成と走査だけ)
        let map = if self.clc.is_some() { comb_src() } else { self.src_map.clone() };
        let p = pipes.get(gpu, "ref3l.cl2", &cl2_src(self.nc, &map))?;
        prog.dispatch(gpu, "ref3l.cl2", &p, &[&self.ca, &self.vs, &self.vc], [1, 1, 1]);
        let p = pipes.get(gpu, "ref3l.cl3", &self.cl3_src())?;
        prog.dispatch(gpu, "ref3l.cl3", &p, &[&self.rp, &self.vs, &self.xe], [(self.n / 8).div_ceil(CL3_WG), 1, 1]);
        prog.append(self.xl.program_words(gpu, pipes, &self.xe, 0, dst, off)?);
        Ok(prog)
    }

    /// cl3 (1 スレッド 1 行): 行の先頭と終わりの δV (VS と RP) から行の差 Δ を書く。xl のチャンクの先頭の行なら、先頭の δV も書く。
    /// Δ の和がチャンクの先頭の δV の差と合うように (xl の遅いモードが Δ を積分する)、行の先頭の δV は前の行の終わりと
    /// 同じ式にする (ワークグループの最後の行の終わりの RP は CA と同じ値で、cl2 の次の VS と同じ式)。
    fn cl3_src(&self) -> String {
        format!(
            r#"@group(0) @binding(0) var<storage, read> RP: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> VS: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> XE: array<f32>;
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  let r = gid.x;
  if (r >= {n8}u) {{ return; }}
  let v0 = VS[r / {rw}u].xyz;
  var vs = v0;
  if (r % {rw}u != 0u) {{
    let b = RP[r - 1u];
    vs = v0 * (1.0 - b.x) + b.yzw;
  }}
  let b1 = RP[r];
  let d = v0 * (1.0 - b1.x) + b1.yzw - vs;
  XE[r * 3u] = d.x;
  XE[r * 3u + 1u] = d.y;
  XE[r * 3u + 2u] = d.z;
  if (r % {lx}u == 0u) {{
    let c = {dv}u + r / {lx}u * 4u;
    XE[c] = vs.x;
    XE[c + 1u] = vs.y;
    XE[c + 2u] = vs.z;
    XE[c + 3u] = 0.0;
  }}
}}
"#,
            wg = CL3_WG,
            n8 = self.n / 8,
            rw = CL_WG * CL_P / 8,
            lx = self.xl.l,
            dv = self.xl.dir_off
        )
    }

    /// cl1: ワークグループは CL_WG · CL_P サンプル。スレッド l はサンプル l·P .. l·P + P − 1 の写像を合成してから走査する
    /// (語はワークグループのメモリに、スレッドをまたいで続けて読む並びで置く)。奇数のスレッドが、ワークグループの先頭から
    /// 行の終わりまでの合成 (包含的な走査) を RP に、最後のスレッドがワークグループの合成を CA に書く。
    fn cl1_src(&self, px: &Pixels) -> String {
        let bb = px.dac_bits;
        let (n, w, h) = (self.n, self.lay.lw, self.lay.lh);
        let mask = (1u32 << (3 * bb)) - 1;
        let lay = &self.lay;
        // 組 (r, j) のサンプルの画素 (Ref-1 の形は前と同じ式)
        let pix = if lay.general {
            let mut g = String::from("      var g = 0;\n");
            for (q, o) in lay.offs.iter().enumerate().take(lay.grp as usize).skip(1) {
                g += &format!("      if (q >= {o}i) {{ g = {q}; }}\n");
            }
            let [r0, r1, x0, x1] = lay.rect;
            format!(
                "      let j = o / {dot}i;
      let q = o - j * {dot}i;
{g}      let x = {grp}i * j + g;
      if (x >= {xm}i) {{
        w = w | ((code(u32({pb}i + {ps}i * r + x)) & {mask}u) << {sh}u);
        if (r >= {r0}i && r < {r1}i && x >= {x0}i && x < {x1}i) {{ w = w | 8u; }}
      }}
",
                dot = self.dot,
                grp = lay.grp,
                xm = lay.xm,
                pb = lay.pb,
                ps = lay.ps,
                sh = SH
            )
        } else {
            format!("      w = w | 8u | ((code(u32(r * {w}i + o / {dot}i)) & {mask}u) << {sh}u);\n", dot = self.dot, sh = SH)
        };
        let clc = if self.clc.is_some() { "@group(0) @binding(6) var<storage, read> CLC: array<vec4<f32>>;\n" } else { "" };
        let body = format!(
            "  if (l % 2u == 1u) {{
    let r = wid.x * {rw}u + l / 2u;
    if (r < {n8}u) {{ RP[r] = a; }}
  }}
  if (l == {last}u) {{ CA[wid.x] = a; }}
",
            rw = CL_WG * CL_P / 8,
            n8 = n / 8,
            last = CL_WG - 1
        );
        format!(
            r#"@group(0) @binding(0) var<storage, read> RAW: array<u32>;
@group(0) @binding(1) var<storage, read> PAL: array<u32>;
@group(0) @binding(2) var<storage, read> PF: array<u32>;
@group(0) @binding(3) var<storage, read> BFW: array<u32>;
@group(0) @binding(4) var<storage, read_write> CA: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> RP: array<vec4<f32>>;
{clc}var<workgroup> WS: array<u32, {ws}>;
{code}
{map}
fn bfv(k: u32) -> u32 {{ return (BFW[k >> 5u] >> (k & 31u)) & 1u; }}
// サンプル i の語 (負なら前のフレーム。フレームの終わりに画素はない)
fn word(i: i32) -> u32 {{
  var k = u32(i);
  if (i < 0) {{ k = u32(i + {n}i); }}
  let b = bfv(k);
  let bp = bfv(select(k - 1u, {nm1}u, k == 0u));
  var w = b | ((b & (1u - bp)) << 1u) | (((1u - b) & bp) << 2u);
  let t = i - {s0}i;
  if (t >= 0) {{
    let r = t / {spl}i;
    let o = t - r * {spl}i;
    if (r < {h}i && o < {dw}i) {{
{pix}    }}
  }}
  return w;
}}
@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let l = lid.x;
  let i0 = wid.x * {wp}u;
  // 語: WS[2 + j] がサンプル i0 + j (WS[0]・WS[1] は i0 − 2・i0 − 1)
  for (var q = 0u; q < {p}u; q = q + 1u) {{
    let j = l + q * {wg}u;
    var b = 0u;
    if (i0 + j < {n}u) {{ b = word(i32(i0 + j)); }}
    WS[2u + j] = b;
  }}
  if (l < 2u) {{ WS[l] = word(i32(i0 + l) - 2); }}
  workgroupBarrier();
  // スレッドの P サンプルの写像の合成
  var m = vec4<f32>(0.0);
  for (var q = 0u; q < {p}u; q = q + 1u) {{
    let j = l * {p}u + q;
    var a = vec4<f32>(0.0);
    if (i0 + j < {n}u) {{ a = cl_map(WS[j + 2u], WS[j + 1u], WS[j], i0 + j); }}
    m = cl_comb(m, a);
  }}
  let a = cl_scan(l, m);
{body}}}
"#,
            ws = CL_WG * CL_P + 2,
            wp = CL_WG * CL_P,
            p = CL_P,
            code = code_src(bb),
            map = self.src_map,
            nm1 = n - 1,
            s0 = self.s0,
            spl = self.spl,
            dw = self.dot * w,
            wg = CL_WG,
        )
    }
}
