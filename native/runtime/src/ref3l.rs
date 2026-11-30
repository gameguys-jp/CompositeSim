//! Ref-3 の軽い版 (モード L、`compositesim/circuit/ref3_light.py`、PLAN §4.3・§6.2) の追加分。
//!
//! Ref-1 の軽い版 (`light.rs`。V_x は灰色の絵の値に止めた画素の応答) に、RGB の入力の結合コンデンサの電圧 V_x の
//! 灰色の絵からの偏差 δV の分を足す:
//! - δV は厳密: δV_{k+1} = (1 − E_p) δV_k + δR_k。パターン p は bf の表 (BFW、1 サンプル 1 ビット、フレームの周期) の
//!   値とその前の値、δR は遅れ 0..2 の画素のコードの、基準のコードからの偏差の分 (`ref3::map_src` の偏差の形)。
//!   走査は Ref-3 のクランプと同じ 3 段 (cl1: 256 サンプルの合成 CA、`ref3::cl2_src`: チャンクの先頭 VS と次の VC、
//!   cl3: e[i] = δV[i + 1] − δV[i] と、xl のチャンクの先頭の δV)。
//! - δV → y は 8 サンプルを 1 行にまとめた時不変の系を e で駆動する形にして縮めた線形ブロック `xl` (入力 24、出力 8)。
//!   一定の δV の分 G δV[8k] はチャンクの先頭の δV から gemm_y で足し (`linear::DirEpi`)、チャンクの中の変化は
//!   テプリッツに畳んである (`export.linear_block(cum=…)`)。出力は生成側の出力 (`ref1l.out` が書いた後) に足す。
//!
//! 語 (サンプル i): ビット 0 bf、1 bfr (立ち上がり)、2 bff (立ち下がり)、3 画素あり、4.. 画素のコード (3B ビット)。

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res};
use crate::linear::LinearBlock;
use crate::ref1::{code_src, Pixels};
use crate::ref3::{cl2_src, map_src, CL_WG};

/// 語の中の画素のコードの位置
const SH: u32 = 4;
/// cl1・cl3 の 1 スレッドのサンプル数 (続いたサンプルの写像をスレッドの中で合成してから、ワークグループで走査する。
/// 1 サンプル 1 スレッドより、実機の cl1 + cl3 が 1.02 → 0.52 ms (1 GHz 換算)。cl3 の書き込み (スレッドの 4 サンプル × 3 を
/// vec4 3 つ) は 4 を前提にする)
const CL_P: u32 = 4;
const _: () = assert!(CL_P == 4);

pub struct ClampL {
    n: u32,
    nc: u32,
    s0: u32,
    spl: u32,
    dot: u32,
    src_map: String,
    /// 線形ブロック xl (行 = 8 サンプル)
    pub xl: LinearBlock,
    bfw: wgpu::Buffer,
    ca: wgpu::Buffer,
    vs: wgpu::Buffer,
    vc: wgpu::Buffer,
    /// e の面 (n × 3) と、後ろに xl のチャンクの先頭の δV の面 (S × 4、4 つ目は 0)
    xe: wgpu::Buffer,
}

impl ClampL {
    pub fn load(gpu: &Gpu, bd: &Bundle, n: u32, px: &Pixels) -> Res<ClampL> {
        let u = |nm: &str| bd.uint(&format!("ref3l.{nm}"));
        let f = |nm: &str| bd.f32(&format!("ref3l.{nm}"));
        let bb = px.dac_bits;
        let e = f("E")?;
        let c = f("C")?;
        let rref = f("rref")?;
        let bfw = bd.u32("ref3l.bfw")?;
        let (s0, spl, dot) = (u("S0")?, u("SPL")?, u("DOT")?);
        if e.len() != 4 || c.len() != (12 * bb) as usize || rref.len() != 12 || bfw.len() != n.div_ceil(32) as usize
            || SH + 3 * bb > 32 || dot == 0 || spl < dot * px.pw  // fmt: skip
        {
            return Err("ref3 (軽い版): クランプの係数の大きさが合いません".into());
        }
        let mut xl = LinearBlock::load(gpu, bd, "xl")?;
        if !n.is_multiple_of(8) || xl.n() * 8 != n || xl.p != 8 || xl.n_sig != 24 || xl.h != 0 || xl.n_dir() != 3 || xl.bits || !xl.acc {
            return Err("ref3 (軽い版): 線形ブロック xl の次元が合いません".into());
        }
        // e の面 (3n 要素、16 B の倍数) の後ろに、チャンクの先頭の δV を vec4 で 1 つずつ
        xl.dir_off = 3 * n;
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
            src_map: map_src(&e, &c, bb, SH, (0, 1, 2), Some((3, &rref))),
            bfw: gpu.upload("ref3l.bfw", &bfw),
            ca: gpu.storage("ref3l.ca", 16 * nc as u64),
            vs: gpu.storage("ref3l.vs", 16 * nc as u64),
            vc,
            xe: gpu.storage("ref3l.xe", 4 * (3 * n + 4 * xl.s) as u64),
            xl,
        })
    }

    /// cl1 → cl2 → cl3 → xl (出力 dst の位置 off (語) に足す)。生成側の出力を書いた後に置く。
    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, px: &Pixels, dst: &wgpu::Buffer, off: u32) -> Res<Program> {
        let mut prog = Program::default();
        let p = pipes.get(gpu, "ref3l.cl1", &self.cl_src(px, false))?;
        prog.dispatch(gpu, "ref3l.cl1", &p, &[&px.raw, &px.pal, &px.fmt, &self.bfw, &self.ca], [self.nc, 1, 1]);
        let p = pipes.get(gpu, "ref3l.cl2", &cl2_src(self.nc, &self.src_map))?;
        prog.dispatch(gpu, "ref3l.cl2", &p, &[&self.ca, &self.vs, &self.vc], [1, 1, 1]);
        let p = pipes.get(gpu, "ref3l.cl3", &self.cl_src(px, true))?;
        prog.dispatch(gpu, "ref3l.cl3", &p, &[&px.raw, &px.pal, &px.fmt, &self.bfw, &self.vs, &self.xe], [self.nc, 1, 1]);
        prog.append(self.xl.program_words(gpu, pipes, &self.xe, 0, dst, off)?);
        Ok(prog)
    }

    /// ワークグループは CL_WG · CL_P サンプル。スレッド l はサンプル l·P .. l·P + P − 1 の写像を合成してから走査する
    /// (語はワークグループのメモリに、スレッドをまたいで続けて読む並びで置く)。
    /// cl1 (out = false): ワークグループの写像の合成を CA に書く。
    /// cl3 (out = true): スレッドの先頭の δV (VS と、前のスレッドまでの走査) から P サンプルを逐次に進め、
    /// e[i] = δV[i + 1] − δV[i] (スレッドの 4 サンプル × 3 を vec4 3 つで続けて書く) と xl のチャンクの先頭の δV を書く。
    fn cl_src(&self, px: &Pixels, out: bool) -> String {
        let bb = px.dac_bits;
        let (n, w, h) = (self.n, px.pw, px.ph);
        let tail = if out {
            "@group(0) @binding(4) var<storage, read> VS: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> XE: array<vec4<f32>>;"
                .to_string()
        } else {
            "@group(0) @binding(4) var<storage, read_write> CA: array<vec4<f32>>;".to_string()
        };
        // e の和がチャンクの先頭の δV の差と合うように (xl の遅いモードが e を積分する)、スレッドの最後のサンプルの δV は
        // 次のスレッドの先頭と同じ式 (VS と包含的な走査 a) にする。間のサンプルはスレッドの先頭からの合成で作る
        // (1 − E を f32 で掛け重ねると E_0 = 7e-7 の丸めが偏り、e の和がずれる)
        let body = if out {
            format!(
                "  workgroupBarrier();
  let v0 = VS[wid.x].xyz;
  var vs = v0;
  if (l > 0u) {{
    let b = CLS[l - 1u];
    vs = v0 * (1.0 - b.x) + b.yzw;
  }}
  let ve = v0 * (1.0 - a.x) + a.yzw;
  let i = i0 + l * 4u;
  if (i < {n}u) {{
    let m1 = cl_comb(ms[0], ms[1]);
    let m2 = cl_comb(m1, ms[2]);
    let v1 = vs * (1.0 - ms[0].x) + ms[0].yzw;
    let v2 = vs * (1.0 - m1.x) + m1.yzw;
    let v3 = vs * (1.0 - m2.x) + m2.yzw;
    let d0 = v1 - vs;
    let d1 = v2 - v1;
    let d2 = v3 - v2;
    let d3 = ve - v3;
    let o = i0 / 4u * 3u + l * 3u;
    XE[o] = vec4<f32>(d0, d1.x);
    XE[o + 1u] = vec4<f32>(d1.yz, d2.xy);
    XE[o + 2u] = vec4<f32>(d2.z, d3);
    if (i % {ch}u == 0u) {{
      XE[{dv}u + i / {ch}u] = vec4<f32>(vs, 0.0);
    }}
  }}
",
                ch = 8 * self.xl.l,
                dv = self.xl.dir_off / 4
            )
        } else {
            format!("  if (l == {}u) {{ CA[wid.x] = a; }}\n", CL_WG - 1)
        };
        format!(
            r#"@group(0) @binding(0) var<storage, read> RAW: array<u32>;
@group(0) @binding(1) var<storage, read> PAL: array<u32>;
@group(0) @binding(2) var<storage, read> PF: array<u32>;
@group(0) @binding(3) var<storage, read> BFW: array<u32>;
{tail}
var<workgroup> WS: array<u32, {ws}>;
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
      w = w | 8u | ((code(u32(r * {w}i + o / {dot}i)) & {mask}u) << {sh}u);
    }}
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
  // スレッドの P サンプルの写像と、その合成
  var ms: array<vec4<f32>, {p}>;
  var m = vec4<f32>(0.0);
  for (var q = 0u; q < {p}u; q = q + 1u) {{
    let j = l * {p}u + q;
    var a = vec4<f32>(0.0);
    if (i0 + j < {n}u) {{ a = cl_map(WS[j + 2u], WS[j + 1u], WS[j]); }}
    ms[q] = a;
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
            dot = self.dot,
            dw = self.dot * w,
            mask = (1u32 << (3 * bb)) - 1,
            sh = SH,
            wg = CL_WG,
        )
    }
}
