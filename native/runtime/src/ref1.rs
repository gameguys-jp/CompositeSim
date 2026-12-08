//! Ref-1 の生成側 (`compositesim/runtime/ref1_gpu.py` の WGSL 版)。係数はバンドル (`export.export_ref1`) から読む。
//!
//! 1 フレーム (生成側の n サンプル、絶対番号 [K, K + n)) の流れ:
//! 1. bits: 論理出力のビット (タイミング | 画素) を履歴 HB 行の後ろに書く。画素はホストが渡した形式 (`set_pixels`) から
//!    DAC のコードにして、論理出力のビットの位置に置く。
//! 2. 線形ブロック a (ビットの窓 → yA = [s_u, s_v, q0, q1, r]、前に HY 行の履歴)。
//! 3. 変調器: 補正 s − Δ²s/12、位相別の表、前のサンプルの Zs (共有メモリ)、線形群への入力 ce と
//!    F 群への駆動 kw (論理入力の分はビットから) を 1 つのカーネルで (行 i = サンプル K − 2 + i)。
//! 4. 線形ブロック b (ce → yB)。
//! 5. 固定点 (passes 回): OUT の F 群のカーネル (入力の和 yA + yB + qN を中で作る) → N → 線形ブロック n → qN。
//!    1 回目の qN はフレームの先頭の状態からの一定値 (qconst)。線形ブロック n の状態は最後の回だけ進める。
//!    n が漸化式のブロックでチャンク = 区間なら、n を F 群のカーネルに融合する (N と qN の行を読み書きしない。`out_src`)。
//! 6. 履歴 (ビット、yA、kw、入力の和の最後の warm 行、N の最後の値) を次のフレームへ。
//!
//! 出力 y はサンプル [K − 2, K + n − 2) のコンポジット電圧 [V]。

use std::fmt::Write as _;

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res, Tex};
use crate::linear::{copy_within, LinearBlock, RecFuse};

/// f32 の値を WGSL の定数に (最短で元に戻る表記)。
pub fn lit(v: f32) -> String {
    if v == 0.0 {
        return "0.0".into();
    }
    let s = format!("{v:e}");
    if v < 0.0 { format!("({s})") } else { s }
}

/// Σ c_i · v_i (0 の係数は省く)。
pub(crate) fn dot(coefs: &[f32], vars: &[String]) -> String {
    let t: Vec<String> = coefs.iter().zip(vars).filter(|(c, _)| **c != 0.0).map(|(c, v)| format!("{} * {v}", lit(*c))).collect();
    if t.is_empty() { "0.0".into() } else { t.join(" + ") }
}

pub(crate) fn names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}{i}")).collect()
}

const V4: [&str; 4] = ["x", "y", "z", "w"];

fn comps(v: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{v}.{}", V4[i])).collect()
}

const BSPLINE: &str = r#"fn bw(t: f32) -> vec4<f32> {
  let t2 = t * t;
  let t3 = t2 * t;
  let u = 1.0 - t;
  return vec4<f32>(u * u * u / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0, (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0);
}
"#;

/// カーネルに焼き込む次元と表の範囲 (Ref-2 は出力段の分だけを使い、ほかは 0)。
#[derive(Default)]
pub(crate) struct Consts {
    pub(crate) n: u32,
    pub(crate) hb: u32,
    pub(crate) hy: u32,
    pub(crate) warm: u32,
    pub(crate) seg: u32,
    pub(crate) passes: u32,
    pub(crate) p: u32,
    pub(crate) ns: u32,
    pub(crate) j: u32,
    pub(crate) nt: u32,
    pub(crate) nv: u32,
    pub(crate) r: u32,
    pub(crate) nf: u32,
    pub(crate) lo: f32,
    pub(crate) inv: f32,
    pub(crate) ph0: u32,
    pub(crate) y_op: f32,
    pub(crate) lo0: f32,
    pub(crate) inv0: f32,
    pub(crate) n0: u32,
    pub(crate) lo1: f32,
    pub(crate) inv1: f32,
    pub(crate) n1: u32,
    pub(crate) dac_bits: u32,
    pub(crate) pix_shift: u32,
    /// 変調器の表の組の数: 1 (Ref-1。V は U の表を位相 +2 で引く) か 2 (Ref-3。表の位相の並び 2P の後ろ半分が V)
    pub(crate) uv: u32,
}

/// 画素の形式 (`set_pixels`)。
pub const PIX_RGBA8: u32 = 0;
/// DAC のコード r | g << B | b << 2B を u16 で (B = DAC のビット数)。
pub const PIX_CODE16: u32 = 1;
/// u8 のパレット番号 (`set_palette` の RGBA8 の表を引く)。
pub const PIX_INDEX8: u32 = 2;
/// DAC のコード r | g << B | b << 2B を u32 で (3B が 16 を超える広い DAC。PLAN §13)。
pub const PIX_CODE32: u32 = 3;

pub struct Ref1 {
    pub n: u32,
    pub passes: u32,
    k: Consts,
    a: LinearBlock,
    b: LinearBlock,
    nb: LinearBlock,
    tbits: wgpu::Buffer,
    pix: wgpu::Buffer,
    pub pix_in: Pixels,
    bits: wgpu::Buffer,
    ya: wgpu::Buffer,
    offa: wgpu::Buffer,
    /// 変調器の表 (バッファか、`mod_tex` ならテクスチャ (rgba32uint、幅 NS·nv・高さ P·NS) のどちらか)
    coef: Option<wgpu::Buffer>,
    coef_tex: Option<Tex>,
    ce: wgpu::Buffer,
    kw: wgpu::Buffer,
    yb: wgpu::Buffer,
    qn: wgpu::Buffer,
    qc: wgpu::Buffer,
    qh: wgpu::Buffer,
    qt: wgpu::Buffer,
    /// 出力段の表 (バッファか、`Gpu::tex_tables` ならテクスチャのどちらか)
    tab: Option<wgpu::Buffer>,
    tab_tex: Option<Tex>,
    nl: wgpu::Buffer,
    gz: wgpu::Buffer,
    gn: wgpu::Buffer,
    pub y: wgpu::Buffer,
    /// 表の範囲外の数の累計 (u32 × 4: 変調器のサンプル、出力段の行 (固定点の最後の回)、空き 2)。GPU が足すだけで 0 に戻さない
    pub oor: wgpu::Buffer,
    nout: wgpu::Buffer,
    src_mod: String,
    src_out: [String; 4],
    pub out_wg: u32,
    /// 線形ブロック n を F 群のカーネルに融合したか
    pub fused: bool,
    /// 処理の先頭の副搬送波の相 (n が P の倍数でない 480i で、処理ごとに n mod P 進む。変調器のカーネルが FP[0] を足す)
    fp: crate::ref2::FramePhase,
    /// Ref-3 の RGB の入力のクランプと線形ブロック x (`ref3.rs`)
    clamp: Option<crate::ref3::Clamp>,
}

impl Ref1 {
    pub fn load(gpu: &Gpu, bd: &Bundle) -> Res<Ref1> {
        let s = |nm: &str| bd.scalar(&format!("ref1.{nm}"));
        let u = |nm: &str| bd.uint(&format!("ref1.{nm}"));
        let f = |nm: &str| bd.f32(&format!("ref1.{nm}"));
        let k = Consts {
            n: u("n")?,
            hb: u("HB")?,
            hy: u("HY")?,
            warm: u("warm")?,
            seg: u("seg")?,
            passes: u("passes")?,
            p: u("P")?,
            ns: u("NS")?,
            j: u("J")?,
            nt: u("NT")?,
            nv: u("NV")?,
            r: u("R")?,
            nf: u("F")?,
            lo: s("lo")? as f32,
            inv: s("inv")? as f32,
            ph0: u("ph0")?,
            y_op: s("y_op")? as f32,
            lo0: s("lo0")? as f32,
            inv0: s("inv0")? as f32,
            n0: u("n0")?,
            lo1: s("lo1")? as f32,
            inv1: s("inv1")? as f32,
            n1: u("n1")?,
            dac_bits: u("dac_bits")?,
            pix_shift: u("pix_shift")?,
            uv: u("uv").unwrap_or(1),
        };
        if !(1..=2).contains(&k.uv) {
            return Err("ref1: 変調器の表の組の数は 1 か 2".into());
        }
        if k.dac_bits > 10 || k.pix_shift + 3 * k.dac_bits > 32 {
            return Err("ref1: 画素のビットの位置が想定外".into());
        }
        if u("NN")? != 4 || k.nf > 4 || k.j > 4 || k.hb < 3 || k.hy < k.j + 3 || 64 % k.p != 0 || !k.n.is_multiple_of(k.seg) {
            return Err("ref1: 想定していない次元".into());
        }
        let a = LinearBlock::load(gpu, bd, "a")?;
        let b = LinearBlock::load(gpu, bd, "b")?;
        let nb = LinearBlock::load(gpu, bd, "n")?;
        if a.n() != k.n || b.n() != k.n || nb.n() != k.n || a.p != 5 || b.p != 3 || nb.p != 3 || b.n_sig != k.r || nb.n_sig != 4 {
            return Err("ref1: 線形ブロックの次元が合いません".into());
        }
        let pk = bd.shape("ref1.mod_pk")?;
        if pk != [(k.uv * k.p) as usize, k.ns as usize, k.ns as usize, 4 * k.nv as usize] {
            return Err("ref1: 変調器の表の大きさが合いません".into());
        }
        mod_slots(&k, bd)?;
        let n = k.n as u64;
        let bits = gpu.storage("bits", 4 * (k.hb as u64 + n));
        gpu.write(&bits, 0, &bd.u32("ref1.bits_hist")?);
        let ya = gpu.storage("ya", 4 * 5 * (k.hy as u64 + n));
        gpu.write(&ya, 0, &f("ya_hist")?);
        let nl = gpu.upload("nl", &f("N0")?);
        let mtex = mod_tex(gpu);
        let fp = crate::ref2::FramePhase::new(gpu, k.n % k.p, k.p);
        let src_mod = mod_src(&k, bd, mtex, fp.moves())?;
        let pkv = bd.u32("ref1.mod_pk")?;
        let (coef, coef_tex) = if mtex {
            (None, Some(gpu.table_tex_u32("mod_pk", k.ns * k.nv, k.uv * k.p * k.ns, &pkv)?))
        } else {
            (Some(gpu.upload("mod_pk", &pkv)), None)
        };
        let (src_out, out_wg, fused) = out_kernels(&k, bd, "ref1", OutIn::Ref1, &nb, gpu.tex_tables, gpu.adreno)?;
        let (tab, tab_tex) = out_table(gpu, &k, &f("tab")?)?;
        // Ref-3: RGB の入力のクランプと線形ブロック x
        let clamp = if bd.has("ref3.E") { Some(crate::ref3::Clamp::load(gpu, bd, k.n, k.hb, k.dac_bits, k.pix_shift)?) } else { None };
        Ok(Ref1 {
            n: k.n,
            passes: k.passes,
            tbits: gpu.upload("tbits", &bd.u32("ref1.tbits")?),
            pix: gpu.upload("pix", &bd.i32("ref1.pix")?),
            pix_in: Pixels::load(gpu, bd)?,
            bits,
            ya,
            offa: gpu.upload("off_a", &f("off_a")?),
            coef,
            coef_tex,
            ce: gpu.storage("ce", 4 * k.r as u64 * n),
            kw: gpu.storage("kw", 16 * (k.warm as u64 + n)),
            yb: gpu.storage("yb", 12 * n),
            qn: gpu.storage("qn", if fused { 16 } else { 12 * n }),
            qc: gpu.storage("qc", 16),
            qh: gpu.storage("qh", 12 * k.warm as u64),
            qt: gpu.storage("qt", 12 * k.warm as u64),
            tab,
            tab_tex,
            nl,
            gz: gpu.upload("gz", &f("Gz")?),
            gn: gpu.upload("gn", &f("Gn")?),
            y: gpu.storage("y", 4 * n),
            oor: gpu.storage("oor", 16),
            nout: out_nout(gpu, &k, &nb, fused),
            src_mod,
            src_out,
            out_wg,
            fused,
            fp,
            clamp,
            a,
            b,
            nb,
            k,
        })
    }

    /// 1 フレームの操作の並び。first: 最初のフレーム (前の履歴がないので、先頭の値で埋める)。
    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, first: bool) -> Res<Program> {
        let k = &self.k;
        let n = k.n;
        let mut prog = Program::default();
        // 1. ビット (Ref-3 はクランプの写像のワークグループの合成も)
        let mut bufs: Vec<&wgpu::Buffer> = vec![&self.tbits, &self.pix, &self.pix_in.raw, &self.pix_in.pal, &self.pix_in.fmt, &self.bits];
        let src = match &self.clamp {
            Some(cl) => {
                bufs.push(&cl.ca);
                bufs.extend(cl.extra());
                crate::ref3::bits_clamp_src(n, k.hb, k.dac_bits, k.pix_shift, &code_src(k.dac_bits), &cl.map_src(7))
            }
            None => bits_src(k),
        };
        let p = pipes.get(gpu, "ref1.bits", &src)?;
        prog.dispatch(gpu, "ref1.bits", &p, &bufs, [n.div_ceil(256), 1, 1]);
        // 2. 線形ブロック a (Ref-3 はクランプの V_x → 線形ブロック x を足す)
        prog.append(self.a.program(gpu, pipes, &self.bits, k.hb, &self.ya, k.hy, Some(&self.offa))?);
        if let Some(cl) = &self.clamp {
            prog.append(cl.program(gpu, pipes, &self.bits, &self.ya, k.hy)?);
        }
        // 3. 変調器
        let p = pipes.get(gpu, "ref1.mod", &self.src_mod)?;
        let mut bufs: Vec<&wgpu::Buffer> = vec![&self.ya, &self.bits];
        if let Some(c) = &self.coef {
            bufs.push(c);
        }
        bufs.extend([&self.ce, &self.kw, &self.oor]);
        if self.fp.moves() {
            bufs.push(&self.fp.buf);
        }
        let tex: Vec<&Tex> = self.coef_tex.iter().collect();
        prog.dispatch_tex(gpu, "ref1.mod", &p, &bufs, &tex, [n.div_ceil(63), 1, 1]);
        // 4. 線形ブロック b
        prog.append(self.b.program(gpu, pipes, &self.ce, 0, &self.yb, 0, None)?);
        // 5. 固定点
        let p = pipes.get(gpu, "ref1.qconst", &qconst_src(self.nb.c))?;
        prog.dispatch(gpu, "ref1.qconst", &p, &[&self.nb.z0, &self.gz, &self.gn, &self.nl, &self.qc], [1, 1, 1]);
        let nseg = n / k.seg;
        for it in 0..k.passes {
            let later = it > 0;
            let p = pipes.get(gpu, "ref1.out", &self.src_out[(first as usize) | ((later as usize) << 1)])?;
            // qN: 1 回目は一定 (qconst)。2 回目からは行ごと (融合ならチャンクの先頭の状態 w)
            let q = match (later, self.fused) {
                (false, _) => &self.qc,
                (true, false) => &self.qn,
                (true, true) => &self.nb.w,
            };
            let pc = if self.fused { self.nb.pc() } else { &self.qc };
            let mut bufs = vec![&self.kw, &self.ya, &self.yb, q, &self.qh];
            bufs.extend(self.tab.iter());
            bufs.extend([&self.nl, &self.y, &self.nout, &self.qt, pc, &self.oor]);
            let tex: Vec<&Tex> = self.tab_tex.iter().collect();
            prog.dispatch_tex(gpu, "ref1.out", &p, &bufs, &tex, [nseg.div_ceil(self.out_wg), 1, 1]);
            let last = it + 1 == k.passes;
            if self.fused {
                prog.append(self.nb.program_scan(gpu, pipes, &self.nout, last)?);
            } else {
                prog.append(self.nb.program_opt(gpu, pipes, &self.nout, 0, &self.qn, 0, None, last)?);
            }
        }
        // 6. 履歴
        copy_within(&mut prog, &self.bits, n, 0, k.hb)?;
        copy_within(&mut prog, &self.ya, 5 * n, 0, 5 * k.hy)?;
        copy_within(&mut prog, &self.kw, 4 * n, 0, 4 * k.warm)?;
        if let Some(cl) = &self.clamp {
            cl.history(&mut prog)?;
        }
        prog.defer(&self.qt, 0, &self.qh, 0, 3 * k.warm);
        let nl_off = if self.fused { nseg * self.nb.c } else { 4 * (n - 1) };
        prog.defer(&self.nout, nl_off, &self.nl, 0, 4);
        Ok(prog)
    }
}

/// 映像チップの出力 (画素) の受け口: ホストの形式の画素の配列、パレット、形式 (`PIX_*`)。Ref-1 と軽い版で共有する。
#[derive(Clone)]
pub struct Pixels {
    pub pw: u32,
    pub ph: u32,
    pub dac_bits: u32,
    pub raw: wgpu::Buffer,
    pub pal: wgpu::Buffer,
    pub fmt: wgpu::Buffer,
}

impl Pixels {
    /// `ref1.pw`・`ref1.ph`・`ref1.dac_bits` と最初の画素 `ref1.pix_raw` (DAC のコード。`ref1.pix_fmt` が PIX_CODE16 (既定、
    /// 2 画素 / 語) か PIX_CODE32 (3B > 16 の広い DAC、1 画素 / 語)) を読む。
    pub fn load(gpu: &Gpu, bd: &Bundle) -> Res<Pixels> {
        let dac_bits = bd.uint("ref1.dac_bits")?;
        let fmt = if bd.has_scalar("ref1.pix_fmt") { bd.uint("ref1.pix_fmt")? } else { PIX_CODE16 };
        if dac_bits > 10 || (fmt == PIX_CODE16 && 3 * dac_bits > 16) || (fmt != PIX_CODE16 && fmt != PIX_CODE32) {
            return Err("ref1: DAC のビット数か最初の画素の形式が想定外".into());
        }
        Pixels::load_with(gpu, bd, "ref1", fmt, dac_bits)
    }

    /// `{pre}.pw`・`{pre}.ph` と最初の画素 `{pre}.pix_raw` (形式 fmt で詰めた語) を読む。dac_bits は `pixel_size` が返す値
    /// (Ref-2 は 0: 画素は回路のパレットの番号)。
    pub fn load_with(gpu: &Gpu, bd: &Bundle, pre: &str, fmt: u32, dac_bits: u32) -> Res<Pixels> {
        let (pw, ph) = (bd.uint(&format!("{pre}.pw"))?, bd.uint(&format!("{pre}.ph"))?);
        let raw = gpu.storage("pix_raw", 4 * (pw * ph) as u64);
        let init = bd.u32(&format!("{pre}.pix_raw"))?;
        if init.len() > (pw * ph) as usize {
            return Err(format!("{pre}: 最初の画素が大きすぎます"));
        }
        gpu.write(&raw, 0, &init);
        Ok(Pixels { pw, ph, dac_bits, raw, pal: gpu.storage("palette", 4 * 256), fmt: gpu.upload("pix_fmt", &[fmt, 0, 0, 0]) })
    }

    /// 映像チップの出力の大きさ: (横の画素数、行数、DAC のビット数)。
    pub fn pixel_size(&self) -> (u32, u32, u32) {
        (self.pw, self.ph, self.dac_bits)
    }

    /// 次のフレームから使う画素を書く (書くまでは前の画素のまま)。stride は行の間隔 (バイト)。
    pub fn set_pixels(&self, gpu: &Gpu, data: &[u8], format: u32, width: u32, height: u32, stride: usize) -> Res<()> {
        let mut v = Vec::new();
        self.pack(&mut v, data, format, width, height, stride)?;
        self.upload(gpu, &v, format);
        Ok(())
    }

    /// 画素を確かめて、行を詰めた配列 (長さは 4 の倍数) を out に作る (`upload` で GPU に書く)。
    pub fn pack(&self, out: &mut Vec<u8>, data: &[u8], format: u32, width: u32, height: u32, stride: usize) -> Res<()> {
        let bpp = match format {
            PIX_RGBA8 => 4,
            PIX_CODE16 if 3 * self.dac_bits <= 16 => 2,
            PIX_CODE16 => return Err(format!("DAC のコード ({} ビット × 3) は u16 に収まりません (CSRT_PIX_CODE32 を使う)", self.dac_bits)),
            PIX_INDEX8 => 1,
            PIX_CODE32 => 4,
            _ => return Err(format!("画素の形式 {format} は知りません")),
        };
        if (width, height) != (self.pw, self.ph) {
            return Err(format!("画素の大きさ {width}×{height} が回路 ({}×{}) と違います", self.pw, self.ph));
        }
        let (w, h) = (width as usize * bpp, height as usize);
        if stride < w || data.len() < stride * (h - 1) + w {
            return Err("画素の配列が短いか、行の間隔が横幅より短い".into());
        }
        out.clear();
        if stride == w {
            out.extend_from_slice(&data[..w * h]);
        } else {
            for r in 0..h {
                out.extend_from_slice(&data[r * stride..r * stride + w]);
            }
        }
        out.resize((w * h).next_multiple_of(4), 0);
        Ok(())
    }

    /// `pack` で詰めた画素を書く。
    pub fn upload(&self, gpu: &Gpu, packed: &[u8], format: u32) {
        gpu.write(&self.raw, 0, packed);
        gpu.write(&self.fmt, 0, &[format]);
    }

    /// パレット (RGBA8、R が下位のバイト。PIX_INDEX8 で引く。256 個まで)。
    pub fn set_palette(&self, gpu: &Gpu, rgba: &[u32]) -> Res<()> {
        check_palette(rgba)?;
        gpu.write(&self.pal, 0, rgba);
        Ok(())
    }
}

pub fn check_palette(rgba: &[u32]) -> Res<()> {
    if rgba.is_empty() || rgba.len() > 256 {
        return Err("パレットは 1〜256 個".into());
    }
    Ok(())
}

/// WGSL: 画素 p の DAC のコード (r | g << B | b << 2B)。RAW・PAL・PF (`Pixels` の raw・pal・fmt) を束縛してある前提。
/// RGBA8 の量子化は `TimingGenerator.quantize` と同じ rint(v / 255 · top) (v · top / 255 は半端にならない)。
pub fn code_src(bb: u32) -> String {
    let top = (1u32 << bb) - 1;
    format!(
        r#"fn q(v: u32) -> u32 {{ return (v * {top2}u + 255u) / 510u; }}
fn code(p: u32) -> u32 {{
  let f = PF[0];
  if (f == 1u) {{ return (RAW[p >> 1u] >> ((p & 1u) * 16u)) & 0xffffu; }}
  if (f == 3u) {{ return RAW[p]; }}
  var c: u32;
  if (f == 2u) {{ c = PAL[(RAW[p >> 2u] >> ((p & 3u) * 8u)) & 0xffu]; }} else {{ c = RAW[p]; }}
  return q(c & 0xffu) | (q((c >> 8u) & 0xffu) << {bb}u) | (q((c >> 16u) & 0xffu) << {bb2}u);
}}
"#,
        top2 = 2 * top,
        bb2 = 2 * bb
    )
}

/// 論理出力のビット: タイミング (表) | 画素 (ホストの形式 → DAC のコード → ビットの位置)。
fn bits_src(k: &Consts) -> String {
    let (n, hb, bb, sh) = (k.n, k.hb, k.dac_bits, k.pix_shift);
    format!(
        r#"@group(0) @binding(0) var<storage, read> TB: array<u32>;
@group(0) @binding(1) var<storage, read> PIX: array<i32>;
@group(0) @binding(2) var<storage, read> RAW: array<u32>;
@group(0) @binding(3) var<storage, read> PAL: array<u32>;
@group(0) @binding(4) var<storage, read> PF: array<u32>;
@group(0) @binding(5) var<storage, read_write> BITS: array<u32>;
{code}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = g.x;
  if (i >= {n}u) {{ return; }}
  var b = TB[i];
  let p = PIX[i];
  if (p >= 0) {{ b = b | ((code(u32(p)) & {mask}u) << {sh}u); }}
  BITS[{hb}u + i] = b;
}}
"#,
        code = code_src(bb),
        mask = (1u32 << (3 * bb)) - 1
    )
}

pub(crate) fn qconst_src(c: u32) -> String {
    format!(
        r#"@group(0) @binding(0) var<storage, read> Z0: array<f32>;
@group(0) @binding(1) var<storage, read> GZ: array<f32>;
@group(0) @binding(2) var<storage, read> GN: array<f32>;
@group(0) @binding(3) var<storage, read> NL: array<f32>;
@group(0) @binding(4) var<storage, read_write> QC: array<f32>;
@compute @workgroup_size(4)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {{
  let o = lid.x;
  if (o >= 3u) {{ return; }}
  var acc = 0.0;
  for (var i = 0u; i < {c}u; i = i + 1u) {{ acc = fma(Z0[i], GZ[i * 3u + o], acc); }}
  for (var j = 0u; j < 4u; j = j + 1u) {{ acc = fma(NL[j], GN[j * 3u + o], acc); }}
  QC[o] = acc;
}}
"#
    )
}

/// 変調器: 1 ワークグループが 64 本 (63 行 + 前の 1 行の重なり)。レーンは位相ごとにまとめる (表の同じ場所を引くので)。
/// 変調器の表の項 (チャンネル t、成分 jc)。4 個ずつ vec4 に詰めてある。t = −1 は詰め物。
/// jc = 0 が F、jc ≥ 1 が記憶の補正 H (差 s'(k − 2 − jc) − s'(k − 2) に掛かる)。
/// 変調器の表の 1 セルの u32 の枠 (`export.mod_terms`)。
#[derive(Clone, Copy)]
enum ModSlot {
    /// f32 の項 (チャンネル t、成分 j)
    F32(u32, u32),
    /// 16 ビットの項 (t, j, 刻みの指数 e) を下位・上位に。上位は空きのことがある
    Q16((u32, u32, i32), Option<(u32, u32, i32)>),
    Pad,
}

fn mod_slots(k: &Consts, bd: &Bundle) -> Res<Vec<ModSlot>> {
    let raw = bd.i32("ref1.mod_slots")?;
    if raw.len() != 7 * 4 * k.nv as usize {
        return Err("ref1: 変調器の表の枠の数が合いません".into());
    }
    let ok = |t: i32, j: i32| t >= 0 && t < k.nt as i32 && j >= 0 && j < k.j as i32;
    let oke = |e: i32| (-100..=100).contains(&e);
    raw.chunks(7)
        .map(|c| match c[0] {
            0 if ok(c[1], c[2]) => Ok(ModSlot::F32(c[1] as u32, c[2] as u32)),
            1 if ok(c[1], c[2]) && oke(c[3]) && (c[4] == -1 || (ok(c[4], c[5]) && oke(c[6]))) => Ok(ModSlot::Q16(
                (c[1] as u32, c[2] as u32, c[3]),
                if c[4] < 0 { None } else { Some((c[4] as u32, c[5] as u32, c[6])) },
            )),
            2 => Ok(ModSlot::Pad),
            _ => Err("ref1: 変調器の表の枠が範囲の外です".into()),
        })
        .collect()
}

/// 変調器の表をテクスチャから読むか (既定は `Gpu::tex_tables`。調整用に環境変数 CSRT_TEX_MOD = 0 / 1)
fn mod_tex(gpu: &Gpu) -> bool {
    match std::env::var("CSRT_TEX_MOD").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => gpu.tex_tables,
    }
}

/// tex: 表をテクスチャ COEFT (束縛はバッファの後ろ) から読む。読む値と足す順はバッファと同じだが、ドライバの式の縮約の
/// 選び方が変わり、表示が f32 の丸めの分だけ違うことがある (`test_mod_tex_matches_buffer`)。
/// fp: 処理の先頭の相 FP[0] を足す (n が P の倍数でないとき。束縛はバッファの最後、テクスチャの前)。
fn mod_src(k: &Consts, bd: &Bundle, tex: bool, fp: bool) -> Res<String> {
    let (r, nt, nf, j) = (k.r as usize, k.nt as usize, k.nf as usize, k.j as usize);
    let slots = mod_slots(k, bd)?;
    let q0 = bd.f32("ref1.Q0")?;
    let ec = bd.f32("ref1.ec")?;
    let wf = bd.f32("ref1.WF")?; // (F, R)
    let wlw = bd.f32("ref1.wl_w")?; // (タップ, F)
    let taps = bd.u32("ref1.wl_taps")?;
    let wlop = bd.f32("ref1.wl_op")?;
    // 区間内のエッジの位置が相で変わる (fc85): F 群への論理入力の重みも相ごと (相, タップ, F)。相は語のサンプルの処理の先頭からの番号 mod wph
    let wph = if bd.has_scalar("ref1.wl_ph") { bd.uint("ref1.wl_ph")? } else { 1 };
    let ntap = taps.len() / 2;
    let wlp = if wph > 1 { bd.f32("ref1.wl_wp")? } else { Vec::new() };
    if wph == 0 || wph > 32 || !k.n.is_multiple_of(wph) || (wph > 1 && wlp.len() != wph as usize * ntap * nf) {
        return Err("ref1: F 群への論理入力の相の重みの大きさが合いません".into());
    }
    let mut s = String::new();
    let _ = write!(
        s,
        r#"@group(0) @binding(0) var<storage, read> YA: array<f32>;
@group(0) @binding(1) var<storage, read> BITS: array<u32>;
{bind}
const N: i32 = {n};
const HY: i32 = {hy};
const HB: i32 = {hb};
const NS: i32 = {ns};
const P: u32 = {p}u;
const LO: f32 = {lo};
const INV: f32 = {inv};
var<workgroup> ZS: array<f32, 64>;
var<workgroup> WC: atomic<u32>;
{BSPLINE}
fn sv(w: u32, m: i32) -> f32 {{ return YA[u32(HY + m) * 5u + w]; }}
fn spf(a: f32, b: f32, c: f32) -> f32 {{ return b - (c - 2.0 * b + a) / 12.0; }}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let l = lid.x;
  let pos = P * (l % (64u / P)) + l / (64u / P);
  let k = i32(wid.x) * 63 - 1 + i32(pos);
  let valid = k < N;
"#,
        n = k.n,
        hy = k.hy,
        hb = k.hb,
        ns = k.ns,
        p = k.p,
        lo = lit(k.lo),
        inv = lit(k.inv),
        bind = {
            let mut v = Vec::new();
            if !tex {
                v.push("var<storage, read> COEF: array<vec4<u32>>;");
            }
            v.extend(["var<storage, read_write> CE: array<f32>;", "var<storage, read_write> KW: array<vec4<f32>>;", "var<storage, read_write> OOR: array<atomic<u32>>;"]);
            if fp {
                v.push("var<storage, read> FP: array<u32>;");
            }
            if tex {
                v.push("var COEFT: texture_2d<u32>;");
            }
            v.iter().enumerate().map(|(i, d)| format!("@group(0) @binding({}) {d}", i + 2)).collect::<Vec<_>>().join("\n")
        }
    );
    for t in 0..nt {
        let _ = writeln!(s, "  var tot{t} = 0.0;");
    }
    // 表の範囲外 (B スプラインが正しく効く u ∈ [1, NS − 2] の外。U か V の s0)。自分の行 (pos > 0) だけ数える
    let _ = writeln!(s, "  var oor = false;\n  if (valid) {{");
    let ns3 = j + 3; // s のサンプル k − 2 − J .. k
    for w in 0..2 {
        let _ = writeln!(s, "    {{");
        for q in 0..ns3 {
            let _ = writeln!(s, "      let a{q} = sv({w}u, k - {}{});", 2 + j, if q > 0 { format!(" + {q}") } else { String::new() });
        }
        // s' (k − 1 − J + q) = spf(a_q, a_{q+1}, a_{q+2})、q = 0..J
        for q in 0..=j {
            let _ = writeln!(s, "      let sp{q} = spf(a{q}, a{}, a{});", q + 1, q + 2);
        }
        // s0 = s'(k − 1) = sp_J、s1 = s'(k − 2) = sp_{J−1}、記憶 s'(k − 2 − jj) = sp_{J−1−jj}
        let mut fac = vec!["1.0".to_string()];
        for jj in 1..j {
            fac.push(format!("sp{} - s1", j - 1 - jj));
        }
        while fac.len() < 4 {
            fac.push("0.0".into());
        }
        let _ = writeln!(
            s,
            r#"      let s0 = sp{j};
      let s1 = sp{jm};
      let fac = vec4<f32>({f});
      let ph = {ph};
      let u0 = (s0 - LO) * INV;
      oor = oor || u0 < 1.0 || u0 > f32(NS - 2);
      let i0 = clamp(i32(floor(u0)), 1, NS - 3);
      let wa = bw(clamp(u0 - f32(i0), 0.0, 1.0));
      let u1 = (s1 - LO) * INV;
      let i1 = clamp(i32(floor(u1)), 1, NS - 3);
      let wb = bw(clamp(u1 - f32(i1), 0.0, 1.0));
      for (var ia = 0; ia < 4; ia = ia + 1) {{
        for (var ib = 0; ib < 4; ib = ib + 1) {{
          let wf = (wa[ia] * wb[ib]) * fac;
          {base}"#,
            jm = j - 1,
            f = fac.join(", "),
            ph = if k.uv == 2 {
                // U と V で別の表 (後ろの P 相が V)
                format!("(u32(k + 1) + {}u{} + P - 1u) % P + {}u", k.ph0, if fp { " + FP[0]" } else { "" }, w * k.p)
            } else {
                // V は U の表を位相 +2 で引く
                format!("(u32(k + 1) + {}u{} + {}u + P - 1u) % P", k.ph0, if fp { " + FP[0]" } else { "" }, 2 * w)
            },
            base = if tex {
                format!("let tr = i32(ph) * NS + i0 - 1 + ia;\n          let tc = (i1 - 1 + ib) * {};", k.nv)
            } else {
                format!("let base = u32(((i32(ph) * NS + i0 - 1 + ia) * NS + i1 - 1 + ib) * {});", k.nv)
            }
        );
        // 詰めた項 (チャンネル t、成分 jc): tot_t += (wab · fac_jc) · 係数。fac_0 = 1 (F)。
        // 16 ビットの項 qq: bitcast<f32>(qq | 0x4b000000) = 2^23 + qq を fma(·, 2^e, −(2^23 + 2^15) · 2^e) で
        // (qq − 2^15) · 2^e に戻す (2 の冪の倍なので厳密)
        for (v, quad) in slots.chunks(4).enumerate() {
            if quad.iter().all(|q| matches!(q, ModSlot::Pad)) {
                continue;
            }
            if tex {
                let _ = writeln!(s, "          let c{v} = textureLoad(COEFT, vec2<i32>(tc + {v}, tr), 0);");
            } else {
                let _ = writeln!(s, "          let c{v} = COEF[base + {v}u];");
            }
            for (e, sl) in quad.iter().enumerate() {
                let x = V4[e];
                match *sl {
                    ModSlot::F32(t, jc) => {
                        let _ = writeln!(s, "          tot{t} = fma(wf[{jc}], bitcast<f32>(c{v}.{x}), tot{t});");
                    }
                    ModSlot::Q16(lo, hi) => {
                        let halves = [Some((lo, format!("c{v}.{x} & 0xffffu"))), hi.map(|h| (h, format!("c{v}.{x} >> 16u")))];
                        for ((t, jc, ex), w) in halves.into_iter().flatten() {
                            let sc = (ex as f64).exp2();
                            let _ = writeln!(
                                s,
                                "          tot{t} = fma(wf[{jc}], fma(bitcast<f32>(({w}) | 0x4b000000u), {}, {}), tot{t});",
                                lit(sc as f32),
                                lit((-8421376.0 * sc) as f32)
                            );
                        }
                    }
                    ModSlot::Pad => {}
                }
            }
        }
        let _ = writeln!(s, "        }}\n      }}\n    }}");
    }
    let _ = writeln!(
        s,
        "    if (oor && pos > 0u) {{\n      atomicAdd(&WC, 1u);\n    }}\n  }}\n  ZS[pos] = tot{r};\n  workgroupBarrier();\n  if (l == 0u) {{\n    let c = atomicLoad(&WC);\n    if (c > 0u) {{\n      atomicAdd(&OOR[0], c);\n    }}\n  }}\n  if (valid && pos > 0u) {{\n    let zp = ZS[pos - 1u];\n    let row = u32(k);"
    );
    for t in 0..r {
        let _ = writeln!(s, "    let ce{t} = tot{t} + zp * {} - {};", lit(q0[t]), lit(ec[t]));
        let _ = writeln!(s, "    CE[row * {r}u + {t}u] = ce{t};");
    }
    // F 群への駆動: 論理入力の分 (ビット、サンプル K − 2 + k と前) + WF ce
    let _ = writeln!(s, "    let bn = BITS[u32(HB + k - 2)];\n    let bp = BITS[u32(HB + k - 3)];");
    let op: Vec<String> = (0..4).map(|d| if d < nf { lit(-wlop[d]) } else { "0.0".into() }).collect();
    let _ = writeln!(s, "    var kw = vec4<f32>({});", op.join(", "));
    let v4 = |row: &[f32]| format!("vec4<f32>({})", (0..4).map(|d| if d < nf { lit(row[d]) } else { "0.0".into() }).collect::<Vec<_>>().join(", "));
    if wph > 1 {
        // 語 bn のサンプル (k − 2) の相の印
        let _ = writeln!(s, "    let phm = 1u << (u32(k + {}) % {wph}u);", wph - 2);
    }
    for (ti, tp) in taps.chunks(2).enumerate() {
        let b = if tp[1] == 0 { "bn" } else { "bp" };
        let w = if wph > 1 {
            // 同じ重みの相をまとめる (最も多い重みを既定にして、ほかは相の印で選ぶ)
            let mut groups: Vec<(Vec<u32>, u32)> = Vec::new();
            for q in 0..wph {
                let o = (q as usize * ntap + ti) * nf;
                let row: Vec<u32> = wlp[o..o + nf].iter().map(|v| v.to_bits()).collect();
                match groups.iter_mut().find(|g| g.0 == row) {
                    Some(g) => g.1 |= 1 << q,
                    None => groups.push((row, 1 << q)),
                }
            }
            groups.sort_by_key(|g| std::cmp::Reverse(g.1.count_ones()));
            let row = |g: &(Vec<u32>, u32)| g.0.iter().map(|v| f32::from_bits(*v)).collect::<Vec<_>>();
            if groups.len() == 1 && row(&groups[0]).iter().all(|v| *v == 0.0) {
                continue;
            }
            let mut e = v4(&row(&groups[0]));
            for g in &groups[1..] {
                e = format!("select({e}, {}, (phm & {}u) != 0u)", v4(&row(g)), g.1);
            }
            e
        } else {
            let row = &wlw[ti * nf..(ti + 1) * nf];
            if row.iter().all(|v| *v == 0.0) {
                continue;
            }
            v4(row)
        };
        let _ = writeln!(s, "    kw = kw + f32(({b} >> {}u) & 1u) * {w};", tp[0]);
    }
    let cev = names("ce", r);
    let wfv: Vec<String> = (0..4).map(|d| if d < nf { dot(&wf[d * r..(d + 1) * r], &cev) } else { "0.0".into() }).collect();
    let _ = writeln!(s, "    kw = kw + vec4<f32>({});\n    KW[{}u + row] = kw;\n  }}\n}}", wfv.join(", "), k.warm);
    Ok(s)
}

/// F 群の表を引く式 (4 × 4 セルの 3 次 B スプライン、行 i0 − 1.. と列 i1 − 1..、重み wa・wb)。
/// 足す順はバッファとテクスチャで同じ (読む値も同じなので結果はビット単位で同じ)。
fn tab_lookup(tex: bool) -> String {
    let mut s = String::new();
    if !tex {
        s.push_str("let t0 = u32((i0 - 1) * N1S + i1 - 1);\n      let t1 = t0 + u32(N1S);\n      let t2 = t1 + u32(N1S);\n      let t3 = t2 + u32(N1S);\n      ");
    }
    let ld = |r: usize, c: usize| {
        if tex {
            format!("textureLoad(TABT, vec2<i32>(i1 + {}, i0 + {}), 0)", c as i32 - 1, r as i32 - 1)
        } else if c == 0 {
            format!("TAB[t{r}]")
        } else {
            format!("TAB[t{r} + {c}u]")
        }
    };
    let rows: Vec<String> = ["wa.x", "wa.y", "wa.z", "wa.w"]
        .iter()
        .enumerate()
        .map(|(r, wr)| {
            let cols: Vec<String> = ["wb.x", "wb.y", "wb.z", "wb.w"].iter().enumerate().map(|(c, wc)| format!("{} * {wc}", ld(r, c))).collect();
            format!("{wr} * ({})", cols.join(" + "))
        })
        .collect();
    s.push_str(&format!("let acc = {};", rows.join("\n              + ")));
    s
}

/// 出力段のカーネルのワークグループのメモリの上限 (wgpu が保証する既定の下限。低い性能の GPU でも動くように)。
const OUT_SHARED_MAX: u32 = 16384;

/// 出力段の F 群のカーネルの入力の形。
#[derive(Clone, Copy)]
pub(crate) enum OutIn {
    /// Ref-1: KW (vec4、前に warm 行)、YA (5 語 / 行、q は 2..4。行 HY + ii − 2)、YB (3 語 / 行)
    Ref1,
    /// 線形ブロック a の出力だけ (p 語 / 行: q0, q1, r, kw0.. (|F| 個)。行 HY + ii、遅れなし)。
    /// ウォームアップの前のフレームの行の kw も YA の履歴から読む (HY ≥ WARM)。Ref-2
    Ya { p: u32 },
}

/// 出力段の F 群のカーネル (最初のフレームか、2 回目以降か の 4 通り)、ワークグループの大きさ、線形ブロック n を融合したか。
/// tex: 表をテクスチャから読む (`Gpu::tex_tables`。束縛は TAB を抜いた残りのバッファの後ろ)。
/// adreno: Adreno のアダプタ (表が大きいときの B の既定)。
pub(crate) fn out_kernels(k: &Consts, bd: &Bundle, pre: &str, inp: OutIn, nb: &LinearBlock, tex: bool, adreno: bool) -> Res<([String; 4], u32, bool)> {
    // 線形ブロック n の融合: 漸化式のブロックで、チャンクが区間と同じ (行 0 から)、入力は遅れのない N、直達項は 0
    let rf = if nb.l == k.seg && nb.s == k.n / k.seg && nb.h == 0 { nb.rec_fuse(4) } else { None };
    let fz = rf.as_ref().map(|r| (r, nb.c));
    let mut src_out: [String; 4] = Default::default();
    let env = |nm: &str, d: u32| std::env::var(nm).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    // 区間 28 で、n を融合するなら W 32・B 2、しないなら W 16・B 8 (PLAN §9)。
    // - RTX 3090 Ti: 融合は B 8 と B 2 がほぼ同じ (Ref-2 90 → 94 µs、モード C 167 → 150 µs)。融合しない (モード A) は B 2 で遅い
    //   (200 → 255 µs)。
    // - Adreno (Snapdragon G3x Gen 2): Ref-2 の F 群が B 8 → 2 で 1 GHz 換算 1.92 → 1.17 ms。モード C (1 GHz) は変わらない。
    //   表が大きい (3.9 MB の Ref-1) と B 4 が速い: モード C の F 群 2 回が B 2 → 4 で 1.88 → 1.43 ms (680 MHz の計測どうし)。
    //   表が小さい (0.25 MB の Ref-2) と B 2 が速い (B 4 で 1.02 → 1.22 ms)。RTX 3090 Ti のモード C は B 4 で遅い (74 → 94 µs)。
    // 共有メモリは (融合なら 36 B、しないなら 52 B) × W × (B | 1)
    let big = k.n0 as u64 * k.n1 as u64 * 16 > 1 << 20;
    let out_wg = env("CSRT_OUT_WG", if fz.is_some() { 32 } else { 16 });
    let out_blk = env("CSRT_OUT_B", if fz.is_none() { 8 } else if adreno && big { 4 } else { 2 });
    let slot_b = if fz.is_some() { 36 } else { 52 };
    if out_wg == 0 || out_blk == 0 || slot_b * out_wg * (out_blk | 1) > OUT_SHARED_MAX {
        return Err(format!("{pre}: 出力段のワークグループのメモリが 16 KB を超えます (CSRT_OUT_WG・CSRT_OUT_B)"));
    }
    if let OutIn::Ya { p } = inp {
        if p < 3 + k.nf || k.hy < k.warm {
            return Err(format!("{pre}: 線形ブロック a の出力 ({p} 語) か履歴 ({} 行) が足りません", k.hy));
        }
    }
    for (i, sv) in src_out.iter_mut().enumerate() {
        // 数えるのは固定点の最後の回 (2 回なら later の版、1 回なら最初の版)
        let later = i & 2 == 2;
        *sv = out_src(k, bd, pre, inp, i & 1 == 1, later, later || k.passes == 1, out_wg, out_blk, fz, tex)?;
    }
    Ok((src_out, out_wg, fz.is_some()))
}

/// 出力段の表 (n0 × n1 セルの vec4): `Gpu::tex_tables` ならテクスチャ (幅 n1・高さ n0)、でなければバッファ。
pub(crate) fn out_table(gpu: &Gpu, k: &Consts, tab: &[f32]) -> Res<(Option<wgpu::Buffer>, Option<Tex>)> {
    if tab.len() != 4 * (k.n0 * k.n1) as usize {
        return Err("出力段の表の大きさが合いません".into());
    }
    Ok(if gpu.tex_tables { (None, Some(gpu.table_tex("tab", k.n1, k.n0, tab)?)) } else { (Some(gpu.upload("tab", tab)), None) })
}

/// F 群のカーネルが書く N (融合: チャンクの終端の値 (S × c) と最後の行の N (4)。しないなら行ごとの N)。
pub(crate) fn out_nout(gpu: &Gpu, k: &Consts, nb: &LinearBlock, fused: bool) -> wgpu::Buffer {
    gpu.storage("nout", if fused { 4 * ((k.n / k.seg * nb.c) as u64 + 4) } else { 16 * k.n as u64 })
}

/// OUT の F 群 (区間ごとのウォームアップつきの漸化式、R3 の表)。入力の和 q = yA (2 サンプル遅れ) + yB + qN を中で作る。
/// first: 最初のフレーム (前のフレームの行は先頭の行で代える)。later: 2 回目以降 (1 回目の qN は一定の QC)。
///
/// 1 スレッド = 1 区間で、スレッドごとに SEG 行離れた行を順に読み書きする。そのままでは 1 回の読み出しが W 本の行に散らばり、
/// キャッシュの行を使い切れない (表を引かなくても 2 回で 218 µs かかっていた)。そこで、ワークグループの W 区間の次の B 行ぶんの
/// 入力 (q と kw) をまとめてワークグループのメモリに読み、出力 (y と N) もワークグループのメモリにためてからまとめて書く
/// (隣のスレッドが同じ区間の続きの行を読み書きする)。共有メモリの 1 区間の行は B を奇数にした間隔で並べる (バンクに重ならない)。
///
/// fz: 線形ブロック n を融合する (漸化式のブロックで、チャンク = 区間のとき。`LinearBlock::rec_fuse`)。
/// - N の行も qN の行も読み書きしない。区間 (= n のチャンク) の中で n の漸化式をゼロ状態から自分の N で回し、
///   終端の値 b = x_end · X0 を NX[区間 · NC + 列] に書く (`LinearBlock::program_scan` がチャンクの先頭の状態 w にする)。
/// - 2 回目からの qN は w[区間] · Pc[j] + C x_j (j は区間の中の行。ウォームアップの行は区間の先頭の値)。
/// - 最後の行の N (次のフレームの nk の初期値) は NX[NSEG · NC ..] に書く。
/// count: 表の範囲外の行を数える (固定点の最後の回)。
/// tex: 表をテクスチャ TABT (幅 n1・高さ n0) から読む。束縛はバッファ (TAB を抜く) の後ろ。読む値はバッファと同じ。
#[allow(clippy::too_many_arguments)]
fn out_src(k: &Consts, bd: &Bundle, pre: &str, inp: OutIn, first: bool, later: bool, count: bool, wg: u32, blk: u32,
           fz: Option<(&RecFuse, u32)>, tex: bool) -> Res<String> {
    let nf = k.nf as usize;
    let g = |nm: &str| bd.f32(&format!("{pre}.{nm}"));
    let (ad, bn0, bn1, cv, dvn0, cy, dyn0, dyn1, xf0) =
        (g("Ad")?, g("BN0")?, g("BN1")?, g("Cv")?, g("DvN0")?, g("Cy")?, g("DyN0")?, g("DyN1")?, g("xF0")?);
    let xv = names("x", nf);
    let xtv = names("xt", nf);
    let nkv = comps("nk", 4);
    let npv = comps("np", 4);
    let accv = comps("acc", 4);
    let t_len = k.warm + k.seg;
    let bp = blk | 1; // 共有メモリの 1 区間の間隔 (奇数)
    let fused = fz.is_some();
    let nc = fz.map(|f| f.1).unwrap_or(0);
    let mut s = String::new();
    // 入力の束縛 (Ref-1 は KW・YA・YB、Ya は YA だけ) の後ろに共通の束縛
    let b0 = match inp {
        OutIn::Ref1 => {
            s.push_str(
                "@group(0) @binding(0) var<storage, read> KW: array<vec4<f32>>;\n@group(0) @binding(1) var<storage, read> YA: array<f32>;\n@group(0) @binding(2) var<storage, read> YB: array<f32>;\n",
            );
            3
        }
        OutIn::Ya { .. } => {
            s.push_str("@group(0) @binding(0) var<storage, read> YA: array<f32>;\n");
            1
        }
    };
    let common = [
        "read> QN: array<f32>",
        "read> QH: array<f32>",
        "read> TAB: array<vec4<f32>>",
        "read> NL: array<f32>",
        "read_write> Y: array<f32>",
        if fused { "read_write> NOUT: array<f32>" } else { "read_write> NOUT: array<vec4<f32>>" },
        "read_write> QT: array<f32>",
        "read> PC: array<f32>",
        "read_write> OOR: array<atomic<u32>>",
    ];
    let common: Vec<&str> = common.into_iter().filter(|d| !(tex && d.contains("TAB"))).collect();
    for (i, d) in common.iter().enumerate() {
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, {d};", b0 + i);
    }
    if tex {
        let _ = writeln!(s, "@group(0) @binding({}) var TABT: texture_2d<f32>;", b0 + common.len());
    }
    let q_at = match inp {
        OutIn::Ref1 => {
            "  let ra = (HY + ii - 2u) * 5u;\n  return vec3<f32>(YA[ra + 2u], YA[ra + 3u], YA[ra + 4u]) + vec3<f32>(YB[ii * 3u], YB[ii * 3u + 1u], YB[ii * 3u + 2u]) + qn;"
                .to_string()
        }
        OutIn::Ya { p } => {
            let kwc: Vec<String> = (0..4).map(|d| if d < nf { format!("YA[o + {d}u]") } else { "0.0".into() }).collect();
            format!(
                "  let ra = (HY + ii) * {p}u;\n  return vec3<f32>(YA[ra], YA[ra + 1u], YA[ra + 2u]) + qn;\n}}\n// 線形ブロック a の行 r (履歴を含む) の F 群への駆動\nfn kw_at(r: u32) -> vec4<f32> {{\n  let o = r * {p}u + 3u;\n  return vec4<f32>({});",
                kwc.join(", ")
            )
        }
    };
    let _ = write!(
        s,
        r#"const N: i32 = {n};
const WARM: i32 = {warm};
const SEG: i32 = {seg};
const T: i32 = {t_len};
const HY: u32 = {hy}u;
const N0S: i32 = {n0};
const N1S: i32 = {n1};
const NSEG: u32 = {nseg}u;
const NC: u32 = {nc}u;
const W: u32 = {wg}u;
const B: u32 = {blk}u;
const BP: u32 = {bp}u;
var<workgroup> QS: array<vec4<f32>, {sz}>;
var<workgroup> KS: array<vec4<f32>, {sz}>;
var<workgroup> YS: array<f32, {sz}>;
{ns_decl}{BSPLINE}
fn q_at(ii: u32) -> vec3<f32> {{
  let qn = {qn};
{q_at}
}}
// 行 i (区間の先頭の前のウォームアップは負になりうる) の入力を共有メモリの slot に
fn fetch(i: i32, slot: u32) {{
"#,
        n = k.n,
        warm = k.warm,
        seg = k.seg,
        hy = k.hy,
        n0 = k.n0,
        n1 = k.n1,
        nseg = k.n / k.seg,
        sz = wg * bp,
        ns_decl = if fused { String::new() } else { format!("var<workgroup> NS: array<vec4<f32>, {}>;\n", wg * bp) },
        qn = if fused {
            "vec3<f32>(0.0)"
        } else if later {
            "vec3<f32>(QN[ii * 3u], QN[ii * 3u + 1u], QN[ii * 3u + 2u])"
        } else {
            "vec3<f32>(QN[0], QN[1], QN[2])"
        },
    );
    // kw の行: Ref-1 は KW[WARM + i] (前に warm 行)、Ya は a の出力の行 HY + i (前に HY 行)
    let (kw0, kwf) = match inp {
        OutIn::Ref1 => ("WARM", "KW"),
        OutIn::Ya { .. } => ("i32(HY)", "kw_at"),
    };
    let kwr = |r: &str| if kwf == "KW" { format!("KW[{r}]") } else { format!("kw_at({r})") };
    if first {
        // 前のフレームの行は使わない (先頭の行で代える)
        let _ = writeln!(s, "  let ii = u32(max(i, 0));\n  QS[slot] = vec4<f32>(q_at(ii), 0.0);\n  KS[slot] = {};", kwr(&format!("u32({kw0}) + ii")));
    } else {
        let _ = writeln!(
            s,
            "  if (i < 0) {{\n    let h = u32(WARM + i);\n    QS[slot] = vec4<f32>(QH[h * 3u], QH[h * 3u + 1u], QH[h * 3u + 2u], 0.0);\n    KS[slot] = {};\n  }} else {{\n    QS[slot] = vec4<f32>(q_at(u32(i)), 0.0);\n    KS[slot] = {};\n  }}",
            kwr(&format!("u32({kw0} + i)")),
            kwr(&format!("u32({kw0} + i)"))
        );
    }
    let _ = writeln!(
        s,
        r#"}}
@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  _ = &QH;
  _ = &PC;
  _ = &OOR;
  let l = lid.x;
  let sg0 = wid.x * W;
  let sg = sg0 + l;
  let valid = sg < NSEG;
  let base = i32(sg) * SEG - WARM;
  var oor = 0u;"#
    );
    for (r, v) in xf0.iter().enumerate().take(nf) {
        let _ = writeln!(s, "  var x{r} = {};", lit(*v));
    }
    let _ = writeln!(s, "  var nk = vec4<f32>(NL[0], NL[1], NL[2], NL[3]);\n  var np = nk;");
    // 融合: n の漸化式の状態 (区間の先頭でゼロ)、区間の先頭の状態 w、ウォームアップの行の qN
    let (d, zv) = match fz {
        Some((rf, _)) => (rf.d, names("z", rf.d)),
        None => (0, Vec::new()),
    };
    if fused {
        for zi in &zv {
            let _ = writeln!(s, "  var {zi} = 0.0;");
        }
        let _ = writeln!(s, "  var nlast = nk;");
        if later {
            let _ = writeln!(s, "  let sgc = min(sg, NSEG - 1u);");
            let mut qw = Vec::new();
            for col in 0..nc as usize {
                let _ = writeln!(s, "  let w{col} = QN[sgc * NC + {col}u];");
                qw.push(format!("w{col} * vec3<f32>(PC[{o}u], PC[{o1}u], PC[{o2}u])", o = col * 3 * k.seg as usize, o1 = col * 3 * k.seg as usize + 1, o2 = col * 3 * k.seg as usize + 2));
            }
            let _ = writeln!(s, "  let qw = {};", qw.join(" + "));
        } else {
            let _ = writeln!(s, "  let qc = vec3<f32>(QN[0], QN[1], QN[2]);");
        }
    }
    let _ = writeln!(
        s,
        r#"  for (var it0 = 0; it0 < T; it0 = it0 + i32(B)) {{
    // W 区間 × B 行の入力をまとめて読む: m = l + W j → 区間 m / B の B 行の m % B 番目 (隣のスレッドは続きの行)
    for (var j = 0u; j < B; j = j + 1u) {{
      let m = l + W * j;
      let t = m / B;
      let jj = m % B;
      let it = it0 + i32(jj);
      if (sg0 + t < NSEG && it < T) {{
        fetch(i32(sg0 + t) * SEG - WARM + it, t * BP + jj);
      }}
    }}
    workgroupBarrier();
    for (var jj = 0u; jj < B; jj = jj + 1u) {{
      let it = it0 + i32(jj);
      if (it >= T) {{
        break;
      }}
      let slot = l * BP + jj;
      let kw = KS[slot];
      let i = base + it;"#
    );
    if let Some((rf, _)) = fz {
        // qN を足す (前のフレームの履歴の行は足してある)
        let _ = writeln!(s, "      var qn = vec3<f32>(0.0);");
        let cond = if first { "true" } else { "i >= 0" };
        let _ = writeln!(s, "      if ({cond}) {{");
        if later {
            let mut terms = Vec::new();
            for col in 0..nc as usize {
                let o = col * 3 * k.seg as usize;
                terms.push(format!("w{col} * vec3<f32>(PC[{o}u + jr * 3u], PC[{o}u + jr * 3u + 1u], PC[{o}u + jr * 3u + 2u])"));
            }
            let cz: Vec<String> = (0..3).map(|q| dot(&rf.cm[q * d..(q + 1) * d], &zv)).collect();
            let _ = writeln!(
                s,
                "        if (it >= WARM) {{\n          let jr = u32(it - WARM);\n          qn = {} + vec3<f32>({}, {}, {});\n        }} else {{\n          qn = qw;\n        }}",
                terms.join(" + "),
                cz[0],
                cz[1],
                cz[2]
            );
        } else {
            let _ = writeln!(s, "        qn = qc;");
        }
        let _ = writeln!(s, "      }}\n      let q = QS[slot].xyz + qn;");
    } else {
        let _ = writeln!(s, "      let q = QS[slot].xyz;");
    }
    let _ = writeln!(
        s,
        r#"      if (it >= WARM) {{
        YS[slot] = {cy} + q.z + {yop} + ({dn1}) + ({dn0});{ns}
        if (valid && i >= N - WARM) {{
          let h = u32(i - (N - WARM));
          QT[h * 3u] = q.x;
          QT[h * 3u + 1u] = q.y;
          QT[h * 3u + 2u] = q.z;
        }}
      }}"#,
        cy = dot(&cy, &xv),
        yop = lit(k.y_op),
        dn1 = dot(&dyn1, &nkv),
        dn0 = dot(&dyn0, &npv),
        ns = if fused { "" } else { "\n        NS[slot] = nk;" }
    );
    for r in 0..nf {
        let _ = writeln!(
            s,
            "      let xt{r} = {} + kw.{} + {};",
            dot(&ad[r * nf..(r + 1) * nf], &xv),
            V4[r],
            dot(&bn0[r * 4..(r + 1) * 4], &nkv)
        );
    }
    for v in 0..2 {
        let _ = writeln!(
            s,
            "      let p{v} = {} + q.{} + {};",
            dot(&cv[v * nf..(v + 1) * nf], &xtv),
            V4[v],
            dot(&dvn0[v * 4..(v + 1) * 4], &nkv)
        );
    }
    let _ = writeln!(
        s,
        r#"      let u0 = (p0 - {lo0}) * {inv0};
      let i0 = clamp(i32(floor(u0)), 1, N0S - 3);
      let wa = bw(clamp(u0 - f32(i0), 0.0, 1.0));
      let u1 = (p1 - {lo1}) * {inv1};
      let i1 = clamp(i32(floor(u1)), 1, N1S - 3);
      let wb = bw(clamp(u1 - f32(i1), 0.0, 1.0));
      {cnt}{tab}"#,
        tab = tab_lookup(tex),
        lo0 = lit(k.lo0),
        inv0 = lit(k.inv0),
        lo1 = lit(k.lo1),
        inv1 = lit(k.inv1),
        cnt = if count {
            "if (valid && it >= WARM && (u0 < 1.0 || u0 > f32(N0S - 2) || u1 < 1.0 || u1 > f32(N1S - 2))) {\n        oor = oor + 1u;\n      }\n      "
        } else {
            ""
        }
    );
    for r in 0..nf {
        let _ = writeln!(s, "      x{r} = xt{r} + {};", dot(&bn1[r * 4..(r + 1) * 4], &accv));
    }
    if let Some((rf, _)) = fz {
        // n の漸化式 (この行の N = nk で 1 歩)
        let _ = writeln!(s, "      if (it >= WARM) {{");
        for i in 0..d {
            let _ = writeln!(s, "        let zn{i} = {} + {};", dot(&rf.a[i * d..(i + 1) * d], &zv), dot(&rf.b[i * 4..(i + 1) * 4], &nkv));
        }
        for i in 0..d {
            let _ = writeln!(s, "        z{i} = zn{i};");
        }
        let _ = writeln!(s, "        if (it == T - 1) {{\n          nlast = nk;\n        }}\n      }}");
    }
    let _ = writeln!(
        s,
        r#"      np = nk;
      nk = acc;
    }}
    workgroupBarrier();
    // 出力をまとめて書く (読みと同じ並び)
    for (var j = 0u; j < B; j = j + 1u) {{
      let m = l + W * j;
      let t = m / B;
      let jj = m % B;
      let it = it0 + i32(jj);
      if (sg0 + t < NSEG && it < T && it >= WARM) {{
        let row = u32(i32(sg0 + t) * SEG - WARM + it);
        Y[row] = YS[t * BP + jj];{nw}
      }}
    }}
  }}"#,
        nw = if fused { "" } else { "\n        NOUT[row] = NS[t * BP + jj];" }
    );
    if let Some((rf, _)) = fz {
        // 区間 (= n のチャンク) の終端の値と、最後の行の N
        let _ = writeln!(s, "  if (valid) {{");
        for col in 0..nc as usize {
            let x0c: Vec<f32> = (0..d).map(|i| rf.x0[i * nc as usize + col]).collect();
            let _ = writeln!(s, "    NOUT[sg * NC + {col}u] = {};", dot(&x0c, &zv));
        }
        let _ = writeln!(
            s,
            "    if (sg == NSEG - 1u) {{\n      NOUT[NSEG * NC] = nlast.x;\n      NOUT[NSEG * NC + 1u] = nlast.y;\n      NOUT[NSEG * NC + 2u] = nlast.z;\n      NOUT[NSEG * NC + 3u] = nlast.w;\n    }}\n  }}"
        );
    }
    if count {
        let _ = writeln!(s, "  if (oor > 0u) {{\n    atomicAdd(&OOR[1], oor);\n  }}");
    }
    let _ = writeln!(s, "}}");
    Ok(s)
}

/// 生成側: Ref-1 の回路 (本番) か、軽い版 (モード L、バンドルの `ref1.light`) か、Ref-2 (バンドルの `ref2.*`)。
pub enum Generator {
    Full(Box<Ref1>),
    Light(Box<crate::light::Ref1Light>),
    Ref2(Box<crate::ref2::Ref2>),
}

impl Generator {
    pub fn load(gpu: &Gpu, bd: &Bundle) -> Res<Generator> {
        Ok(if bd.scalar("ref2.n").is_ok() {
            Generator::Ref2(Box::new(crate::ref2::Ref2::load(gpu, bd)?))
        } else if bd.scalar("ref1.light").unwrap_or(0.0) != 0.0 {
            Generator::Light(Box::new(crate::light::Ref1Light::load(gpu, bd)?))
        } else {
            Generator::Full(Box::new(Ref1::load(gpu, bd)?))
        })
    }

    pub fn n(&self) -> u32 {
        match self {
            Generator::Full(r) => r.n,
            Generator::Light(r) => r.n,
            Generator::Ref2(r) => r.n,
        }
    }

    /// 出力 (フレームの n サンプル、75 Ω 終端の電圧)
    pub fn y(&self) -> &wgpu::Buffer {
        match self {
            Generator::Full(r) => &r.y,
            Generator::Light(r) => &r.y,
            Generator::Ref2(r) => &r.y,
        }
    }

    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, first: bool) -> Res<Program> {
        match self {
            Generator::Full(r) => r.program(gpu, pipes, first),
            Generator::Light(r) => r.program(gpu, pipes, first, None),
            Generator::Ref2(r) => r.program(gpu, pipes, first),
        }
    }

    pub fn pixels(&self) -> &Pixels {
        match self {
            Generator::Full(r) => &r.pix_in,
            Generator::Light(r) => &r.pix_in,
            Generator::Ref2(r) => &r.pix_in,
        }
    }

    /// 表の範囲外の数 (u32 × 2: 変調器のサンプル、出力段の行。作ってからの累計で、0 に戻さない)。軽い版は表がない。
    /// Ref-2 は変調器がない (0 のまま)。
    pub fn oor(&self) -> Option<&wgpu::Buffer> {
        match self {
            Generator::Full(r) => Some(&r.oor),
            Generator::Light(_) => None,
            Generator::Ref2(r) => Some(&r.oor),
        }
    }

    /// 映像チップの出力の大きさ: (横の画素数、行数、DAC のビット数)。
    pub fn pixel_size(&self) -> (u32, u32, u32) {
        let p = self.pixels();
        (p.pw, p.ph, p.dac_bits)
    }

    pub fn set_pixels(&self, gpu: &Gpu, data: &[u8], format: u32, width: u32, height: u32, stride: usize) -> Res<()> {
        self.check_format(format)?;
        self.pixels().set_pixels(gpu, data, format, width, height, stride)
    }

    /// 画素の形式がこの生成側で使えるか (Ref-2 は回路のパレットの番号だけ)。
    pub fn check_format(&self, format: u32) -> Res<()> {
        match self {
            Generator::Ref2(_) => crate::ref2::Ref2::check_format(format),
            _ => Ok(()),
        }
    }

    pub fn set_palette(&self, gpu: &Gpu, rgba: &[u32]) -> Res<()> {
        if let Generator::Ref2(_) = self {
            return Err("Ref-2 のパレットは回路で決まっています (画素はパレットの番号)".into());
        }
        self.pixels().set_palette(gpu, rgba)
    }

    /// 線形ブロック n を出力段の F 群に融合したか (本番の Ref-1 と Ref-2)
    pub fn fused(&self) -> bool {
        match self {
            Generator::Full(r) => r.fused,
            Generator::Light(_) => false,
            Generator::Ref2(r) => r.fused,
        }
    }

    pub fn ref2(&self) -> bool {
        matches!(self, Generator::Ref2(_))
    }

    /// 毎回 G1 を送る前に書くフレームの定数 (副搬送波の相: Ref-2 と、1 回の処理で相が進む Ref-1 (480i)。ほかは None)。
    pub fn frame_phase(&self) -> Option<crate::ref2::FramePhase> {
        match self {
            Generator::Ref2(r) => Some(r.frame_phase()),
            Generator::Full(r) if r.fp.moves() => Some(r.fp.clone()),
            _ => None,
        }
    }

    pub fn light(&self) -> bool {
        matches!(self, Generator::Light(_))
    }

    /// 1 フレームの操作の並びで、出力をバッファ dst の位置 off (語) に置く。軽い版は直接書き、Ref-1 は y から写す。
    pub fn program_into(&self, gpu: &Gpu, pipes: &mut Pipelines, first: bool, dst: &wgpu::Buffer, off: u32) -> Res<Program> {
        match self {
            Generator::Full(r) => {
                let mut prog = r.program(gpu, pipes, first)?;
                prog.copy(&r.y, 0, dst, 4 * off as u64, 4 * r.n as u64);
                Ok(prog)
            }
            Generator::Light(r) => r.program(gpu, pipes, first, Some((dst, off))),
            Generator::Ref2(r) => {
                let mut prog = r.program(gpu, pipes, first)?;
                prog.copy(&r.y, 0, dst, 4 * off as u64, 4 * r.n as u64);
                Ok(prog)
            }
        }
    }
}
