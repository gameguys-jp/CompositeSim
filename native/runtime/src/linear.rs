//! 線形ブロックのチャンク並列の厳密評価 (`compositesim/backend/chunked.py` の WGSL 版)。
//!
//! 入力 (信号の列、先頭に H 行の履歴) をチャンク長 L に分け、チャンク s の窓 (行 [s·L − H, s·L + L)) について:
//! 1. b[s] = 窓 · Kc (チャンクが状態に残す分を、モードの座標で)。後処理で 64 チャンクのタイルごとに局所のスキャン
//!    (タイルの先頭を 0 として w に書き、タイルの終わりを E に)。写す列は w[s + h] = b[s]。 … チャンク行列積 1
//! 2. 繰り上がり (モードごとに 1 ワークグループの並列スキャン) → タイルの先頭の状態 Cst
//! 3. 修正: w[r] += μ^j Cst[t] (w[s] = チャンク s の先頭の状態の座標)
//! 4. Y[s] = 窓 · Tw + w[s] · Pc (テプリッツは下三角なので、N のタイルごとに K の範囲を切る) … チャンク行列積 2
//! 5. 次のフレームの z0 = w[S] · M (M = Xe X0)
//!
//! 列は [モード (実: 1 列、複素: 実部・虚部の 2 列)、写す列 (前の j チャンクの寄与、j 行ずらす)]。
//! 係数 (累乗の表を含む) はオフラインに float64 で作って 1 回だけ丸めてある (`compositesim/runtime/export.py`)。

use std::fmt::Write as _;

use crate::bundle::Bundle;
use crate::gpu::{Gpu, Pipelines, Program, Res};

/// チャンク行列積の仕様。
#[derive(Clone, Debug)]
pub struct GemmSpec {
    pub m: u32,
    pub n: u32,
    /// 窓の部分の K (= 窓の行 · n_sig)
    pub ka: u32,
    /// 状態の部分の K (= 列数 c。0 なら無し)
    pub kw: u32,
    /// 入力が u32 のビット (信号 i = ビット i) か。このとき K の刻み BK は n_sig (1 刻み = 窓の 1 行)
    pub bits: bool,
    /// 行 0 の窓の先頭 (f32: 要素、bits: 行)
    pub a_base: u32,
    /// チャンクの間隔 (f32: 要素、bits: 行)
    pub lda: u32,
    pub n_sig: u32,
    /// テプリッツの下三角 (p, H, L)
    pub tri: Option<(u32, u32, u32)>,
    pub c_base: u32,
    pub ldc: u32,
    /// 列 col に OFF[col % off_p] を足す (0 なら足さない)
    pub off_p: u32,
    /// スレッドの並び: N 方向 txn 本 × M 方向 (256 / txn) 本。1 スレッドが tm 行 × tn 列 (4 本ずつ連続、4 の倍数)
    pub txn: u32,
    pub tm: u32,
    pub tn: u32,
    /// 後処理で局所のスキャンをする (C の代わりに w と E に書く)
    pub scan: Option<ScanEpi>,
}

/// 1 回目の行列積の後処理: b を w に書き (走査の列は行 s + 1、写す列は行 s + h)、
/// 64 行のタイルごとに、モードごとの逐次の再帰で上書きする (タイルの先頭を 0 とした局所の値)。タイルの終わりを E に。
#[derive(Clone, Debug)]
pub struct ScanEpi {
    pub s: u32,
    pub c: u32,
    /// スキャンする単位 (実・複素) の数と、写す列の数 (units の後ろ)
    pub nu: u32,
    pub ncopy: u32,
    /// 写す列の先頭の列 (無ければ c)
    pub c_scan: u32,
    /// タイルの数 (= ceil(S / 64))
    pub tiles: u32,
}

impl GemmSpec {
    pub fn tym(&self) -> u32 {
        256 / self.txn
    }
    pub fn bm(&self) -> u32 {
        self.tym() * self.tm
    }
    pub fn bn(&self) -> u32 {
        self.txn * self.tn
    }
    pub fn bk(&self) -> u32 {
        if self.bits { self.n_sig } else { 16 }
    }
}

/// スレッドの行 i (0..tm) のタイル内の位置: (i / 4)·4·tym + ty·4 + i % 4 の定数部分。
fn row_off(i: u32, tym: u32) -> u32 {
    (i / 4) * 4 * tym + i % 4
}

pub fn gemm_src(g: &GemmSpec) -> String {
    let (bm, bn, bk, tym, txn, tm, tn) = (g.bm(), g.bn(), g.bk(), g.tym(), g.txn, g.tm, g.tn);
    assert!(txn * tym == 256 && tm % 4 == 0 && tn % 4 == 0 && bk <= 32);
    let sa = (bm + 4) / 4; // A のタイルの 1 刻みの vec4 の数 (余白 1 本でバンクの衝突を減らす)
    let sb = bn / 4;
    let mut s = String::new();
    let a_ty = if g.bits { "u32" } else { "f32" };
    let mut bind = 0;
    let mut decl = |s: &mut String, txt: &str| {
        let _ = writeln!(s, "@group(0) @binding({bind}) {txt}");
        bind += 1;
    };
    decl(&mut s, &format!("var<storage, read> A: array<{a_ty}>;"));
    decl(&mut s, "var<storage, read> B: array<f32>;");
    if g.kw > 0 {
        decl(&mut s, "var<storage, read> Wst: array<f32>;");
    }
    if g.scan.is_some() {
        decl(&mut s, "var<storage, read_write> Wt: array<f32>;");
        decl(&mut s, "var<storage, read_write> E: array<f32>;");
        decl(&mut s, "var<storage, read> U: array<u32>;");
        decl(&mut s, "var<storage, read> MU: array<f32>;");
    } else {
        decl(&mut s, "var<storage, read_write> C: array<f32>;");
    }
    if g.off_p > 0 {
        decl(&mut s, "var<storage, read> OFF: array<f32>;");
    }
    let _ = writeln!(
        s,
        "const M: u32 = {}u;\nconst N: u32 = {}u;\nconst KA: u32 = {}u;\nconst KW: u32 = {}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;",
        g.m, g.n, g.ka, g.kw
    );
    let _ = writeln!(s, "var<workgroup> As: array<vec4<f32>, {}>;\nvar<workgroup> Bs: array<vec4<f32>, {}>;", bk * sa, bk * sb);
    let _ = writeln!(
        s,
        "@compute @workgroup_size({txn}, {tym}, 1)\nfn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{"
    );
    let _ = writeln!(s, "  let tx = lid.x;\n  let ty = lid.y;\n  let t = ty * {txn}u + tx;\n  let m0 = wid.y * {bm}u;\n  let n0 = wid.x * BN;");
    for i in 0..tm {
        for j in 0..tn {
            let _ = writeln!(s, "  var c{i}_{j} = 0.0;");
        }
    }
    match g.tri {
        Some((p, h, l)) => {
            let _ = writeln!(
                s,
                "  let i_max = min({}u, (n0 + BN - 1u) / {p}u);\n  let kend = min(KA, (i_max + {}u) * {}u);",
                l - 1,
                h + 1,
                g.n_sig
            );
        }
        None => {
            let _ = writeln!(s, "  let kend = KA;");
        }
    }
    let n_bs = (bk * bn).div_ceil(256);
    let n_as = (bm * bk).div_ceil(256);
    let n_rw = bm.div_ceil(256);
    // 窓の部分と状態の部分。次の刻みの値をレジスタに先読みしてから計算する (グローバルの待ちを隠す)
    for part in 0..2 {
        if part == 1 && g.kw == 0 {
            break;
        }
        let kmax = if part == 0 { "kend" } else { "KW" };
        let bits = part == 0 && g.bits;
        let b_row = if part == 0 { "k" } else { "(KA + k)" };
        let a_expr = if part == 0 { format!("A[{}u + s * {}u + k]", g.a_base, g.lda) } else { "Wst[s * KW + k]".to_string() };
        let load = |s: &mut String, kx: &str| {
            if bits {
                for q in 0..n_rw {
                    let _ = writeln!(
                        s,
                        "    {{\n      let mm = t + {}u;\n      let s = m0 + mm;\n      rw{q} = 0u;\n      if (mm < {bm}u && s < M && {kx} < kend) {{ rw{q} = A[{}u + s * {}u + {kx} / BK]; }}\n    }}",
                        q * 256,
                        g.a_base,
                        g.lda
                    );
                }
            } else {
                for i in 0..n_as {
                    let _ = writeln!(
                        s,
                        "    {{\n      let e = t + {}u;\n      let mm = e / BK;\n      let s = m0 + mm;\n      let k = {kx} + e % BK;\n      ra{i} = 0.0;\n      if (mm < {bm}u && s < M && k < {kmax}) {{ ra{i} = {a_expr}; }}\n    }}",
                        i * 256
                    );
                }
            }
            for i in 0..n_bs {
                let _ = writeln!(
                    s,
                    "    {{\n      let e = t + {}u;\n      let k = {kx} + e / BN;\n      let col = n0 + e % BN;\n      rb{i} = 0.0;\n      if (e < BK * BN && k < {kmax} && col < N) {{ rb{i} = B[{b_row} * N + col]; }}\n    }}",
                    i * 256
                );
            }
        };
        if part == 0 {
            for q in 0..n_rw {
                let _ = writeln!(s, "  var rw{q} = 0u;");
            }
            for i in 0..n_as {
                let _ = writeln!(s, "  var ra{i} = 0.0;");
            }
            for i in 0..n_bs {
                let _ = writeln!(s, "  var rb{i} = 0.0;");
            }
        }
        load(&mut s, "0u");
        let _ = writeln!(s, "  for (var k0 = 0u; k0 < {kmax}; k0 = k0 + BK) {{");
        if bits {
            for q in 0..n_rw {
                let _ = writeln!(
                    s,
                    "    {{\n      let mm = t + {}u;\n      if (mm < {bm}u) {{\n        for (var kk = 0u; kk < BK; kk = kk + 1u) {{ As[kk * {sa}u + mm / 4u][mm % 4u] = f32((rw{q} >> kk) & 1u); }}\n      }}\n    }}",
                    q * 256
                );
            }
        } else {
            for i in 0..n_as {
                let _ = writeln!(
                    s,
                    "    {{\n      let e = t + {}u;\n      let mm = e / BK;\n      if (mm < {bm}u) {{ As[(e % BK) * {sa}u + mm / 4u][mm % 4u] = ra{i}; }}\n    }}",
                    i * 256
                );
            }
        }
        for i in 0..n_bs {
            let _ = writeln!(
                s,
                "    {{\n      let e = t + {}u;\n      if (e < BK * BN) {{ Bs[(e / BN) * {sb}u + (e % BN) / 4u][e % 4u] = rb{i}; }}\n    }}",
                i * 256
            );
        }
        let _ = writeln!(s, "    workgroupBarrier();");
        load(&mut s, "(k0 + BK)");
        let _ = writeln!(s, "    for (var kk = 0u; kk < BK; kk = kk + 1u) {{");
        for i4 in 0..tm / 4 {
            let _ = writeln!(s, "      let a{i4} = As[kk * {sa}u + {}u + ty];", i4 * tym);
        }
        for j4 in 0..tn / 4 {
            let _ = writeln!(s, "      let b{j4} = Bs[kk * {sb}u + {}u + tx];", j4 * txn);
        }
        let comp = ["x", "y", "z", "w"];
        for i in 0..tm {
            for j in 0..tn {
                let _ = writeln!(
                    s,
                    "      c{i}_{j} = fma(a{}.{}, b{}.{}, c{i}_{j});",
                    i / 4,
                    comp[(i % 4) as usize],
                    j / 4,
                    comp[(j % 4) as usize]
                );
            }
        }
        let _ = writeln!(s, "    }}\n    workgroupBarrier();\n  }}");
    }
    if let Some(sc) = &g.scan {
        assert!(bn >= sc.c && bm % 64 == 0, "スキャンの後処理は全列が 1 タイル、行は 64 の倍数");
        for i in 0..tm {
            for j in 0..tn {
                let _ = writeln!(
                    s,
                    "  {{\n    let s = m0 + ty * 4u + {}u;\n    let col = tx * 4u + {}u;\n    if (s < M && col < {c}u) {{\n      if (col < {cs}u) {{ Wt[(s + 1u) * {c}u + col] = c{i}_{j}; }} else {{\n        let h = U[({nu}u + col - {cs}u) * 3u + 2u];\n        if (s + h <= M) {{ Wt[(s + h) * {c}u + col] = c{i}_{j}; }}\n      }}\n    }}\n  }}",
                    row_off(i, tym),
                    row_off(j, txn),
                    c = sc.c,
                    cs = sc.c_scan,
                    nu = sc.nu
                );
            }
        }
        s.push_str(&scan_epilogue(sc, bm / 64));
        return s;
    }
    for i in 0..tm {
        for j in 0..tn {
            let off = if g.off_p > 0 { format!(" + OFF[col % {}u]", g.off_p) } else { String::new() };
            let _ = writeln!(
                s,
                "  {{\n    let s = m0 + ty * 4u + {}u;\n    let col = n0 + tx * 4u + {}u;\n    if (s < M && col < N) {{ C[{}u + s * {}u + col] = c{i}_{j}{off}; }}\n  }}",
                row_off(i, tym),
                row_off(j, txn),
                g.c_base,
                g.ldc
            );
        }
    }
    s.push_str("}\n");
    s
}

/// 局所のスキャン: (単位, 64 行の小タイル) の組をスレッドに配る。w には b が入っている (走査の列の行 s + 1)。
fn scan_epilogue(sc: &ScanEpi, subs: u32) -> String {
    format!(
        r#"  storageBarrier();
  for (var e = t; e < {nu}u * {subs}u; e = e + 256u) {{
    let u = e % {nu}u;
    let tile = wid.y * {subs}u + e / {nu}u;
    if (tile < {tiles}u) {{
      let r0 = tile * 64u;
      let col = U[u * 3u];
      let kind = U[u * 3u + 1u];
      if (kind == 0u) {{
        let mu = MU[{c}u + col];
        var v = 0.0;
        for (var j = 0u; j < 64u; j = j + 1u) {{
          let sj = r0 + j;
          if (sj >= {sn}u) {{ break; }}
          let a = (sj + 1u) * {c}u + col;
          v = fma(mu, v, Wt[a]);
          Wt[a] = v;
        }}
        E[tile * {c}u + col] = v;
      }} else {{
        let mr = MU[{c}u + col];
        let mi = MU[{c}u + col + 1u];
        var vr = 0.0;
        var vi = 0.0;
        for (var j = 0u; j < 64u; j = j + 1u) {{
          let sj = r0 + j;
          if (sj >= {sn}u) {{ break; }}
          let a = (sj + 1u) * {c}u + col;
          let nr = fma(mr, vr, fma(-mi, vi, Wt[a]));
          let ni = fma(mr, vi, fma(mi, vr, Wt[a + 1u]));
          vr = nr;
          vi = ni;
          Wt[a] = vr;
          Wt[a + 1u] = vi;
        }}
        E[tile * {c}u + col] = vr;
        E[tile * {c}u + col + 1u] = vi;
      }}
    }}
  }}
}}
"#,
        nu = sc.nu,
        c = sc.c,
        sn = sc.s,
        tiles = sc.tiles
    )
}

pub fn gemm_groups(g: &GemmSpec) -> [u32; 3] {
    [g.n.div_ceil(g.bn()), g.m.div_ceil(g.bm()), 1]
}

/// スレッドの並び (txn, tm, tn)。環境変数 CSRT_GEMM_Y / CSRT_GEMM_K = "txn,tm,tn" で変えられる (調整用)。
fn gemm_shape(var: &str, n: u32, scan: bool) -> (u32, u32, u32) {
    if let Ok(v) = std::env::var(var) {
        let f: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if f.len() == 3 {
            return (f[0], f[1], f[2]);
        }
    }
    if scan {
        // 全列が 1 タイル (BN ≥ n)。行のタイルは 64 の倍数
        return (8, 4, n.div_ceil(8).div_ceil(4) * 4);
    }
    // N のタイルは 64 列前後 (テプリッツの下三角を飛ばせるように)
    let _ = n;
    (16, 8, 4)
}

/// 同じバッファの中で u32 の語を写す (重ならない範囲)。
pub fn copy_src(src_off: u32, dst_off: u32, count: u32) -> String {
    format!(
        "@group(0) @binding(0) var<storage, read_write> X: array<u32>;\n@compute @workgroup_size(256)\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n  let i = g.x;\n  if (i < {count}u) {{ X[{dst_off}u + i] = X[{src_off}u + i]; }}\n}}\n"
    )
}

pub fn copy_within(prog: &mut Program, gpu: &Gpu, pipes: &mut Pipelines, buf: &wgpu::Buffer, src_off: u32, dst_off: u32, count: u32) -> Res<()> {
    if count == 0 {
        return Ok(());
    }
    if src_off.max(dst_off) < src_off.min(dst_off) + count {
        return Err("copy_within: 範囲が重なっています".into());
    }
    let p = pipes.get(gpu, "copy", &copy_src(src_off, dst_off, count))?;
    prog.dispatch(gpu, "copy", &p, &[buf], [count.div_ceil(256), 1, 1]);
    Ok(())
}

pub struct LinearBlock {
    pub name: String,
    pub l: u32,
    pub s: u32,
    pub n_sig: u32,
    pub h: u32,
    pub p: u32,
    pub c: u32,
    pub r: u32,
    pub t: u32,
    pub bits: bool,
    n_scan: u32,
    n_units: u32,
    c_scan: u32,
    kc: wgpu::Buffer,
    tp: wgpu::Buffer,
    pub z0: wgpu::Buffer,
    mm: wgpu::Buffer,
    units: wgpu::Buffer,
    mu: wgpu::Buffer,
    mur: wgpu::Buffer,
    pub w: wgpu::Buffer,
    e: wgpu::Buffer,
    cst: wgpu::Buffer,
}

impl LinearBlock {
    pub fn load(gpu: &Gpu, bd: &Bundle, name: &str) -> Res<LinearBlock> {
        let k = |s: &str| format!("{name}.{s}");
        let (l, s, n_sig, h, p, c, r) = (
            bd.uint(&k("L"))?,
            bd.uint(&k("S"))?,
            bd.uint(&k("n_sig"))?,
            bd.uint(&k("H"))?,
            bd.uint(&k("p"))?,
            bd.uint(&k("c"))?,
            bd.uint(&k("R"))?,
        );
        let bits = bd.int(&k("bits"))? != 0;
        let ka = (l + h) * n_sig;
        let tw = bd.f32(&k("Tw"))?;
        if tw.len() != (ka * l * p) as usize {
            return Err(format!("{name}.Tw の大きさ"));
        }
        let mut tp = tw;
        let units = bd.u32(&k("units"))?;
        let n_units = (units.len() / 3) as u32;
        let n_scan = units.chunks(3).filter(|u| u[1] != 2).count() as u32;
        let c_scan = units.get(3 * n_scan as usize).copied().unwrap_or(c);
        if units.chunks(3).take(n_scan as usize).any(|u| u[1] == 2) {
            return Err(format!("{name}.units: 写す列は後ろに"));
        }
        let (kc, z0, mm, mu, mur) = if c > 0 {
            tp.extend(bd.f32(&k("Pc"))?);
            (bd.f32(&k("Kc"))?, bd.f32(&k("z0"))?, bd.f32(&k("M"))?, bd.f32(&k("mu"))?, bd.f32(&k("mur"))?)
        } else {
            (vec![0.0], vec![0.0], vec![0.0], vec![0.0], vec![0.0])
        };
        if c > 0 && (r != 64 || c > 128) {
            return Err(format!("{name}: スキャンのタイルは 64 行、列は 128 以下 (R = {r}、c = {c})"));
        }
        let t = s.div_ceil(r.max(1));
        if t > 256 * 16 {
            return Err(format!("{name}: タイルが多すぎます ({t})"));
        }
        let f = 4u64;
        Ok(LinearBlock {
            name: name.to_string(),
            l,
            s,
            n_sig,
            h,
            p,
            c,
            r,
            t,
            bits,
            n_scan,
            n_units,
            c_scan,
            kc: gpu.upload(&k("Kc"), &kc),
            tp: gpu.upload(&k("TP"), &tp),
            z0: gpu.upload(&k("z0"), &z0),
            mm: gpu.upload(&k("M"), &mm),
            units: gpu.upload(&k("units"), &if units.is_empty() { vec![0u32] } else { units }),
            mu: gpu.upload(&k("mu"), &mu),
            mur: gpu.upload(&k("mur"), &mur),
            w: gpu.storage(&k("w"), f * (s as u64 + 1) * c.max(1) as u64),
            e: gpu.storage(&k("e"), f * t as u64 * c.max(1) as u64),
            cst: gpu.storage(&k("cst"), f * t as u64 * c.max(1) as u64),
        })
    }

    pub fn n(&self) -> u32 {
        self.s * self.l
    }

    /// 入力 (行 in_row0 がサンプル 0。前に H 行以上の履歴) → 出力 (行 out_row0 がサンプル 0) の 1 フレーム。
    /// off: 出力の列ごとに足す値 (p 個)。
    #[allow(clippy::too_many_arguments)]
    pub fn program(&self, gpu: &Gpu, pipes: &mut Pipelines, input: &wgpu::Buffer, in_row0: u32, out: &wgpu::Buffer,
                   out_row0: u32, off: Option<&wgpu::Buffer>) -> Res<Program> {
        self.program_opt(gpu, pipes, input, in_row0, out, out_row0, off, true)
    }

    /// commit = false なら状態 (z0) を進めない (同じフレームを何回も流す固定点の反復用)。
    #[allow(clippy::too_many_arguments)]
    pub fn program_opt(&self, gpu: &Gpu, pipes: &mut Pipelines, input: &wgpu::Buffer, in_row0: u32, out: &wgpu::Buffer,
                       out_row0: u32, off: Option<&wgpu::Buffer>, commit: bool) -> Res<Program> {
        if in_row0 < self.h {
            return Err(format!("{}: 入力の履歴が足りません", self.name));
        }
        let mut prog = Program::default();
        let ka = (self.l + self.h) * self.n_sig;
        let (a_base, lda) = if self.bits {
            (in_row0 - self.h, self.l)
        } else {
            ((in_row0 - self.h) * self.n_sig, self.l * self.n_sig)
        };
        let nm = &self.name;
        if self.c > 0 {
            // 1. b = 窓 · Kc と、その後処理で局所のスキャン (w、E)
            let (s, c, t) = (self.s, self.c, self.t);
            let g1 = GemmSpec {
                m: s,
                n: c,
                ka,
                kw: 0,
                bits: self.bits,
                a_base,
                lda,
                n_sig: self.n_sig,
                tri: None,
                c_base: 0,
                ldc: c,
                off_p: 0,
                txn: 0,
                tm: 0,
                tn: 0,
                scan: Some(ScanEpi { s, c, nu: self.n_scan, ncopy: self.n_units - self.n_scan, c_scan: self.c_scan, tiles: t }),
            };
            let mut g1 = g1;
            (g1.txn, g1.tm, g1.tn) = gemm_shape("CSRT_GEMM_K", c, true);
            let p1 = pipes.get(gpu, &format!("{nm}.gemm_k"), &gemm_src(&g1))?;
            prog.dispatch(gpu, &format!("{nm}.gemm_k"), &p1, &[input, &self.kc, &self.w, &self.e, &self.units, &self.mu],
                          gemm_groups(&g1));
            // 2. 繰り上がり (モードごとに 1 ワークグループの並列スキャン)
            if self.n_scan > 0 {
                let pc = pipes.get(gpu, "scan_carry", &scan_carry_src(c, t))?;
                prog.dispatch(gpu, &format!("{nm}.scan_carry"), &pc, &[&self.e, &self.cst, &self.z0, &self.units, &self.mur],
                              [self.n_scan, 1, 1]);
            }
            // 3. 修正
            let total = (s + 1) * self.n_units;
            let pf = pipes.get(gpu, "scan_fix", &scan_fix_src(s, c, self.r, self.n_units))?;
            let gx = total.div_ceil(256);
            let (gx, gy) = if gx > 65535 { (65535, gx.div_ceil(65535)) } else { (gx, 1) };
            prog.dispatch(gpu, &format!("{nm}.scan_fix"), &pf, &[&self.w, &self.cst, &self.z0, &self.units, &self.mu],
                          [gx, gy, 1]);
        }
        // 4. Y = 窓 · Tw + w · Pc
        let g2 = GemmSpec {
            m: self.s,
            n: self.l * self.p,
            ka,
            kw: self.c,
            bits: self.bits,
            a_base,
            lda,
            n_sig: self.n_sig,
            tri: Some((self.p, self.h, self.l)),
            c_base: out_row0 * self.p,
            ldc: self.l * self.p,
            off_p: if off.is_some() { self.p } else { 0 },
            txn: 0,
            tm: 0,
            tn: 0,
            scan: None,
        };
        let mut g2 = g2;
        (g2.txn, g2.tm, g2.tn) = gemm_shape("CSRT_GEMM_Y", self.l * self.p, false);
        let p2 = pipes.get(gpu, &format!("{nm}.gemm_y"), &gemm_src(&g2))?;
        let mut bufs: Vec<&wgpu::Buffer> = vec![input, &self.tp];
        if self.c > 0 {
            bufs.push(&self.w);
        }
        bufs.push(out);
        if let Some(o) = off {
            bufs.push(o);
        }
        prog.dispatch(gpu, &format!("{nm}.gemm_y"), &p2, &bufs, gemm_groups(&g2));
        // 5. 次のフレームの z0
        if self.c > 0 && commit {
            let pz = pipes.get(gpu, "z0_next", &z0_next_src(self.s, self.c))?;
            prog.dispatch(gpu, &format!("{nm}.z0"), &pz, &[&self.w, &self.mm, &self.z0], [self.c.div_ceil(64), 1, 1]);
        }
        Ok(prog)
    }
}

/// 繰り上がり: Cst[t] = タイル t の先頭の状態 = μ^{Rt} z0 + Σ_{i<t} μ^{R(t−1−i)} E[i]。
/// 1 ワークグループが 1 単位。スレッド i がタイル [i·TP, (i + 1)·TP) を受け持ち、区間の和を倍々の並列スキャンでつなぐ。
/// 累乗は表 MUR[k] = μ^{R·k} (float64 で作ったもの) だけを使う (float32 で掛け重ねない)。
fn scan_carry_src(c: u32, t: u32) -> String {
    let tp = t.div_ceil(256);
    format!(
        r#"@group(0) @binding(0) var<storage, read> E: array<f32>;
@group(0) @binding(1) var<storage, read_write> Cst: array<f32>;
@group(0) @binding(2) var<storage, read> Z0: array<f32>;
@group(0) @binding(3) var<storage, read> U: array<u32>;
@group(0) @binding(4) var<storage, read> MUR: array<f32>;
const C: u32 = {c}u;
const T: u32 = {t}u;
const TP: u32 = {tp}u;
var<workgroup> Gr: array<f32, 256>;
var<workgroup> Gi: array<f32, 256>;
fn mur(k: u32, col: u32, cplx: bool) -> vec2<f32> {{
  if (cplx) {{ return vec2<f32>(MUR[k * C + col], MUR[k * C + col + 1u]); }}
  return vec2<f32>(MUR[k * C + col], 0.0);
}}
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {{
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}}
fn ld(i: u32, col: u32, cplx: bool) -> vec2<f32> {{
  if (cplx) {{ return vec2<f32>(E[i * C + col], E[i * C + col + 1u]); }}
  return vec2<f32>(E[i * C + col], 0.0);
}}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let i = lid.x;
  let col = U[wid.x * 3u];
  let cplx = U[wid.x * 3u + 1u] == 1u;
  // 区間の和 (区間の終わりの値)
  var g = vec2<f32>(0.0, 0.0);
  for (var q = 0u; q < TP; q = q + 1u) {{
    let ti = i * TP + q;
    if (ti < T) {{ g = cmul(mur(1u, col, cplx), g) + ld(ti, col, cplx); }}
  }}
  Gr[i] = g.x;
  Gi[i] = g.y;
  workgroupBarrier();
  // 包含的な並列スキャン: G[i] ← G[i] + μ^(R·TP·o) G[i − o]
  for (var o = 1u; o < 256u; o = o * 2u) {{
    var add = vec2<f32>(0.0, 0.0);
    if (i >= o && TP * o <= T) {{ add = cmul(mur(TP * o, col, cplx), vec2<f32>(Gr[i - o], Gi[i - o])); }}
    workgroupBarrier();
    Gr[i] = Gr[i] + add.x;
    Gi[i] = Gi[i] + add.y;
    workgroupBarrier();
  }}
  // 各タイルの先頭: Cst[t] = μ^(Rt) z0 + (t の前までの和)
  var q_acc = vec2<f32>(0.0, 0.0);
  if (i > 0u) {{ q_acc = vec2<f32>(Gr[i - 1u], Gi[i - 1u]); }}
  var z = vec2<f32>(Z0[col], 0.0);
  if (cplx) {{ z.y = Z0[col + 1u]; }}
  for (var q = 0u; q < TP; q = q + 1u) {{
    let ti = i * TP + q;
    if (ti < T) {{
      let st = cmul(mur(ti, col, cplx), z) + q_acc;
      Cst[ti * C + col] = st.x;
      if (cplx) {{ Cst[ti * C + col + 1u] = st.y; }}
      q_acc = cmul(mur(1u, col, cplx), q_acc) + ld(ti, col, cplx);
    }}
  }}
}}
"#
    )
}

/// 修正: w[r] += μ^(r − t·R) Cst[t] (t = (r − 1) / R)、w[0] = z0。写す列は w[h − 1] = z0、それより前は 0 (後ろは済み)。
fn scan_fix_src(s: u32, c: u32, r: u32, nu_all: u32) -> String {
    format!(
        r#"@group(0) @binding(0) var<storage, read_write> Wt: array<f32>;
@group(0) @binding(1) var<storage, read> Cst: array<f32>;
@group(0) @binding(2) var<storage, read> Z0: array<f32>;
@group(0) @binding(3) var<storage, read> U: array<u32>;
@group(0) @binding(4) var<storage, read> MU: array<f32>;
const S: u32 = {s}u;
const C: u32 = {c}u;
const R: u32 = {r}u;
const NA: u32 = {nu_all}u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {{
  let idx = g.x + g.y * nw.x * 256u;
  let u = idx % NA;
  let row = idx / NA;
  if (row > S) {{ return; }}
  let col = U[u * 3u];
  let kind = U[u * 3u + 1u];
  if (kind == 2u) {{
    let h = U[u * 3u + 2u];
    if (row + 1u == h) {{ Wt[row * C + col] = Z0[col]; }} else if (row < h) {{ Wt[row * C + col] = 0.0; }}
    return;
  }}
  if (row == 0u) {{
    Wt[col] = Z0[col];
    if (kind == 1u) {{ Wt[col + 1u] = Z0[col + 1u]; }}
    return;
  }}
  let tile = (row - 1u) / R;
  let j = row - tile * R;
  if (kind == 0u) {{
    Wt[row * C + col] = fma(MU[j * C + col], Cst[tile * C + col], Wt[row * C + col]);
  }} else {{
    let pr = MU[j * C + col];
    let pi = MU[j * C + col + 1u];
    let cr = Cst[tile * C + col];
    let ci = Cst[tile * C + col + 1u];
    Wt[row * C + col] = Wt[row * C + col] + pr * cr - pi * ci;
    Wt[row * C + col + 1u] = Wt[row * C + col + 1u] + pr * ci + pi * cr;
  }}
}}
"#
    )
}

/// 次のフレームの z0 = w[S] · M。
fn z0_next_src(s: u32, c: u32) -> String {
    format!(
        r#"@group(0) @binding(0) var<storage, read> Wt: array<f32>;
@group(0) @binding(1) var<storage, read> MM: array<f32>;
@group(0) @binding(2) var<storage, read_write> Z0: array<f32>;
const S: u32 = {s}u;
const C: u32 = {c}u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let col = g.x;
  if (col >= C) {{ return; }}
  var acc = 0.0;
  for (var i = 0u; i < C; i = i + 1u) {{
    acc = fma(Wt[S * C + i], MM[i * C + col], acc);
  }}
  Z0[col] = acc;
}}
"#
    )
}
