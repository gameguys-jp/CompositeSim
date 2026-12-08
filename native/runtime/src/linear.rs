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
    /// 窓の行をスロットにまとめた (bits のみ): (P, c0)。K の刻み q はスロット q (先頭の行 max(q·P − c0, 0))
    pub hold: Option<(u32, u32)>,
    pub c_base: u32,
    pub ldc: u32,
    /// 列 col に OFF[col % off_p] を足す (0 なら足さない)
    pub off_p: u32,
    /// スレッドの並び: N 方向 txn 本 × M 方向 tym 本 (0 なら 256 / txn。txn · tym ≤ 256)。
    /// 1 スレッドが tm 行 × tn 列 (4 本ずつ連続、4 の倍数)
    pub txn: u32,
    pub ty: u32,
    pub tm: u32,
    pub tn: u32,
    /// 後処理で局所のスキャンをする (C の代わりに w と E に書く)
    pub scan: Option<ScanEpi>,
    /// ワークグループ (0, 0) が最初に次のフレームの z0 = w[M] · MM を書く (Wst があるとき)
    pub z0: bool,
    /// 窓を画素の種類ごとのスロットにした (bits のみ)
    pub typed: Option<TypedSpec>,
    /// B を列を 4 本ずつ詰めた vec4 の配列 (行の間隔 ⌈N/4⌉、余りの列は 0) で読み、ワークグループのメモリに vec4 のまま書く。
    /// bits の窓の語も 4 行ずつ vec4<u32> で置き、ビットは内側のループで取り出す (Adreno では vec4 の成分を選んで
    /// ワークグループのメモリに書くのが遅い。PLAN §9)。結果はビット単位で同じ
    pub bvec: bool,
    /// 出力 C に足す (書き換えずに C + 積。Ref-3 の線形ブロック x を a の出力に足す)
    pub acc: bool,
    /// チャンクの先頭の直達の入力を足す (gemm_y だけ。`DirEpi`)
    pub dir: Option<DirEpi>,
}

/// チャンクの先頭の直達の入力 (Ref-3 のモード C の x の G(1) V_{K0})。出力 (チャンク s、列 col = i·p + q) に
/// Σ_c G[q][c] · A[base + s·stride + c] を足す (チャンクの中の V の変化はテプリッツに畳んである。`export.linear_block(cum=…)`)。
/// 係数はシェーダに焼き込む (f32)。累積のレジスタの初期値として K のループの前に入れる (`dir_init`。後処理で足すと、
/// 32 個の累積を持ったまま一時の値が増えて、実機で x.gemm_y が 0.34 ms 重かった)。
#[derive(Clone, Debug)]
pub struct DirEpi {
    /// チャンク 0 の入力の位置 (A の要素)
    pub base: u32,
    pub p: u32,
    pub nd: u32,
    /// チャンクの間隔 (A の要素、≥ nd)
    pub stride: u32,
    /// G (p × nd、行が出力)
    pub g: Vec<f32>,
}

/// 直達の入力の WGSL の関数: gdq(q) (出力 q の係数の行。実行時の添字で定数の配列を引かないよう select で選ぶ)、
/// gdv(s) (チャンク s の入力)。
fn dir_src(d: &DirEpi) -> String {
    assert!((1..=4).contains(&d.nd) && d.stride >= d.nd && d.g.len() == (d.p * d.nd) as usize);
    let ty = if d.nd == 1 { "f32".to_string() } else { format!("vec{}<f32>", d.nd) };
    let row = |q: u32| {
        let v: Vec<String> = (0..d.nd).map(|c| crate::ref1::lit(d.g[(q * d.nd + c) as usize])).collect();
        format!("{ty}({})", v.join(", "))
    };
    let mut sel = row(d.p - 1);
    for q in (0..d.p - 1).rev() {
        sel = format!("select({sel}, {}, q == {q}u)", row(q));
    }
    let ld: Vec<String> = (0..d.nd).map(|c| format!("A[o + {c}u]")).collect();
    let mut s = String::new();
    let _ = writeln!(s, "fn gdq(q: u32) -> {ty} {{\n  return {sel};\n}}");
    let _ = writeln!(s, "fn gdv(s: u32) -> {ty} {{\n  let o = {}u + s * {}u;\n  return {ty}({});\n}}", d.base, d.stride, ld.join(", "));
    s
}

/// 累積のレジスタ c{i}_{j} の初期値をチャンクの先頭の直達の入力の分にする (K のループの前)。スレッドの列は行によらないので、
/// 4 列の組ごとに係数の行を先に作る。組ごとのブロックにして、一時の値をループに残さない。
fn dir_init(d: &DirEpi, tm: u32, tn: u32, tym: u32, txn: u32, srow: &dyn Fn(&str) -> String) -> String {
    let p = d.p;
    let dot = |v: &str, g: &str| if d.nd == 1 { format!("{v} * {g}") } else { format!("dot({v}, {g})") };
    let mut s = String::new();
    for j4 in 0..tn / 4 {
        let _ = writeln!(s, "  {{\n    let dc = n0 + tx * 4u + {}u;", row_off(4 * j4, txn));
        for q in 0..4 {
            let _ = writeln!(s, "    let dg{q} = gdq((dc + {q}u) % {p}u);");
        }
        for i in 0..tm {
            let _ = writeln!(s, "    {{\n      let s = {};\n      if (s < M && dc < N) {{", srow(&format!("ty * 4u + {}u", row_off(i, tym))));
            let _ = writeln!(s, "        let v = gdv(s);");
            for q in 0..4 {
                // 最後の列が N を超える組は、その列を書かない
                let _ = writeln!(s, "        if (dc + {q}u < N) {{ c{i}_{} = {}; }}", 4 * j4 + q, dot("v", &format!("dg{q}")));
            }
            let _ = writeln!(s, "      }}\n    }}");
        }
        let _ = writeln!(s, "  }}");
    }
    s
}

/// 窓を画素の種類ごとのスロットにした行列積 (bits のみ。`compositesim/runtime/export.py` の `window_plan`)。
/// 窓には画素のビット [sh, sh + nw) だけを通し (K の刻み BK = nw)、スロット q は種類ごとの先頭の行の語を読む。
/// 論理信号は窓の模様の表で足す (チャンク 0 の履歴の行だけは語から)。行は表 TQ (u32) の行の枠から読む:
/// [行の枠 → チャンク (rows 個。無い枠は 0xffffffff) | 組の種類 (rows / gsz) | チャンクの模様 (M) |
///  スロットの先頭の行 (ntp × nq) | 模様の表 (np × N、f32 のビット) | チャンク 0 の履歴の行の論理信号の表 (H · tbl × N)]
#[derive(Clone, Debug)]
pub struct TypedSpec {
    pub sh: u32,
    pub nw: u32,
    pub nq: u32,
    /// 種類の数 (種類 ntp = 窓に画素がない: 窓の分を飛ばす)
    pub ntp: u32,
    /// 種類をそろえる行の組の大きさ。per_thread なら 1 スレッドの 4 行で、B を全種類ワークグループのメモリに置く
    /// (gemm_k。行の枠はタイルの中の並べ替え)。そうでなければ 1 ワークグループ (gemm_y。行の枠は種類ごとに並べたもの)
    pub gsz: u32,
    pub per_thread: bool,
    pub rows: u32,
    /// 模様の数
    pub np: u32,
    /// 履歴の行の数と、論理信号のビット
    pub h: u32,
    pub tbl: Vec<u32>,
}

impl TypedSpec {
    fn o_tg(&self) -> u32 {
        self.rows
    }
    fn o_pat(&self) -> u32 {
        self.rows + self.rows / self.gsz
    }
    fn o_tf(&self, m: u32) -> u32 {
        self.o_pat() + m
    }
    fn o_pt(&self, m: u32) -> u32 {
        self.o_tf(m) + self.ntp * self.nq
    }
    fn o_ht(&self, m: u32, n: u32) -> u32 {
        self.o_pt(m) + self.np * n
    }
    /// 表 TQ の中身
    pub fn pack(rows: &[u32], grp: &[u32], pat: &[u32], tf: &[u32], pt: &[f32], ht: &[f32]) -> Vec<u32> {
        let mut v = Vec::with_capacity(rows.len() + grp.len() + pat.len() + tf.len() + pt.len() + ht.len());
        v.extend_from_slice(rows);
        v.extend_from_slice(grp);
        v.extend_from_slice(pat);
        v.extend_from_slice(tf);
        v.extend(pt.iter().map(|x| x.to_bits()));
        v.extend(ht.iter().map(|x| x.to_bits()));
        v
    }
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
        if self.ty > 0 { self.ty } else { 256 / self.txn }
    }
    /// ワークグループのスレッド数
    pub fn nt(&self) -> u32 {
        self.txn * self.tym()
    }
    pub fn bm(&self) -> u32 {
        self.tym() * self.tm
    }
    pub fn bn(&self) -> u32 {
        self.txn * self.tn
    }
    pub fn bk(&self) -> u32 {
        match &self.typed {
            Some(t) => t.nw,
            None if self.bits => self.n_sig,
            None => 16,
        }
    }
    /// 出力 C を 4 列ずつ vec4 で書く (後処理のスキャンなし、先頭・行の間隔・列数が 4 の倍数)
    pub fn vec_store(&self) -> bool {
        self.scan.is_none() && self.c_base.is_multiple_of(4) && self.ldc.is_multiple_of(4) && self.n.is_multiple_of(4)
    }
}

/// スレッドの行 i (0..tm) のタイル内の位置: (i / 4)·4·tym + ty·4 + i % 4 の定数部分。
fn row_off(i: u32, tym: u32) -> u32 {
    (i / 4) * 4 * tym + i % 4
}

pub fn gemm_src(g: &GemmSpec) -> String {
    let (bm, bn, bk, tym, txn, tm, tn, nt) = (g.bm(), g.bn(), g.bk(), g.tym(), g.txn, g.tm, g.tn, g.nt());
    assert!(nt <= 256 && tm % 4 == 0 && tn % 4 == 0 && bk <= 32);
    let ty = g.typed.as_ref();
    if let Some(t) = ty {
        assert!(g.bits && g.hold.is_none() && t.nw == bk && t.rows.is_multiple_of(bm), "種類のスロットはビット入力");
        if t.per_thread {
            assert!(t.gsz == 4 && tm == 4 && g.kw == 0 && g.tri.is_none(), "スレッドごとの種類は 4 行、窓だけ");
        } else {
            assert!(t.gsz == bm, "ワークグループごとの種類");
        }
    }
    // ワークグループのメモリに置く B の種類の数
    let nbt = match ty {
        Some(t) if t.per_thread => t.ntp,
        _ => 1,
    };
    let sa = (bm + 4) / 4; // A のタイルの 1 刻みの vec4 の数 (余白 1 本でバンクの衝突を減らす)
    let sb = bn / 4;
    // ワークグループのメモリ: A のタイル (NAS 個の vec4) と B のタイル。種類ごとの後処理のスキャンはその上に重ねる
    let n_as4 = bk * sa;
    let mut sm4 = n_as4 + nbt * bk * sb;
    if let (true, Some(sc)) = (scan_sm(g), &g.scan) {
        sm4 = sm4.max((bm * sc.c_scan.max(1)).div_ceil(4));
    }
    assert!(sm4 * 16 <= 16384, "ワークグループのメモリ {} B", sm4 * 16);
    let mut s = String::new();
    let a_ty = if g.bits { "u32" } else { "f32" };
    let mut bind = 0;
    let mut decl = |s: &mut String, txt: &str| {
        let _ = writeln!(s, "@group(0) @binding({bind}) {txt}");
        bind += 1;
    };
    let bv = g.bvec;
    // bits の窓の語を 4 行ずつ vec4<u32> で置く
    let wv = bv && g.bits;
    decl(&mut s, &format!("var<storage, read> A: array<{a_ty}>;"));
    decl(&mut s, if bv { "var<storage, read> B: array<vec4<f32>>;" } else { "var<storage, read> B: array<f32>;" });
    if g.kw > 0 {
        decl(&mut s, "var<storage, read> Wst: array<f32>;");
    }
    if g.scan.is_some() {
        decl(&mut s, "var<storage, read_write> Wt: array<f32>;");
        decl(&mut s, "var<storage, read_write> E: array<f32>;");
        decl(&mut s, "var<storage, read> U: array<u32>;");
        decl(&mut s, "var<storage, read> MU: array<f32>;");
    } else {
        // 4 列ずつ vec4 で書ける (先頭・行の間隔・列数が 4 の倍数) なら vec4 の配列として書く
        decl(&mut s, if g.vec_store() { "var<storage, read_write> C: array<vec4<f32>>;" } else { "var<storage, read_write> C: array<f32>;" });
    }
    if g.off_p > 0 {
        decl(&mut s, "var<storage, read> OFF: array<f32>;");
    }
    if g.z0 {
        assert!(g.kw > 0);
        decl(&mut s, "var<storage, read> MM: array<f32>;");
        decl(&mut s, "var<storage, read_write> Z0: array<f32>;");
    }
    if ty.is_some() {
        decl(&mut s, "var<storage, read> TQ: array<u32>;");
    }
    let _ = writeln!(
        s,
        "const M: u32 = {}u;\nconst N: u32 = {}u;\nconst NV: u32 = {}u;\nconst KA: u32 = {}u;\nconst KW: u32 = {}u;\nconst BN: u32 = {bn}u;\nconst BK: u32 = {bk}u;\nconst NAS: u32 = {n_as4}u;",
        g.m,
        g.n,
        g.n.div_ceil(4),
        g.ka,
        g.kw
    );
    let _ = writeln!(s, "var<workgroup> Sm: array<vec4<f32>, {sm4}>;");
    if wv {
        assert!(bm % 4 == 0);
        let _ = writeln!(s, "var<workgroup> Sw: array<vec4<u32>, {}>;", bm / 4);
    }
    if let Some(t) = ty {
        // 論理信号の模様の表 (チャンク 0 は履歴の行の論理信号を語から足す)
        let (o_pat, o_pt, o_ht) = (t.o_pat(), t.o_pt(g.m), t.o_ht(g.m, g.n));
        let _ = writeln!(s, "fn tpt(s: u32, col: u32) -> f32 {{\n  var v = bitcast<f32>(TQ[{o_pt}u + TQ[{o_pat}u + s] * N + col]);\n  if (s == 0u) {{");
        let ntb = t.tbl.len() as u32;
        for w in 0..t.h {
            let _ = writeln!(s, "    {{\n      let word = A[{}u];", g.a_base + w);
            for (bi, b) in t.tbl.iter().enumerate() {
                let _ = writeln!(
                    s,
                    "      if (((word >> {b}u) & 1u) != 0u) {{ v = v + bitcast<f32>(TQ[{o_ht}u + {}u * N + col]); }}",
                    w * ntb + bi as u32
                );
            }
            let _ = writeln!(s, "    }}");
        }
        let _ = writeln!(s, "  }}\n  return v;\n}}");
    }
    if let Some(d) = &g.dir {
        assert!(!g.bits && g.scan.is_none() && ty.is_none(), "直達だけの入力は f32 の入力の gemm_y");
        s.push_str(&dir_src(d));
    }
    let _ = writeln!(
        s,
        "@compute @workgroup_size({txn}, {tym}, 1)\nfn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{"
    );
    let _ = writeln!(s, "  let tx = lid.x;\n  let ty = lid.y;\n  let t = ty * {txn}u + tx;\n  let m0 = wid.y * {bm}u;\n  let n0 = wid.x * BN;");
    if g.z0 {
        // 次のフレームの z0 (w の最後の行 M は修正が済んでいる。このディスパッチで Z0 を読むものはない)
        let _ = writeln!(
            s,
            "  if (wid.x == 0u && wid.y == 0u) {{\n    for (var col = t; col < KW; col = col + {nt}u) {{\n      var acc = 0.0;\n      for (var i = 0u; i < KW; i = i + 1u) {{ acc = fma(Wst[M * KW + i], MM[i * KW + col], acc); }}\n      Z0[col] = acc;\n    }}\n  }}"
        );
    }
    for i in 0..tm {
        for j in 0..tn {
            let _ = writeln!(s, "  var c{i}_{j} = 0.0;");
        }
    }
    // 行の枠 mm → チャンク (種類のスロットなら表から。無い枠は 0xffffffff で s < M にならない)
    let srow = |mm: &str| if ty.is_some() { format!("TQ[m0 + {mm}]") } else { format!("m0 + {mm}") };
    if let Some(t) = ty {
        if t.per_thread {
            let _ = writeln!(s, "  let gtt = TQ[{}u + (m0 + ty * 4u) / 4u];", t.o_tg());
        } else {
            let _ = writeln!(s, "  let gtw = TQ[{}u + wid.y];", t.o_tg());
        }
    }
    match (g.tri, ty) {
        (Some((p, h, l)), Some(t)) => {
            // 窓の行 i_max + H までに先頭があるスロット (種類 ntp は窓に画素がない)
            let _ = writeln!(
                s,
                "  let i_max = min({}u, (n0 + BN - 1u) / {p}u);\n  var nqk = 0u;\n  if (gtw < {ntp}u) {{\n    for (var q = 0u; q < {nq}u; q = q + 1u) {{\n      if (TQ[{tf}u + gtw * {nq}u + q] <= i_max + {h}u) {{ nqk = q + 1u; }}\n    }}\n  }}\n  let kend = nqk * BK;",
                l - 1,
                ntp = t.ntp,
                nq = t.nq,
                tf = t.o_tf(g.m)
            );
        }
        (None, Some(t)) => {
            if t.per_thread {
                let _ = writeln!(s, "  let kend = KA;");
            } else {
                let _ = writeln!(s, "  let kend = select(KA, 0u, gtw >= {}u);", t.ntp);
            }
        }
        (Some((p, h, l)), None) => {
            // 窓の行 i_max + H まで (スロットなら、先頭の行がそれ以下のスロットまで)
            let rows = match g.hold {
                Some((hp, c0)) => format!("((i_max + {}u) / {hp}u + 1u)", h + c0),
                None => format!("(i_max + {}u)", h + 1),
            };
            let _ = writeln!(
                s,
                "  let i_max = min({}u, (n0 + BN - 1u) / {p}u);\n  let kend = min(KA, {rows} * {}u);",
                l - 1,
                g.n_sig
            );
        }
        (None, None) => {
            let _ = writeln!(s, "  let kend = KA;");
        }
    }
    // B のタイルの要素 (bv なら vec4) の数と、1 スレッドが読む数
    let b_cnt = |part: u32| (if part == 0 { nbt } else { 1 }) * bk * if bv { sb } else { bn };
    let n_bs = |part: u32| b_cnt(part).div_ceil(nt);
    // f32 の A のタイルの要素 (bv なら 4 行の組の vec4) の数
    let n_as = if bv { (bm / 4 * bk).div_ceil(nt) } else { (bm * bk).div_ceil(nt) };
    // bits の窓の語: 1 スレッドが 1 行 (wv なら 4 行の組)
    let n_rw = if wv { (bm / 4).div_ceil(nt) } else { bm.div_ceil(nt) };
    let sh = ty.map_or(0, |t| t.sh);
    if let Some(d) = &g.dir {
        s.push_str(&dir_init(d, tm, tn, tym, txn, &srow));
    }
    // 窓の部分と状態の部分。次の刻みの値をレジスタに先読みしてから計算する (グローバルの待ちを隠す)
    for part in 0..2 {
        if part == 1 && g.kw == 0 {
            break;
        }
        let kmax = if part == 0 { "kend" } else { "KW" };
        let bits = part == 0 && g.bits;
        let nbp = if part == 0 { nbt } else { 1 };
        let b_row = match (part, ty) {
            (0, Some(t)) if t.per_thread => "((kr / BK) * KA + k)".to_string(),
            (0, Some(_)) => "(gtw * KA + k)".to_string(),
            (0, None) => "k".to_string(),
            (_, Some(t)) => format!("({}u * KA + k)", t.ntp),
            (_, None) => "(KA + k)".to_string(),
        };
        let a_expr = if part == 0 { format!("A[{}u + s * {}u + k]", g.a_base, g.lda) } else { "Wst[s * KW + k]".to_string() };
        let load = |s: &mut String, kx: &str| {
            if bits {
                // 窓の行 (スロットなら、その先頭の行)
                let row = match (ty, g.hold) {
                    (Some(t), _) => {
                        let gt = if t.per_thread { format!("TQ[{}u + (m0 + mm) / 4u]", t.o_tg()) } else { "gtw".to_string() };
                        format!("TQ[{}u + {gt} * {}u + {kx} / BK]", t.o_tf(g.m), t.nq)
                    }
                    (None, Some((hp, c0))) => format!("(max(({kx} / BK) * {hp}u, {c0}u) - {c0}u)"),
                    (None, None) => format!("{kx} / BK"),
                };
                for q in 0..n_rw {
                    if wv {
                        // 4 行の組 g4 (行 4·g4 + r の語を成分 r に。窓の行は組の 4 行で同じ)
                        let _ = write!(s, "    {{\n      let g4 = t + {}u;\n      let mm = g4 * 4u;\n      rw{q} = vec4<u32>(0u);\n      if (g4 < {}u && {kx} < kend) {{\n        let row = {row};\n", q * nt, bm / 4);
                        for (r, cp) in ["x", "y", "z", "w"].iter().enumerate() {
                            let _ = writeln!(
                                s,
                                "        {{\n          let s = {};\n          if (s < M) {{ rw{q}.{cp} = A[{}u + s * {}u + row]; }}\n        }}",
                                srow(&format!("mm + {r}u")),
                                g.a_base,
                                g.lda
                            );
                        }
                        let _ = writeln!(s, "      }}\n    }}");
                        continue;
                    }
                    let _ = writeln!(
                        s,
                        "    {{\n      let mm = t + {}u;\n      rw{q} = 0u;\n      if (mm < {bm}u && {kx} < kend) {{\n        let s = {};\n        if (s < M) {{ rw{q} = A[{}u + s * {}u + {row}]; }}\n      }}\n    }}",
                        q * nt,
                        srow("mm"),
                        g.a_base,
                        g.lda
                    );
                }
            } else if bv {
                // 4 行の組 g4 の 1 列 (行 4·g4 + r を成分 r に)
                for i in 0..n_as {
                    let _ = write!(
                        s,
                        "    {{\n      let e = t + {}u;\n      let g4 = e / BK;\n      let k = {kx} + e % BK;\n      ra{i} = vec4<f32>(0.0);\n      if (g4 < {}u && k < {kmax}) {{\n",
                        i * nt,
                        bm / 4
                    );
                    for (r, cp) in ["x", "y", "z", "w"].iter().enumerate() {
                        let _ = writeln!(s, "        {{\n          let s = {};\n          if (s < M) {{ ra{i}.{cp} = {a_expr}; }}\n        }}", srow(&format!("g4 * 4u + {r}u")));
                    }
                    let _ = writeln!(s, "      }}\n    }}");
                }
            } else {
                for i in 0..n_as {
                    let _ = writeln!(
                        s,
                        "    {{\n      let e = t + {}u;\n      let mm = e / BK;\n      let k = {kx} + e % BK;\n      ra{i} = 0.0;\n      if (mm < {bm}u && k < {kmax}) {{\n        let s = {};\n        if (s < M) {{ ra{i} = {a_expr}; }}\n      }}\n    }}",
                        i * nt,
                        srow("mm")
                    );
                }
            }
            for i in 0..n_bs(part) {
                if bv {
                    let _ = writeln!(
                        s,
                        "    {{\n      let e = t + {}u;\n      let kr = e / {sb}u;\n      let k = {kx} + kr % BK;\n      let c4 = wid.x * {sb}u + e % {sb}u;\n      rb{i} = vec4<f32>(0.0);\n      if (e < {}u && k < {kmax} && c4 < NV) {{ rb{i} = B[{b_row} * NV + c4]; }}\n    }}",
                        i * nt,
                        b_cnt(part)
                    );
                    continue;
                }
                let _ = writeln!(
                    s,
                    "    {{\n      let e = t + {}u;\n      let kr = e / BN;\n      let k = {kx} + kr % BK;\n      let col = n0 + e % BN;\n      rb{i} = 0.0;\n      if (e < {}u && k < {kmax} && col < N) {{ rb{i} = B[{b_row} * N + col]; }}\n    }}",
                    i * nt,
                    nbp * bk * bn
                );
            }
        };
        if part == 0 {
            for q in 0..n_rw {
                let _ = writeln!(s, "  var rw{q} = {};", if wv { "vec4<u32>(0u)" } else { "0u" });
            }
            for i in 0..n_as {
                let _ = writeln!(s, "  var ra{i} = {};", if bv { "vec4<f32>(0.0)" } else { "0.0" });
            }
            for i in 0..n_bs(0).max(n_bs(1)) {
                let _ = writeln!(s, "  var rb{i} = {};", if bv { "vec4<f32>(0.0)" } else { "0.0" });
            }
        }
        load(&mut s, "0u");
        let _ = writeln!(s, "  for (var k0 = 0u; k0 < {kmax}; k0 = k0 + BK) {{");
        if bits && wv {
            for q in 0..n_rw {
                let _ = writeln!(s, "    {{\n      let g4 = t + {}u;\n      if (g4 < {}u) {{ Sw[g4] = rw{q}; }}\n    }}", q * nt, bm / 4);
            }
        } else if bits {
            for q in 0..n_rw {
                let _ = writeln!(
                    s,
                    "    {{\n      let mm = t + {}u;\n      if (mm < {bm}u) {{\n        for (var kk = 0u; kk < BK; kk = kk + 1u) {{ Sm[kk * {sa}u + mm / 4u][mm % 4u] = f32((rw{q} >> ({sh}u + kk)) & 1u); }}\n      }}\n    }}",
                    q * nt
                );
            }
        } else if bv {
            for i in 0..n_as {
                let _ = writeln!(s, "    {{\n      let e = t + {}u;\n      let g4 = e / BK;\n      if (g4 < {}u) {{ Sm[(e % BK) * {sa}u + g4] = ra{i}; }}\n    }}", i * nt, bm / 4);
            }
        } else {
            for i in 0..n_as {
                let _ = writeln!(
                    s,
                    "    {{\n      let e = t + {}u;\n      let mm = e / BK;\n      if (mm < {bm}u) {{ Sm[(e % BK) * {sa}u + mm / 4u][mm % 4u] = ra{i}; }}\n    }}",
                    i * nt
                );
            }
        }
        for i in 0..n_bs(part) {
            if bv {
                // B のタイルは行 kr ごとに sb 個の vec4 (読んだ並びのまま)
                let _ = writeln!(s, "    {{\n      let e = t + {}u;\n      if (e < {}u) {{ Sm[NAS + e] = rb{i}; }}\n    }}", i * nt, b_cnt(part));
                continue;
            }
            let _ = writeln!(
                s,
                "    {{\n      let e = t + {}u;\n      if (e < {}u) {{ Sm[NAS + (e / BN) * {sb}u + (e % BN) / 4u][e % 4u] = rb{i}; }}\n    }}",
                i * nt,
                nbp * bk * bn
            );
        }
        let _ = writeln!(s, "    workgroupBarrier();");
        load(&mut s, "(k0 + BK)");
        let word_a = bits && wv;
        if word_a {
            for i4 in 0..tm / 4 {
                let _ = writeln!(s, "    let w{i4} = Sw[{}u + ty];", i4 * tym);
            }
        }
        let _ = writeln!(s, "    for (var kk = 0u; kk < BK; kk = kk + 1u) {{");
        for i4 in 0..tm / 4 {
            if word_a {
                let _ = writeln!(s, "      let a{i4} = vec4<f32>((w{i4} >> vec4<u32>({sh}u + kk)) & vec4<u32>(1u));");
            } else {
                let _ = writeln!(s, "      let a{i4} = Sm[kk * {sa}u + {}u + ty];", i4 * tym);
            }
        }
        let bt = match ty {
            Some(t) if t.per_thread && part == 0 => "gtt * BK + ",
            _ => "",
        };
        for j4 in 0..tn / 4 {
            let _ = writeln!(s, "      let b{j4} = Sm[NAS + ({bt}kk) * {sb}u + {}u + tx];", j4 * txn);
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
        if let Some(t) = ty {
            // 種類のスロット: 行の枠はタイル (bm = R チャンク) の行を並べ替えたもの。b (+ 論理信号の模様の分) の走査の列を
            // ワークグループのメモリ (A・B のタイルの上) に、写す列は w[s + h] に書き、メモリの上で局所のスキャン
            let csm = sc.c_scan.max(1);
            let _ = writeln!(s, "  let r0 = wid.y * {bm}u;");
            for i in 0..tm {
                for j in 0..tn {
                    let _ = writeln!(
                        s,
                        "  {{\n    let s = TQ[m0 + ty * 4u + {}u];\n    let col = tx * 4u + {}u;\n    if (s < M && col < {c}u) {{\n      let v = c{i}_{j} + tpt(s, col);\n      if (col < {cs}u) {{\n        let o = (s - r0) * {csm}u + col;\n        Sm[o / 4u][o % 4u] = v;\n      }} else {{\n        let h = U[({nu}u + col - {cs}u) * 3u + 2u];\n        if (s + h <= M) {{ Wt[(s + h) * {c}u + col] = v; }}\n      }}\n    }}\n  }}",
                        row_off(i, tym),
                        row_off(j, txn),
                        c = sc.c,
                        cs = sc.c_scan,
                        nu = sc.nu
                    );
                }
            }
            let _ = t;
            let _ = writeln!(s, "  workgroupBarrier();");
            s.push_str(&tile_scan_epi(&TileScan { r: bm, step: nt, tile: "wid.y", s: sc.s, c: sc.c, cs: csm, nu: sc.nu }, &|i| {
                format!("Sm[({i}) / 4u][({i}) % 4u]")
            }));
            return s;
        }
        assert!(bn >= sc.c && bm % 64 == 0, "スキャンの後処理は全列が 1 タイル、行は 64 の倍数");
        if scan_sm(g) {
            // 走査の列はワークグループのメモリに置いて局所のスキャン (1 ワークグループ = 1 タイル)、写す列は w[s + h] に
            let csm = sc.c_scan.max(1);
            for i in 0..tm {
                for j in 0..tn {
                    let _ = writeln!(
                        s,
                        "  {{\n    let s = m0 + ty * 4u + {}u;\n    let col = tx * 4u + {}u;\n    if (s < M && col < {c}u) {{\n      if (col < {cs}u) {{\n        let o = (s - m0) * {csm}u + col;\n        Sm[o / 4u][o % 4u] = c{i}_{j};\n      }} else {{\n        let h = U[({nu}u + col - {cs}u) * 3u + 2u];\n        if (s + h <= M) {{ Wt[(s + h) * {c}u + col] = c{i}_{j}; }}\n      }}\n    }}\n  }}",
                        row_off(i, tym),
                        row_off(j, txn),
                        c = sc.c,
                        cs = sc.c_scan,
                        nu = sc.nu
                    );
                }
            }
            s.push_str(&tile_scan_epi(&TileScan { r: bm, step: nt, tile: "wid.y", s: sc.s, c: sc.c, cs: csm, nu: sc.nu }, &|i| {
                format!("Sm[({i}) / 4u][({i}) % 4u]")
            }));
            return s;
        }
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
        s.push_str(&scan_epilogue(sc, bm / 64, nt));
        return s;
    }
    // 論理信号の模様の分 (種類のスロット)
    let pt = |col: &str| if ty.is_some() { format!(" + tpt(s, {col})") } else { String::new() };
    if g.vec_store() {
        for i in 0..tm {
            for j4 in 0..tn / 4 {
                let v = (0..4).map(|q| format!("c{i}_{}", 4 * j4 + q)).collect::<Vec<_>>().join(", ");
                let mut add = Vec::new();
                if g.off_p > 0 {
                    let o = (0..4).map(|q| format!("OFF[(col + {q}u) % {}u]", g.off_p)).collect::<Vec<_>>().join(", ");
                    add.push(format!(" + vec4<f32>({o})"));
                }
                if ty.is_some() {
                    let o = (0..4).map(|q| format!("tpt(s, col + {q}u)")).collect::<Vec<_>>().join(", ");
                    add.push(format!(" + vec4<f32>({o})"));
                }
                let o = format!("({}u + s * {}u + col) / 4u", g.c_base, g.ldc);
                // acc なら C に足す (そうでなければ前と同じシェーダの文字列)
                let st = if g.acc { format!("let o = {o};\n      C[o] = C[o] + ") } else { format!("C[{o}] = ") };
                let _ = writeln!(
                    s,
                    "  {{\n    let s = {};\n    let col = n0 + tx * 4u + {}u;\n    if (s < M && col < N) {{ {st}vec4<f32>({v}){}; }}\n  }}",
                    srow(&format!("ty * 4u + {}u", row_off(i, tym))),
                    row_off(4 * j4, txn),
                    add.concat()
                );
            }
        }
    } else {
        for i in 0..tm {
            for j in 0..tn {
                let off = if g.off_p > 0 { format!(" + OFF[col % {}u]", g.off_p) } else { String::new() };
                let o = format!("{}u + s * {}u + col", g.c_base, g.ldc);
                let st = if g.acc { format!("let o = {o};\n      C[o] = C[o] + ") } else { format!("C[{o}] = ") };
                let _ = writeln!(
                    s,
                    "  {{\n    let s = {};\n    let col = n0 + tx * 4u + {}u;\n    if (s < M && col < N) {{ {st}c{i}_{j}{off}{}; }}\n  }}",
                    srow(&format!("ty * 4u + {}u", row_off(i, tym))),
                    row_off(j, txn),
                    pt("col")
                );
            }
        }
    }
    s.push_str("}\n");
    s
}

/// 行列積の後処理の局所のスキャンを、ワークグループのメモリに置いた b で行うか (`tile_scan_epi`)。種類のスロットは常に。
/// そうでなければ 1 ワークグループ = 1 タイル (BM = 64) で、走査の列がワークグループのメモリ (16 KB) に入るとき。
/// DRAM の w の上で 64 行を逐次に読み書きする形 (`scan_epilogue`) より速く (実機の Ref-3 の x.gemm_k 0.71 → 0.55 ms)、
/// 式と足す順は同じで結果はビット単位で同じ。調整用に `CSRT_SCAN_SM=0` で前の形。
fn scan_sm(g: &GemmSpec) -> bool {
    match &g.scan {
        None => false,
        Some(_) if g.typed.is_some() => true,
        Some(sc) => g.bm() == 64 && sc.c_scan.max(1) <= 64 && std::env::var("CSRT_SCAN_SM").map_or(true, |v| v != "0"),
    }
}

/// 局所のスキャン: (単位, 64 行の小タイル) の組をスレッドに配る。w には b が入っている (走査の列の行 s + 1)。
fn scan_epilogue(sc: &ScanEpi, subs: u32, nt: u32) -> String {
    format!(
        r#"  storageBarrier();
  for (var e = t; e < {nu}u * {subs}u; e = e + {nt}u) {{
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
    let rows = g.typed.as_ref().map_or(g.m, |t| t.rows);
    [g.n.div_ceil(g.bn()), rows.div_ceil(g.bm()), 1]
}

/// スレッドの並び (txn, tym, tm, tn) (tym = 0 なら 256 / txn)。環境変数 CSRT_GEMM_Y / CSRT_GEMM_K = "txn,tm,tn[,tym]" で
/// 変えられる (調整用)。
/// 行列積の B を vec4 で読み、窓の語を vec4<u32> で置くか (`GemmSpec::bvec`。調整用に `CSRT_GEMM_BV=0` で前の形)
fn gemm_bvec() -> bool {
    std::env::var("CSRT_GEMM_BV").map_or(true, |v| v != "0")
}

fn gemm_shape(var: &str, n: u32, scan: bool) -> (u32, u32, u32, u32) {
    if let Ok(v) = std::env::var(var) {
        let f: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if f.len() == 3 || f.len() == 4 {
            return (f[0], f.get(3).copied().unwrap_or(0), f[1], f[2]);
        }
    }
    if scan {
        // 全列が 1 タイル (BN ≥ n)。行のタイルは 64 の倍数。64 列までは 16 × 4 × 4 (BM 64) が速い (a: 64 → 56 µs)
        if n <= 64 {
            return (16, 0, 4, 4);
        }
        return (8, 0, 4, n.div_ceil(8).div_ceil(4) * 4);
    }
    // N のタイルは 64 列前後 (テプリッツの下三角を飛ばせるように)
    let _ = n;
    (16, 0, 8, 4)
}

/// gemm_y の形。窓の 1 刻みの数 bk が 16 を超える (広い DAC の a の画素の語、24 ビット) と、BM 128 の A のタイルがワークグループの
/// メモリ (16 KB) に入らないので、行を半分 (tm 4、BM 64) にする。種類のスロットの行の組 (`typed_blk`) もこの形から作る。
fn gemm_y_shape(n: u32, bk: u32) -> (u32, u32, u32, u32) {
    let (txn, ty, tm, tn) = gemm_shape("CSRT_GEMM_Y", n, false);
    if bk > 16 && tm == 8 && std::env::var("CSRT_GEMM_Y").is_err() {
        return (txn, ty, 4, tn);
    }
    (txn, ty, tm, tn)
}

/// 同じバッファの中で u32 の語を写す (重ならない範囲)。
/// 同じバッファの中の履歴のコピー (u32 の語)。プログラムの最後にまとめて写す (`Program::finish`)。
pub fn copy_within(prog: &mut Program, buf: &wgpu::Buffer, src_off: u32, dst_off: u32, count: u32) -> Res<()> {
    if count == 0 {
        return Ok(());
    }
    if src_off.max(dst_off) < src_off.min(dst_off) + count {
        return Err("copy_within: 範囲が重なっています".into());
    }
    prog.defer(buf, src_off, buf, dst_off, count);
    Ok(())
}

/// 窓の部分の K: 窓の行 (L + H) · n_sig。スロット (P, c0) なら、先頭の行 max(q·P − c0, 0) が窓 (< L + H) に入る
/// スロットの数 · n_sig。
fn window_k(l: u32, h: u32, n_sig: u32, hold: Option<(u32, u32)>) -> u32 {
    match hold {
        Some((hp, c0)) => ((l + h - 1 + c0) / hp + 1) * n_sig,
        None => (l + h) * n_sig,
    }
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
    /// 窓の行をまとめたスロット (P, c0) (`GemmSpec::hold`)
    pub hold: Option<(u32, u32)>,
    n_scan: u32,
    n_units: u32,
    c_scan: u32,
    kc: wgpu::Buffer,
    tp: wgpu::Buffer,
    /// 行列積のブロックの Kc・TP の列を 4 本ずつ vec4 に詰めたもの (行の間隔 ⌈列/4⌉、`GemmSpec::bvec`)
    kcv: Option<wgpu::Buffer>,
    tpv: Option<wgpu::Buffer>,
    /// 漸化式のブロックの Pc を、(行 j、出力 q) ごとに列を vec4 に詰めたもの (rec_out 用。PCV[(j · p + q) · ⌈c/4⌉ + col / 4])
    pcv: Option<wgpu::Buffer>,
    pub z0: wgpu::Buffer,
    mm: wgpu::Buffer,
    units: wgpu::Buffer,
    mu: wgpu::Buffer,
    mur: wgpu::Buffer,
    pub w: wgpu::Buffer,
    e: wgpu::Buffer,
    /// チャンクの中を漸化式で回す (状態の少ないブロック)。None ならテプリッツの行列積
    rec: Option<RecCoef>,
    /// 窓を画素の種類ごとのスロットにした (`TypedSpec`)
    typed: Option<TypedBlk>,
    /// 出力を書き換えずに足す (`{name}.acc`、行列積のブロックだけ。`GemmSpec::acc`)
    pub acc: bool,
    /// チャンクの先頭の直達の入力の係数 (`{name}.dirc`、p × nd。`DirEpi`)。入力は入力のバッファの要素 `dir_off` から
    /// チャンクごとに nd 本 (持ち主が置き場を決める)
    dir: Option<Vec<f32>>,
    pub dir_off: u32,
    /// その入力のチャンクの間隔 (要素、0 なら nd。Ref-3 のモード L の xl は vec4 で書くので 4)
    pub dir_stride: u32,
}

/// 種類のスロットのブロックの表 (gemm_k: タイルの中の並べ替え、gemm_y: 種類ごとに並べた行の枠)。
struct TypedBlk {
    spec_k: TypedSpec,
    spec_y: TypedSpec,
    tqk: wgpu::Buffer,
    tqy: wgpu::Buffer,
}

/// 種類のスロットの表を読む (`export.linear_block(typed=…)`)。dims = (L, S, H, p, c, R)。
fn load_typed(gpu: &Gpu, bd: &Bundle, name: &str, ntp: u32, dims: (u32, u32, u32, u32, u32, u32)) -> Res<TypedBlk> {
    let (l, s, h, p, c, r) = dims;
    let k = |x: &str| format!("{name}.{x}");
    let (nq, sh, nw, kg) = (bd.uint(&k("nq"))?, bd.uint(&k("win_sh"))?, bd.uint(&k("win_n"))?, bd.uint(&k("kg"))?);
    let (ttype, tpat, tf, krows, kgrp, tbl) =
        (bd.u32(&k("ttype"))?, bd.u32(&k("tpat"))?, bd.u32(&k("tfirst"))?, bd.u32(&k("krows"))?, bd.u32(&k("kgrp"))?, bd.u32(&k("tbl"))?);
    let (yt, bt, hyt, hbt) = (bd.f32(&k("YT"))?, bd.f32(&k("BT"))?, bd.f32(&k("HYT"))?, bd.f32(&k("HBT"))?);
    let t = s.div_ceil(r.max(1));
    let (us, lp) = (|x: u32| x as usize, (l * p) as usize);
    let np = bt.len() / us(c.max(1));
    let ntb = tbl.len();
    if c == 0 || kg != 4 || !r.is_multiple_of(4) || nw == 0 || nw > 32 || sh + nw > 32
        || ttype.len() != us(s) || tpat.len() != us(s) || tf.len() != us(ntp * nq) || krows.len() != us(t * r) || kgrp.len() != us(t * r / 4)
        || yt.len() != np * lp || bt.len() != np * us(c) || hyt.len() != us(h) * ntb * lp || hbt.len() != us(h) * ntb * us(c)
        || ttype.iter().any(|&v| v > ntp) || tpat.iter().any(|&v| us(v) >= np) || tf.iter().any(|&v| v >= l + h)
        || kgrp.iter().any(|&v| v >= ntp) || tbl.iter().any(|&b| b >= 32 || (sh..sh + nw).contains(&b))
        || krows.iter().enumerate().any(|(i, &v)| v != u32::MAX && (v >= s || us(v) / us(r) != i / us(r)))
    {
        return Err(format!("{name}: 種類のスロットの表"));
    }
    // gemm_y の行の枠: 種類ごとに BM 行の組 (種類 ntp = 窓に画素がない → 窓の分を飛ばす)
    let (txn, ty, tm, _) = gemm_y_shape(l * p, nw);
    let bmy = (if ty > 0 { ty } else { 256 / txn }) * tm;
    // 組はフレームの中の位置の順に並べる (ワークグループがおおよそフレームの順に書き、後の段がキャッシュに残った所を読める)
    let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();
    for kt in 0..=ntp {
        let rows: Vec<u32> = (0..s).filter(|&i| ttype[us(i)] == kt).collect();
        groups.extend(rows.chunks(us(bmy)).map(|ch| (kt, ch.to_vec())));
    }
    groups.sort_by_key(|(_, ch)| ch[0]);
    let (mut yrows, mut ygrp) = (Vec::new(), Vec::new());
    for (kt, ch) in groups {
        ygrp.push(kt);
        yrows.extend_from_slice(&ch);
        yrows.resize(yrows.len() + us(bmy) - ch.len(), u32::MAX);
    }
    let spec = |gsz, per_thread, rows| TypedSpec { sh, nw, nq, ntp, gsz, per_thread, rows, np: np as u32, h, tbl: tbl.clone() };
    Ok(TypedBlk {
        spec_k: spec(4, true, t * r),
        spec_y: spec(bmy, false, yrows.len() as u32),
        tqk: gpu.upload(&k("tqk"), &TypedSpec::pack(&krows, &kgrp, &tpat, &tf, &bt, &hbt)),
        tqy: gpu.upload(&k("tqy"), &TypedSpec::pack(&yrows, &ygrp, &tpat, &tf, &yt, &hyt)),
    })
}

/// 漸化式の係数 (実の状態、f32 でシェーダに焼き込む)。x_{k+1} = A x_k + B v_k、y_k = C x_k + D v_k (v はタップの値)、
/// チャンクの終端の状態 → 列の座標 b = x X0。
pub struct RecCoef {
    d: usize,
    m: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    cm: Vec<f32>,
    dm: Vec<f32>,
    /// タップ (信号、遅れ) の組を並べたもの
    taps: Vec<u32>,
    /// ビット入力のタップの幅 w (値 = (語 >> 信号) & (2^w − 1)。`merge_bit_taps`)。ビット入力でなければ 1
    wid: Vec<u32>,
    x0: Vec<f32>,
}

/// ビット入力の漸化式で、同じ遅れの続いたビット (sig, sig + 1, …) の係数の列 [B; D] が 2 の累乗の比 (DAC のコードの重み) なら、
/// 1 つのタップ (sig、幅 w、係数はビット sig の列) にまとめる (Ref-2 の a: 40 → 8 タップ)。式は同じで、足す順が変わる
/// (結果は f32 の丸めの分だけ変わる)。まとめるのは、ずれ Σ_k |col_{sig+k} − 2^k col_sig| が組の列の最大の 1e-9 以下
/// (f32 の丸め 6e-8 より十分小さい) のときだけ。
fn merge_bit_taps(rc: RecCoef, p: usize) -> RecCoef {
    let (d, m) = (rc.d, rc.m);
    let col = |q: usize| -> Vec<f64> { (0..d).map(|i| rc.b[i * m + q] as f64).chain((0..p).map(|r| rc.dm[r * m + q] as f64)).collect() };
    let amax = |v: &[f64]| v.iter().fold(0f64, |a, &x| a.max(x.abs()));
    let find = |sig: u32, lag: u32| (0..m).find(|&q| rc.taps[2 * q] == sig && rc.taps[2 * q + 1] == lag);
    let mut used = vec![false; m];
    let mut groups: Vec<(usize, u32)> = Vec::new();
    for q in 0..m {
        if used[q] {
            continue;
        }
        used[q] = true;
        let (sig, lag) = (rc.taps[2 * q], rc.taps[2 * q + 1]);
        let c0 = col(q);
        let mut dev = vec![0f64; d + p];
        let mut big = amax(&c0);
        let mut w = 1u32;
        while sig + w < 32 && w < 16 {
            let Some(q2) = find(sig + w, lag).filter(|&q2| !used[q2]) else { break };
            let (c2, s) = (col(q2), (1u32 << w) as f64);
            let nd: Vec<f64> = c2.iter().zip(&c0).zip(&dev).map(|((&x, &y), &e)| e + (x - s * y).abs()).collect();
            let nbig = big.max(amax(&c2));
            if amax(&nd) > 1e-9 * nbig {
                break;
            }
            dev = nd;
            big = nbig;
            used[q2] = true;
            w += 1;
        }
        groups.push((q, w));
    }
    let m2 = groups.len();
    let (mut b, mut dm, mut taps, mut wid) = (vec![0f32; d * m2], vec![0f32; p * m2], Vec::new(), Vec::new());
    for (g, &(q, w)) in groups.iter().enumerate() {
        for i in 0..d {
            b[i * m2 + g] = rc.b[i * m + q];
        }
        for r in 0..p {
            dm[r * m2 + g] = rc.dm[r * m + q];
        }
        taps.extend([rc.taps[2 * q], rc.taps[2 * q + 1]]);
        wid.push(w);
    }
    RecCoef { d, m: m2, a: rc.a, b, cm: rc.cm, dm, taps, wid, x0: rc.x0 }
}

/// 漸化式のブロックを外のカーネルに融合するための係数 (`ref1` の出力段の F 群に線形ブロック n を入れる)。
/// 入力はすべて遅れなしで信号の番号 < n_in、直達項は 0 のときだけ作る。
/// a: d×d、b: d×n_in (信号ごと)、cm: p×d (出力 = cm · x)、x0: d×c (チャンクの終端の状態 → 列の座標)。
pub struct RecFuse {
    pub d: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub cm: Vec<f32>,
    pub x0: Vec<f32>,
}

impl LinearBlock {
    /// 融合用の係数 (`RecFuse`)。漸化式のブロックでなければ、または条件に合わなければ None。
    pub fn rec_fuse(&self, n_in: usize) -> Option<RecFuse> {
        let rc = self.rec.as_ref()?;
        if self.bits || rc.dm.iter().any(|&v| v != 0.0) || rc.taps.chunks(2).any(|t| t[1] != 0 || t[0] as usize >= n_in) {
            return None;
        }
        let mut b = vec![0f32; rc.d * n_in];
        for q in 0..rc.m {
            let sig = rc.taps[2 * q] as usize;
            for i in 0..rc.d {
                b[i * n_in + sig] += rc.b[i * rc.m + q];
            }
        }
        Some(RecFuse { d: rc.d, a: rc.a.clone(), b, cm: rc.cm.clone(), x0: rc.x0.clone() })
    }

    /// 自由応答の表 Pc (列 col、チャンクの中の行 j、出力 q → PC[col · L · p + j · p + q]。float64 で作って丸めたもの)。
    pub fn pc(&self) -> &wgpu::Buffer {
        &self.tp
    }

    /// 次のフレームの z0 = w[S] · MM の MM (列 i、列 j → MM[i · c + j])。融合したカーネルが自分で z0 を書くとき用。
    pub fn mm(&self) -> &wgpu::Buffer {
        &self.mm
    }

    /// 融合したカーネルが書いたチャンクの終端の値 b[s] = x_end · X0 (S × c、ゼロ状態から L サンプル回した状態) から、
    /// 局所のスキャン (rec_k の後半と同じ)、繰り上がりと修正 (scan_fix) をして、チャンクの先頭の状態 w[s] (`w`) を作る。
    /// commit なら次のフレームの z0 = w[S] · MM も書く (rec_free の z0 と同じ)。
    pub fn program_scan(&self, gpu: &Gpu, pipes: &mut Pipelines, bs: &wgpu::Buffer, commit: bool) -> Res<Program> {
        if self.rec.is_none() {
            return Err(format!("{}: 融合は漸化式のブロックだけ", self.name));
        }
        let nm = &self.name;
        let mut prog = Program::default();
        let p1 = pipes.get(gpu, &format!("{nm}.tile_scan"), &tile_scan_src(self))?;
        prog.dispatch(gpu, &format!("{nm}.tile_scan"), &p1, &[bs, &self.w, &self.e, &self.units, &self.mu], [self.t, 1, 1]);
        let pf = pipes.get(gpu, "scan_fix", &scan_fix_src(self.s, self.c, self.r, self.t, self.n_scan, self.n_units))?;
        prog.dispatch(gpu, &format!("{nm}.scan_fix"), &pf, &[&self.w, &self.e, &self.z0, &self.units, &self.mu, &self.mur],
                      [self.t, 1, 1]);
        if commit {
            let pc = pipes.get(gpu, &format!("{nm}.commit"), &commit_src(self))?;
            prog.dispatch(gpu, &format!("{nm}.commit"), &pc, &[&self.w, &self.mm, &self.z0], [1, 1, 1]);
        }
        Ok(prog)
    }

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
        let hold = match (bd.scalar(&k("hold_p")), bd.scalar(&k("hold_c0"))) {
            (Ok(hp), Ok(c0)) => Some((hp as u32, c0 as u32)),
            _ => None,
        };
        if let Some((hp, c0)) = hold {
            if !bits || hp == 0 || !l.is_multiple_of(hp) || c0 > h + hp {
                return Err(format!("{name}: スロットはビットの入力で、チャンク長が P の倍数"));
            }
        }
        // 種類のスロットなら窓の K は種類ごとに nq · nw (Tw・Kc は種類の数だけ縦に並ぶ)
        let ntp = bd.scalar(&k("ntp")).ok().map(|v| v as u32);
        let ka = match ntp {
            Some(nt) => nt * bd.uint(&k("nq"))? * bd.uint(&k("win_n"))?,
            None => window_k(l, h, n_sig, hold),
        };
        let tw = bd.f32(&k("Tw"))?;
        if tw.len() != (ka * l * p) as usize {
            return Err(format!("{name}.Tw の大きさ"));
        }
        let rec_on = bd.scalar(&k("rec")).unwrap_or(0.0) != 0.0;
        // rec では Tw (チャンクの中の応答) は使わない
        let mut tp = if rec_on { Vec::new() } else { tw };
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
        if c > 0 && ((r != 64 && ntp.is_none()) || c > 128) {
            return Err(format!("{name}: スキャンのタイルは 64 行、列は 128 以下 (R = {r}、c = {c})"));
        }
        let t = s.div_ceil(r.max(1));
        if t > 256 * 16 {
            return Err(format!("{name}: タイルが多すぎます ({t})"));
        }
        let rec = if rec_on {
            let a = bd.f32(&k("rA"))?;
            let d = (a.len() as f64).sqrt().round() as usize;
            let taps = bd.u32(&k("rtaps"))?;
            let m = taps.len() / 2;
            let rc = RecCoef { d, m, a, b: bd.f32(&k("rB"))?, cm: bd.f32(&k("rC"))?, dm: bd.f32(&k("rD"))?, taps, wid: vec![1; m], x0: bd.f32(&k("rX0"))? };
            let pu = p as usize;
            if d == 0 || rc.a.len() != d * d || rc.b.len() != d * m || rc.cm.len() != pu * d || rc.dm.len() != pu * m || rc.x0.len() != d * c as usize {
                return Err(format!("{name}: 漸化式の係数の大きさ"));
            }
            if c == 0 || c_scan * 64 * 4 > 12 * 1024 {
                return Err(format!("{name}: 漸化式のブロックは状態があり、走査の列が 48 以下 (c_scan = {c_scan})"));
            }
            if rc.taps.chunks(2).any(|t| t[1] > h || (bits && t[0] >= 32) || (!bits && t[0] >= n_sig)) {
                return Err(format!("{name}: 漸化式のタップが範囲外"));
            }
            // ビットのタップを DAC のコードにまとめる (調整用に CSRT_REC_MERGE = 0 でまとめない)
            if bits && std::env::var("CSRT_REC_MERGE").map_or(true, |v| v != "0") {
                Some(merge_bit_taps(rc, pu))
            } else {
                Some(rc)
            }
        } else {
            None
        };
        let acc = bd.scalar(&k("acc")).unwrap_or(0.0) != 0.0;
        if acc && rec.is_some() {
            return Err(format!("{name}: 出力に足すのは行列積のブロックだけ"));
        }
        if bd.f32(&k("dir")).is_ok() {
            // サンプルごとの直達の入力 (前の版のモード C) は読まない
            return Err(format!("{name}: 前の版のバンドルです (直達の入力がサンプルごと)。作り直してください"));
        }
        let dir = bd.f32(&k("dirc")).ok();
        if let Some(g) = &dir {
            let nd = g.len() / p.max(1) as usize;
            if bits || rec.is_some() || ntp.is_some() || h > 0 || nd == 0 || nd > 4 || g.len() != nd * p as usize {
                return Err(format!("{name}: 直達の入力は履歴のない f32 の入力の行列積のブロックで 4 本まで"));
            }
        }
        let typed = match ntp {
            Some(nt) => {
                if !bits || hold.is_some() || rec.is_some() {
                    return Err(format!("{name}: 種類のスロットはビット入力の行列積のブロック"));
                }
                Some(load_typed(gpu, bd, name, nt, (l, s, h, p, c, r))?)
            }
            None => None,
        };
        // rec_out は 1 行ごとに Pc の c × p 個を読む (スレッドで同じ番地)。列を vec4 に詰めて読む命令を 1/4 にする
        let pcv = if rec.is_some() {
            let (nv, lp) = (c.div_ceil(4) as usize, (l * p) as usize);
            if tp.len() != c as usize * lp {
                return Err(format!("{name}.Pc の大きさ"));
            }
            let mut v = vec![0f32; lp * nv * 4];
            for col in 0..c as usize {
                for e in 0..lp {
                    v[(e * nv + col / 4) * 4 + col % 4] = tp[col * lp + e];
                }
            }
            Some(gpu.upload(&k("PCV"), &v))
        } else {
            None
        };
        // 行列積の B (Kc・TP) を列 4 本ずつ vec4 に詰めた写し (余りの列は 0)
        let pad4 = |v: &[f32], cols: usize| -> Vec<f32> {
            let (rows, nv) = (v.len() / cols.max(1), cols.div_ceil(4));
            let mut o = vec![0f32; rows * nv * 4];
            for r in 0..rows {
                o[r * nv * 4..r * nv * 4 + cols].copy_from_slice(&v[r * cols..(r + 1) * cols]);
            }
            o
        };
        let (kcv, tpv) = if rec.is_none() {
            let kcv = (c > 0).then(|| gpu.upload(&k("KCV"), &pad4(&kc, c as usize)));
            (kcv, Some(gpu.upload(&k("TPV"), &pad4(&tp, (l * p) as usize))))
        } else {
            (None, None)
        };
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
            hold,
            n_scan,
            n_units,
            c_scan,
            kc: gpu.upload(&k("Kc"), &kc),
            tp: gpu.upload(&k("TP"), &tp),
            kcv,
            tpv,
            pcv,
            z0: gpu.upload(&k("z0"), &z0),
            mm: gpu.upload(&k("M"), &mm),
            units: gpu.upload(&k("units"), &if units.is_empty() { vec![0u32] } else { units }),
            mu: gpu.upload(&k("mu"), &mu),
            mur: gpu.upload(&k("mur"), &mur),
            w: gpu.storage(&k("w"), f * (s as u64 + 1) * c.max(1) as u64),
            e: gpu.storage(&k("e"), f * t as u64 * c.max(1) as u64),
            rec,
            typed,
            acc,
            dir,
            dir_off: 0,
            dir_stride: 0,
        })
    }

    pub fn n(&self) -> u32 {
        self.s * self.l
    }

    /// チャンクの先頭の直達の入力の数 (`DirEpi`。0 なら無し)
    pub fn n_dir(&self) -> u32 {
        self.dir.as_ref().map_or(0, |g| g.len() as u32 / self.p)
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
        self.program_impl(gpu, pipes, input, in_row0, out, out_row0 * self.p, off, commit, None)
    }

    /// `program` と同じで、出力の先頭の位置を語で与える (p の倍数でなくてよい。Ref-3 の軽い版の xl を生成側の出力に足す)。
    pub fn program_words(&self, gpu: &Gpu, pipes: &mut Pipelines, input: &wgpu::Buffer, in_row0: u32, out: &wgpu::Buffer,
                         out_word0: u32) -> Res<Program> {
        self.program_impl(gpu, pipes, input, in_row0, out, out_word0, None, true, None)
    }

    /// 漸化式のブロックで、最後の出力をリングの面に書く (`RingOut`)。scratch は強制応答の置き場 (行 0 がサンプル 0)。
    pub fn program_ring(&self, gpu: &Gpu, pipes: &mut Pipelines, input: &wgpu::Buffer, in_row0: u32, scratch: &wgpu::Buffer,
                        ring: &RingOut) -> Res<Program> {
        self.program_impl(gpu, pipes, input, in_row0, scratch, 0, None, true, Some(ring))
    }

    /// out_w0: 出力の先頭 (サンプル 0 の出力 0) の位置 (語)。
    #[allow(clippy::too_many_arguments)]
    fn program_impl(&self, gpu: &Gpu, pipes: &mut Pipelines, input: &wgpu::Buffer, in_row0: u32, out: &wgpu::Buffer,
                    out_w0: u32, off: Option<&wgpu::Buffer>, commit: bool, ring: Option<&RingOut>) -> Res<Program> {
        if in_row0 < self.h {
            return Err(format!("{}: 入力の履歴が足りません", self.name));
        }
        if ring.is_some() && self.rec.is_none() {
            return Err(format!("{}: リングへの出力は漸化式のブロックだけ", self.name));
        }
        let mut prog = Program::default();
        let ka = match &self.typed {
            Some(tb) => tb.spec_k.nq * tb.spec_k.nw,
            None => window_k(self.l, self.h, self.n_sig, self.hold),
        };
        let (a_base, lda) = if self.bits {
            (in_row0 - self.h, self.l)
        } else {
            ((in_row0 - self.h) * self.n_sig, self.l * self.n_sig)
        };
        let nm = &self.name;
        if let Some(rc) = &self.rec {
            // 出力を 1 回だけ書く形 (入力を 2 回読んで漸化式を 2 回回す。強制応答を書いて読み直さない)。DRAM の語は
            // 1 サンプルあたり nw + 3p → 2nw + p。漸化式を回し直す分があるので、入力の語数が出力の数の半分以下のときだけ
            // (受像機の r1: 10 → 5 語、3090 Ti で 39 → 31 µs。rd (nw = p = 2) は 8 → 6 語だが 28 → 29 µs。調整用に CSRT_REC_SINGLE)
            // リングに書くときは使わない (最後の書き手は rec_free)
            let nw = if self.bits { 1 } else { self.n_sig };
            let single = ring.is_none()
                && match std::env::var("CSRT_REC_SINGLE").ok().as_deref() {
                    Some("0") => false,
                    Some("1") => true,
                    _ => 2 * nw <= self.p,
                };
            // 1. チャンクごとにゼロ状態から漸化式: 終端の状態 → b (局所のスキャンまで)。single でなければ強制応答も出力に書く
            let mode = if single { RecMode::Ends } else { RecMode::Full };
            let ks = rec_k_src(self, rc, in_row0, out_w0, off.is_some(), mode);
            let p1 = pipes.get(gpu, &format!("{nm}.rec_k{}", if single { "0" } else { "" }), &ks)?;
            let mut bufs: Vec<&wgpu::Buffer> = vec![input, &self.w, &self.e, &self.units, &self.mu, out];
            if let Some(o) = off {
                bufs.push(o);
            }
            prog.dispatch(gpu, &format!("{nm}.rec_k"), &p1, &bufs, [self.t, 1, 1]);
            // 2. 繰り上がりと修正 (行列積のときと同じ)
            let pf = pipes.get(gpu, "scan_fix", &scan_fix_src(self.s, self.c, self.r, self.t, self.n_scan, self.n_units))?;
            prog.dispatch(gpu, &format!("{nm}.scan_fix"), &pf, &[&self.w, &self.e, &self.z0, &self.units, &self.mu, &self.mur],
                          [self.t, 1, 1]);
            if single {
                // 3'. 漸化式を回し直し、強制応答 + 自由応答 w[s] · Pc を 1 回で書く (と次のフレームの z0)
                // Pc を vec4 で読む (調整用に CSRT_REC_PCV = 0 でスカラー)
                let vec = std::env::var("CSRT_REC_PCV").map_or(true, |v| v != "0");
                let os = rec_k_src(self, rc, in_row0, out_w0, off.is_some(), RecMode::Out { commit, vec });
                let p3 = pipes.get(gpu, &format!("{nm}.rec_out{}", if commit { "" } else { "_nc" }), &os)?;
                let pc = if vec { self.pcv.as_ref().ok_or("rec_out: PCV がない")? } else { &self.tp };
                let mut bufs: Vec<&wgpu::Buffer> = vec![input, &self.w, pc, out];
                if let Some(o) = off {
                    bufs.push(o);
                }
                if commit {
                    bufs.push(&self.mm);
                    bufs.push(&self.z0);
                }
                prog.dispatch(gpu, &format!("{nm}.rec_out"), &p3, &bufs, [self.t, 1, 1]);
                return Ok(prog);
            }
            // 3. 自由応答 w[s] · Pc を足す (と次のフレームの z0)。ring ならリングの面に書く
            let fs = rec_free_src(self, out_w0, commit, ring.map(|r| (r.cap, r.plane0, r.scale, r.word)));
            let p2 = pipes.get(gpu, &format!("{nm}.rec_free"), &fs)?;
            let mut bufs: Vec<&wgpu::Buffer> = vec![&self.w, &self.tp, out];
            if commit {
                bufs.push(&self.mm);
                bufs.push(&self.z0);
            }
            if let Some(r) = ring {
                bufs.push(r.buf);
                bufs.push(r.pos);
            }
            prog.dispatch(gpu, &format!("{nm}.rec_free"), &p2, &bufs, [(self.s * self.l).div_ceil(256), 1, 1]);
            return Ok(prog);
        }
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
                hold: self.hold,
                c_base: 0,
                ldc: c,
                off_p: 0,
                txn: 0,
                ty: 0,
                tm: 0,
                tn: 0,
                scan: Some(ScanEpi { s, c, nu: self.n_scan, ncopy: self.n_units - self.n_scan, c_scan: self.c_scan, tiles: t }),
                z0: false,
                typed: self.typed.as_ref().map(|tb| tb.spec_k.clone()),
                bvec: gemm_bvec(),
                acc: false,
                dir: None,
            };
            let mut g1 = g1;
            let kc = if g1.bvec { self.kcv.as_ref().ok_or("gemm_k: KCV がない")? } else { &self.kc };
            let mut bufs: Vec<&wgpu::Buffer> = vec![input, kc, &self.w, &self.e, &self.units, &self.mu];
            if let Some(tb) = &self.typed {
                // 1 ワークグループ = 1 タイル (R チャンク)、1 スレッド = 種類のそろった 4 行
                let tn = if c <= 64 { 4 } else { 8 };
                (g1.txn, g1.ty, g1.tm, g1.tn) = (c.div_ceil(tn), self.r / 4, 4, tn);
                bufs.push(&tb.tqk);
            } else {
                (g1.txn, g1.ty, g1.tm, g1.tn) = gemm_shape("CSRT_GEMM_K", c, true);
            }
            let p1 = pipes.get(gpu, &format!("{nm}.gemm_k"), &gemm_src(&g1))?;
            prog.dispatch(gpu, &format!("{nm}.gemm_k"), &p1, &bufs, gemm_groups(&g1));
            // 2. 繰り上がりと修正 (タイルごとに 1 ワークグループ。タイルの先頭の状態を累乗の表で直接足す)
            let pf = pipes.get(gpu, "scan_fix", &scan_fix_src(s, c, self.r, t, self.n_scan, self.n_units))?;
            prog.dispatch(gpu, &format!("{nm}.scan_fix"), &pf, &[&self.w, &self.e, &self.z0, &self.units, &self.mu, &self.mur],
                          [t, 1, 1]);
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
            hold: self.hold,
            c_base: out_w0,
            ldc: self.l * self.p,
            off_p: if off.is_some() { self.p } else { 0 },
            txn: 0,
            ty: 0,
            tm: 0,
            tn: 0,
            scan: None,
            z0: self.c > 0 && commit,
            typed: self.typed.as_ref().map(|tb| tb.spec_y.clone()),
            bvec: gemm_bvec(),
            acc: self.acc,
            dir: self.dir.as_ref().map(|gd| DirEpi {
                base: self.dir_off,
                p: self.p,
                nd: self.n_dir(),
                stride: if self.dir_stride == 0 { self.n_dir() } else { self.dir_stride },
                g: gd.clone(),
            }),
        };
        let mut g2 = g2;
        (g2.txn, g2.ty, g2.tm, g2.tn) = gemm_y_shape(self.l * self.p, g2.bk());
        if let Some(tb) = &self.typed {
            if g2.bm() != tb.spec_y.gsz {
                return Err(format!("{nm}: gemm_y の行のタイルが表と違います"));
            }
        }
        let p2 = pipes.get(gpu, &format!("{nm}.gemm_y"), &gemm_src(&g2))?;
        let tp = if g2.bvec { self.tpv.as_ref().ok_or("gemm_y: TPV がない")? } else { &self.tp };
        let mut bufs: Vec<&wgpu::Buffer> = vec![input, tp];
        if self.c > 0 {
            bufs.push(&self.w);
        }
        bufs.push(out);
        if let Some(o) = off {
            bufs.push(o);
        }
        if g2.z0 {
            bufs.push(&self.mm);
            bufs.push(&self.z0);
        }
        if let Some(tb) = &self.typed {
            bufs.push(&tb.tqy);
        }
        prog.dispatch(gpu, &format!("{nm}.gemm_y"), &p2, &bufs, gemm_groups(&g2));
        Ok(prog)
    }
}

/// 繰り上がりと修正 (1 ワークグループ = 1 タイル)。
/// 1. タイル t の先頭の状態 Cst = μ^{Rt} z0 + Σ_{q<t} μ^{R(t−1−q)} E[q] を、走査の単位ごとに LN 本のスレッドで足す
///    (LN = 256 / next_pow2(単位の数)、8 本以上。累乗は float64 で作った表 MUR[k] = μ^{R·k} だけを使う。float32 で掛け重ねない)。
/// 2. タイルの行 r = tR + j (j = 1..R) を w[r] += μ^j Cst で直す。
/// 3. タイル 0 は w[0] = z0 と、写す列の w[h − 1] = z0、それより前の 0 も書く (後ろは gemm_k が書いた)。
fn scan_fix_src(s: u32, c: u32, r: u32, t: u32, n_scan: u32, n_units: u32) -> String {
    // 単位あたりのレーン (2 のべき、1 回に 256 / LN 単位)
    let ln = (256 / n_scan.max(1).next_power_of_two()).max(8);
    let red = {
        let mut v = String::new();
        let mut st = ln / 2;
        while st > 0 {
            let _ = write!(v, "    if (lane < {st}u) {{ Red[i] = Red[i] + Red[i + {st}u]; }}\n    workgroupBarrier();\n");
            st /= 2;
        }
        v
    };
    format!(
        r#"@group(0) @binding(0) var<storage, read_write> Wt: array<f32>;
@group(0) @binding(1) var<storage, read> E: array<f32>;
@group(0) @binding(2) var<storage, read> Z0: array<f32>;
@group(0) @binding(3) var<storage, read> U: array<u32>;
@group(0) @binding(4) var<storage, read> MU: array<f32>;
@group(0) @binding(5) var<storage, read> MUR: array<f32>;
const S: u32 = {s}u;
const C: u32 = {c}u;
const R: u32 = {r}u;
const T: u32 = {t}u;
const NS: u32 = {n_scan}u;
const NA: u32 = {n_units}u;
const LN: u32 = {ln}u;
var<workgroup> Cs: array<f32, {c}>;
var<workgroup> Red: array<vec2<f32>, 256>;
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {{
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}}
fn ld2(buf_e: bool, k: u32, col: u32, cplx: bool) -> vec2<f32> {{
  if (buf_e) {{
    if (cplx) {{ return vec2<f32>(E[k * C + col], E[k * C + col + 1u]); }}
    return vec2<f32>(E[k * C + col], 0.0);
  }}
  if (cplx) {{ return vec2<f32>(MUR[k * C + col], MUR[k * C + col + 1u]); }}
  return vec2<f32>(MUR[k * C + col], 0.0);
}}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let tile = wid.x;
  let i = lid.x;
  let lane = i % LN;
  // 1. タイルの先頭の状態 (256 / LN 単位ずつ)
  for (var u0 = 0u; u0 < NS; u0 = u0 + 256u / LN) {{
    let u = u0 + i / LN;
    var acc = vec2<f32>(0.0, 0.0);
    var col = 0u;
    var cplx = false;
    if (u < NS) {{
      col = U[u * 3u];
      cplx = U[u * 3u + 1u] == 1u;
      for (var q = lane; q < tile; q = q + LN) {{ acc = acc + cmul(ld2(false, tile - 1u - q, col, cplx), ld2(true, q, col, cplx)); }}
      if (lane == 0u) {{
        var z = vec2<f32>(Z0[col], 0.0);
        if (cplx) {{ z.y = Z0[col + 1u]; }}
        acc = acc + cmul(ld2(false, tile, col, cplx), z);
      }}
    }}
    Red[i] = acc;
    workgroupBarrier();
{red}    if (lane == 0u && u < NS) {{
      let v = Red[i];
      Cs[col] = v.x;
      if (cplx) {{ Cs[col + 1u] = v.y; }}
    }}
    workgroupBarrier();
  }}
  // 2. 修正
  for (var e = i; e < R * NS; e = e + 256u) {{
    let u = e % NS;
    let j = e / NS + 1u;
    let row = tile * R + j;
    if (row <= S) {{
      let col = U[u * 3u];
      if (U[u * 3u + 1u] == 0u) {{
        Wt[row * C + col] = fma(MU[j * C + col], Cs[col], Wt[row * C + col]);
      }} else {{
        let pr = MU[j * C + col];
        let pi = MU[j * C + col + 1u];
        let cr = Cs[col];
        let ci = Cs[col + 1u];
        Wt[row * C + col] = Wt[row * C + col] + pr * cr - pi * ci;
        Wt[row * C + col + 1u] = Wt[row * C + col + 1u] + pr * ci + pi * cr;
      }}
    }}
  }}
  // 3. 先頭の行と写す列の頭
  if (tile == 0u) {{
    for (var u = i; u < NA; u = u + 256u) {{
      let col = U[u * 3u];
      let kind = U[u * 3u + 1u];
      if (kind == 2u) {{
        let h = U[u * 3u + 2u];
        for (var row = 0u; row < h; row = row + 1u) {{
          var v = 0.0;
          if (row + 1u == h) {{ v = Z0[col]; }}
          Wt[row * C + col] = v;
        }}
      }} else {{
        Wt[col] = Z0[col];
        if (kind == 1u) {{ Wt[col + 1u] = Z0[col + 1u]; }}
      }}
    }}
  }}
}}
"#
    )
}

/// f32 の定数をシェーダの式に (最短で戻せる 10 進の指数表記、負は括弧)。
fn lit(v: f32) -> String {
    if v < 0.0 { format!("({v:e})") } else { format!("{v:e}") }
}

/// Σ k_i · x_i (0 の係数は飛ばす)。fma の入れ子。
fn lin(terms: &[(f32, String)]) -> String {
    let mut e = String::from("0.0");
    for (k, x) in terms.iter().filter(|(k, _)| *k != 0.0) {
        e = format!("fma({}, {x}, {e})", lit(*k));
    }
    e
}

/// 局所のスキャンの設定 (`tile_scan_epi`): タイルの行数 r、単位を配るスレッドの間隔 step、タイルの番号の式、
/// チャンク数 s、列数 c、走査の列 cs (ワークグループのメモリの 1 行)、走査の単位の数 nu。
struct TileScan<'a> {
    r: u32,
    step: u32,
    tile: &'a str,
    s: u32,
    c: u32,
    cs: u32,
    nu: u32,
}

/// 局所のスキャン (rec_k と tile_scan の後半、種類のスロットの gemm_k の後処理): ワークグループのタイル (r チャンク) の
/// 終端の値 b (行 j・列 col が rd(j · cs + col)) を、走査の単位ごとに順に足し込み、w[s + 1] と タイルの終端 E を書く。
fn tile_scan_epi(ts: &TileScan, rd: &dyn Fn(&str) -> String) -> String {
    let (r, step, tile, sn, c, nu) = (ts.r, ts.step, ts.tile, ts.s, ts.c, ts.nu);
    let cs = ts.cs;
    format!(
        r#"  workgroupBarrier();
  let tile = {tile};
  for (var u = t; u < {nu}u; u = u + {step}u) {{
    let col = U[u * 3u];
    let rs = tile * {r}u;
    if (U[u * 3u + 1u] == 0u) {{
      let mu = MU[{c}u + col];
      var v = 0.0;
      for (var j = 0u; j < {r}u; j = j + 1u) {{
        let sj = rs + j;
        if (sj >= {sn}u) {{ break; }}
        v = fma(mu, v, {b0});
        Wt[(sj + 1u) * {c}u + col] = v;
      }}
      E[tile * {c}u + col] = v;
    }} else {{
      let mr = MU[{c}u + col];
      let mi = MU[{c}u + col + 1u];
      var vr = 0.0;
      var vi = 0.0;
      for (var j = 0u; j < {r}u; j = j + 1u) {{
        let sj = rs + j;
        if (sj >= {sn}u) {{ break; }}
        let nr = fma(mr, vr, fma(-mi, vi, {b0}));
        let ni = fma(mr, vi, fma(mi, vr, {b1}));
        vr = nr;
        vi = ni;
        Wt[(sj + 1u) * {c}u + col] = vr;
        Wt[(sj + 1u) * {c}u + col + 1u] = vi;
      }}
      E[tile * {c}u + col] = vr;
      E[tile * {c}u + col + 1u] = vi;
    }}
  }}
}}
"#,
        b0 = rd(&format!("j * {cs}u + col")),
        b1 = rd(&format!("j * {cs}u + col + 1u"))
    )
}

/// 漸化式の 1 回目: 1 スレッド = 1 チャンク、1 ワークグループ = 1 タイル (64 チャンク)。
/// ゼロ状態から L サンプル回し、強制応答 C x + D v (+ OFF) を出力に書く。終端の状態 x から b = x X0 を作り、
/// 走査の列はワークグループのメモリで局所のスキャンをして w と E に (行列積の後処理と同じ値)、写す列は w[s + h] に書く。
///
/// 出力は U サンプルずつワークグループのメモリを通して書く (チャンクの中は連続なので、隣のスレッドが隣の語に書く。
/// 直接書くより 3090 Ti で 1.5〜2 倍速い)。入力も通せる (CSRT_REC_STAGE) が、L1 に乗るので通さない方が速い。
/// 遅れたタップは、信号ごとに前の値をレジスタで持ち回す (チャンクの頭で前の行から読む)。
/// 漸化式のブロックの最後の出力の書き先 (リングの面): RING[(plane0 + q) · cap + (POS[word] + i) mod cap] = scale · y[i, q]。
/// POS[word] はサンプル 0 のリングの位置 (受像機の段 2 の表の頭)。
pub struct RingOut<'a> {
    pub buf: &'a wgpu::Buffer,
    pub pos: &'a wgpu::Buffer,
    pub word: u32,
    pub cap: u32,
    pub plane0: u32,
    pub scale: f32,
}

/// 漸化式のカーネルの種類。Full: 強制応答を出力に書き、終端 → b (局所のスキャン)。Ends: 終端 → b だけ (出力は書かない)。
/// Out: 強制応答 + 自由応答 w[s] · Pc を出力に書く (scan_fix の後。commit ならワークグループ 0 が次のフレームの z0)。
/// vec なら Pc を列を詰めた vec4 の表 (`LinearBlock::pcv`) から読む (足す順は同じで、結果はビット単位で同じ)。
#[derive(Clone, Copy, PartialEq)]
enum RecMode {
    Full,
    Ends,
    Out { commit: bool, vec: bool },
}

fn rec_k_src(lb: &LinearBlock, rc: &RecCoef, row0: u32, c_base: u32, off: bool, mode: RecMode) -> String {
    let write_y = mode != RecMode::Ends;
    let out_mode = matches!(mode, RecMode::Out { .. });
    let (d, m, p, c, cs) = (rc.d, rc.m, lb.p as usize, lb.c as usize, lb.c_scan as usize);
    let l = lb.l as usize;
    // 1 行の語数 (bits は 1 語)
    let nw = if lb.bits { 1 } else { lb.n_sig as usize };
    let pad = |x: usize| if x % 2 == 0 { x + 1 } else { x };
    // U (内側のループの行数): L の約数で 4 以下 (調整用に CSRT_REC_U)、入出力の段のメモリが 12 KB に入る最大。
    // Adreno (Snapdragon G3x Gen 2) では U を L (28・20) にすると遅い (段のメモリで同時に載るワークグループが減り、
    // 段のない rec_k も内側のループが長いと遅い)。U ≤ 4 で Ref-2 の漸化式の計が 1 GHz 換算 2.14 → 1.61 ms、
    // RTX 3090 Ti はほぼ同じ (PLAN §9)。rec_k (Full・Ends) は 8 以下: モード C の b.rec_k (L 56) が U 4 → 8 で 1 割〜2 割速い。
    // rec_out は 4 以下のまま (Ref-2 の a (L 28) が U 7 で 0.51 → 0.66 ms)
    // 段を通すか (調整用に CSRT_REC_STAGE = 0: なし、1: 出力、2: 入力、3: 両方)
    let st: u32 = std::env::var("CSRT_REC_STAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let (stage_out, stage_in) = (st & 1 != 0 && write_y, st & 2 != 0);
    // 入力を vec4 で読む: gv 行 (gv · NW が 4 の倍数) ずつ。f32 の入力を段に通さず、チャンクの先頭が 16 B にそろうとき。
    // スレッドごとに L 行離れた行を 4 B ずつ読むと読み出しの命令が多い (b: 入力を読まないと rec_k 51 → 19 µs)
    let gv = match nw % 4 {
        0 => 1,
        2 => 2,
        _ => 4,
    };
    let vin = !lb.bits
        && !stage_in
        && (row0 as usize * nw).is_multiple_of(4)
        && (l * nw).is_multiple_of(4)
        && std::env::var("CSRT_REC_VEC").map(|v| v != "0").unwrap_or(true);
    let need = |u: usize| 64 * (if stage_in { pad(u * nw) } else { 0 } + if stage_out { pad(u * p) } else { 0 }) * 4;
    let umax: usize = std::env::var("CSRT_REC_U").ok().and_then(|v| v.parse().ok()).unwrap_or(if out_mode { 4 } else { 8 });
    let u = (1..=l.min(umax.max(1)))
        .rev()
        .filter(|&u| l.is_multiple_of(u) && (!vin || u.is_multiple_of(gv)))
        .find(|&u| need(u) <= 12 * 1024)
        .unwrap_or(gv);
    let (is, os) = (if stage_in { pad(u * nw) } else { 0 }, if stage_out { pad(u * p) } else { 0 });
    let a_ty = if lb.bits { "u32" } else { "f32" };
    let zero = if lb.bits { "0u" } else { "0.0" };
    // 信号 (bits は語 0) ごとの最大の遅れ
    let sig_of = |q: usize| if lb.bits { 0 } else { rc.taps[2 * q] as usize };
    let mut maxlag = vec![0usize; nw];
    let mut used = vec![false; nw];
    for q in 0..m {
        let g = sig_of(q);
        used[g] = true;
        maxlag[g] = maxlag[g].max(rc.taps[2 * q + 1] as usize);
    }
    let mut s = String::new();
    let a_decl = if vin { "vec4<f32>".to_string() } else { a_ty.to_string() };
    let pc_vec = matches!(mode, RecMode::Out { vec: true, .. });
    let nv = c.div_ceil(4);
    if let RecMode::Out { commit, .. } = mode {
        let pc_decl = if pc_vec { "PCV: array<vec4<f32>>" } else { "PC: array<f32>" };
        let _ = writeln!(
            s,
            "@group(0) @binding(0) var<storage, read> A: array<{a_decl}>;\n@group(0) @binding(1) var<storage, read> Wt: array<f32>;\n@group(0) @binding(2) var<storage, read> {pc_decl};\n@group(0) @binding(3) var<storage, read_write> Y: array<f32>;"
        );
        let mut b = 4;
        if off {
            let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read> OFF: array<f32>;");
            b += 1;
        }
        if commit {
            let _ = writeln!(
                s,
                "@group(0) @binding({b}) var<storage, read> MM: array<f32>;\n@group(0) @binding({}) var<storage, read_write> Z0: array<f32>;",
                b + 1
            );
        }
    } else {
        let _ = writeln!(
            s,
            "@group(0) @binding(0) var<storage, read> A: array<{a_decl}>;\n@group(0) @binding(1) var<storage, read_write> Wt: array<f32>;\n@group(0) @binding(2) var<storage, read_write> E: array<f32>;\n@group(0) @binding(3) var<storage, read> U: array<u32>;\n@group(0) @binding(4) var<storage, read> MU: array<f32>;\n@group(0) @binding(5) var<storage, read_write> Y: array<f32>;"
        );
        if off {
            let _ = writeln!(s, "@group(0) @binding(6) var<storage, read> OFF: array<f32>;");
        }
    }
    if vin {
        let _ = writeln!(s, "fn a_at(i: u32) -> f32 {{ return A[i >> 2u][i & 3u]; }}");
    }
    let _ = writeln!(
        s,
        "const S: u32 = {}u;\nconst L: u32 = {l}u;\nconst C: u32 = {c}u;\nconst CS: u32 = {}u;\nconst NU: u32 = {}u;\nconst NW: u32 = {nw}u;\nconst UB: u32 = {u}u;",
        lb.s,
        cs.max(1),
        lb.n_scan,
    );
    if !out_mode {
        let _ = writeln!(s, "var<workgroup> Bw: array<f32, {}>;", 64 * cs.max(1));
    }
    if stage_in {
        let _ = writeln!(s, "var<workgroup> Inb: array<{a_ty}, {}>;", 64 * is);
    }
    if stage_out {
        let _ = writeln!(s, "var<workgroup> Outb: array<f32, {}>;", 64 * os);
    }
    let _ = writeln!(
        s,
        "@compute @workgroup_size(64)\nfn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{\n  let t = lid.x;\n  let s0 = wid.x * 64u;\n  let s = s0 + t;\n  let live = s < S;\n  let rb = {row0}u + s * L;"
    );
    match mode {
        RecMode::Ends => {
            // 出力は書かない (束縛は残す)
            s.push_str("  _ = &Y;\n");
            if off {
                s.push_str("  _ = &OFF;\n");
            }
        }
        RecMode::Out { commit, .. } => {
            if commit {
                s.push_str("  if (wid.x == 0u) {\n    for (var col = t; col < C; col = col + 64u) {\n      var acc = 0.0;\n      for (var i = 0u; i < C; i = i + 1u) { acc = fma(Wt[S * C + i], MM[i * C + col], acc); }\n      Z0[col] = acc;\n    }\n  }\n");
            }
            // チャンクの先頭の状態 w[s] (列の座標)
            for col in 0..c {
                let _ = writeln!(s, "  var wv{col} = 0.0;\n  if (live) {{ wv{col} = Wt[s * C + {col}u]; }}");
            }
        }
        RecMode::Full => {}
    }
    for i in 0..d {
        let _ = writeln!(s, "  var x{i} = 0.0;");
    }
    for g in 0..nw {
        for k in 1..=maxlag[g] {
            let src = if vin { format!("a_at((rb - {k}u) * NW + {g}u)") } else { format!("A[(rb - {k}u) * NW + {g}u]") };
            let _ = writeln!(s, "  var h{g}_{k} = {zero};\n  if (live) {{ h{g}_{k} = {src}; }}");
        }
    }
    let _ = writeln!(s, "  for (var jb = 0u; jb < L; jb = jb + UB) {{");
    if stage_in {
        let _ = writeln!(
            s,
            "    for (var e = t; e < 64u * UB * NW; e = e + 64u) {{\n      let ch = e / (UB * NW);\n      let o = e % (UB * NW);\n      var v = {zero};\n      if (s0 + ch < S) {{ v = A[({row0}u + (s0 + ch) * L + jb) * NW + o]; }}\n      Inb[ch * {is}u + o] = v;\n    }}\n    workgroupBarrier();"
        );
    }
    let main_s = s;
    let mut s = String::new();
    for q in 0..m {
        let (sig, lag) = (rc.taps[2 * q] as usize, rc.taps[2 * q + 1] as usize);
        let g = sig_of(q);
        let src = if lag == 0 { format!("c{g}") } else { format!("h{g}_{lag}") };
        if lb.bits {
            let mask = (1u64 << rc.wid[q]) - 1;
            let _ = writeln!(s, "        let v{q} = f32(({src} >> {sig}u) & {mask}u);");
        } else {
            let _ = writeln!(s, "        let v{q} = {src};");
        }
    }
    for q in 0..p {
        if !write_y {
            break;
        }
        let mut tm: Vec<(f32, String)> = (0..d).map(|i| (rc.cm[q * d + i], format!("x{i}"))).collect();
        tm.extend((0..m).map(|t| (rc.dm[q * m + t], format!("v{t}"))));
        let o = if off { format!(" + OFF[{q}u]") } else { String::new() };
        let val = if out_mode {
            // 強制応答 f と自由応答 a (rec_free と同じ順の fma) の和
            let _ = writeln!(s, "        let f{q} = {}{o};\n        var a{q} = 0.0;", lin(&tm));
            if pc_vec {
                for g in 0..nv {
                    let _ = writeln!(s, "        let pv{q}_{g} = PCV[((jb + jj) * {p}u + {q}u) * {nv}u + {g}u];");
                }
            }
            for col in 0..c {
                if pc_vec {
                    let _ = writeln!(s, "        a{q} = fma(wv{col}, pv{q}_{}.{}, a{q});", col / 4, ["x", "y", "z", "w"][col % 4]);
                } else {
                    let _ = writeln!(s, "        a{q} = fma(wv{col}, PC[{}u + (jb + jj) * {p}u + {q}u], a{q});", col * l * p);
                }
            }
            format!("f{q} + a{q}")
        } else {
            format!("{}{o}", lin(&tm))
        };
        if stage_out {
            let _ = writeln!(s, "        Outb[t * {os}u + jj * {p}u + {q}u] = {val};");
        } else {
            let _ = writeln!(s, "        Y[{c_base}u + (s * L + jb + jj) * {p}u + {q}u] = {val};");
        }
    }
    for i in 0..d {
        let mut tm: Vec<(f32, String)> = (0..d).map(|k| (rc.a[i * d + k], format!("x{k}"))).collect();
        tm.extend((0..m).map(|t| (rc.b[i * m + t], format!("v{t}"))));
        let _ = writeln!(s, "        let n{i} = {};", lin(&tm));
    }
    for i in 0..d {
        let _ = writeln!(s, "        x{i} = n{i};");
    }
    for g in 0..nw {
        for k in (1..=maxlag[g]).rev() {
            let prev = if k == 1 { format!("c{g}") } else { format!("h{g}_{}", k - 1) };
            let _ = writeln!(s, "        h{g}_{k} = {prev};");
        }
    }
    let body = s;
    let mut s = main_s;
    if vin {
        let nvi = gv * nw / 4;
        let _ = writeln!(
            s,
            "    if (live) {{\n      for (var jg = 0u; jg < UB; jg = jg + {gv}u) {{\n        let ia = ((rb + jb + jg) * NW) >> 2u;"
        );
        for v in 0..nvi {
            let _ = writeln!(s, "        let va{v} = A[ia + {v}u];");
        }
        for r in 0..gv {
            let _ = writeln!(s, "        {{\n        let jj = jg + {r}u;");
            for (g, _) in used.iter().enumerate().filter(|(_, &u)| u) {
                let e = r * nw + g;
                let _ = writeln!(s, "        let c{g} = va{}.{};", e / 4, ["x", "y", "z", "w"][e % 4]);
            }
            s.push_str(&body);
            let _ = writeln!(s, "        }}");
        }
    } else {
        let _ = writeln!(s, "    if (live) {{\n      for (var jj = 0u; jj < UB; jj = jj + 1u) {{");
        for g in 0..nw {
            if used[g] {
                if stage_in {
                    let _ = writeln!(s, "        let c{g} = Inb[t * {is}u + jj * NW + {g}u];");
                } else {
                    let _ = writeln!(s, "        let c{g} = A[(rb + jb + jj) * NW + {g}u];");
                }
            }
        }
        s.push_str(&body);
    }
    let _ = writeln!(s, "      }}\n    }}");
    if stage_out {
        let _ = writeln!(
            s,
            "    workgroupBarrier();\n    for (var e = t; e < 64u * UB * {p}u; e = e + 64u) {{\n      let ch = e / (UB * {p}u);\n      let o = e % (UB * {p}u);\n      if (s0 + ch < S) {{ Y[{c_base}u + ((s0 + ch) * L + jb) * {p}u + o] = Outb[ch * {os}u + o]; }}\n    }}"
        );
    }
    if stage_in || stage_out {
        let _ = writeln!(s, "    workgroupBarrier();");
    }
    if out_mode {
        let _ = writeln!(s, "  }}\n}}");
        return s;
    }
    let _ = writeln!(s, "  }}\n  if (live) {{");
    for col in 0..c {
        let tm: Vec<(f32, String)> = (0..d).map(|i| (rc.x0[i * c + col], format!("x{i}"))).collect();
        if col < cs {
            let _ = writeln!(s, "    Bw[t * CS + {col}u] = {};", lin(&tm));
        } else {
            let _ = writeln!(
                s,
                "    {{\n      let h = U[(NU + {}u) * 3u + 2u];\n      if (s + h <= S) {{ Wt[(s + h) * C + {col}u] = {}; }}\n    }}",
                col - cs,
                lin(&tm)
            );
        }
    }
    s.push_str("  }\n");
    s.push_str(&tile_scan_epi(
        &TileScan { r: 64, step: 64, tile: "wid.x", s: lb.s, c: lb.c, cs: lb.c_scan.max(1), nu: lb.n_scan },
        &|i| format!("Bw[{i}]"),
    ));
    s
}

/// 融合したときの局所のスキャン: 1 スレッド = 1 チャンク、1 ワークグループ = 1 タイル (64 チャンク)。
/// 終端の値 b[s] を外のバッファ BS (S × C) から読む (rec_k の後半と同じ)。
fn tile_scan_src(lb: &LinearBlock) -> String {
    let (c, cs) = (lb.c, lb.c_scan);
    let mut s = format!(
        r#"@group(0) @binding(0) var<storage, read> BS: array<f32>;
@group(0) @binding(1) var<storage, read_write> Wt: array<f32>;
@group(0) @binding(2) var<storage, read_write> E: array<f32>;
@group(0) @binding(3) var<storage, read> U: array<u32>;
@group(0) @binding(4) var<storage, read> MU: array<f32>;
const S: u32 = {s}u;
const C: u32 = {c}u;
const CS: u32 = {csm}u;
const NU: u32 = {nu}u;
var<workgroup> Bw: array<f32, {bw}>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
  let t = lid.x;
  let s = wid.x * 64u + t;
  if (s < S) {{
    for (var col = 0u; col < C; col = col + 1u) {{
      let v = BS[s * C + col];
      if (col < {cs}u) {{
        Bw[t * CS + col] = v;
      }} else {{
        let h = U[(NU + col - {cs}u) * 3u + 2u];
        if (s + h <= S) {{ Wt[(s + h) * C + col] = v; }}
      }}
    }}
  }}
"#,
        s = lb.s,
        csm = cs.max(1),
        nu = lb.n_scan,
        bw = 64 * cs.max(1),
    );
    s.push_str(&tile_scan_epi(
        &TileScan { r: 64, step: 64, tile: "wid.x", s: lb.s, c: lb.c, cs: lb.c_scan.max(1), nu: lb.n_scan },
        &|i| format!("Bw[{i}]"),
    ));
    s
}

/// 融合したときの次のフレームの z0 = w[S] · MM (rec_free の z0 と同じ)。
fn commit_src(lb: &LinearBlock) -> String {
    format!(
        r#"@group(0) @binding(0) var<storage, read> Wst: array<f32>;
@group(0) @binding(1) var<storage, read> MM: array<f32>;
@group(0) @binding(2) var<storage, read_write> Z0: array<f32>;
const S: u32 = {s}u;
const C: u32 = {c}u;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {{
  for (var col = lid.x; col < C; col = col + 64u) {{
    var acc = 0.0;
    for (var i = 0u; i < C; i = i + 1u) {{ acc = fma(Wst[S * C + i], MM[i * C + col], acc); }}
    Z0[col] = acc;
  }}
}}
"#,
        s = lb.s,
        c = lb.c
    )
}

/// 漸化式の 2 回目: 1 スレッド = 1 サンプル。自由応答 w[s] · Pc[:, j·p + q] を出力に足す。
/// z0 なら、ワークグループ 0 が次のフレームの z0 = w[S] · MM を書く (このディスパッチで Z0 を読むものはない)。
/// ring = (cap, plane0, scale, word): 出力 y[i, q] を Y に書き戻さず、RING[(plane0 + q) · cap + (POS[word] + i) mod cap] = scale · y
/// に書く。
fn rec_free_src(lb: &LinearBlock, c_base: u32, z0: bool, ring: Option<(u32, u32, f32, u32)>) -> String {
    let (c, l, p) = (lb.c, lb.l, lb.p);
    let mut s = format!(
        "@group(0) @binding(0) var<storage, read> Wst: array<f32>;\n@group(0) @binding(1) var<storage, read> PC: array<f32>;\n@group(0) @binding(2) var<storage, {}> Y: array<f32>;\n",
        if ring.is_some() { "read" } else { "read_write" }
    );
    let mut b = 3;
    if z0 {
        s.push_str("@group(0) @binding(3) var<storage, read> MM: array<f32>;\n@group(0) @binding(4) var<storage, read_write> Z0: array<f32>;\n");
        b = 5;
    }
    if ring.is_some() {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read_write> RING: array<f32>;\n@group(0) @binding({}) var<storage, read> POS: array<u32>;", b + 1);
    }
    let _ = writeln!(
        s,
        "const S: u32 = {}u;\nconst L: u32 = {l}u;\nconst C: u32 = {c}u;\n@compute @workgroup_size(256)\nfn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{",
        lb.s
    );
    if z0 {
        s.push_str("  if (wid.x == 0u) {\n    for (var col = lid.x; col < C; col = col + 256u) {\n      var acc = 0.0;\n      for (var i = 0u; i < C; i = i + 1u) { acc = fma(Wst[S * C + i], MM[i * C + col], acc); }\n      Z0[col] = acc;\n    }\n  }\n");
    }
    s.push_str("  let i = wid.x * 256u + lid.x;\n  if (i < S * L) {\n    let s = i / L;\n    let j = i % L;\n");
    if let Some((cap, _, _, w)) = ring {
        let _ = writeln!(s, "    let r = (POS[{w}] + i) % {cap}u;");
    }
    for q in 0..p {
        let store = match ring {
            Some((cap, pl0, sc, _)) => format!("RING[{}u + r] = {} * (Y[o] + acc);", (pl0 + q) * cap, crate::ref1::lit(sc)),
            None => "Y[o] = Y[o] + acc;".to_string(),
        };
        let _ = writeln!(
            s,
            "    {{\n      var acc = 0.0;\n      for (var col = 0u; col < C; col = col + 1u) {{ acc = fma(Wst[s * C + col], PC[col * {}u + j * {p}u + {q}u], acc); }}\n      let o = {c_base}u + i * {p}u + {q}u;\n      {store}\n    }}",
            l * p
        );
    }
    s.push_str("  }\n}\n");
    s
}
