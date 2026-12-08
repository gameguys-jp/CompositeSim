//! CompositeSim の実時間ランタイムの本番実装 (wgpu の計算シェーダ)。
//!
//! - `gpu`: wgpu の初期化、1 フレームの操作の並び (`Program`)、時間の計測
//! - `bundle`: オフライン (Python) が書き出した係数・表・初期状態の読み込み
//! - `linear`: 線形ブロックのチャンク並列の厳密評価 (チャンク行列積 + モードのスキャン)
//! - `ref1`: Ref-1 の生成側 (論理出力 → 線形部 → 変調器 → 出力段)
//! - `link`: 「送信だけ」のモードの受け手側 (エミュレータの機械から TCP で画素を受ける)
//!
//! C ABI (`csrt_*`) は Python (ctypes) の試験と、エミュレータへの組み込みに使う。
//! 受像側の PC のアプリ (`native/tv`) は rlib として使う (同じ wgpu を `compositesim_rt::wgpu` で使う)。

pub mod bundle;
pub mod chain;
pub mod channel;
pub mod gpu;
pub mod linear;
pub mod link;
pub mod params;
pub mod receiver;
pub mod light;
pub mod ref1;
pub mod ref2;
pub mod ref3;
pub mod ref3l;
pub mod vk;

pub use wgpu;

use std::ffi::{c_char, CStr};
use std::path::Path;

use bundle::Bundle;
use gpu::{Gpu, Pipelines, Profiler, Res};
use linear::{copy_within, LinearBlock};

/// C ABI の版 (`include/compositesim_rt.h` の `CSRT_ABI_VERSION` と同じ値)。今ある関数の引数・戻り値・意味・定数を、
/// 前の呼び出し側がそのままでは動かなくなる形で変えたときに上げる (関数や情報の JSON の項目を足すだけなら上げない)。
pub const ABI_VERSION: u32 = 1;

/// C ABI の版 (呼び出し側は、組み込んだヘッダの `CSRT_ABI_VERSION` と同じかを最初に確かめる)。
#[no_mangle]
pub extern "C" fn csrt_abi_version() -> u32 {
    ABI_VERSION
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn put(buf: *mut c_char, len: usize, msg: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let b = msg.as_bytes();
    let n = b.len().min(len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf as *mut u8, n);
        *buf.add(n) = 0;
    }
}

/// パニックを C ABI の外に出さない (エラーの文字列にする)。
fn guard<T>(f: impl FnOnce() -> Res<T>) -> Res<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(e) => Err(e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "panic".into())),
    }
}

fn json_times(t: &[(String, f64)]) -> String {
    let labels: Vec<String> = t.iter().map(|(l, _)| format!("\"{l}\"")).collect();
    let us: Vec<String> = t.iter().map(|(_, v)| format!("{v:.3}")).collect();
    format!("{{\"labels\": [{}], \"us\": [{}]}}", labels.join(", "), us.join(", "))
}

/// 線形ブロック 1 つを frames フレーム流す (試験用)。input は frames·n·n_sig 語 (f32 か、bits なら u32)、
/// output は frames·n·p。最後のフレームは計測しながら流し、info に JSON ({"gpu", "labels", "us"}) を書く。
fn linear_run(dir: &str, name: &str, backend: &str, checked: bool, frames: usize, input: &[u32], output: &mut [f32]) -> Res<String> {
    let gpu = Gpu::new(backend, checked)?;
    let bd = Bundle::load(Path::new(dir))?;
    let blk = LinearBlock::load(&gpu, &bd, name)?;
    let n = blk.n() as usize;
    let ns = if blk.bits { 1 } else { blk.n_sig as usize }; // 1 行の語数
    let p = blk.p as usize;
    if input.len() != frames * n * ns || output.len() != frames * n * p {
        return Err("入力・出力の大きさが違います".into());
    }
    let hin = blk.h.max(1);
    let hist: Vec<u32> = if blk.bits { bd.u32(&format!("{name}.hist"))? } else { bytemuck::cast_vec(bd.f32(&format!("{name}.hist"))?) };
    if hist.len() != (blk.h as usize) * ns {
        return Err(format!("{name}.hist の大きさ"));
    }
    let inbuf = gpu.storage("in", 4 * ((hin as usize + n) * ns) as u64);
    gpu.write(&inbuf, ((hin - blk.h) as usize * ns) as u64, &hist);
    let outbuf = gpu.storage("out", 4 * (n * p) as u64);
    let mut pipes = Pipelines::default();
    let mut prog = blk.program(&gpu, &mut pipes, &inbuf, hin, &outbuf, 0, None)?;
    copy_within(&mut prog, &inbuf, (n * ns) as u32, 0, hin * ns as u32)?;
    prog.finish(&gpu, &mut pipes)?;
    let prof = Profiler::new(&gpu, 64).ok();
    let mut times = Vec::new();
    for f in 0..frames {
        gpu.write(&inbuf, (hin as usize * ns) as u64, &input[f * n * ns..(f + 1) * n * ns]);
        match (&prof, f + 1 == frames) {
            (Some(pr), true) => times = pr.run(&gpu, &prog)?,
            _ => {
                prog.run(&gpu)?;
            }
        }
        let y: Vec<f32> = gpu.read(&outbuf, 0, n * p)?;
        output[f * n * p..(f + 1) * n * p].copy_from_slice(&y);
    }
    Ok(format!("{{\"gpu\": \"{}\", \"times\": {}}}", gpu.info.replace('"', "'"), json_times(&times)))
}

/// # Safety
/// ポインタは Python 側が確保した十分な大きさの配列。
#[no_mangle]
pub unsafe extern "C" fn csrt_linear_run(dir: *const c_char, name: *const c_char, backend: *const c_char, checked: i32,
                                         frames: usize, input: *const u32, n_in: usize, output: *mut f32, n_out: usize,
                                         info: *mut c_char, info_len: usize) -> i32 {
    let inp = std::slice::from_raw_parts(input, n_in);
    let out = std::slice::from_raw_parts_mut(output, n_out);
    match guard(|| linear_run(&cstr(dir), &cstr(name), &cstr(backend), checked != 0, frames, inp, out)) {
        Ok(s) => {
            put(info, info_len, &s);
            0
        }
        Err(e) => {
            put(info, info_len, &e);
            1
        }
    }
}

/// Ref-1 の生成側を frames フレーム流す (試験用)。output は frames·n (各フレームのコンポジット電圧)。
/// info に JSON ({"gpu", "times": 最後のフレームの起動ごとの時間, "wall_us": 2 フレーム目以降の 1 フレームの壁時計の時間}) を書く。
fn ref1_run(dir: &str, backend: &str, checked: bool, frames: usize, pix: Option<&[u8]>, output: &mut [f32]) -> Res<String> {
    let gpu = Gpu::new(backend, checked)?;
    let bd = Bundle::load(Path::new(dir))?;
    let r = ref1::Generator::load(&gpu, &bd)?;
    let n = r.n() as usize;
    if output.len() != frames * n {
        return Err("出力の大きさが違います".into());
    }
    let (pw, ph, _) = r.pixel_size();
    // 画素はフレームごとに RGBA8 (4 バイト / 画素) かパレットの番号 (1 バイト / 画素、Ref-2)
    let np = (pw * ph) as usize;
    let (fmt, bpp) = match pix.map(|p| p.len()) {
        Some(l) if l == frames * np => (ref1::PIX_INDEX8, 1),
        Some(l) if l == frames * np * 4 => (ref1::PIX_RGBA8, 4),
        Some(_) => return Err("画素の大きさが違います".into()),
        None => (ref1::PIX_RGBA8, 4),
    };
    let fsz = np * bpp;
    let mut pipes = Pipelines::default();
    let mut p_first = r.program(&gpu, &mut pipes, true)?;
    let mut p_next = r.program(&gpu, &mut pipes, false)?;
    p_first.finish(&gpu, &mut pipes)?;
    p_next.finish(&gpu, &mut pipes)?;
    let prof = Profiler::new(&gpu, 256).ok();
    let mut times = Vec::new();
    let mut wall = Vec::new();
    // 表の範囲外の数 (フレームごと: 変調器、出力段)
    let mut oor = receiver::OutOfRange::default();
    let mut oor_f = Vec::new();
    let mut fphase = r.frame_phase();
    for f in 0..frames {
        let prog = if f == 0 { &p_first } else { &p_next };
        if let Some(p) = pix {
            r.set_pixels(&gpu, &p[f * fsz..(f + 1) * fsz], fmt, pw, ph, bpp * pw as usize)?;
        }
        if let Some(fp) = &mut fphase {
            fp.begin(&gpu);
        }
        let t0 = std::time::Instant::now();
        match (&prof, f + 1 == frames && f > 0) {
            (Some(pr), true) => times = pr.run(&gpu, prog)?,
            _ => {
                prog.run(&gpu)?;
                gpu.wait()?;
                if f > 0 {
                    wall.push(t0.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
        let y: Vec<f32> = gpu.read(r.y(), 0, n)?;
        output[f * n..(f + 1) * n].copy_from_slice(&y);
        if let Some(b) = r.oor() {
            let c: Vec<u32> = gpu.read(b, 0, 2)?;
            oor.update([c[0], c[1]]);
            oor_f.push(format!("[{}, {}]", oor.last[0], oor.last[1]));
        }
    }
    let w = if wall.is_empty() { 0.0 } else { wall.iter().cloned().fold(f64::INFINITY, f64::min) };
    Ok(format!("{{\"gpu\": \"{}\", \"times\": {}, \"wall_us\": {w:.1}, \"fused\": {}, \"oor\": [{}]}}", gpu.info.replace('"', "'"),
               json_times(&times), r.fused(), oor_f.join(", ")))
}

/// # Safety
/// ポインタは Python 側が確保した十分な大きさの配列。
#[no_mangle]
pub unsafe extern "C" fn csrt_ref1_run(dir: *const c_char, backend: *const c_char, checked: i32, frames: usize, pix: *const u8,
                                       pix_len: usize, output: *mut f32, n_out: usize, info: *mut c_char, info_len: usize) -> i32 {
    let out = std::slice::from_raw_parts_mut(output, n_out);
    let pix = (!pix.is_null()).then(|| std::slice::from_raw_parts(pix, pix_len));
    match guard(|| ref1_run(&cstr(dir), &cstr(backend), checked != 0, frames, pix, out)) {
        Ok(s) => {
            put(info, info_len, &s);
            0
        }
        Err(e) => {
            put(info, info_len, &e);
            1
        }
    }
}

/// 鎖 (`export.export_chain` / `export.export_receiver` のバンドル) を frames ブロック回す (検証とベンチマーク用)。
/// input: ホストの信号源なら (frames, n)。disp: 最後の表示 (2H, W, 3)。
/// rows / idx があれば、描いた行を描いた順に (max_rows, W, 3) / (max_rows,) で返す。
#[allow(clippy::too_many_arguments)]
fn chain_run(dir: &str, backend: &str, checked: bool, frames: usize, input: Option<&[f32]>, disp: &mut [f32], mut rows: Option<&mut [f32]>,
             mut idx: Option<&mut [i32]>) -> Res<String> {
    let mut c = chain::Chain::load(Path::new(dir), backend, checked)?;
    let n = c.n() as usize;
    let (h2, w) = c.shape();
    let nd = (h2 * w * 3) as usize;
    let nr = (w * 3) as usize;
    if input.is_some_and(|x| x.len() != frames * n) || input.is_some() != c.host_source() || disp.len() != nd {
        return Err("入出力の大きさが違います".into());
    }
    let collect = rows.is_some();
    let frame = |f: usize| input.map(|x| &x[f * n..(f + 1) * n]);
    let mut tm: Vec<chain::StepTiming> = Vec::new();
    let (mut t1, mut t2) = (Vec::new(), Vec::new());
    let mut n_rows = 0usize;
    for f in 0..frames {
        if f + 1 == frames && f > 0 && !collect {
            (t1, t2) = c.profile(frame(f))?;
        } else {
            c.step(frame(f), true, collect)?;
            if f > 0 {
                tm.push(c.timing);
            }
        }
        if let (Some(r), Some(ix)) = (rows.as_deref_mut(), idx.as_deref_mut()) {
            let (d, dr) = c.with_rx(|rx| -> Res<(Vec<f32>, Vec<u32>)> {
                let m = rx.n_draw as usize;
                let d = if m > 0 { c.gpu.read(&rx.rows, 0, m * nr)? } else { Vec::new() };
                Ok((d, rx.draw_rows.clone()))
            })??;
            let m = dr.len();
            if (n_rows + m) * nr > r.len() || n_rows + m > ix.len() {
                return Err("描いた行が出力に入りません".into());
            }
            r[n_rows * nr..(n_rows + m) * nr].copy_from_slice(&d);
            for (q, &v) in dr.iter().enumerate() {
                ix[n_rows + q] = v as i32;
            }
            n_rows += m;
        }
    }
    c.read_yuv(disp)?;
    let med = |g: fn(&chain::StepTiming) -> f64| {
        let mut v: Vec<f64> = tm.iter().map(g).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if v.is_empty() { 0.0 } else { v[v.len() / 2] }
    };
    let wall = [
        med(|t| t.encode1),
        med(|t| t.wait1),
        med(|t| t.slow),
        med(|t| t.tables),
        med(|t| t.encode2),
        med(|t| t.total),
    ];
    let ws: Vec<String> = wall.iter().map(|v| format!("{v:.1}")).collect();
    let labels = "[\"encode1\", \"wait1\", \"slowpath\", \"tables\", \"encode2\", \"total\"]";
    Ok(format!(
        "{{\"gpu\": \"{}\", \"late\": {}, \"lines\": {}, \"oor_mod_total\": {}, \"oor_out_total\": {}, \"n_rows\": {n_rows}, \"g1\": {}, \"g2\": {}, \"wall_us\": [{}], \"wall_labels\": {labels}}}",
        c.gpu.info.replace('"', "'"),
        c.late,
        c.lines,
        c.oor.total[0],
        c.oor.total[1],
        json_times(&t1),
        json_times(&t2),
        ws.join(", ")
    ))
}

/// # Safety
/// ポインタは Python 側が確保した十分な大きさの配列。input (ホストの信号源でなければ) と rows / idx は null でもよい。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_run(dir: *const c_char, backend: *const c_char, checked: i32, frames: usize, input: *const f32,
                                        n_in: usize, disp: *mut f32, n_disp: usize, rows: *mut f32, idx: *mut i32, max_rows: usize,
                                        row_len: usize, info: *mut c_char, info_len: usize) -> i32 {
    let inp = if input.is_null() { None } else { Some(std::slice::from_raw_parts(input, n_in)) };
    let d = std::slice::from_raw_parts_mut(disp, n_disp);
    let (r, ix) = if rows.is_null() || idx.is_null() {
        (None, None)
    } else {
        (Some(std::slice::from_raw_parts_mut(rows, max_rows * row_len)), Some(std::slice::from_raw_parts_mut(idx, max_rows)))
    };
    match guard(|| chain_run(&cstr(dir), &cstr(backend), checked != 0, frames, inp, d, r, ix)) {
        Ok(s) => {
            put(info, info_len, &s);
            0
        }
        Err(e) => {
            put(info, info_len, &e);
            1
        }
    }
}

// ---- エミュレータ向けの C ABI (鎖を作って、1 フレームずつ回す) ----

fn status(r: Res<()>, err: *mut c_char, err_len: usize) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) => {
            put(err, err_len, &e);
            1
        }
    }
}

/// 鎖をバンドル (`export.export_chain`) から作る。失敗したら null を返し、err にわけを書く。
///
/// # Safety
/// dir / backend は NUL 終端の文字列、err は err_len バイトの領域。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_new(dir: *const c_char, backend: *const c_char, err: *mut c_char, err_len: usize) -> *mut chain::Chain {
    match guard(|| chain::Chain::load(Path::new(&cstr(dir)), &cstr(backend), false)) {
        Ok(c) => Box::into_raw(Box::new(c)),
        Err(e) => {
            put(err, err_len, &e);
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// c は `csrt_chain_new` が返したもの (null でもよい)。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_free(c: *mut chain::Chain) {
    if !c.is_null() {
        drop(Box::from_raw(c));
    }
}

/// 大きさ: out[0..4] = [ブロック長 n (サンプル), 表示の行 2H, 表示の幅 W, ホストの信号源なら 1]。
///
/// # Safety
/// c は有効な鎖、out は 4 個の u32。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_size(c: *const chain::Chain, out: *mut u32) {
    let c = &*c;
    let (h2, w) = c.shape();
    std::slice::from_raw_parts_mut(out, 4).copy_from_slice(&[c.n(), h2, w, c.host_source() as u32]);
}

/// 1 フレーム進める (G2 は待たずに戻る)。input はホストの信号源のときだけ (n 個、それ以外は null)。
///
/// # Safety
/// c は有効な鎖、input は n_in 個の f32 (または null)、err は err_len バイト。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_step(c: *mut chain::Chain, input: *const f32, n_in: usize, err: *mut c_char, err_len: usize) -> i32 {
    let c = &mut *c;
    let inp = if input.is_null() { None } else { Some(std::slice::from_raw_parts(input, n_in)) };
    status(guard(|| c.step(inp, false, false)), err, err_len)
}

/// パイプライン化した 1 フレーム (前のフレームの遅いパスと G2、このフレームの G1 を 1 回で送り、待たずに戻る)。
/// 表示は 1 フレーム遅れる。input は `csrt_chain_step` と同じ。
///
/// # Safety
/// c は有効な鎖、input は n_in 個の f32 (または null)、err は err_len バイト。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_submit(c: *mut chain::Chain, input: *const f32, n_in: usize, err: *mut c_char, err_len: usize) -> i32 {
    let c = &mut *c;
    let inp = if input.is_null() { None } else { Some(std::slice::from_raw_parts(input, n_in)) };
    status(guard(|| c.submit(inp)), err, err_len)
}

/// パイプラインの深さ (1 か 2、既定 1)。submit(N) は N − depth が済むのを待ち、表示は depth フレーム遅れる。
///
/// # Safety
/// c は有効な鎖、err は err_len バイト。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_set_depth(c: *mut chain::Chain, depth: u32, err: *mut c_char, err_len: usize) -> i32 {
    let c = &mut *c;
    status(guard(|| c.set_depth(depth)), err, err_len)
}

/// パイプラインに残ったフレームを済ませる (表示が最後に渡したフレームまで進む)。
///
/// # Safety
/// c は有効な鎖、err は err_len バイト。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_flush(c: *mut chain::Chain, err: *mut c_char, err_len: usize) -> i32 {
    let c = &mut *c;
    status(guard(|| c.flush()), err, err_len)
}

/// 表示を RGBA8 で読む (行は row0 から row_step おき、u32 で R が下位のバイト)。表示するフレームの段 2 の完了を待つ
/// (作業のスレッドが map 済みなら写すだけ)。
///
/// # Safety
/// c は有効な鎖、out は n_out 個の u32。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_read_rgba(c: *const chain::Chain, out: *mut u32, n_out: usize, row0: u32, row_step: u32, err: *mut c_char,
                                              err_len: usize) -> i32 {
    let c = &*c;
    let o = std::slice::from_raw_parts_mut(out, n_out);
    status(guard(|| c.read_rgba(o, row0, row_step)), err, err_len)
}

/// 表示 (2H 行 × W、RGBA8) を写さずに見る: *pix に先頭の画素 (行の間隔は W 画素) を書く。read_rgba と同じフレーム。
/// 次の submit・step・free まで有効。
///
/// # Safety
/// c は有効な鎖、pix は書ける場所。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_map_rgba(c: *const chain::Chain, pix: *mut *const u32, err: *mut c_char, err_len: usize) -> i32 {
    let c = &*c;
    status(
        guard(|| {
            *pix = c.map_rgba()?;
            Ok(())
        }),
        err,
        err_len,
    )
}

/// 映像チップの出力の大きさ: out[0..3] = [横の画素数、行数、DAC のビット数]。Ref-1 の回路がない鎖では −1。
///
/// # Safety
/// c は有効な鎖、out は 3 個の u32。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_pixel_size(c: *const chain::Chain, out: *mut u32) -> i32 {
    let c = &*c;
    match c.pixel_size() {
        Ok((w, h, b)) => {
            std::slice::from_raw_parts_mut(out, 3).copy_from_slice(&[w, h, b]);
            0
        }
        Err(_) => -1,
    }
}

/// 次に送るフレームの画素 (映像チップの出力)。format: 0 = RGBA8 (u32、R が下位のバイト。DAC のビット数に丸める)、
/// 1 = DAC のコード r | g << B | b << 2B (u16)、2 = パレット番号 (u8、`csrt_chain_set_palette`)、3 = DAC のコード (u32、
/// 3B > 16 の広い DAC)。stride は行の間隔 (バイト)。
/// 書くまでは前の画素のまま (静止画なら 1 回でよい)。
///
/// # Safety
/// c は有効な鎖、data は n_bytes バイト、err は err_len バイト。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_set_pixels(c: *mut chain::Chain, data: *const u8, n_bytes: usize, format: u32, width: u32, height: u32,
                                               stride: usize, err: *mut c_char, err_len: usize) -> i32 {
    let c = &mut *c;
    let d = std::slice::from_raw_parts(data, n_bytes);
    status(guard(|| c.set_pixels(d, format, width, height, stride)), err, err_len)
}

/// パレット (RGBA8、count は 1〜256)。
///
/// # Safety
/// c は有効な鎖、rgba は count 個の u32、err は err_len バイト。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_set_palette(c: *mut chain::Chain, rgba: *const u32, count: usize, err: *mut c_char, err_len: usize) -> i32 {
    let c = &mut *c;
    let p = std::slice::from_raw_parts(rgba, count);
    status(guard(|| c.set_palette(p)), err, err_len)
}

/// 実行中に変えるパラメータ (名前は "rx.hue_deg" など、`params::DEFS`。PLAN §13)。次の submit・step のブロックから効く。
///
/// # Safety
/// c は有効な鎖、name は NUL 終端の文字列、err は err_len バイト。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_set_param(c: *mut chain::Chain, name: *const c_char, value: f64, err: *mut c_char, err_len: usize) -> i32 {
    let c = &mut *c;
    status(guard(|| c.set_param(&cstr(name), value)), err, err_len)
}

/// パラメータの今の値を *value に書く。名前がないか、このバンドルで使えなければ −1。
///
/// # Safety
/// c は有効な鎖、name は NUL 終端の文字列、value は書ける場所。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_get_param(c: *const chain::Chain, name: *const c_char, value: *mut f64) -> i32 {
    match (*c).param(&cstr(name)) {
        Some(v) => {
            *value = v;
            0
        }
        None => -1,
    }
}

/// 使えるパラメータの i 番目: name (name_len バイト) に名前、out[0..3] に [下限, 上限, 今の値]。i が数を超えたら −1。
///
/// # Safety
/// c は有効な鎖、name は name_len バイト、out は 3 個の f64。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_param_info(c: *const chain::Chain, i: u32, name: *mut c_char, name_len: usize, out: *mut f64) -> i32 {
    match (*c).param_info(i as usize) {
        Some((nm, v)) => {
            put(name, name_len, nm);
            std::slice::from_raw_parts_mut(out, 3).copy_from_slice(&v);
            0
        }
        None => -1,
    }
}

/// 表示を YUV (IRE、(2H, W, 3) の f32) で読む。GPU の完了を待つ。
///
/// # Safety
/// c は有効な鎖、out は n_out 個の f32。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_read_yuv(c: *const chain::Chain, out: *mut f32, n_out: usize, err: *mut c_char, err_len: usize) -> i32 {
    let c = &*c;
    let o = std::slice::from_raw_parts_mut(out, n_out);
    status(guard(|| if o.len() == (c.shape().0 * c.shape().1 * 3) as usize { c.read_yuv(o) } else { Err("出力の大きさが違います".into()) }), err, err_len)
}

/// 状態と最後のフレームの時間 (JSON)。
///
/// # Safety
/// c は有効な鎖、info は info_len バイト。
#[no_mangle]
pub unsafe extern "C" fn csrt_chain_info(c: *const chain::Chain, info: *mut c_char, info_len: usize) {
    let c = &*c;
    let t = c.timing;
    put(
        info,
        info_len,
        &format!(
            "{{\"gpu\": \"{}\", \"frames\": {}, \"late\": {}, \"lines\": {}, \"worker\": {}, \"vk\": {}, \"oor_mod\": {}, \"oor_out\": {}, \"oor_mod_total\": {}, \"oor_out_total\": {}, \"encode1_us\": {:.1}, \"wait1_us\": {:.1}, \"slow_us\": {:.1}, \"tables_us\": {:.1}, \"encode2_us\": {:.1}, \"total_us\": {:.1}, \"wait_worker_us\": {:.1}, \"ahead\": {}, \"tex\": {}, \"depth\": {}, \"shown\": {}, \"abi\": {}, \"bundle_format\": {}}}",
            c.gpu.info.replace('"', "'"),
            c.frames,
            c.late,
            c.lines,
            c.threaded() as u32,
            c.gpu.vk.is_some() as u32,
            c.oor.last[0],
            c.oor.last[1],
            c.oor.total[0],
            c.oor.total[1],
            t.encode1,
            t.wait1,
            t.slow,
            t.tables,
            t.encode2,
            t.total,
            t.wait_worker,
            c.ahead,
            c.gpu.tex_tables as u32,
            c.depth(),
            c.shown().map_or(-1, |f| f as i64),
            ABI_VERSION,
            c.bundle_format,
        ),
    );
}
