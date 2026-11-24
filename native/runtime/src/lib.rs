//! CompositeSim の実時間ランタイムの本番実装 (wgpu の計算シェーダ)。
//!
//! - `gpu`: wgpu の初期化、1 フレームの操作の並び (`Program`)、時間の計測
//! - `bundle`: オフライン (Python) が書き出した係数・表・初期状態の読み込み
//! - `linear`: 線形ブロックのチャンク並列の厳密評価 (チャンク行列積 + モードのスキャン)
//! - `ref1`: Ref-1 の生成側 (論理出力 → 線形部 → 変調器 → 出力段)
//!
//! C ABI (`csrt_*`) は Python (ctypes) の試験と、エミュレータへの組み込みに使う。

pub mod bundle;
pub mod gpu;
pub mod linear;
pub mod ref1;

use std::ffi::{c_char, CStr};
use std::path::Path;

use bundle::Bundle;
use gpu::{Gpu, Pipelines, Profiler, Res};
use linear::{copy_within, LinearBlock};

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
    copy_within(&mut prog, &gpu, &mut pipes, &inbuf, (n * ns) as u32, 0, hin * ns as u32)?;
    let prof = Profiler::new(&gpu, 64).ok();
    let mut times = Vec::new();
    for f in 0..frames {
        gpu.write(&inbuf, (hin as usize * ns) as u64, &input[f * n * ns..(f + 1) * n * ns]);
        match (&prof, f + 1 == frames) {
            (Some(pr), true) => times = pr.run(&gpu, &prog)?,
            _ => prog.run(&gpu),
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
fn ref1_run(dir: &str, backend: &str, checked: bool, frames: usize, output: &mut [f32]) -> Res<String> {
    let gpu = Gpu::new(backend, checked)?;
    let bd = Bundle::load(Path::new(dir))?;
    let r = ref1::Ref1::load(&gpu, &bd)?;
    let n = r.n as usize;
    if output.len() != frames * n {
        return Err("出力の大きさが違います".into());
    }
    let mut pipes = Pipelines::default();
    let p_first = r.program(&gpu, &mut pipes, true)?;
    let p_next = r.program(&gpu, &mut pipes, false)?;
    let prof = Profiler::new(&gpu, 256).ok();
    let mut times = Vec::new();
    let mut wall = Vec::new();
    for f in 0..frames {
        let prog = if f == 0 { &p_first } else { &p_next };
        let t0 = std::time::Instant::now();
        match (&prof, f + 1 == frames && f > 0) {
            (Some(pr), true) => times = pr.run(&gpu, prog)?,
            _ => {
                prog.run(&gpu);
                gpu.wait()?;
                if f > 0 {
                    wall.push(t0.elapsed().as_secs_f64() * 1e6);
                }
            }
        }
        let y: Vec<f32> = gpu.read(&r.y, 0, n)?;
        output[f * n..(f + 1) * n].copy_from_slice(&y);
    }
    let w = if wall.is_empty() { 0.0 } else { wall.iter().cloned().fold(f64::INFINITY, f64::min) };
    Ok(format!("{{\"gpu\": \"{}\", \"times\": {}, \"wall_us\": {w:.1}}}", gpu.info.replace('"', "'"), json_times(&times)))
}

/// # Safety
/// ポインタは Python 側が確保した十分な大きさの配列。
#[no_mangle]
pub unsafe extern "C" fn csrt_ref1_run(dir: *const c_char, backend: *const c_char, checked: i32, frames: usize, output: *mut f32,
                                       n_out: usize, info: *mut c_char, info_len: usize) -> i32 {
    let out = std::slice::from_raw_parts_mut(output, n_out);
    match guard(|| ref1_run(&cstr(dir), &cstr(backend), checked != 0, frames, out)) {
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
