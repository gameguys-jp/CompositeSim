//! 試験用: 生成側 (Ref-1・Ref-2・モード L) だけを F フレーム流し、最後のフレームの出力 (コンポジット電圧、f32) を書き出す。
//! 実機と PC の結果、同じ機械での 2 回の結果を比べる (GPU のカーネルの競合を探す)。
//!
//!     csrt_gendump BUNDLE FRAMES OUT [--pix random]
//!
//! 画素は `csrt_bench --pix random` と同じ乱数 (毎フレーム同じ)。

use std::path::Path;

use compositesim_rt::bundle::Bundle;
use compositesim_rt::gpu::{Gpu, Pipelines, Res};
use compositesim_rt::ref1::Generator;

fn run() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("使い方: csrt_gendump BUNDLE FRAMES OUT [--pix random]".into());
    }
    let frames: usize = args[2].parse().map_err(|e| format!("FRAMES: {e}"))?;
    let random = args.get(4).map(|s| s.as_str()) == Some("--pix") && args.get(5).map(|s| s.as_str()) == Some("random");
    let gpu = Gpu::new("", false)?;
    let bd = Bundle::load(Path::new(&args[1]))?;
    let r = Generator::load(&gpu, &bd)?;
    let n = r.n() as usize;
    let mut pipes = Pipelines::default();
    let mut p_first = r.program(&gpu, &mut pipes, true)?;
    let mut p_next = r.program(&gpu, &mut pipes, false)?;
    p_first.finish(&gpu, &mut pipes)?;
    p_next.finish(&gpu, &mut pipes)?;
    let mut fphase = r.frame_phase();
    if random {
        let (pw, ph, bits) = r.pixel_size();
        let np = (pw * ph) as usize;
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        if bits == 0 {
            let d: Vec<u8> = (0..np).map(|_| (rnd() % 64) as u8).collect();
            r.set_pixels(&gpu, &d, compositesim_rt::ref1::PIX_INDEX8, pw, ph, pw as usize)?;
        } else {
            let top = 1u64 << (3 * bits);
            let d: Vec<u8> = (0..np).flat_map(|_| ((rnd() % top) as u16).to_le_bytes()).collect();
            r.set_pixels(&gpu, &d, compositesim_rt::ref1::PIX_CODE16, pw, ph, 2 * pw as usize)?;
        }
    }
    for f in 0..frames {
        if let Some(fp) = &mut fphase {
            fp.begin(&gpu);
        }
        let prog = if f == 0 { &p_first } else { &p_next };
        prog.run(&gpu)?;
        gpu.wait()?;
    }
    let y: Vec<f32> = gpu.read(r.y(), 0, n)?;
    std::fs::write(&args[3], bytemuck::cast_slice::<f32, u8>(&y)).map_err(|e| format!("{}: {e}", args[3]))?;
    println!("{}: n = {n}, {} フレーム → {}", gpu.info, frames, args[3]);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    }
}
