//! 計測用: 鎖のバンドル (`runtime --native` の `--out`/bundle) を回して、GPU の時間 (カーネルごと) と、同期・パイプラインの
//! CPU の時間を出す。Python のない実機 (Android など) で、PC の `runtime --native` と同じ計り方をする。
//!
//!     csrt_bench BUNDLE [--frames N] [--emu-ms MS] [--profiles R] [--pix FILE] [--rows interlaced|field] [--backend B] [--warm S] [--unpaced] [--dump FILE] [--depth D]
//!
//! - `--depth D`: パイプラインの深さ (`Chain::set_depth`、既定 1)。表示が 1 フレームずつ進まなかった (同じフレームを 2 回
//!   見せたか飛ばした) 回数も数える。
//! - `--warm S`: 測る前に S 秒、同期で回し続ける (携帯機の GPU は負荷が続かないとクロックが上がらない)。
//! - `--unpaced`: パイプラインを 59.94 Hz にそろえずに続けて回す (1 フレームの周期 = GPU の仕事 + GPU が空く時間)。
//!   環境変数 `CSRT_LOOKAHEAD=0` (次のフレームの G1 を先に送らない) と比べる。
//! - `--dump FILE`: カーネルの時間を測った後の表示の YUV (f32、2H × W × 3) を書き出す。`--warm 0` なら 8 + R フレーム目で、
//!   ほかの GPU (PC) の結果と比べられる。
//! - GPU: 同期で 8 フレーム回した後、カーネルごとの時間を R 回 (既定 10) 測り、カーネルごとの中央値の和を G1・G2 とする。
//! - 同期 (step) の 1 フレーム: その 8 フレームのうち 2 フレーム目からの中央値。
//! - パイプライン (エミュレータの使い方): [エミュレータの 1 フレーム (MS ミリ秒眠る)] → 画素を渡す → submit → 表示を読む
//!   (深さ 2 は表示を読む → 画素 → submit) を N フレーム (既定 600) 回し、呼び出し側が止まる時間の中央値と 95 % 点、
//!   表示の遅れ (最後に渡したフレームの何フレーム前を見せたか) を出す。
//! - FILE は 1 フレームの画素 (生のバイト列)。大きさで形式を決める (幅 × 高さ × 1: パレット番号 u8、× 2: DAC のコード u16、
//!   × 4: RGBA8)。`random` なら乱数の画素 (表を引くカーネルが最も遅い絵)。なければ画素を渡さない (バンドルの最初の画素のまま)。
//!
//! 最後の行に結果の JSON を出す (`RESULT {...}`)。

use std::path::Path;
use std::time::{Duration, Instant};

use compositesim_rt::chain::Chain;

type Res<T> = Result<T, String>;

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// カーネルごとの時間 (R 回) の中央値。並びは 1 回目のもの。
fn kernel_medians(runs: &[Vec<(String, f64)>]) -> Vec<(String, f64)> {
    let Some(first) = runs.first() else { return Vec::new() };
    (0..first.len())
        .map(|i| {
            let mut v: Vec<f64> = runs.iter().filter_map(|r| r.get(i).map(|x| x.1)).collect();
            (first[i].0.clone(), median(&mut v))
        })
        .collect()
}

/// Adreno (kgsl) の GPU のクロック (読めなければ空)。
fn gpu_clock() -> String {
    match std::fs::read_to_string("/sys/class/kgsl/kgsl-3d0/gpuclk") {
        Ok(s) => s.trim().parse::<f64>().map_or(String::new(), |hz| format!(" [GPU のクロック {:.0} MHz]", hz / 1e6)),
        Err(_) => String::new(),
    }
}

fn json_kernels(t: &[(String, f64)]) -> String {
    let items: Vec<String> = t.iter().map(|(n, us)| format!("[\"{n}\", {us:.2}]")).collect();
    format!("[{}]", items.join(", "))
}

fn run() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        return Err("使い方: csrt_bench BUNDLE [--frames N] [--emu-ms MS] [--profiles R] [--pix FILE] [--rows interlaced|field] [--backend B]".into());
    }
    let dir = &args[1];
    let (mut frames, mut emu_ms, mut profiles, mut pix_file, mut rows_mode, mut backend, mut warm_s) =
        (600usize, 16.0f64, 10usize, None::<String>, None::<String>, String::new(), 0.0f64);
    let mut unpaced = false;
    let mut dump: Option<String> = None;
    let mut depth = 1u32;
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--unpaced" {
            unpaced = true;
            i += 1;
            continue;
        }
        let v = args.get(i + 1).cloned().ok_or(format!("{} の値がありません", args[i]))?;
        match args[i].as_str() {
            "--frames" => frames = v.parse().map_err(|e| format!("--frames: {e}"))?,
            "--emu-ms" => emu_ms = v.parse().map_err(|e| format!("--emu-ms: {e}"))?,
            "--profiles" => profiles = v.parse().map_err(|e| format!("--profiles: {e}"))?,
            "--pix" => pix_file = Some(v),
            "--rows" => rows_mode = Some(v),
            "--backend" => backend = v,
            "--warm" => warm_s = v.parse().map_err(|e| format!("--warm: {e}"))?,
            "--dump" => dump = Some(v),
            "--depth" => depth = v.parse().map_err(|e| format!("--depth: {e}"))?,
            a => return Err(format!("不明な引数 {a}")),
        }
        i += 2;
    }

    let t0 = Instant::now();
    let mut c = Chain::load(Path::new(dir), &backend, false)?;
    let load_s = t0.elapsed().as_secs_f64();
    if c.host_source() {
        return Err("ホストが信号を渡す鎖は計れません (生成回路の鎖のバンドルを使う)".into());
    }
    let (h2, w) = c.shape();
    println!("GPU: {}", c.gpu.info);
    println!("バンドル {dir}: n = {}, 表示 {h2} × {w}, 読み込み {load_s:.2} s", c.n());

    // 画素 (1 フレーム分。毎フレーム同じものを渡す)
    let pix = match &pix_file {
        Some(f) if f == "random" => {
            // 乱数の画素 (表を引くカーネルが最も遅い絵)。Ref-2 はパレットの番号 u8、ほかは DAC のコード u16
            // (広い DAC (3 × ビット数 > 16) は u32)
            let (pw, ph, bits) = c.pixel_size()?;
            let np = (pw * ph) as usize;
            let mut s = 0x9e3779b97f4a7c15u64;
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            if bits == 0 {
                Some(((0..np).map(|_| (rnd() % 64) as u8).collect::<Vec<u8>>(), 2u32, pw, ph, pw as usize))
            } else if 3 * bits > 16 {
                let top = 1u64 << (3 * bits);
                let d: Vec<u8> = (0..np).flat_map(|_| ((rnd() % top) as u32).to_le_bytes()).collect();
                Some((d, 3u32, pw, ph, 4 * pw as usize))
            } else {
                let top = 1u64 << (3 * bits);
                let d: Vec<u8> = (0..np).flat_map(|_| ((rnd() % top) as u16).to_le_bytes()).collect();
                Some((d, 1u32, pw, ph, 2 * pw as usize))
            }
        }
        Some(f) => {
            let data = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
            let (pw, ph, _) = c.pixel_size()?;
            let np = (pw * ph) as usize;
            let (fmt, bpp) = match data.len() / np.max(1) {
                1 => (2u32, 1usize),
                2 => (1, 2),
                4 => (0, 4),
                _ => return Err(format!("{f}: 画素の大きさ {} が {pw} × {ph} に合いません", data.len())),
            };
            if data.len() != np * bpp {
                return Err(format!("{f}: 画素の大きさ {} が {pw} × {ph} に合いません", data.len()));
            }
            Some((data, fmt, pw, ph, bpp * pw as usize))
        }
        None => None,
    };
    let set_pix = |c: &mut Chain| -> Res<()> {
        if let Some((d, fmt, pw, ph, stride)) = &pix {
            c.set_pixels(d, *fmt, *pw, *ph, *stride)?;
        }
        Ok(())
    };

    // 測る前に S 秒、同期で回し続ける (携帯機の GPU は負荷が続かないとクロックが上がらない)
    if warm_s > 0.0 {
        let tw = Instant::now();
        let mut k = 0usize;
        while tw.elapsed().as_secs_f64() < warm_s {
            set_pix(&mut c)?;
            c.step(None, true, false)?;
            k += 1;
        }
        println!("負荷をかけ続けた時間 {warm_s:.0} s ({k} フレーム){}", gpu_clock());
    }

    // 同期で回し、カーネルごとの時間を測る
    let mut wall = Vec::new();
    for f in 0..8 {
        set_pix(&mut c)?;
        c.step(None, true, false)?;
        if f > 0 {
            wall.push(c.timing);
        }
    }
    let (mut r1, mut r2) = (Vec::new(), Vec::new());
    for _ in 0..profiles.max(1) {
        set_pix(&mut c)?;
        let (t1, t2) = c.profile(None)?;
        r1.push(t1);
        r2.push(t2);
    }
    let clk_prof = gpu_clock();
    // 表示の YUV (f32、2H × W × 3) を書き出す (--warm 0 なら 8 + R フレーム目。ほかの GPU の結果と比べる用)
    if let Some(f) = &dump {
        let (h2, w) = c.shape();
        let mut v = vec![0f32; (h2 * w * 3) as usize];
        c.read_yuv(&mut v)?;
        std::fs::write(f, bytemuck::cast_slice::<f32, u8>(&v)).map_err(|e| format!("{f}: {e}"))?;
        println!("表示の YUV を {f} に書いた ({h2} × {w} × 3、f32)");
    }
    let (k1, k2) = (kernel_medians(&r1), kernel_medians(&r2));
    let (g1, g2): (f64, f64) = (k1.iter().map(|x| x.1).sum(), k2.iter().map(|x| x.1).sum());
    let tot = |r: &[Vec<(String, f64)>]| -> Vec<f64> { r.iter().map(|x| x.iter().map(|y| y.1).sum()).collect() };
    let (mut s1, mut s2) = (tot(&r1), tot(&r2));
    let (g1min, g1max) = (s1.iter().cloned().fold(f64::MAX, f64::min), s1.iter().cloned().fold(0.0, f64::max));
    let (g2min, g2max) = (s2.iter().cloned().fold(f64::MAX, f64::min), s2.iter().cloned().fold(0.0, f64::max));
    let (g1med, g2med) = (median(&mut s1), median(&mut s2));
    println!("GPU (同期、カーネルごとの中央値の和): G1 {:.3} ms ({} 起動)、G2 {:.3} ms ({} 起動){clk_prof}", g1 / 1e3, k1.len(), g2 / 1e3, k2.len());
    println!("  回ごとの和: G1 {:.3}〜{:.3} ms (中央値 {:.3})、G2 {:.3}〜{:.3} ms (中央値 {:.3})",
             g1min / 1e3, g1max / 1e3, g1med / 1e3, g2min / 1e3, g2max / 1e3, g2med / 1e3);
    let mut top: Vec<&(String, f64)> = k1.iter().chain(k2.iter()).collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let tops: Vec<String> = top.iter().take(8).map(|(n, us)| format!("{n} {us:.0}")).collect();
    println!("  重いカーネル [µs]: {}", tops.join("、"));
    let med = |g: fn(&compositesim_rt::chain::StepTiming) -> f64| {
        let mut v: Vec<f64> = wall.iter().map(g).collect();
        median(&mut v)
    };
    let (e1, wt1, sl, tb, e2, st) =
        (med(|t| t.encode1), med(|t| t.wait1), med(|t| t.slow), med(|t| t.tables), med(|t| t.encode2), med(|t| t.total));
    println!("同期 (step) の 1 フレーム: 計 {:.2} ms (CPU: 記録 {:.2} ms、遅いパス {:.2} ms、表 {:.2} ms、段 1 の待ち {:.2} ms)",
             st / 1e3, (e1 + e2) / 1e3, sl / 1e3, tb / 1e3, wt1 / 1e3);

    // パイプライン (エミュレータの使い方)
    let interlaced = match rows_mode.as_deref() {
        Some("interlaced") => true,
        Some("field") => false,
        Some(m) => return Err(format!("--rows: 不明な値 {m}")),
        None => c.lines() > 300,
    };
    let (row0, step) = if interlaced { (0, 1) } else { (0, 2) };
    let mut out = vec![0u32; (c.rgba_rows(row0, step) * w) as usize];
    let (mut stall, mut rd, mut sp, mut sb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut ww, mut pe1, mut pw1, mut psl, mut ptb, mut pe2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let emu = Duration::from_secs_f64(emu_ms / 1e3);
    let tp = Instant::now();
    let mut late_frames = 0usize;
    let period = Duration::from_secs_f64(1.0 / 59.94);
    let mut next = Instant::now() + period;
    c.set_depth(depth)?;
    // 表示が 1 フレームずつ進まなかった回数 (同じフレームを 2 回、飛ばした)、表示の遅れ (最後に渡したフレーム − 表示のフレーム)
    let (mut repeat, mut skip, mut prev_shown) = (0usize, 0usize, None::<u64>);
    let mut lag = [0usize; 4];
    for f in 0..frames {
        // エミュレータの 1 フレーム (眠る) の後、表示の周期 (59.94 Hz) にそろえる (--unpaced ならそろえない)
        std::thread::sleep(emu);
        if !unpaced {
            let now = Instant::now();
            if now < next {
                std::thread::sleep(next - now);
            } else if f > 2 {
                late_frames += 1;
            }
            next = next.max(Instant::now()) + period;
        }
        // 深さ 2 は表示を submit の前に、深さ 1 は後に読む (compositesim_rt.h の使い方。遅れが depth フレームでそろう)
        let ta = Instant::now();
        if depth >= 2 {
            c.read_rgba(&mut out, row0, step)?;
        }
        let tr = Instant::now();
        set_pix(&mut c)?;
        let tc = Instant::now();
        c.submit(None)?;
        let td = Instant::now();
        if depth < 2 {
            c.read_rgba(&mut out, row0, step)?;
        }
        let te = Instant::now();
        let sh = c.shown();
        if let (Some(a), Some(b), true) = (prev_shown, sh, f > 2) {
            repeat += (b == a) as usize;
            skip += (b > a + 1) as usize;
        }
        prev_shown = sh;
        // 遅れ: このフレームの表示に出るのは、最後に渡した (このフレームの) 画素の何フレーム前か
        if let (Some(b), true) = (sh, f > 2) {
            lag[(c.frames - 1 - b).min(3) as usize] += 1;
        }
        if f >= 2 {
            let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
            rd.push(ms(ta, tr) + ms(td, te));
            sp.push(ms(tr, tc));
            sb.push(ms(tc, td));
            stall.push(ms(ta, te));
            let t = c.timing;
            ww.push(t.wait_worker / 1e3);
            pe1.push(t.encode1 / 1e3);
            pw1.push(t.wait1 / 1e3);
            psl.push(t.slow / 1e3);
            ptb.push(t.tables / 1e3);
            pe2.push(t.encode2 / 1e3);
        }
    }
    c.flush()?;
    let wall_s = tp.elapsed().as_secs_f64();
    let (st_med, st_p95, st_max) = (median(&mut stall.clone()), quantile(&mut stall.clone(), 0.95), stall.iter().cloned().fold(0.0, f64::max));
    let pace = if unpaced { "そろえずに続けて回す" } else { "59.94 Hz にそろえる" };
    println!("パイプライン ({frames} フレーム、{:.1} s (1 フレーム {:.2} ms)、エミュレータの時間 {emu_ms:.0} ms、{pace}){}:", wall_s,
             wall_s * 1e3 / frames as f64, gpu_clock());
    println!("  CPU が止まる時間: 中央値 {st_med:.3} ms、95 % 点 {st_p95:.3} ms、最大 {st_max:.3} ms");
    println!("  表示の読み出し {:.3} ms、画素を渡す {:.3} ms、submit {:.3} ms (前のフレームを待った時間 {:.3} ms)",
             median(&mut rd), median(&mut sp), median(&mut sb), median(&mut ww.clone()));
    println!("  作業のスレッド: 段 1 の記録・送信 {:.3} ms、段 1 の完了の待ち {:.3} ms (中央値、95 % 点 {:.3})、遅いパス {:.3} ms、表 {:.3} ms、段 2 の記録・送信 {:.3} ms",
             median(&mut pe1), median(&mut pw1.clone()), quantile(&mut pw1.clone(), 0.95), median(&mut psl), median(&mut ptb), median(&mut pe2));
    println!("  59.94 Hz に間に合わなかったフレーム: {late_frames}、段 1 を先に送ったフレーム {}、late {}、表の範囲外 (変調器 {}, 出力段 {})", c.ahead, c.late, c.oor.total[0], c.oor.total[1]);
    println!("  パイプラインの深さ {depth}: 表示が 1 フレームずつ進まなかった回数: 同じフレーム {repeat}、飛ばした {skip}");
    println!("  表示の遅れ (フレーム): 0: {}、1: {}、2: {}、3 以上: {}", lag[0], lag[1], lag[2], lag[3]);
    println!(
        "RESULT {{\"gpu\": \"{}\", \"n\": {}, \"g1_us\": {g1:.1}, \"g2_us\": {g2:.1}, \"g1_run_us\": [{g1min:.1}, {g1med:.1}, {g1max:.1}], \"g2_run_us\": [{g2min:.1}, {g2med:.1}, {g2max:.1}], \"g1\": {}, \"g2\": {}, \"step_ms\": {:.3}, \"step_cpu_ms\": [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}], \"stall_ms\": [{st_med:.3}, {st_p95:.3}, {st_max:.3}], \"wait1_ms\": [{:.3}, {:.3}], \"wait_worker_ms\": {:.3}, \"late_frames\": {late_frames}, \"depth\": {depth}, \"repeat\": {repeat}, \"skip\": {skip}, \"lag\": [{}, {}, {}, {}], \"ahead\": {}, \"late\": {}, \"oor\": [{}, {}]}}",
        c.gpu.info.replace('"', "'"),
        c.n(),
        json_kernels(&k1),
        json_kernels(&k2),
        st / 1e3,
        e1 / 1e3,
        wt1 / 1e3,
        sl / 1e3,
        tb / 1e3,
        e2 / 1e3,
        median(&mut pw1.clone()),
        quantile(&mut pw1.clone(), 0.95),
        median(&mut ww),
        lag[0],
        lag[1],
        lag[2],
        lag[3],
        c.ahead,
        c.late,
        c.oor.total[0],
        c.oor.total[1],
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    }
}
