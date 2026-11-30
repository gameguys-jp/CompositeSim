//! 信号源 → 伝送路 → 受像機の鎖 (`compositesim/runtime/chain.py` の WGSL 版)。エミュレータに組み込む単位。
//!
//! 1 ブロック (生成側の 1 フレーム) = G1 (GPU: 信号源 → 伝送路 → 受像機の段 1) → CPU (遅いパス、表) → G2 (GPU: 段 2、表示)。
//! - 信号源: 生成回路 (Ref-1 (バンドルに `ref1.*`)、その軽い版、Ref-2 (`ref2.*`)) か、ホストが渡すフレーム。
//! - 伝送路が何もしない (利得 1 だけ) なら、伝送路のカーネルを飛ばして信号源の出力を受像機の入力に写す。
//! - G1・G2 の起動の列 (`Program`) は作っておく。Vulkan では最初に 1 回だけコマンドバッファに記録して送り直す (`vk.rs`)。
//!   ほかのバックエンド (と `CSRT_VK=0`) は毎ブロック wgpu で記録し直す (バインドグループは作っておく)。
//! - G2 の render が描いた行を YUV と RGBA8 で書き、最後に RGBA8 を読み戻し用のバッファ (2 枚を交互) に写す。
//!   `read_rgba` は表示するブロックの G2 の送信だけを待つ。
//!
//! パイプライン (`submit`、エミュレータ向け) では、1 ブロックの GPU の仕事 (画素の書き込み → G1 の記録と送信 → G1 の完了を待つ →
//! 遅いパス → 表 → G2 の記録と送信、`Worker`) を作業のスレッドが回す。呼び出し側のスレッドがするのは、画素を詰めて渡すこと
//! (`set_pixels`。GPU に書くのは次の submit の仕事の最初) と、表示の読み出しだけになる (送信は Vulkan を直接使っても 1 回
//! 30〜50 µs、wgpu なら記録も 1 起動 6〜8 µs かかる。PLAN §4.3)。`submit(N)` は N を作業のスレッドに渡し、N − 1 を終えるのを
//! 待って戻る (ふつうはエミュレータの 1 フレームの間に終わっていて、待たない)。送信の順番はふつう G1(N − 1) → G2(N − 1) → G1(N)、
//! N − 1 が済む前に N が来たら G1(N − 1) → G1(N) → G2(N − 1) (下の「G1 を 1 ブロック先に送る」)。
//! 作業のスレッドは G2 の完了を待って、表示の読み戻し用のバッファを map しておく (次に同じバッファに写す G2 の前に unmap)。
//! `read_rgba` は作業のスレッドが済ませた最新のブロックの表示を map 済みのバッファから写すだけになる (map と poll の固定費
//! 0.09 ms ほどを呼び出し側から除く)。submit の前に呼ぶと前のブロックの表示 (submit の直後に読むのと同じ遅れ) で、GPU とも
//! 作業のスレッドの wgpu の呼び出しとも待ち合わせない。
//! 環境変数 `CSRT_WORKER=0` でスレッドを使わない (`submit(N)` がその場で N の G1 と N − 1 の後半 (遅いパスと G2) を送る)。
//!
//! G1 を 1 ブロック先に送る (`Receiver::lookahead`): `submit(N)` は N を作業のスレッドに渡してから N − 1 の済むのを待つ。
//! 作業のスレッドは、N − 1 の G1 の完了を待つ前 (と完了の直後) に N が来ていれば、N の G1 を先に送る。GPU の並びは
//! G1(N − 1) → G1(N) → G2(N − 1) になり、遅いパス (N − 1) の間も GPU が空かない (携帯機の GPU の調速器は、GPU が空く時間が
//! あると使用率が上がらず、仕事が 1 フレームを超えてもクロックを上げないことがある。PLAN §9)。G1 は遅いパスの結果を使わない
//! (段 2 の表だけが遅いパスの結果) ので、表示は変わらない。遅いパスへの読み戻しはブロックの偶奇で 2 枚、G1 のプログラムも 2 本。
//! ふつう (GPU の仕事がエミュレータの 1 フレームより短い) は N が来る前に N − 1 が済んでいて、先に送ることはない。

use std::path::Path;
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::bundle::Bundle;
use crate::channel::Channel;
use crate::gpu::{Gpu, Pipelines, Profiler, Program, Res, Sub};
use crate::receiver::{OutOfRange, Receiver};
use crate::ref1::{check_palette, Generator, Pixels};


/// 1 ブロックの時間 (µs)
#[derive(Clone, Copy, Default, Debug)]
pub struct StepTiming {
    /// 画素の書き込みと G1 の記録と送信
    pub encode1: f64,
    /// G1 の完了と読み戻しの待ち
    pub wait1: f64,
    /// 遅いパス (読み戻しのバッファを直接読む)
    pub slow: f64,
    /// 段 2 の表
    pub tables: f64,
    /// G2 の記録と送信
    pub encode2: f64,
    /// 全体 (step: G2 の完了まで待ったときだけ。submit: 呼び出しの全体)
    pub total: f64,
    /// submit が前のブロックを待った (作業のスレッドがないときは、その場で回した) 時間
    pub wait_worker: f64,
}

/// 1 ブロックの前半への入力 (次の submit / step で GPU に書く画素とパレット、ホストの信号源の入力)
#[derive(Default)]
struct Job {
    slot: usize,
    first: bool,
    pix: Option<(Vec<u8>, u32)>,
    pal: Option<Vec<u32>>,
    input: Option<Vec<f32>>,
}

/// G1 を送ったブロック (後半を待つ)
struct Started {
    slot: usize,
    /// G1 の送信
    sub: Sub,
    /// 前半の時間 (µs)
    encode1: f64,
    /// 使い終わった画素・入力の配列
    spare: Option<Vec<u8>>,
    spare_in: Option<Vec<f32>>,
}

/// 1 ブロックの GPU の仕事 (画素、G1、遅いパス、表、G2)。パイプラインでは作業のスレッドが回す
/// (呼び出し側は作業がないときだけ触る)。
struct Back {
    gpu: Arc<Gpu>,
    pipes: Pipelines,
    rx: Receiver,
    ch: Option<Channel>,
    pix: Option<Pixels>,
    /// 毎回 G1 の前に書く生成側のフレームの定数 (Ref-2 の副搬送波の相)
    fphase: Option<crate::ref2::FramePhase>,
    g1_first: Option<Program>,
    /// G1 (ブロックの偶奇 i: 遅いパスへの読み戻しを受像機の rb_hc[i]・rb_e[i] に写す)
    g1: [Program; 2],
    /// G2 (最後に表示の RGBA8 を読み戻し用のバッファ rb[i] に写す)
    g2: [Program; 2],
    /// 検証用の行も書く G2 (step で collect のときだけ作る)
    g2_collect: [Option<Program>; 2],
    rgba: wgpu::Buffer,
    rb: [wgpu::Buffer; 2],
    kc: [f64; 4],
    disp: Arc<Mutex<Disp>>,
}

/// 表示の読み戻しの状態 (呼び出し側と GPU の側で共有)
#[derive(Default)]
struct Disp {
    /// 最後に G2 を送ったブロックの (送信、読み戻し用のバッファの番号)。None: まだ描いていない
    shown: Option<(Sub, usize)>,
    /// 読み戻し用のバッファが map 済みか (作業のスレッドが G2 の完了後に map する)
    mapped: [bool; 2],
}

/// 1 ブロックの結果
struct Done {
    /// [読み戻しの待ち, 遅いパス, 表] (µs)
    cpu_us: [f64; 3],
    /// 前半 (画素の書き込み、G1 の記録と送信)、G2 の記録と送信 (µs)
    encode1: f64,
    encode2: f64,
    late: u32,
    lines: u64,
    oor: OutOfRange,
    /// 使い終わった画素・入力の配列 (呼び出し側で使い回す)
    spare: Option<Vec<u8>>,
    spare_in: Option<Vec<f32>>,
    /// このブロックの後半の前に、次のブロックの G1 を送ったか
    ahead: bool,
}

impl Back {
    fn g1_program(&mut self, ref1: Option<&Generator>, first: bool, slot: usize) -> Res<Program> {
        let gpu = self.gpu.clone();
        let Back { pipes, rx, ch, .. } = self;
        let mut prog = Program::default();
        let r1h = rx.r1.h;
        let ch_on = ch.as_ref().is_some_and(|c| !c.identity());
        if let Some(r) = ref1 {
            let (dst, off) = match ch {
                Some(c) if ch_on => (&c.xin, c.h),
                _ => (&rx.r1in, r1h),
            };
            prog.append(r.program_into(&gpu, pipes, first, dst, off)?);
        }
        if let (Some(c), true) = (ch.as_ref(), ch_on) {
            prog.append(c.program(&gpu, pipes, &rx.r1in, r1h)?);
        }
        prog.append(rx.stage1(&gpu, pipes, slot)?);
        if let Some(b) = ref1.and_then(|r| r.oor()) {
            rx.copy_oor(&mut prog, b, slot);
        }
        prog.finish(&gpu, pipes)?;
        Ok(prog)
    }

    fn g2_program(&mut self, collect: bool, slot: usize) -> Res<Program> {
        let gpu = self.gpu.clone();
        let mut p = self.rx.stage2(&gpu, &mut self.pipes, collect, &self.rgba, self.kc)?;
        p.finish(&gpu, &mut self.pipes)?;
        // 表示の RGBA8 → 読み戻し用のバッファ
        let (h2, w) = self.rx.shape();
        p.copy(&self.rgba, 0, &self.rb[slot], 0, 4 * (h2 * w) as u64);
        Ok(p)
    }

    /// ホストの信号源の入力を書く (G1 を送る前)。
    fn write_input(&self, x: &[f32]) {
        let ch_on = self.ch.as_ref().is_some_and(|c| !c.identity());
        match &self.ch {
            Some(c) if ch_on => self.gpu.write(&c.xin, c.h as u64, x),
            _ => self.gpu.write(&self.rx.r1in, self.rx.r1.h as u64, x),
        }
    }

    /// G1 の前の書き込み (入力、パレット、画素、G1 のフレームの定数)。G1 を送るたびに 1 回だけ呼ぶ。
    fn begin_block(&mut self, job: &Job) {
        let gpu = self.gpu.clone();
        if let Some(x) = &job.input {
            self.write_input(x);
        }
        if let (Some(p), Some(pal)) = (&self.pix, &job.pal) {
            gpu.write(&p.pal, 0, pal);
        }
        if let (Some(p), Some((v, fmt))) = (&self.pix, &job.pix) {
            p.upload(&gpu, v, *fmt);
        }
        if let Some(f) = &mut self.fphase {
            f.begin(&gpu);
        }
        self.rx.begin(&gpu);
        if let Some(c) = &mut self.ch {
            c.begin(&gpu);
        }
    }

    fn g1_for(&self, job: &Job) -> &Program {
        match (&self.g1_first, job.first) {
            (Some(p), true) => p,
            _ => &self.g1[job.slot],
        }
    }

    /// 前半: G1 の前の書き込みをして G1 を送る。
    fn first_half(&mut self, job: Job) -> Res<Started> {
        let t = Instant::now();
        self.begin_block(&job);
        let sub = self.g1_for(&job).run(&self.gpu)?;
        Ok(Started {
            slot: job.slot,
            sub,
            encode1: t.elapsed().as_secs_f64() * 1e6,
            spare: job.pix.map(|p| p.0),
            spare_in: job.input,
        })
    }

    fn disp(&self) -> Res<MutexGuard<'_, Disp>> {
        self.disp.lock().map_err(|_| "鎖の表示の状態が壊れています".into())
    }

    /// rb[slot] に写す G2 の前: map してあれば unmap する (表示しているのはもう一方のバッファ)。
    fn release(&self, slot: usize) -> Res<()> {
        let mut d = self.disp()?;
        if d.mapped[slot] {
            self.gpu.unmap(&self.rb[slot]);
            d.mapped[slot] = false;
        }
        Ok(())
    }

    /// 後半: G1 (送信 g1。None: すべての送信) の完了を待って遅いパスと表を済ませ、G2 を送る (表示は rb[slot] に写す)。
    /// map = true なら G2 の完了を待って rb[slot] を map する (作業のスレッド)。
    fn second_half(&mut self, slot: usize, collect: bool, map: bool, g1: Option<&Sub>) -> Res<Done> {
        self.rx.slow(&self.gpu, slot, g1)?;
        let t = Instant::now();
        if collect && self.g2_collect[slot].is_none() {
            self.g2_collect[slot] = Some(self.g2_program(true, slot)?);
        }
        self.release(slot)?;
        let prog = if collect { self.g2_collect[slot].as_ref().unwrap() } else { &self.g2[slot] };
        let sub = prog.run(&self.gpu)?;
        let encode2 = t.elapsed().as_secs_f64() * 1e6;
        if map {
            self.gpu.map_wait_sub(&self.rb[slot], Some(&sub))?;
        }
        {
            let mut d = self.disp()?;
            d.shown = Some((sub, slot));
            d.mapped[slot] = map;
        }
        Ok(Done {
            cpu_us: self.rx.cpu_us,
            encode1: 0.0,
            encode2,
            late: self.rx.late,
            lines: self.rx.lines,
            oor: self.rx.oor,
            spare: None,
            spare_in: None,
            ahead: false,
        })
    }

    /// G1 を送ったブロックの後半 (前半の時間と配列を結果に移す)。
    fn finish(&mut self, s: Started, collect: bool, map: bool) -> Res<Done> {
        let mut d = self.second_half(s.slot, collect, map, Some(&s.sub))?;
        (d.encode1, d.spare, d.spare_in) = (s.encode1, s.spare, s.spare_in);
        Ok(d)
    }

    /// 1 ブロック全体 (step。map = false)
    fn frame(&mut self, job: Job, collect: bool, map: bool) -> Res<Done> {
        let s = self.first_half(job)?;
        self.finish(s, collect, map)
    }
}

/// 作業のスレッドを大きいコアに載せる (Android・Linux。呼んだスレッドの CPU の集合を、最大クロックが一番低い群を除いた
/// コアにする)。作業のスレッドは G1 の完了を待っている時間が長く、負荷で置き場所を決める調速器は小さいコアに置きやすい。
/// 小さいコアでは G1 と G2 の間の遅いパスが 5 倍ほど遅く (実機の Ref-3 のモード C で 0.65 ms、大きいコアで 0.12 ms)、
/// 1 フレームの仕事が 1 ms 長くなった (PLAN §9)。コアのクロックが全部同じ機械と、`CSRT_WORKER_BIG=0` では何もしない。
/// 返り値: 載せたコアの数 (載せなければ 0)。
#[cfg(any(target_os = "android", target_os = "linux"))]
fn pin_big_cores() -> usize {
    if std::env::var("CSRT_WORKER_BIG").is_ok_and(|v| v == "0") {
        return 0;
    }
    let mut f = Vec::new();
    for c in 0..8 * std::mem::size_of::<libc::cpu_set_t>() {
        let dir = format!("/sys/devices/system/cpu/cpu{c}");
        if !std::path::Path::new(&dir).exists() {
            break;
        }
        // オフラインのコアには cpufreq がない
        if let Some(v) = std::fs::read_to_string(format!("{dir}/cpufreq/cpuinfo_max_freq")).ok().and_then(|s| s.trim().parse::<u64>().ok()) {
            f.push((c, v));
        }
    }
    let (Some(lo), Some(hi)) = (f.iter().map(|x| x.1).min(), f.iter().map(|x| x.1).max()) else { return 0 };
    if lo == hi {
        return 0;
    }
    // SAFETY: cpu_set_t は 0 で初期化した値で、CPU_SET の番号はそのビット数未満。pid 0 は呼んだスレッド
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        let mut k = 0;
        for &(c, v) in &f {
            if v > lo {
                libc::CPU_SET(c, &mut set);
                k += 1;
            }
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0 {
            k
        } else {
            0
        }
    }
}

#[cfg(not(any(target_os = "android", target_os = "linux")))]
fn pin_big_cores() -> usize {
    0
}

/// 作業のスレッド: 渡されたブロックの GPU の仕事を回し、結果を (渡された順に 1 つずつ) 返す。
struct Worker {
    jobs: Option<mpsc::Sender<Job>>,
    done: mpsc::Receiver<Res<Done>>,
    handle: Option<JoinHandle<()>>,
}

impl Worker {
    /// lookahead: 次のブロックが来ていれば、前のブロックの後半の前にその G1 を送る (`Receiver::lookahead`)。
    fn start(back: Arc<Mutex<Back>>, lookahead: bool) -> Res<Worker> {
        let (jtx, jrx) = mpsc::channel::<Job>();
        let (dtx, drx) = mpsc::channel::<Res<Done>>();
        let handle = std::thread::Builder::new()
            .name("csrt-chain".into())
            .spawn(move || {
                pin_big_cores();
                let broken = || "鎖の GPU の側の状態が壊れています".to_string();
                // G1 を先に送ったブロック (次の周回で後半を回す)
                let mut ahead: Option<Res<Started>> = None;
                loop {
                    let cur = match ahead.take() {
                        Some(s) => s,
                        None => match jrx.recv() {
                            Ok(job) => back.lock().map_err(|_| broken()).and_then(|mut b| b.first_half(job)),
                            Err(_) => break,
                        },
                    };
                    let r = back.lock().map_err(|_| broken()).and_then(|mut b| {
                        let s = cur?;
                        let (mut early, mut wait_us) = (false, 0.0);
                        if lookahead {
                            // G1(N) の完了を待つ前と、完了の直後に、N + 1 が来ていればその G1 を送る
                            if let Ok(job) = jrx.try_recv() {
                                ahead = Some(b.first_half(job));
                            }
                            let t = Instant::now();
                            b.gpu.wait_sub(&s.sub)?;
                            wait_us = t.elapsed().as_secs_f64() * 1e6;
                            if ahead.is_none() {
                                if let Ok(job) = jrx.try_recv() {
                                    ahead = Some(b.first_half(job));
                                }
                            }
                            early = ahead.is_some();
                        }
                        let mut d = b.finish(s, false, true)?;
                        d.ahead = early;
                        d.cpu_us[0] += wait_us;
                        Ok(d)
                    });
                    if dtx.send(r).is_err() {
                        break;
                    }
                }
                // 先に送った G1 が残っていれば、GPU の完了を待ってから抜ける (バッファを解放する前)
                if ahead.is_some() {
                    if let Ok(b) = back.lock() {
                        let _ = b.gpu.wait();
                    }
                }
            })
            .map_err(|e| format!("作業のスレッドを作れません: {e}"))?;
        Ok(Worker { jobs: Some(jtx), done: drx, handle: Some(handle) })
    }

    fn send(&self, job: Job) -> Res<()> {
        self.jobs.as_ref().and_then(|j| j.send(job).ok()).ok_or_else(|| "作業のスレッドが止まっています".to_string())
    }

    fn wait(&self) -> Res<Done> {
        self.done.recv().map_err(|_| "作業のスレッドが止まりました".to_string())?
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // 送り口を閉じると、スレッドは今の作業を終えて抜ける
        self.jobs = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct Chain {
    pub gpu: Arc<Gpu>,
    /// 生成側 (G1 のプログラムを作った後は、画素の形式を確かめるのに使うだけ)
    generator: Option<Generator>,
    /// 画素の大きさと詰め方 (GPU に書くのは Back)
    pix: Option<Pixels>,
    pub rgba: wgpu::Buffer,
    /// 表示の RGBA8 の読み戻し (G2 の最後で写す。ブロックごとに交互)
    rb: [wgpu::Buffer; 2],
    disp: wgpu::Buffer,
    /// (n, 2H, W, 1 ブロックのライン数)
    dims: (u32, u32, u32, u32),
    back: Arc<Mutex<Back>>,
    worker: Option<Worker>,
    /// 次のブロックで書く画素 (詰めた配列、形式) とパレット、使い回す画素の配列
    pend_pix: Option<(Vec<u8>, u32)>,
    pend_pal: Option<Vec<u32>>,
    spare: Vec<Vec<u8>>,
    spare_in: Vec<Vec<f32>>,
    /// read_rgba で読む表示 (GPU の側と共有)
    disp_state: Arc<Mutex<Disp>>,
    pub frames: u64,
    /// パイプライン (`submit`): 渡したが、まだ結果を受け取っていないブロックのスロットと G1 の送信 (スレッドを使わないとき)
    in_flight: Option<(usize, Option<Sub>)>,
    pub timing: StepTiming,
    /// 後半の前に次のブロックの G1 を送ったブロックの数 (受け取ったブロックまでの合計)
    pub ahead: u64,
    /// G1 を 1 ブロック先に送れる (`Receiver::lookahead`)
    lookahead: bool,
    /// 段 2 が遅いパスより先を読んだブロックの数、遅いパスが処理したラインの数 (受け取った最後のブロックまで)
    pub late: u32,
    pub lines: u64,
    /// 生成側の表の範囲外の数 (受け取った最後のブロックと、その合計)
    pub oor: OutOfRange,
}

impl Drop for Chain {
    fn drop(&mut self) {
        // 作業のスレッドを先に止める (GPU の側は Arc で共有していて、スレッドが抜けてから解放される)
        self.worker = None;
    }
}

impl Chain {
    pub fn load(dir: &Path, backend: &str, checked: bool) -> Res<Chain> {
        Self::load_with(Gpu::new(backend, checked)?, dir)
    }

    /// 作ってある GPU で鎖を作る (窓に描くアプリは、窓に合うアダプタで作った GPU を渡す)。
    pub fn load_with(gpu: Arc<Gpu>, dir: &Path) -> Res<Chain> {
        let bd = Bundle::load(dir)?;
        let ref1 = if bd.scalar("chain.ref1").unwrap_or(0.0) != 0.0 { Some(Generator::load(&gpu, &bd)?) } else { None };
        let ch = if bd.scalar("ch.n").is_ok() { Some(Channel::load(&gpu, &bd)?) } else { None };
        let rx = Receiver::load(&gpu, &bd)?;
        let n = rx.n();
        if ref1.as_ref().is_some_and(|r| r.n() != n) || ch.as_ref().is_some_and(|c| c.n != n) {
            return Err("鎖: ブロック長がそろっていません".into());
        }
        let (h2, w) = rx.shape();
        let rgba = gpu.storage("rgba", 4 * (h2 * w) as u64);
        // まだ描いていない行は YUV が 0 の色 (不透明の黒)
        gpu.write(&rgba, 0, &vec![0xff00_0000u32; (h2 * w) as usize]);
        let rb = [gpu.readback("rgba_rb0", 4 * (h2 * w) as u64)?, gpu.readback("rgba_rb1", 4 * (h2 * w) as u64)?];
        let dims = (n, h2, w, rx.lines());
        let disp = rx.disp.clone();
        let pix = ref1.as_ref().map(|r| r.pixels().clone());
        let disp_state = Arc::new(Mutex::new(Disp::default()));
        let mut back = Back {
            gpu: gpu.clone(),
            pipes: Pipelines::default(),
            rx,
            ch,
            pix: pix.clone(),
            fphase: ref1.as_ref().and_then(|r| r.frame_phase()),
            g1_first: None,
            g1: [Program::default(), Program::default()],
            g2: [Program::default(), Program::default()],
            g2_collect: [None, None],
            rgba: rgba.clone(),
            rb: rb.clone(),
            kc: [bd.scalar("rx.KR")?, bd.scalar("rx.KB")?, bd.scalar("rx.U_SCALE")?, bd.scalar("rx.V_SCALE")?],
            disp: disp_state.clone(),
        };
        if ref1.is_some() {
            // 最初のブロックは偶数
            back.g1_first = Some(back.g1_program(ref1.as_ref(), true, 0)?);
        }
        back.g1 = [back.g1_program(ref1.as_ref(), false, 0)?, back.g1_program(ref1.as_ref(), false, 1)?];
        let lookahead = back.rx.lookahead();
        back.g2 = [back.g2_program(false, 0)?, back.g2_program(false, 1)?];
        Ok(Chain {
            gpu,
            generator: ref1,
            pix,
            rgba,
            rb,
            disp,
            dims,
            back: Arc::new(Mutex::new(back)),
            worker: None,
            pend_pix: None,
            pend_pal: None,
            spare: Vec::new(),
            spare_in: Vec::new(),
            disp_state,
            frames: 0,
            in_flight: None,
            timing: StepTiming::default(),
            ahead: 0,
            lookahead,
            late: 0,
            lines: 0,
            oor: OutOfRange::default(),
        })
    }

    /// GPU の側 (作業のスレッドが作業をしていないときだけ呼ぶ)
    fn back(&self) -> Res<MutexGuard<'_, Back>> {
        self.back.lock().map_err(|_| "鎖の GPU の側の状態が壊れています".into())
    }

    fn pixels(&self) -> Res<&Pixels> {
        self.pix.as_ref().ok_or_else(|| "鎖: Ref-1 の回路がありません (ホストの信号源)".into())
    }

    /// 映像チップの出力の大きさ (横の画素数、行数、DAC のビット数)。Ref-1 の回路があるときだけ。
    pub fn pixel_size(&self) -> Res<(u32, u32, u32)> {
        Ok(self.pixels()?.pixel_size())
    }

    /// 次に送るフレームの画素 (`ref1::PIX_*` の形式)。詰めて持っておき、次の submit / step の最初に GPU に書く
    /// (それまでは前の画素のまま)。
    pub fn set_pixels(&mut self, data: &[u8], format: u32, width: u32, height: u32, stride: usize) -> Res<()> {
        if let Some(g) = &self.generator {
            g.check_format(format)?;
        }
        let mut v = match self.pend_pix.take() {
            Some((v, _)) => v,
            None => self.spare.pop().unwrap_or_default(),
        };
        let r = self.pixels()?.pack(&mut v, data, format, width, height, stride);
        if r.is_err() {
            self.spare.push(v);
            return r;
        }
        self.pend_pix = Some((v, format));
        Ok(())
    }

    pub fn set_palette(&mut self, rgba: &[u32]) -> Res<()> {
        self.pixels()?;
        if self.generator.as_ref().is_some_and(|g| g.ref2()) {
            return Err("Ref-2 のパレットは回路で決まっています (画素はパレットの番号)".into());
        }
        check_palette(rgba)?;
        self.pend_pal = Some(rgba.to_vec());
        Ok(())
    }

    /// ホストが入力を渡す鎖か (Ref-1 の回路がない)。
    pub fn host_source(&self) -> bool {
        self.pix.is_none()
    }

    pub fn n(&self) -> u32 {
        self.dims.0
    }

    /// 表示の大きさ (2H, W)
    pub fn shape(&self) -> (u32, u32) {
        (self.dims.1, self.dims.2)
    }

    /// 1 ブロックのライン数 (240p は 262、480i は 525)。奇数ならインタレース (表示の行は 2 つのフィールドが交互)。
    pub fn lines(&self) -> u32 {
        self.dims.3
    }

    /// パイプラインを作業のスレッドで回しているか
    pub fn threaded(&self) -> bool {
        self.worker.is_some()
    }

    /// 受像機を見る (検証用。パイプラインに残ったブロックがないときだけ)。
    pub fn with_rx<R>(&self, f: impl FnOnce(&Receiver) -> R) -> Res<R> {
        if self.in_flight.is_some() {
            return Err("鎖: submit の後は flush してから受像機を見る".into());
        }
        Ok(f(&self.back()?.rx))
    }

    /// 次のブロックの前半への入力 (入力を確かめて写す。GPU に書くのは前半)。
    fn next_job(&mut self, input: Option<&[f32]>) -> Res<Job> {
        let n = self.n() as usize;
        let input = match (input, self.host_source()) {
            (Some(x), true) if x.len() == n => {
                let mut v = self.spare_in.pop().unwrap_or_default();
                v.clear();
                v.extend_from_slice(x);
                Some(v)
            }
            (None, false) => None,
            _ => return Err("鎖: 入力はホストの信号源のときだけ (n 個)".into()),
        };
        Ok(Job {
            slot: (self.frames & 1) as usize,
            first: self.frames == 0,
            pix: self.pend_pix.take(),
            pal: self.pend_pal.take(),
            input,
        })
    }

    /// 1 ブロックの結果を受け取る (late、lines、画素・入力の配列)。
    fn accept(&mut self, d: &mut Done) {
        self.late = d.late;
        self.lines = d.lines;
        self.oor = d.oor;
        self.ahead += d.ahead as u64;
        self.spare.extend(d.spare.take());
        self.spare_in.extend(d.spare_in.take());
    }

    fn timing_of(d: &Done) -> StepTiming {
        StepTiming {
            encode1: d.encode1,
            wait1: d.cpu_us[0],
            slow: d.cpu_us[1],
            tables: d.cpu_us[2],
            encode2: d.encode2,
            ..Default::default()
        }
    }

    /// 1 ブロック (同期): 画素 → G1 → 遅いパス → G2。input はホストの信号源のとき (n 個、生成側の 75 Ω 終端の電圧)。
    /// wait = true なら G2 の完了まで待つ (時間を測るとき)。collect = true なら検証用の行も書く。
    pub fn step(&mut self, input: Option<&[f32]>, wait: bool, collect: bool) -> Res<()> {
        if self.in_flight.is_some() {
            return Err("鎖: submit の後は flush してから step を使う".into());
        }
        let job = self.next_job(input)?;
        let t0 = Instant::now();
        let mut d = self.back()?.frame(job, collect, false)?;
        self.accept(&mut d);
        let mut tm = Self::timing_of(&d);
        if wait {
            self.gpu.wait()?;
            tm.total = t0.elapsed().as_secs_f64() * 1e6;
        }
        self.timing = tm;
        self.frames += 1;
        Ok(())
    }

    /// パイプライン化した 1 ブロック (エミュレータ向け): このブロック (画素、G1 → 遅いパス → G2) を作業のスレッドに渡し、
    /// 前のブロックが済むのを待って (作業のスレッドがエミュレータの 1 フレームの間に済ませている) 戻る。
    /// 表示は 1 ブロック遅れる (前のブロックの G2 の結果)。前のブロックが済んでいなければ、作業のスレッドはこのブロックの G1 を
    /// 前のブロックの後半より先に送る (GPU を空けない。`Receiver::lookahead`)。
    pub fn submit(&mut self, input: Option<&[f32]>) -> Res<()> {
        let t0 = Instant::now();
        // 環境変数 CSRT_LOOKAHEAD=0 で先に送らない (比べるとき)。GPU の側 (Back) のロックはここで取らない
        // (作業のスレッドが前のブロックの間ずっと持っている)
        let lookahead = self.lookahead && std::env::var("CSRT_LOOKAHEAD").map_or(true, |v| v != "0");
        if self.worker.is_none() && std::env::var("CSRT_WORKER").map_or(true, |v| v != "0") {
            self.worker = Some(Worker::start(self.back.clone(), lookahead)?);
        }
        let mut tm = StepTiming::default();
        let job = self.next_job(input)?;
        let slot = job.slot;
        let prev = self.in_flight.take();
        let mut tw = Instant::now();
        let d = match &self.worker {
            Some(w) => {
                w.send(job)?;
                self.in_flight = Some((slot, None));
                tw = Instant::now();
                match prev {
                    Some(_) => Some(w.wait()?),
                    None => None,
                }
            }
            None => {
                // その場で: このブロックの G1 → 前のブロックの後半 (lookahead でなければ逆)
                let back = self.back.clone();
                let mut b = back.lock().map_err(|_| "鎖の GPU の側の状態が壊れています")?;
                let mut d = None;
                if let (false, Some((ps, psub))) = (lookahead, &prev) {
                    d = Some(b.second_half(*ps, false, false, psub.as_ref())?);
                }
                let s = b.first_half(job)?;
                if let (true, Some((ps, psub))) = (lookahead, &prev) {
                    d = Some(b.second_half(*ps, false, false, psub.as_ref())?);
                    d.as_mut().unwrap().ahead = true;
                }
                drop(b);
                tm.encode1 = s.encode1;
                self.spare.extend(s.spare);
                self.spare_in.extend(s.spare_in);
                self.in_flight = Some((slot, Some(s.sub)));
                d
            }
        };
        if let Some(mut d) = d {
            self.accept(&mut d);
            let e1 = tm.encode1;
            tm = Self::timing_of(&d);
            if self.worker.is_none() {
                tm.encode1 = e1;
            }
        }
        tm.wait_worker = tw.elapsed().as_secs_f64() * 1e6;
        tm.total = t0.elapsed().as_secs_f64() * 1e6;
        self.timing = tm;
        self.frames += 1;
        Ok(())
    }

    /// パイプラインに残ったブロックを済ませる (表示が最後の入力のブロックまで進む)。
    pub fn flush(&mut self) -> Res<()> {
        if let Some((slot, sub)) = self.in_flight.take() {
            let mut d = match &self.worker {
                Some(w) => w.wait()?,
                None => self.back()?.second_half(slot, false, false, sub.as_ref())?,
            };
            self.accept(&mut d);
        }
        Ok(())
    }

    /// G1 と G2 をカーネルごとの時間を測りながら 1 ブロック流す (入力は step と同じ)。
    pub fn profile(&mut self, input: Option<&[f32]>) -> Res<(Vec<(String, f64)>, Vec<(String, f64)>)> {
        let gpu = self.gpu.clone();
        let prof = Profiler::new(&gpu, 512)?;
        self.flush()?;
        let job = self.next_job(input)?;
        let back = self.back.clone();
        let mut b = back.lock().map_err(|_| "鎖の GPU の側の状態が壊れています")?;
        b.begin_block(&job);
        let t1 = prof.run(&gpu, b.g1_for(&job))?;
        b.rx.slow(&gpu, job.slot, None)?;
        b.release(job.slot)?;
        let t2 = prof.run(&gpu, &b.g2[job.slot])?;
        (self.late, self.lines, self.oor) = (b.rx.late, b.rx.lines, b.rx.oor);
        drop(b);
        self.spare.extend(job.pix.map(|p| p.0));
        self.spare_in.extend(job.input);
        // 表示は rb[slot] に写してある (Profiler はコピーも流し、完了を待つ)
        if let Ok(mut d) = self.disp_state.lock() {
            d.shown = None;
        }
        self.frames += 1;
        Ok((t1, t2))
    }

    /// 表示 (2H, W) の YUV (IRE) を読む (GPU の完了を待つ)。
    pub fn read_yuv(&self, out: &mut [f32]) -> Res<()> {
        let (h2, w) = self.shape();
        let v: Vec<f32> = self.gpu.read(&self.disp, 0, (h2 * w * 3) as usize)?;
        out.copy_from_slice(&v);
        Ok(())
    }

    /// 表示の行数 (row0 から row_step おき)。
    pub fn rgba_rows(&self, row0: u32, row_step: u32) -> u32 {
        let h2 = self.shape().0;
        if row_step == 0 || row0 >= h2 { 0 } else { (h2 - row0).div_ceil(row_step) }
    }

    /// 表示する読み戻し用のバッファを map 済みにして (作業のスレッドが済ませていればそのまま)、状態のロックと番号を返す。
    /// 表示は最後に G2 を送ったブロック。待つのはその G2 の送信の完了だけ。map したバッファは、次にそこへ写す G2 の前に
    /// unmap する (`Back::release`)。
    fn mapped_display(&self) -> Res<(MutexGuard<'_, Disp>, usize)> {
        let mut d = self.disp_state.lock().map_err(|_| "鎖の表示の状態が壊れています")?;
        let (sub, slot) = match &d.shown {
            Some((s, i)) => (Some(s.clone()), *i),
            // まだ受け取っていない (最初のブロックの前、profile の後): GPU の完了をすべて待って、最後に写したほうを読む
            None => (None, ((self.frames + 1) & 1) as usize),
        };
        if !d.mapped[slot] {
            self.gpu.map_wait_sub(&self.rb[slot], sub.as_ref())?;
            d.mapped[slot] = true;
        }
        Ok((d, slot))
    }

    /// 最後に G2 を送ったブロックの表示を RGBA8 (u32、R が下位のバイト) で読む。行は row0 から row_step おき
    /// (240p は row0 = 0, row_step = 2 でフィールドの行だけ)。待つのはその G2 の送信の完了だけ。
    /// パイプラインでは、submit の直後なら前のブロック、作業のスレッドが済ませた後 (次の submit の前) ならそのブロック
    /// (作業のスレッドが map しておいたバッファから写すだけ)。
    pub fn read_rgba(&self, out: &mut [u32], row0: u32, row_step: u32) -> Res<()> {
        let (_, w) = self.shape();
        let rows = self.rgba_rows(row0, row_step);
        if rows == 0 || out.len() != (rows * w) as usize {
            return Err("出力の大きさが違います".into());
        }
        // 写し終えるまでロックを持つ
        let (_d, slot) = self.mapped_display()?;
        let view = self.rb[slot].get_mapped_range(..).map_err(|e| format!("{e:?}"))?;
        let src: &[u32] = bytemuck::cast_slice(&view);
        let w = w as usize;
        for (i, r) in (row0 as usize..).step_by(row_step as usize).take(rows as usize).enumerate() {
            out[i * w..(i + 1) * w].copy_from_slice(&src[r * w..(r + 1) * w]);
        }
        Ok(())
    }

    /// `read_rgba` と同じ表示 (2H 行 × W、RGBA8) を写さずに見る: map 済みの読み戻し用のバッファの先頭 (行の間隔は W 語)。
    /// 次の submit・step・profile まで有効で、それまで書き換わらない (そのバッファに次に写す G2 は、早くても次の次の
    /// ブロックで、その前に unmap する)。
    pub fn map_rgba(&self) -> Res<*const u32> {
        let (_d, slot) = self.mapped_display()?;
        let view = self.rb[slot].get_mapped_range(..).map_err(|e| format!("{e:?}"))?;
        // view を閉じても、unmap するまでは map したメモリのまま
        Ok(view.as_ptr() as *const u32)
    }
}
