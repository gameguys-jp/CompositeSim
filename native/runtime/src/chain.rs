//! 信号源 → 伝送路 → 受像機の鎖 (`compositesim/runtime/chain.py` の WGSL 版)。エミュレータに組み込む単位。
//!
//! 1 ブロック (生成側の 1 フレーム) = G1 (GPU: 信号源 → 伝送路 → 受像機の段 1) → CPU (遅いパス、表) → G2 (GPU: 段 2、表示)。
//! - 信号源: Ref-1 の回路 (バンドルに `ref1.*` があるとき) か、ホストが渡すフレーム。
//! - 伝送路が何もしない (利得 1 だけ) なら、伝送路のカーネルを飛ばして信号源の出力を受像機の入力に写す。
//! - コマンドバッファは毎ブロック記録し直す (wgpu には CUDA Graph に当たるものがない)。バインドグループは作っておく。

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::bundle::Bundle;
use crate::channel::Channel;
use crate::gpu::{Gpu, Pipelines, Profiler, Program, Res};
use crate::receiver::Receiver;
use crate::ref1::{lit, Ref1};

/// 1 ブロックの時間 (µs)
#[derive(Clone, Copy, Default, Debug)]
pub struct StepTiming {
    /// G1 の記録と送信
    pub encode1: f64,
    /// G1 の完了と読み戻しの待ち
    pub wait1: f64,
    /// 遅いパス (読み戻しのバッファを直接読む)
    pub slow: f64,
    /// 段 2 の表
    pub tables: f64,
    /// G2 の記録と送信
    pub encode2: f64,
    /// 全体 (G2 の完了まで待ったときだけ)
    pub total: f64,
}

pub struct Chain {
    pub gpu: Arc<Gpu>,
    pipes: Pipelines,
    ref1: Option<Ref1>,
    ch: Option<Channel>,
    pub rx: Receiver,
    g1_first: Option<Program>,
    g1: Program,
    g2: Program,
    g2_collect: Option<Program>,
    rgb: Program,
    pub rgba: wgpu::Buffer,
    pub frames: u64,
    /// パイプライン (`submit`): G1 を出したが、まだ遅いパスと G2 を済ませていない
    in_flight: bool,
    pub timing: StepTiming,
}

impl Chain {
    pub fn load(dir: &Path, backend: &str, checked: bool) -> Res<Chain> {
        let gpu = Gpu::new(backend, checked)?;
        let bd = Bundle::load(dir)?;
        let ref1 = if bd.scalar("chain.ref1").unwrap_or(0.0) != 0.0 { Some(Ref1::load(&gpu, &bd)?) } else { None };
        let ch = if bd.scalar("ch.n").is_ok() { Some(Channel::load(&gpu, &bd)?) } else { None };
        let rx = Receiver::load(&gpu, &bd)?;
        let n = rx.n();
        if ref1.as_ref().is_some_and(|r| r.n != n) || ch.as_ref().is_some_and(|c| c.n != n) {
            return Err("鎖: ブロック長がそろっていません".into());
        }
        let (h2, w) = rx.shape();
        let rgba = gpu.storage("rgba", 4 * (h2 * w) as u64);
        let mut c = Chain {
            gpu: gpu.clone(),
            pipes: Pipelines::default(),
            ref1,
            ch,
            rx,
            g1_first: None,
            g1: Program::default(),
            g2: Program::default(),
            g2_collect: None,
            rgb: Program::default(),
            rgba,
            frames: 0,
            in_flight: false,
            timing: StepTiming::default(),
        };
        let kc = [bd.scalar("rx.KR")?, bd.scalar("rx.KB")?, bd.scalar("rx.U_SCALE")?, bd.scalar("rx.V_SCALE")?];
        if c.ref1.is_some() {
            c.g1_first = Some(c.g1_program(true)?);
        }
        c.g1 = c.g1_program(false)?;
        c.g2 = c.rx.stage2(&gpu, &mut c.pipes, false)?;
        c.g2.finish(&gpu, &mut c.pipes)?;
        let p = c.pipes.get(&gpu, "rgb", &rgb_src(h2 * w, kc))?;
        c.rgb.dispatch(&gpu, "rgb", &p, &[&c.rx.disp, &c.rgba], [(h2 * w).div_ceil(256), 1, 1]);
        Ok(c)
    }

    fn g1_program(&mut self, first: bool) -> Res<Program> {
        let gpu = self.gpu.clone();
        let mut prog = Program::default();
        let n = self.rx.n() as u64;
        let r1h = self.rx.r1.h;
        let ch_on = self.ch.as_ref().is_some_and(|c| !c.identity());
        if let Some(r) = &self.ref1 {
            prog.append(r.program(&gpu, &mut self.pipes, first)?);
            match &self.ch {
                Some(c) if ch_on => prog.copy(&r.y, 0, &c.xin, 4 * c.h as u64, 4 * n),
                _ => prog.copy(&r.y, 0, &self.rx.r1in, 4 * r1h as u64, 4 * n),
            }
        }
        if let (Some(c), true) = (&self.ch, ch_on) {
            prog.append(c.program(&gpu, &mut self.pipes, &self.rx.r1in, r1h)?);
        }
        prog.append(self.rx.stage1(&gpu, &mut self.pipes)?);
        prog.finish(&gpu, &mut self.pipes)?;
        Ok(prog)
    }

    /// ホストが入力を渡す鎖か (Ref-1 の回路がない)。
    pub fn host_source(&self) -> bool {
        self.ref1.is_none()
    }

    pub fn n(&self) -> u32 {
        self.rx.n()
    }

    /// 1 ブロック。input はホストの信号源のとき (n 個、生成側の 75 Ω 終端の電圧)。
    /// wait = true なら G2 の完了まで待つ (時間を測るとき)。collect = true なら検証用の行も書く。
    /// 入力 (ホストの信号源のとき) と、G1 のフレームの定数を書く。
    fn begin_frame(&mut self, input: Option<&[f32]>) -> Res<()> {
        let gpu = self.gpu.clone();
        let n = self.rx.n() as usize;
        match (input, self.host_source()) {
            (Some(x), true) if x.len() == n => {
                let ch_on = self.ch.as_ref().is_some_and(|c| !c.identity());
                match &self.ch {
                    Some(c) if ch_on => gpu.write(&c.xin, c.h as u64, x),
                    _ => gpu.write(&self.rx.r1in, self.rx.r1.h as u64, x),
                }
            }
            (None, false) => {}
            _ => return Err("鎖: 入力はホストの信号源のときだけ (n 個)".into()),
        }
        if let Some(c) = &mut self.ch {
            c.begin(&gpu);
        }
        self.rx.begin(&gpu);
        Ok(())
    }

    /// 1 ブロック (同期): G1 → 遅いパス → G2。input はホストの信号源のとき (n 個、生成側の 75 Ω 終端の電圧)。
    /// wait = true なら G2 の完了まで待つ (時間を測るとき)。collect = true なら検証用の行も書く。
    pub fn step(&mut self, input: Option<&[f32]>, wait: bool, collect: bool) -> Res<()> {
        if self.in_flight {
            return Err("鎖: submit の後は flush してから step を使う".into());
        }
        let gpu = self.gpu.clone();
        self.begin_frame(input)?;
        let t0 = Instant::now();
        let g1 = if self.frames == 0 { self.g1_first.as_ref().unwrap_or(&self.g1) } else { &self.g1 };
        g1.run(&gpu);
        let t1 = Instant::now();
        self.rx.slow(&gpu)?;
        let t2 = Instant::now();
        if collect {
            if self.g2_collect.is_none() {
                let mut p = self.rx.stage2(&gpu, &mut self.pipes, true)?;
                p.finish(&gpu, &mut self.pipes)?;
                self.g2_collect = Some(p);
            }
            self.g2_collect.as_ref().unwrap().run(&gpu);
        } else {
            self.g2.run(&gpu);
        }
        let t3 = Instant::now();
        let us = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e6;
        let c = self.rx.cpu_us;
        let mut tm = StepTiming { encode1: us(t0, t1), wait1: c[0], slow: c[1], tables: c[2], encode2: us(t2, t3), total: 0.0 };
        if wait {
            gpu.wait()?;
            tm.total = us(t0, Instant::now());
        }
        self.timing = tm;
        self.frames += 1;
        Ok(())
    }

    /// パイプライン化した 1 ブロック (エミュレータ向け): 前のブロックの G1 の完了を待って遅いパスと表を済ませ、
    /// [前のブロックの G2、このブロックの G1] を 1 つのコマンドバッファで送って、待たずに戻る。
    /// 表示は 1 ブロック遅れる (前のブロックの G2 の結果)。CPU が待つのは前の G1 が終わっていないときだけ。
    pub fn submit(&mut self, input: Option<&[f32]>) -> Res<()> {
        let gpu = self.gpu.clone();
        let t0 = Instant::now();
        let prev = self.in_flight;
        if prev {
            self.rx.slow(&gpu)?;
        }
        let c = if prev { self.rx.cpu_us } else { [0.0; 3] };
        self.begin_frame(input)?;
        let t1 = Instant::now();
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        if prev {
            self.g2.encode(&mut enc);
        }
        let g1 = if self.frames == 0 { self.g1_first.as_ref().unwrap_or(&self.g1) } else { &self.g1 };
        g1.encode(&mut enc);
        let cb = enc.finish();
        gpu.queue.submit([cb]);
        let t2 = Instant::now();
        let us = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e6;
        self.timing = StepTiming {
            encode1: us(t1, t2),
            wait1: c[0],
            slow: c[1],
            tables: c[2],
            encode2: 0.0,
            total: us(t0, t2),
        };
        self.in_flight = true;
        self.frames += 1;
        Ok(())
    }

    /// パイプラインに残ったブロックの遅いパスと G2 を済ませる (表示が最後の入力のブロックまで進む)。
    pub fn flush(&mut self) -> Res<()> {
        if self.in_flight {
            let gpu = self.gpu.clone();
            self.rx.slow(&gpu)?;
            self.g2.run(&gpu);
            self.in_flight = false;
        }
        Ok(())
    }

    /// G1 と G2 をカーネルごとの時間を測りながら 1 ブロック流す (入力は step と同じ)。
    pub fn profile(&mut self, input: Option<&[f32]>) -> Res<(Vec<(String, f64)>, Vec<(String, f64)>)> {
        let gpu = self.gpu.clone();
        let prof = Profiler::new(&gpu, 512)?;
        self.flush()?;
        self.begin_frame(input)?;
        let g1 = if self.frames == 0 { self.g1_first.as_ref().unwrap_or(&self.g1) } else { &self.g1 };
        let t1 = prof.run(&gpu, g1)?;
        self.rx.slow(&gpu)?;
        let t2 = prof.run(&gpu, &self.g2)?;
        self.frames += 1;
        Ok((t1, t2))
    }

    /// 表示 (2H, W) の YUV (IRE) を読む (GPU の完了を待つ)。
    pub fn read_yuv(&self, out: &mut [f32]) -> Res<()> {
        let (h2, w) = self.rx.shape();
        let v: Vec<f32> = self.gpu.read(&self.rx.disp, 0, (h2 * w * 3) as usize)?;
        out.copy_from_slice(&v);
        Ok(())
    }

    /// 表示を RGBA8 (u32、R が下位のバイト) にして読む。
    pub fn read_rgba(&self, out: &mut [u32]) -> Res<()> {
        self.rgb.run(&self.gpu);
        let (h2, w) = self.rx.shape();
        let v: Vec<u32> = self.gpu.read(&self.rgba, 0, (h2 * w) as usize)?;
        out.copy_from_slice(&v);
        Ok(())
    }
}

/// 表示の YUV (IRE) → R′G′B′ (0..1 で切る) → RGBA8 (`chain.ChainRuntime.rgb` と同じ式)。
fn rgb_src(np: u32, k: [f64; 4]) -> String {
    let (kr, kb, us, vs) = (k[0], k[1], k[2], k[3]);
    let kg = 1.0 - kr - kb;
    format!(
        r#"@group(0) @binding(0) var<storage, read> D: array<f32>;
@group(0) @binding(1) var<storage, read_write> O: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = g.x;
  if (i >= {np}u) {{ return; }}
  let y = 0.01 * D[i * 3u];
  let u = 0.01 * D[i * 3u + 1u];
  let v = 0.01 * D[i * 3u + 2u];
  let b = y + u * {iu};
  let r = y + v * {iv};
  let gg = (y - {kr} * r - {kb} * b) * {ikg};
  let c = clamp(vec3<f32>(r, gg, b), vec3<f32>(0.0), vec3<f32>(1.0));
  O[i] = pack4x8unorm(vec4<f32>(c, 1.0));
}}
"#,
        iu = lit((1.0 / us) as f32),
        iv = lit((1.0 / vs) as f32),
        kr = lit(kr as f32),
        kb = lit(kb as f32),
        ikg = lit((1.0 / kg) as f32)
    )
}
