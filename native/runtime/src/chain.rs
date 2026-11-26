//! 信号源 → 伝送路 → 受像機の鎖 (`compositesim/runtime/chain.py` の WGSL 版)。エミュレータに組み込む単位。
//!
//! 1 ブロック (生成側の 1 フレーム) = G1 (GPU: 信号源 → 伝送路 → 受像機の段 1) → CPU (遅いパス、表) → G2 (GPU: 段 2、表示)。
//! - 信号源: Ref-1 の回路 (バンドルに `ref1.*` があるとき) か、ホストが渡すフレーム。
//! - 伝送路が何もしない (利得 1 だけ) なら、伝送路のカーネルを飛ばして信号源の出力を受像機の入力に写す。
//! - コマンドバッファは毎ブロック記録し直す (wgpu には CUDA Graph に当たるものがない)。バインドグループは作っておく。
//! - G2 の最後で表示を RGBA8 にして読み戻し用のバッファに写す。`read_rgba` は最後の G2 の送信だけを待つ
//!   (パイプラインでは、その後に送った G1 の完了は待たない)。

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::bundle::Bundle;
use crate::channel::Channel;
use crate::gpu::{Gpu, Pipelines, Profiler, Program, Res};
use crate::receiver::Receiver;
use crate::ref1::{lit, Generator};

/// G2 の後ろに、表示 → RGBA8 → 読み戻し用のバッファを足す。
fn add_output(gpu: &Gpu, pipes: &mut Pipelines, prog: &mut Program, rx: &Receiver, rgba: &wgpu::Buffer, rb: &wgpu::Buffer, kc: [f64; 4]) -> Res<()> {
    let (h2, w) = rx.shape();
    let p = pipes.get(gpu, "rgb", &rgb_src(h2 * w, kc))?;
    prog.dispatch(gpu, "rgb", &p, &[&rx.disp, rgba], [(h2 * w).div_ceil(256), 1, 1]);
    prog.copy(rgba, 0, rb, 0, 4 * (h2 * w) as u64);
    Ok(())
}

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
    ref1: Option<Generator>,
    ch: Option<Channel>,
    pub rx: Receiver,
    g1_first: Option<Program>,
    g1: Program,
    g2: Program,
    g2_collect: Option<Program>,
    pub rgba: wgpu::Buffer,
    /// 表示の RGBA8 の読み戻し (G2 の最後で写す)
    rb_rgba: wgpu::Buffer,
    /// 最後に G2 を送った送信の番号 (None: すべて完了を待つ)
    g2_sub: Option<wgpu::SubmissionIndex>,
    /// 表示の YUV → RGB の係数 (KR, KB, U_SCALE, V_SCALE)
    kc: [f64; 4],
    pub frames: u64,
    /// パイプライン (`submit`): G1 を出したが、まだ遅いパスと G2 を済ませていない
    in_flight: bool,
    pub timing: StepTiming,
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
            rb_rgba: gpu.readback("rgba_rb", 4 * (h2 * w) as u64),
            rgba,
            g2_sub: None,
            kc: [bd.scalar("rx.KR")?, bd.scalar("rx.KB")?, bd.scalar("rx.U_SCALE")?, bd.scalar("rx.V_SCALE")?],
            frames: 0,
            in_flight: false,
            timing: StepTiming::default(),
        };
        if c.ref1.is_some() {
            c.g1_first = Some(c.g1_program(true)?);
        }
        c.g1 = c.g1_program(false)?;
        c.g2 = c.g2_program(false)?;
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
                Some(c) if ch_on => prog.copy(r.y(), 0, &c.xin, 4 * c.h as u64, 4 * n),
                _ => prog.copy(r.y(), 0, &self.rx.r1in, 4 * r1h as u64, 4 * n),
            }
        }
        if let (Some(c), true) = (&self.ch, ch_on) {
            prog.append(c.program(&gpu, &mut self.pipes, &self.rx.r1in, r1h)?);
        }
        prog.append(self.rx.stage1(&gpu, &mut self.pipes)?);
        prog.finish(&gpu, &mut self.pipes)?;
        Ok(prog)
    }

    fn g2_program(&mut self, collect: bool) -> Res<Program> {
        let gpu = self.gpu.clone();
        let mut p = self.rx.stage2(&gpu, &mut self.pipes, collect)?;
        p.finish(&gpu, &mut self.pipes)?;
        add_output(&gpu, &mut self.pipes, &mut p, &self.rx, &self.rgba, &self.rb_rgba, self.kc)?;
        Ok(p)
    }

    fn ref1(&self) -> Res<&Generator> {
        self.ref1.as_ref().ok_or_else(|| "鎖: Ref-1 の回路がありません (ホストの信号源)".into())
    }

    /// 映像チップの出力の大きさ (横の画素数、行数、DAC のビット数)。Ref-1 の回路があるときだけ。
    pub fn pixel_size(&self) -> Res<(u32, u32, u32)> {
        Ok(self.ref1()?.pixel_size())
    }

    /// 次に送るフレームの画素 (`ref1::PIX_*` の形式)。書くまでは前の画素のまま。
    pub fn set_pixels(&self, data: &[u8], format: u32, width: u32, height: u32, stride: usize) -> Res<()> {
        self.ref1()?.set_pixels(&self.gpu, data, format, width, height, stride)
    }

    pub fn set_palette(&self, rgba: &[u32]) -> Res<()> {
        self.ref1()?.set_palette(&self.gpu, rgba)
    }

    /// ホストが入力を渡す鎖か (Ref-1 の回路がない)。
    pub fn host_source(&self) -> bool {
        self.ref1.is_none()
    }

    pub fn n(&self) -> u32 {
        self.rx.n()
    }

    /// 1 ブロックのライン数 (240p は 262、480i は 525)。奇数ならインタレース (表示の行は 2 つのフィールドが交互)。
    pub fn lines(&self) -> u32 {
        self.rx.lines()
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
                self.g2_collect = Some(self.g2_program(true)?);
            }
            self.g2_sub = Some(self.g2_collect.as_ref().unwrap().run(&gpu));
        } else {
            self.g2_sub = Some(self.g2.run(&gpu));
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
    /// 前のブロックの G2 と、このブロックの G1 を送って、待たずに戻る (G2 は別の送信にして、`read_rgba` が G1 を待たないようにする)。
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
        if prev {
            self.g2_sub = Some(self.g2.run(&gpu));
        }
        let g1 = if self.frames == 0 { self.g1_first.as_ref().unwrap_or(&self.g1) } else { &self.g1 };
        g1.run(&gpu);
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
            self.g2_sub = Some(self.g2.run(&gpu));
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
        self.g2_sub = None;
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

    /// 表示の行数 (row0 から row_step おき)。
    pub fn rgba_rows(&self, row0: u32, row_step: u32) -> u32 {
        let h2 = self.rx.shape().0;
        if row_step == 0 || row0 >= h2 { 0 } else { (h2 - row0).div_ceil(row_step) }
    }

    /// 最後の G2 の後の表示を RGBA8 (u32、R が下位のバイト) で読む。行は row0 から row_step おき
    /// (240p は row0 = 0, row_step = 2 でフィールドの行だけ)。待つのは最後の G2 の送信の完了だけ。
    pub fn read_rgba(&self, out: &mut [u32], row0: u32, row_step: u32) -> Res<()> {
        let (_, w) = self.rx.shape();
        let rows = self.rgba_rows(row0, row_step);
        if rows == 0 || out.len() != (rows * w) as usize {
            return Err("出力の大きさが違います".into());
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.rb_rgba.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.gpu
            .device
            .poll(wgpu::PollType::Wait { submission_index: self.g2_sub.clone(), timeout: None })
            .map_err(|e| format!("poll: {e}"))?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))?;
        {
            let view = self.rb_rgba.get_mapped_range(..).map_err(|e| format!("{e:?}"))?;
            let src: &[u32] = bytemuck::cast_slice(&view);
            let w = w as usize;
            for (i, r) in (row0 as usize..).step_by(row_step as usize).take(rows as usize).enumerate() {
                out[i * w..(i + 1) * w].copy_from_slice(&src[r * w..(r + 1) * w]);
            }
        }
        self.rb_rgba.unmap();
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
