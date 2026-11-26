//! csrt_tv — 受像側の PC のアプリ (「送信だけ」のモード、PLAN §4.3)。
//!
//! エミュレータの機械から TCP で映像チップの出力 (画素) を受け (`compositesim_rt::link`、送り手は `native/link/csrt_link.c`)、
//! 鎖全体 (Ref-1 の回路 → 伝送路 → 受像機) を回して窓に表示する。
//!
//!   csrt_tv BUNDLE [--listen ADDR:PORT] [--backend vulkan|dx12|metal] [--headless FRAMES OUT.ppm]
//!
//! - BUNDLE は Ref-1 の回路の鎖 (`python -m compositesim runtime --native` が書く --out/bundle など)。
//! - 受けたフレーム 1 つで鎖を 1 フレーム進める (同期の step。遅延を小さくする)。表示は GPU の上の RGBA8 を
//!   そのまま窓に描く (CPU に読み戻さない)。240p はフィールドの行 (偶数の行) を、480i は全部の行を描く。4:3 の枠に収める。
//! - 窓のモードで処理が追いつかないときは、たまった古いフレームを捨てる (数をタイトルに出す)。F11 で全画面。
//! - --headless: 窓を出さず、FRAMES フレームを受けたら (または送り手が閉じたら) 表示を PPM に書いて終わる。
//!   すべてのフレームを順に処理する (試験用)。
//! - 待ち受けを始めたら標準出力に "listening ADDR" を出す (--listen 127.0.0.1:0 のときの番号が分かる)。

use std::collections::VecDeque;
use std::io::Write as _;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use compositesim_rt::chain::Chain;
use compositesim_rt::gpu::{Gpu, Res};
use compositesim_rt::link::{self, LinkConn, Msg};
use compositesim_rt::wgpu;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Fullscreen, Window, WindowId};

const USAGE: &str = "usage: csrt_tv BUNDLE [--listen ADDR:PORT] [--backend vulkan|dx12|metal] [--headless FRAMES OUT.ppm]";
/// 窓のモードで、1 回に処理するフレームの数の上限 (これより古いフレームは捨てる)
const MAX_BACKLOG: usize = 2;

#[derive(Clone)]
struct Args {
    bundle: PathBuf,
    listen: String,
    backend: String,
    headless: Option<(u64, PathBuf)>,
}

fn parse_args() -> Res<Args> {
    let mut it = std::env::args().skip(1);
    let mut a = Args { bundle: PathBuf::new(), listen: format!("0.0.0.0:{}", link::PORT), backend: String::new(), headless: None };
    let mut bundle = None;
    while let Some(s) = it.next() {
        match s.as_str() {
            "--listen" => a.listen = it.next().ok_or(USAGE)?,
            "--backend" => a.backend = it.next().ok_or(USAGE)?,
            "--headless" => {
                let n = it.next().and_then(|v| v.parse().ok()).ok_or(USAGE)?;
                a.headless = Some((n, PathBuf::from(it.next().ok_or(USAGE)?)));
            }
            "-h" | "--help" => return Err(USAGE.into()),
            _ if bundle.is_none() && !s.starts_with("--") => bundle = Some(PathBuf::from(s)),
            _ => return Err(format!("不明な引数 {s}\n{USAGE}")),
        }
    }
    a.bundle = bundle.ok_or(USAGE)?;
    Ok(a)
}

/// メッセージを鎖に渡す。フレームなら鎖を 1 フレーム進めて true。
fn apply(chain: &mut Chain, m: Msg) -> Res<bool> {
    match m {
        Msg::Palette(p) => chain.set_palette(&p).map(|_| false),
        Msg::Frame { format, width, height, data, .. } => {
            let stride = width as usize * link::bytes_per_pixel(format)?;
            chain.set_pixels(&data, format, width, height, stride)?;
            chain.step(None, false, false)?;
            Ok(true)
        }
    }
}

/// 表示の行の間隔: 240p (ライン数が偶数) はフィールドの行だけ、480i は全部
fn row_step(chain: &Chain) -> u32 {
    if chain.lines() % 2 == 1 {
        1
    } else {
        2
    }
}

fn listen(addr: &str) -> Res<TcpListener> {
    let l = TcpListener::bind(addr).map_err(|e| format!("{addr} で待ち受けできません: {e}"))?;
    println!("listening {}", l.local_addr().map_err(|e| e.to_string())?);
    std::io::stdout().flush().ok();
    Ok(l)
}

fn write_ppm(path: &Path, w: u32, h: u32, px: &[u32]) -> Res<()> {
    let mut b = format!("P6\n{w} {h}\n255\n").into_bytes();
    for &c in px {
        b.extend([c as u8, (c >> 8) as u8, (c >> 16) as u8]);
    }
    std::fs::write(path, b).map_err(|e| format!("{}: {e}", path.display()))
}

fn headless(a: &Args, frames: u64, out: &Path) -> Res<()> {
    let mut chain = Chain::load(&a.bundle, &a.backend, false)?;
    let ps = chain.pixel_size()?;
    let l = listen(&a.listen)?;
    let (st, peer) = l.accept().map_err(|e| e.to_string())?;
    let mut c = LinkConn::new(st, ps)?;
    let (mut n, mut wire, mut busy) = (0u64, 0usize, 0.0f64);
    while n < frames {
        let Some(m) = c.next()? else { break };
        if let Msg::Frame { wire_bytes, .. } = &m {
            wire += wire_bytes;
        }
        let t = Instant::now();
        if apply(&mut chain, m)? {
            n += 1;
        }
        busy += t.elapsed().as_secs_f64();
    }
    let step = row_step(&chain);
    let rows = chain.rgba_rows(0, step);
    let (_, w) = chain.rx.shape();
    let mut px = vec![0u32; (rows * w) as usize];
    chain.read_rgba(&mut px, 0, step)?;
    write_ppm(out, w, rows, &px)?;
    let k = n.max(1) as f64;
    println!(
        "{n} フレーム ({peer} から)、1 フレーム平均 {:.1} KB、処理 {:.2} ms、seq の飛び {}",
        wire as f64 / k / 1024.0,
        busy * 1e3 / k,
        c.gaps
    );
    Ok(())
}

// ---- 窓のモード ----

#[derive(Debug, Clone, Copy)]
struct Wake;

type Queue = Arc<Mutex<VecDeque<Msg>>>;

/// ネットワークのスレッド: 1 本ずつ接続を受け、メッセージを queue に積んで窓のスレッドを起こす。
fn serve(l: TcpListener, ps: (u32, u32, u32), q: Queue, proxy: EventLoopProxy<Wake>, status: Arc<Mutex<String>>) {
    for st in l.incoming() {
        let Ok(st) = st else { continue };
        let peer = st.peer_addr().map(|a| a.to_string()).unwrap_or_default();
        *status.lock().unwrap() = format!("{peer} から受信中");
        let _ = proxy.send_event(Wake);
        match LinkConn::new(st, ps) {
            Ok(mut c) => loop {
                match c.next() {
                    Ok(Some(m)) => {
                        q.lock().unwrap().push_back(m);
                        if proxy.send_event(Wake).is_err() {
                            return;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        eprintln!("csrt_tv: {e}");
                        break;
                    }
                }
            },
            Err(e) => eprintln!("csrt_tv: {e}"),
        }
        *status.lock().unwrap() = "接続待ち".into();
        let _ = proxy.send_event(Wake);
    }
}

/// 表示 (鎖の RGBA8 の storage バッファ) を 4:3 の枠に描く。横は隣の画素と線形に補間し、縦はフィールドの行を引き伸ばす。
const TV_WGSL: &str = r#"
struct P { w: u32, h2: u32, step: u32, srgb: u32, rect: vec4<f32> }
@group(0) @binding(0) var<storage, read> RGBA: array<u32>;
@group(0) @binding(1) var<uniform> p: P;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}

fn px(x: u32, r: u32) -> vec3<f32> { return unpack4x8unorm(RGBA[r * p.w + x]).rgb; }

// 窓の形式が sRGB のときは、ハードウェアが符号化し直すので、R'G'B' を線形に戻して渡す
fn lin(c: vec3<f32>) -> vec3<f32> {
  return select(pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let u = (pos.x - p.rect.x) / (p.rect.z - p.rect.x);
  let v = (pos.y - p.rect.y) / (p.rect.w - p.rect.y);
  if (u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
  let rows = p.h2 / p.step;
  let r = min(u32(v * f32(rows)), rows - 1u) * p.step;
  let fx = clamp(u * f32(p.w) - 0.5, 0.0, f32(p.w - 1u));
  let x0 = u32(fx);
  let x1 = min(x0 + 1u, p.w - 1u);
  var c = mix(px(x0, r), px(x1, r), fx - f32(x0));
  if (p.srgb != 0u) { c = lin(c); }
  return vec4<f32>(c, 1.0);
}
"#;

struct View {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    _instance: wgpu::Instance,
    config: wgpu::SurfaceConfiguration,
    chain: Chain,
    pipe: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    params: wgpu::Buffer,
    srgb: bool,
    step: u32,
}

impl View {
    fn render(&mut self) {
        let gpu = self.chain.gpu.clone();
        let st = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&gpu.device, &self.config);
                return;
            }
            _ => return,
        };
        let (h2, w) = self.chain.rx.shape();
        let (ww, wh) = (self.config.width as f32, self.config.height as f32);
        let (fw, fh) = if ww * 3.0 > wh * 4.0 { (wh * 4.0 / 3.0, wh) } else { (ww, ww * 3.0 / 4.0) };
        let (x0, y0) = ((ww - fw) / 2.0, (wh - fh) / 2.0);
        let p: [u32; 8] = [w, h2, self.step, self.srgb as u32, x0.to_bits(), y0.to_bits(), (x0 + fw).to_bits(), (y0 + fh).to_bits()];
        gpu.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&p));
        let view = st.texture.create_view(&Default::default());
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tv"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&self.pipe);
            rp.set_bind_group(0, &self.bind, &[]);
            rp.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        gpu.queue.present(st);
    }
}

struct Tv {
    args: Args,
    proxy: EventLoopProxy<Wake>,
    queue: Queue,
    status: Arc<Mutex<String>>,
    view: Option<View>,
    err: Option<String>,
    dropped: u64,
    /// タイトルに出す統計 (前に出してからの数)
    t_title: Instant,
    frames_title: u64,
    busy_title: f64,
}

impl Tv {
    fn open(&mut self, el: &ActiveEventLoop) -> Res<View> {
        let attrs = Window::default_attributes().with_title("csrt_tv").with_inner_size(LogicalSize::new(960.0, 720.0));
        let window = Arc::new(el.create_window(attrs).map_err(|e| e.to_string())?);
        let mut found = None;
        for &b in Gpu::backend_order(&self.args.backend)? {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = b;
            let instance = wgpu::Instance::new(desc);
            let Ok(surface) = instance.create_surface(window.clone()) else { continue };
            if let Ok(a) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })) {
                found = Some((instance, surface, a));
                break;
            }
        }
        let (instance, surface, adapter) = found.ok_or("窓に描ける GPU のアダプタがありません")?;
        let gpu = Gpu::from_adapter(&adapter, false)?;
        let chain = Chain::load_with(gpu.clone(), &self.args.bundle)?;
        let ps = chain.pixel_size()?;
        let size = window.inner_size();
        let mut config =
            surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)).ok_or("窓の surface に合う設定がありません")?;
        let caps = surface.get_capabilities(&adapter);
        if let Some(f) = caps.formats.iter().find(|f| !f.is_srgb()) {
            config.format = *f;
        }
        config.present_mode =
            if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) { wgpu::PresentMode::Mailbox } else { wgpu::PresentMode::Fifo };
        config.desired_maximum_frame_latency = 1;
        surface.configure(&gpu.device, &config);
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("tv"), source: wgpu::ShaderSource::Wgsl(TV_WGSL.into()) });
        let pipe = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tv"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(config.format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let params = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tv.params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tv"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: chain.rgba.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
            ],
        });
        let l = listen(&self.args.listen)?;
        let (q, proxy, status) = (self.queue.clone(), self.proxy.clone(), self.status.clone());
        std::thread::spawn(move || serve(l, ps, q, proxy, status));
        window.request_redraw();
        let step = row_step(&chain);
        Ok(View { window, surface, _instance: instance, srgb: config.format.is_srgb(), config, chain, pipe, bind, params, step })
    }

    fn title(&mut self) {
        let Some(v) = &self.view else { return };
        let dt = self.t_title.elapsed().as_secs_f64();
        if dt < 1.0 {
            return;
        }
        let n = self.frames_title.max(1) as f64;
        v.window.set_title(&format!(
            "csrt_tv — {} — {:.1} フレーム/秒、処理 {:.2} ms、捨てた {}  ({})",
            self.status.lock().unwrap(),
            self.frames_title as f64 / dt,
            self.busy_title * 1e3 / n,
            self.dropped,
            v.chain.gpu.info
        ));
        (self.t_title, self.frames_title, self.busy_title) = (Instant::now(), 0, 0.0);
    }
}

impl ApplicationHandler<Wake> for Tv {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.view.is_some() {
            return;
        }
        match self.open(el) {
            Ok(v) => self.view = Some(v),
            Err(e) => {
                self.err = Some(e);
                el.exit();
            }
        }
    }

    fn user_event(&mut self, _el: &ActiveEventLoop, _: Wake) {
        let Some(v) = self.view.as_mut() else { return };
        let msgs: Vec<Msg> = self.queue.lock().unwrap().drain(..).collect();
        let n_frames = msgs.iter().filter(|m| matches!(m, Msg::Frame { .. })).count();
        let mut skip = n_frames.saturating_sub(MAX_BACKLOG);
        let t = Instant::now();
        let mut stepped = 0;
        for m in msgs {
            if skip > 0 && matches!(m, Msg::Frame { .. }) {
                skip -= 1;
                self.dropped += 1;
                continue;
            }
            match apply(&mut v.chain, m) {
                Ok(true) => stepped += 1,
                Ok(false) => {}
                Err(e) => eprintln!("csrt_tv: {e}"),
            }
        }
        if stepped > 0 {
            self.frames_title += stepped;
            self.busy_title += t.elapsed().as_secs_f64();
            v.window.request_redraw();
        }
        self.title();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(v) = self.view.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(sz) => {
                v.config.width = sz.width.max(1);
                v.config.height = sz.height.max(1);
                v.surface.configure(&v.chain.gpu.device, &v.config);
                v.window.request_redraw();
            }
            WindowEvent::RedrawRequested => v.render(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => match event.logical_key {
                Key::Named(NamedKey::F11) => {
                    let fs = if v.window.fullscreen().is_some() { None } else { Some(Fullscreen::Borderless(None)) };
                    v.window.set_fullscreen(fs);
                }
                Key::Named(NamedKey::Escape) if v.window.fullscreen().is_some() => v.window.set_fullscreen(None),
                _ => {}
            },
            _ => {}
        }
    }
}

fn run_window(args: Args) -> Res<()> {
    let el = EventLoop::<Wake>::with_user_event().build().map_err(|e| e.to_string())?;
    let mut tv = Tv {
        args,
        proxy: el.create_proxy(),
        queue: Queue::default(),
        status: Arc::new(Mutex::new("接続待ち".into())),
        view: None,
        err: None,
        dropped: 0,
        t_title: Instant::now(),
        frames_title: 0,
        busy_title: 0.0,
    };
    el.run_app(&mut tv).map_err(|e| e.to_string())?;
    tv.err.map_or(Ok(()), Err)
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let r = match args.headless.clone() {
        Some((n, out)) => headless(&args, n, &out),
        None => run_window(args),
    };
    if let Err(e) = r {
        eprintln!("csrt_tv: {e}");
        std::process::exit(1);
    }
}
