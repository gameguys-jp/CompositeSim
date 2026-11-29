//! wgpu の初期化と、バッファ・パイプライン・1 フレーム分のコマンドの組み立て。
//!
//! 1 フレームの処理は「操作」(計算シェーダの起動、バッファのコピー) の並び (`Program`) にしておく。
//! - Vulkan では、Vulkan を直接使う経路 (`vk.rs`) で操作の並びを 1 回だけコマンドバッファに記録し、毎回それを送る
//!   (wgpu の記録と送信は 1 起動 6〜8 µs、1 回 30〜120 µs かかる。PLAN §4.3)。環境変数 `CSRT_VK=0` で使わない。
//!   範囲検査つき (`checked`) と、窓に描くアプリ (`from_adapter`) も使わない。
//! - それ以外は、毎回 wgpu のコマンドバッファに書いて投入する (wgpu のコマンドバッファは使い回せない)。
//! 計測するときは起動ごとにタイムスタンプを取る。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use wgpu::util::DeviceExt;

use crate::vk::{Baked, Direct};

pub type Res<T> = Result<T, String>;

/// 送信 (完了を待つときに使う)
#[derive(Clone, Debug)]
pub enum Sub {
    Wgpu(wgpu::SubmissionIndex),
    /// Vulkan を直接使う経路の送信 (タイムライン・セマフォの値)
    Vk(u64),
}

/// 計算パイプライン
#[derive(Clone)]
pub enum Pipe {
    Wgpu(wgpu::ComputePipeline),
    Vk(Arc<crate::vk::Pipe>),
}

impl Pipe {
    pub fn vk(&self) -> Res<&Arc<crate::vk::Pipe>> {
        match self {
            Pipe::Vk(p) => Ok(p),
            Pipe::Wgpu(_) => Err("wgpu のパイプラインを Vulkan の経路で使おうとしました".into()),
        }
    }

    fn wgpu(&self) -> &wgpu::ComputePipeline {
        match self {
            Pipe::Wgpu(p) => p,
            Pipe::Vk(_) => panic!("Vulkan の経路のパイプラインを wgpu で使おうとしました"),
        }
    }
}

pub struct Gpu {
    /// Vulkan を直接使う経路 (None: wgpu で毎回記録して送る)
    pub vk: Option<Direct>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: String,
    pub timestamps: bool,
    /// シェーダの配列の範囲検査 (true は安全だが遅い。試験用)
    pub checked: bool,
    /// 表を引くカーネル (出力段の F 群) の表をテクスチャから読む。Adreno ではバッファの読み出しが L1 に乗らず、テクスチャが
    /// 1.9 倍速い (RTX 3090 Ti では 3 割遅い。PLAN §9)。既定は Qualcomm のアダプタだけ、環境変数 CSRT_TEX = 0 / 1 で変える
    pub tex_tables: bool,
    /// Adreno (Qualcomm) のアダプタか (カーネルの形の既定を選ぶ)
    pub adreno: bool,
}

/// 読むだけの表のテクスチャ (rgba32float、`Gpu::table_tex`)。シェーダはバッファの束縛の後ろの番号で `textureLoad` する。
#[derive(Clone)]
pub struct Tex {
    pub tex: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl Gpu {
    /// backend: "vulkan" | "dx12" | "metal" | "" (既定: Vulkan があれば Vulkan、なければ Metal / DX12)。
    /// DX12 は既定のシェーダコンパイラ (FXC) だと行列積のシェーダのコンパイルに十数分かかるので、既定では後回しにする
    /// (DX12 を使うときは dxcompiler.dll を PATH に置くと DXC になる)。
    /// Vulkan で checked でなければ、Vulkan を直接使う経路にする (`CSRT_VK=0` で使わない)。
    pub fn new(backend: &str, checked: bool) -> Res<Arc<Gpu>> {
        let mut found = None;
        for &b in Self::backend_order(backend)? {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = b;
            let instance = wgpu::Instance::new(desc);
            if let Ok(a) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })) {
                found = Some(a);
                break;
            }
        }
        let direct = !checked && std::env::var("CSRT_VK").map_or(true, |v| v != "0");
        Self::open(&found.ok_or("GPU のアダプタがありません")?, checked, direct)
    }

    /// バックエンドを探す順番 (`new` の backend と同じ指定)。窓に描くアプリが自分でインスタンスを作るときに使う。
    pub fn backend_order(backend: &str) -> Res<&'static [wgpu::Backends]> {
        Ok(match backend {
            "vulkan" => &[wgpu::Backends::VULKAN],
            "dx12" => &[wgpu::Backends::DX12],
            "metal" => &[wgpu::Backends::METAL],
            "" => &[wgpu::Backends::VULKAN, wgpu::Backends::PRIMARY],
            b => return Err(format!("不明なバックエンド {b}")),
        })
    }

    /// 選んだアダプタからデバイスを作る (窓に描くアプリは、窓の surface に合うアダプタを渡す)。wgpu で記録して送る。
    pub fn from_adapter(adapter: &wgpu::Adapter, checked: bool) -> Res<Arc<Gpu>> {
        Self::open(adapter, checked, false)
    }

    fn open(adapter: &wgpu::Adapter, checked: bool, direct: bool) -> Res<Arc<Gpu>> {
        let ai = adapter.get_info();
        let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("compositesim"),
            required_features: features,
            required_limits: limits,
            experimental_features: Default::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: Default::default(),
        }))
        .map_err(|e| format!("デバイスを作れません: {e}"))?;
        let vk = if direct { Direct::new(&device, &queue)? } else { None };
        let mut timestamps = features.contains(wgpu::Features::TIMESTAMP_QUERY);
        if let Some(d) = &vk {
            timestamps = d.timestamps();
        }
        let adreno = ai.vendor == 0x5143 || ai.name.contains("Adreno");
        let tex_tables = match std::env::var("CSRT_TEX").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => adreno,
        };
        Ok(Arc::new(Gpu {
            tex_tables,
            adreno,
            info: format!(
                "{} ({:?}, {:?}{})",
                ai.name,
                ai.backend,
                ai.device_type,
                if vk.is_some() { ", Vulkan 直接" } else { "" }
            ),
            vk,
            device,
            queue,
            timestamps,
            checked,
        }))
    }

    /// 計測用: 環境変数 CSRT_PAD = "ラベル=バイト数,…" なら、そのラベルのバッファの前に使わないバッファを確保する
    /// (GPU の時間はバッファの配置で揺れるので、カーネルの変更の効果を配置を変えた何通りかで比べる。PLAN §9)。
    fn pad_before(&self, label: &str) {
        let Ok(v) = std::env::var("CSRT_PAD") else { return };
        for (l, b) in v.split(',').filter_map(|it| it.split_once('=')) {
            if let (true, Ok(bytes)) = (l == label, b.parse::<u64>()) {
                // 確保したままにする (フレームの間ずっと配置を変えておく)
                std::mem::forget(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pad"),
                    size: bytes.max(4).next_multiple_of(4),
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
            }
        }
    }

    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.pad_before(label);
        // Vulkan を直接使う経路では wgpu の遅延の 0 初期化が効かないので、作るときに 0 を書く (map したまま作って閉じる)
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(4).next_multiple_of(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: self.vk.is_some(),
        });
        if let Some(d) = &self.vk {
            b.unmap();
            d.mark_dirty();
        }
        b
    }

    pub fn upload<T: bytemuck::Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return self.storage(label, 4);
        }
        self.pad_before(label);
        let b = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        if let Some(d) = &self.vk {
            d.mark_dirty();
        }
        b
    }

    /// 読むだけの表のテクスチャ (rgba32float、幅 width・高さ height のテクセル。data はテクセルの行の順に 4 語ずつ)。
    /// 作った後に wgpu で 1 回読む起動を送って待つ (書き込みを済ませ、Vulkan では配置を SHADER_READ_ONLY_OPTIMAL にする。
    /// Vulkan を直接使う経路の記述子はその配置で読む)。
    pub fn table_tex(&self, label: &str, width: u32, height: u32, data: &[f32]) -> Res<Tex> {
        if data.len() != 4 * (width * height) as usize {
            return Err(format!("{label}: テクスチャの大きさが合いません"));
        }
        self.table_tex_fmt(label, width, height, bytemuck::cast_slice(data), wgpu::TextureFormat::Rgba32Float, "f32")
    }

    /// `table_tex` の u32 版 (rgba32uint。シェーダは texture_2d<u32> で、ビットのまま読む)。
    pub fn table_tex_u32(&self, label: &str, width: u32, height: u32, data: &[u32]) -> Res<Tex> {
        if data.len() != 4 * (width * height) as usize {
            return Err(format!("{label}: テクスチャの大きさが合いません"));
        }
        self.table_tex_fmt(label, width, height, bytemuck::cast_slice(data), wgpu::TextureFormat::Rgba32Uint, "u32")
    }

    fn table_tex_fmt(&self, label: &str, width: u32, height: u32, data: &[u8], format: wgpu::TextureFormat, ty: &str) -> Res<Tex> {
        if width == 0 || height == 0 {
            return Err(format!("{label}: テクスチャの大きさが合いません"));
        }
        let lim = self.device.limits().max_texture_dimension_2d;
        if width > lim || height > lim {
            return Err(format!("{label}: テクスチャが大きすぎます ({width} × {height}、上限 {lim})"));
        }
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        // Vulkan を直接使う経路: 送ったものを済ませ、ロックを持ったまま wgpu で送る (`read` と同じ)
        let _quiet = match &self.vk {
            Some(d) => Some(d.quiesce()?),
            None => None,
        };
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16 * width), rows_per_image: Some(height) },
            size,
        );
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tex-prime"),
            source: wgpu::ShaderSource::Wgsl(
                format!("@group(0) @binding(0) var T: texture_2d<{ty}>;\n@group(0) @binding(1) var<storage, read_write> O: array<{ty}>;\n@compute @workgroup_size(1)\nfn main() {{ O[0] = textureLoad(T, vec2<i32>(0, 0), 0).x; }}\n").into(),
            ),
        });
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tex-prime"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let dummy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tex-prime"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: dummy.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&p);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit([enc.finish()]);
        self.device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map_err(|e| format!("poll: {e}"))?;
        Ok(Tex { tex, view })
    }

    /// buf に書く (次の送信の前に効く)。
    pub fn write<T: bytemuck::Pod>(&self, buf: &wgpu::Buffer, offset_elems: u64, data: &[T]) {
        let off = offset_elems * std::mem::size_of::<T>() as u64;
        match &self.vk {
            Some(d) => d.write(buf, off, bytemuck::cast_slice(data)),
            None => self.queue.write_buffer(buf, off, bytemuck::cast_slice(data)),
        }
    }

    /// buf の [offset, offset + count) (要素単位) を CPU に読む (GPU の完了を待つ)。
    pub fn read<T: bytemuck::Pod>(&self, buf: &wgpu::Buffer, offset_elems: u64, count: usize) -> Res<Vec<T>> {
        let sz = std::mem::size_of::<T>() as u64;
        let bytes = count as u64 * sz;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        // Vulkan を直接使う経路: 送ったものを済ませ、ロックを持ったまま wgpu で読む
        let _quiet = match &self.vk {
            Some(d) => Some(d.quiesce()?),
            None => None,
        };
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: bytes.next_multiple_of(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, offset_elems * sz, &staging, 0, bytes);
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map_err(|e| format!("poll: {e}"))?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))?;
        let view = staging.get_mapped_range(..).map_err(|e| format!("{e:?}"))?;
        let out = bytemuck::cast_slice::<u8, T>(&view[..bytes as usize]).to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    /// CPU に読み戻す用のバッファ (MAP_READ)。`Program::copy` で書き、`map_wait` で待って `get_mapped_range` で読み、
    /// `Gpu::unmap` で閉じる。Vulkan を直接使う経路では作ったときから map したまま (GPU のコピーはそのまま書く)。
    pub fn readback(&self, label: &str, bytes: u64) -> Res<wgpu::Buffer> {
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(4).next_multiple_of(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if self.vk.is_some() {
            let (tx, rx) = std::sync::mpsc::channel();
            b.map_async(wgpu::MapMode::Read, .., move |r| {
                let _ = tx.send(r);
            });
            self.device
                .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
                .map_err(|e| format!("poll: {e}"))?;
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))?;
        }
        Ok(b)
    }

    /// 読み戻し用のバッファを閉じる (Vulkan を直接使う経路では map したままにする)。
    pub fn unmap(&self, buf: &wgpu::Buffer) {
        if self.vk.is_none() {
            buf.unmap();
        }
    }

    /// 読み戻し用のバッファ buf を写像する。待つのは送信 sub (None: すべて) の完了。読んだら `Gpu::unmap` で閉じる。
    pub fn map_wait_sub(&self, buf: &wgpu::Buffer, sub: Option<&Sub>) -> Res<()> {
        if let Some(d) = &self.vk {
            return match sub {
                Some(Sub::Vk(v)) => d.wait(*v),
                _ => d.wait_all(),
            };
        }
        let (tx, rx) = std::sync::mpsc::channel();
        buf.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        let submission_index = match sub {
            Some(Sub::Wgpu(i)) => Some(i.clone()),
            _ => None,
        };
        self.device.poll(wgpu::PollType::Wait { submission_index, timeout: None }).map_err(|e| format!("poll: {e}"))?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))
    }

    /// 読み戻し用のバッファ (複数可) を写像する。待つのは送信 sub (None: すべて) の完了。読んだら `Gpu::unmap` で閉じる。
    pub fn map_wait(&self, bufs: &[&wgpu::Buffer], sub: Option<&Sub>) -> Res<()> {
        if let Some(d) = &self.vk {
            return match sub {
                Some(Sub::Vk(v)) => d.wait(*v),
                _ => d.wait_all(),
            };
        }
        let (tx, rx) = std::sync::mpsc::channel();
        for buf in bufs {
            let tx = tx.clone();
            buf.map_async(wgpu::MapMode::Read, .., move |r| {
                let _ = tx.send(r);
            });
        }
        match sub {
            Some(s) => self.wait_sub(s)?,
            None => self.wait()?,
        }
        for _ in 0..bufs.len() {
            rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map: {e}"))?;
        }
        Ok(())
    }

    /// 送信 sub の完了を待つ (後から送ったものは待たない)。
    pub fn wait_sub(&self, sub: &Sub) -> Res<()> {
        match (sub, &self.vk) {
            (Sub::Vk(v), Some(d)) => d.wait(*v),
            (Sub::Wgpu(i), None) => self
                .device
                .poll(wgpu::PollType::Wait { submission_index: Some(i.clone()), timeout: None })
                .map(|_| ())
                .map_err(|e| format!("poll: {e}")),
            _ => self.wait(),
        }
    }

    pub fn wait(&self) -> Res<()> {
        if let Some(d) = &self.vk {
            d.wait_all()?;
        }
        self.device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map(|_| ())
            .map_err(|e| format!("poll: {e}"))
    }

    /// WGSL のソースから計算パイプラインを作る (配置はシェーダから自動で決める)。
    pub fn pipeline(&self, label: &str, src: &str) -> Res<Pipe> {
        if let Some(d) = &self.vk {
            return Ok(Pipe::Vk(d.pipeline(label, src)?));
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let desc = wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) };
        let module = if self.checked {
            self.device.create_shader_module(desc)
        } else {
            // 自前のシェーダなので範囲検査を外す (配列の添字はシェーダの側で範囲内にしてある)
            unsafe { self.device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
        };
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("シェーダ {label}: {e}\n---- source ----\n{}", numbered(src)));
        }
        Ok(Pipe::Wgpu(p))
    }

    /// buffers を束縛 0.. に、textures をその後ろの番号に。
    pub fn bind(&self, p: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer], textures: &[&Tex]) -> wgpu::BindGroup {
        let layout = p.get_bind_group_layout(0);
        let nb = buffers.len();
        let mut entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        entries.extend(
            textures
                .iter()
                .enumerate()
                .map(|(i, t)| wgpu::BindGroupEntry { binding: (nb + i) as u32, resource: wgpu::BindingResource::TextureView(&t.view) }),
        );
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries })
    }
}

fn numbered(src: &str) -> String {
    src.lines().enumerate().map(|(i, l)| format!("{:4} {l}\n", i + 1)).collect()
}

/// 1 フレームの処理の 1 つの操作。
pub enum Op {
    /// buffers[i] を束縛 i に、textures[j] を束縛 buffers.len() + j に (bind は wgpu のときだけ)
    Dispatch { label: String, pipe: Pipe, buffers: Vec<wgpu::Buffer>, textures: Vec<Tex>, bind: Option<wgpu::BindGroup>, groups: [u32; 3] },
    /// 別々のバッファの間のコピー (バイト単位)
    Copy { src: wgpu::Buffer, src_off: u64, dst: wgpu::Buffer, dst_off: u64, bytes: u64 },
}

/// 後回しにするコピー (u32 の語単位)。フレームの終わりに履歴を前へ写すもの。
pub struct Deferred {
    pub src: wgpu::Buffer,
    pub src_off: u32,
    pub dst: wgpu::Buffer,
    pub dst_off: u32,
    pub count: u32,
}

/// 操作の並び。`run` で送る (wgpu は毎回 1 つのコマンドバッファに書く。Vulkan を直接使う経路は最初の 1 回だけ記録する)。
/// 履歴のコピーは `defer` でためておき、`finish` で最後に 1 本のカーネルにまとめる (読むものが全部済んだ後に写す)。
/// 操作は `dispatch`・`copy`・`append` で足す (記録したコマンドバッファを捨てる)。
#[derive(Default)]
pub struct Program {
    pub ops: Vec<Op>,
    pub deferred: Vec<Deferred>,
    baked: Mutex<Option<Arc<Baked>>>,
}

impl Program {
    fn changed(&mut self) {
        *self.baked.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn dispatch(&mut self, gpu: &Gpu, label: &str, p: &Pipe, buffers: &[&wgpu::Buffer], groups: [u32; 3]) {
        self.dispatch_tex(gpu, label, p, buffers, &[], groups);
    }

    /// テクスチャも束縛する起動 (テクスチャの束縛の番号はバッファの後ろ)。
    pub fn dispatch_tex(&mut self, gpu: &Gpu, label: &str, p: &Pipe, buffers: &[&wgpu::Buffer], textures: &[&Tex], groups: [u32; 3]) {
        assert!(groups.iter().all(|&g| (1..=65535).contains(&g)), "{label}: groups {groups:?}");
        let bind = match p {
            Pipe::Wgpu(w) => Some(gpu.bind(w, buffers, textures)),
            Pipe::Vk(_) => None,
        };
        let buffers = buffers.iter().map(|b| (*b).clone()).collect();
        let textures = textures.iter().map(|t| (*t).clone()).collect();
        self.ops.push(Op::Dispatch { label: label.to_string(), pipe: p.clone(), buffers, textures, bind, groups });
        self.changed();
    }

    pub fn copy(&mut self, src: &wgpu::Buffer, src_off: u64, dst: &wgpu::Buffer, dst_off: u64, bytes: u64) {
        assert!(src != dst, "同じバッファの中のコピーは copy カーネルで");
        if bytes > 0 {
            self.ops.push(Op::Copy { src: src.clone(), src_off, dst: dst.clone(), dst_off, bytes });
            self.changed();
        }
    }

    pub fn append(&mut self, other: Program) {
        self.ops.extend(other.ops);
        self.deferred.extend(other.deferred);
        self.changed();
    }

    /// Vulkan を直接使う経路で記録したコマンドバッファ (最初の 1 回だけ記録する)
    fn baked(&self, d: &Direct) -> Res<Arc<Baked>> {
        assert!(self.deferred.is_empty(), "Program::finish を呼んでいません");
        let mut g = self.baked.lock().map_err(|_| "記録したプログラムが壊れています")?;
        if let Some(b) = &*g {
            return Ok(b.clone());
        }
        let b = Arc::new(d.bake(&self.ops)?);
        *g = Some(b.clone());
        Ok(b)
    }

    /// 最後に写す (src と dst の範囲は重ならないこと。同じバッファでもよい)。
    pub fn defer(&mut self, src: &wgpu::Buffer, src_off: u32, dst: &wgpu::Buffer, dst_off: u32, count: u32) {
        if count > 0 {
            self.deferred.push(Deferred { src: src.clone(), src_off, dst: dst.clone(), dst_off, count });
        }
    }

    /// ためたコピーを 1 本のカーネルにして最後に足す。
    pub fn finish(&mut self, gpu: &Gpu, pipes: &mut Pipelines) -> Res<()> {
        if self.deferred.is_empty() {
            return Ok(());
        }
        let d = std::mem::take(&mut self.deferred);
        let mut bufs: Vec<wgpu::Buffer> = Vec::new();
        let mut idx = |b: &wgpu::Buffer| match bufs.iter().position(|x| x == b) {
            Some(i) => i,
            None => {
                bufs.push(b.clone());
                bufs.len() - 1
            }
        };
        let mut body = String::new();
        let mut start = 0u32;
        for (q, c) in d.iter().enumerate() {
            let (si, di) = (idx(&c.src), idx(&c.dst));
            let end = start + c.count;
            body += &format!(
                "  {}if (g < {end}u) {{ X{di}[{}u + (g - {start}u)] = X{si}[{}u + (g - {start}u)]; }}\n",
                if q > 0 { "else " } else { "" },
                c.dst_off,
                c.src_off
            );
            start = end;
        }
        let mut src = String::new();
        for i in 0..bufs.len() {
            src += &format!("@group(0) @binding({i}) var<storage, read_write> X{i}: array<u32>;\n");
        }
        src += &format!(
            "@compute @workgroup_size(256)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n  let g = gid.x;\n  if (g >= {start}u) {{ return; }}\n{body}}}\n"
        );
        let p = pipes.get(gpu, "history", &src)?;
        let refs: Vec<&wgpu::Buffer> = bufs.iter().collect();
        self.dispatch(gpu, "history", &p, &refs, [start.div_ceil(256), 1, 1]);
        Ok(())
    }

    /// 起動を 1 つの計算パスにまとめて書く (コピーの前後でパスを分ける)。
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder) {
        assert!(self.deferred.is_empty(), "Program::finish を呼んでいません");
        let mut i = 0;
        while i < self.ops.len() {
            match &self.ops[i] {
                Op::Copy { src, src_off, dst, dst_off, bytes } => {
                    enc.copy_buffer_to_buffer(src, *src_off, dst, *dst_off, *bytes);
                    i += 1;
                }
                Op::Dispatch { .. } => {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    while i < self.ops.len() {
                        if let Op::Dispatch { pipe, bind, groups, .. } = &self.ops[i] {
                            pass.set_pipeline(pipe.wgpu());
                            pass.set_bind_group(0, bind.as_ref(), &[]);
                            pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                            i += 1;
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    /// 送る (前に書いたもの (`Gpu::write`) は、この送信の前に効く)。
    pub fn run(&self, gpu: &Gpu) -> Res<Sub> {
        if let Some(d) = &gpu.vk {
            let b = self.baked(d)?;
            return Ok(Sub::Vk(d.submit(&b)?));
        }
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.encode(&mut enc);
        Ok(Sub::Wgpu(gpu.queue.submit([enc.finish()])))
    }
}

/// 起動ごとの GPU の時間を測る (wgpu: 起動ごとに計算パスを分け、前後にタイムスタンプを書く。
/// Vulkan を直接使う経路: 起動ごとに前にバリアを置き、前後にタイムスタンプを書く)。
pub struct Profiler {
    /// wgpu のとき
    wg: Option<(wgpu::QuerySet, wgpu::Buffer)>,
    cap: u32,
}

impl Profiler {
    pub fn new(gpu: &Gpu, cap: u32) -> Res<Profiler> {
        if !gpu.timestamps {
            return Err("このアダプタはタイムスタンプに対応していません".into());
        }
        if gpu.vk.is_some() {
            return Ok(Profiler { wg: None, cap });
        }
        let qs = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * cap,
        });
        let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ts-resolve"),
            size: 16 * cap as u64,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Ok(Profiler { wg: Some((qs, resolve)), cap })
    }

    /// プログラムを 1 回流し、(ラベル, µs) を返す (起動ごと。完了を待つ)。
    pub fn run(&self, gpu: &Gpu, prog: &Program) -> Res<Vec<(String, f64)>> {
        let (qs, resolve) = match (&gpu.vk, &self.wg) {
            (Some(d), _) => return d.profile(&*prog.baked(d)?),
            (None, Some((q, r))) => (q, r),
            (None, None) => return Err("計測の準備が違います".into()),
        };
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let mut labels = Vec::new();
        for op in &prog.ops {
            match op {
                Op::Copy { src, src_off, dst, dst_off, bytes } => {
                    enc.copy_buffer_to_buffer(src, *src_off, dst, *dst_off, *bytes);
                }
                Op::Dispatch { label, pipe, bind, groups, .. } => {
                    let q = labels.len() as u32;
                    if q >= self.cap {
                        return Err("起動が多すぎます".into());
                    }
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                            query_set: qs,
                            beginning_of_pass_write_index: Some(2 * q),
                            end_of_pass_write_index: Some(2 * q + 1),
                        }),
                    });
                    pass.set_pipeline(pipe.wgpu());
                    pass.set_bind_group(0, bind.as_ref(), &[]);
                    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                    drop(pass);
                    labels.push(label.clone());
                }
            }
        }
        let nq = 2 * labels.len() as u32;
        if nq > 0 {
            enc.resolve_query_set(qs, 0..nq, resolve, 0);
        }
        gpu.queue.submit([enc.finish()]);
        let ts: Vec<u64> = gpu.read(resolve, 0, nq as usize)?;
        let period = gpu.queue.get_timestamp_period() as f64;
        Ok(labels
            .into_iter()
            .enumerate()
            .map(|(i, l)| (l, (ts[2 * i + 1].wrapping_sub(ts[2 * i])) as f64 * period * 1e-3))
            .collect())
    }
}

/// パイプラインをソースの文字列ごとに 1 回だけ作る。
#[derive(Default)]
pub struct Pipelines {
    map: HashMap<String, Pipe>,
}

impl Pipelines {
    pub fn get(&mut self, gpu: &Gpu, label: &str, src: &str) -> Res<Pipe> {
        if let Some(p) = self.map.get(src) {
            return Ok(p.clone());
        }
        // 調整用: 環境変数 CSRT_DUMP_WGSL = ディレクトリ なら、作るシェーダを {ラベル}.wgsl として書き出す
        if let Ok(dir) = std::env::var("CSRT_DUMP_WGSL") {
            let nm: String = label.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '_' }).collect();
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{nm}_{}.wgsl", self.map.len())), src);
        }
        let p = gpu.pipeline(label, src)?;
        self.map.insert(src.to_string(), p.clone());
        Ok(p)
    }
}
