//! wgpu の初期化と、バッファ・パイプライン・1 フレーム分のコマンドの組み立て。
//!
//! 1 フレームの処理は「操作」(計算シェーダの起動、バッファのコピー) の並び (`Program`) にしておき、毎回コマンドバッファに
//! 書いて投入する (wgpu のコマンドバッファは使い回せない。書くのは数十個の起動なので CPU の負荷は小さい)。
//! 計測するときは起動ごとに計算パスを分けてタイムスタンプを取る。

use std::collections::HashMap;
use std::sync::Arc;

use wgpu::util::DeviceExt;

pub type Res<T> = Result<T, String>;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: String,
    pub timestamps: bool,
    /// シェーダの配列の範囲検査 (true は安全だが遅い。試験用)
    pub checked: bool,
}

impl Gpu {
    /// backend: "vulkan" | "dx12" | "metal" | "" (既定)。
    pub fn new(backend: &str, checked: bool) -> Res<Arc<Gpu>> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = match backend {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            "metal" => wgpu::Backends::METAL,
            "" => wgpu::Backends::PRIMARY,
            b => return Err(format!("不明なバックエンド {b}")),
        };
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("GPU のアダプタがありません: {e}"))?;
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
        Ok(Arc::new(Gpu {
            device,
            queue,
            info: format!("{} ({:?}, {:?})", ai.name, ai.backend, ai.device_type),
            timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
            checked,
        }))
    }

    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(4).next_multiple_of(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn upload<T: bytemuck::Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return self.storage(label, 4);
        }
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        })
    }

    pub fn write<T: bytemuck::Pod>(&self, buf: &wgpu::Buffer, offset_elems: u64, data: &[T]) {
        self.queue.write_buffer(buf, offset_elems * std::mem::size_of::<T>() as u64, bytemuck::cast_slice(data));
    }

    /// buf の [offset, offset + count) (要素単位) を CPU に読む (GPU の完了を待つ)。
    pub fn read<T: bytemuck::Pod>(&self, buf: &wgpu::Buffer, offset_elems: u64, count: usize) -> Res<Vec<T>> {
        let sz = std::mem::size_of::<T>() as u64;
        let bytes = count as u64 * sz;
        if bytes == 0 {
            return Ok(Vec::new());
        }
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

    pub fn wait(&self) -> Res<()> {
        self.device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map(|_| ())
            .map_err(|e| format!("poll: {e}"))
    }

    /// WGSL のソースから計算パイプラインを作る (配置はシェーダから自動で決める)。
    pub fn pipeline(&self, label: &str, src: &str) -> Res<wgpu::ComputePipeline> {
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
        Ok(p)
    }

    pub fn bind(&self, p: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let layout = p.get_bind_group_layout(0);
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries })
    }
}

fn numbered(src: &str) -> String {
    src.lines().enumerate().map(|(i, l)| format!("{:4} {l}\n", i + 1)).collect()
}

/// 1 フレームの処理の 1 つの操作。
pub enum Op {
    Dispatch { label: String, pipeline: wgpu::ComputePipeline, bind: wgpu::BindGroup, groups: [u32; 3] },
    /// 別々のバッファの間のコピー (バイト単位)
    Copy { src: wgpu::Buffer, src_off: u64, dst: wgpu::Buffer, dst_off: u64, bytes: u64 },
}

/// 操作の並び。`encode` で 1 つのコマンドバッファに書く。
#[derive(Default)]
pub struct Program {
    pub ops: Vec<Op>,
}

impl Program {
    pub fn dispatch(&mut self, gpu: &Gpu, label: &str, p: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer], groups: [u32; 3]) {
        assert!(groups.iter().all(|&g| (1..=65535).contains(&g)), "{label}: groups {groups:?}");
        let bind = gpu.bind(p, buffers);
        self.ops.push(Op::Dispatch { label: label.to_string(), pipeline: p.clone(), bind, groups });
    }

    pub fn copy(&mut self, src: &wgpu::Buffer, src_off: u64, dst: &wgpu::Buffer, dst_off: u64, bytes: u64) {
        assert!(src != dst, "同じバッファの中のコピーは copy カーネルで");
        if bytes > 0 {
            self.ops.push(Op::Copy { src: src.clone(), src_off, dst: dst.clone(), dst_off, bytes });
        }
    }

    pub fn append(&mut self, other: Program) {
        self.ops.extend(other.ops);
    }

    /// 起動を 1 つの計算パスにまとめて書く (コピーの前後でパスを分ける)。
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder) {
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
                        if let Op::Dispatch { pipeline, bind, groups, .. } = &self.ops[i] {
                            pass.set_pipeline(pipeline);
                            pass.set_bind_group(0, bind, &[]);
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

    pub fn run(&self, gpu: &Gpu) {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.encode(&mut enc);
        gpu.queue.submit([enc.finish()]);
    }
}

/// 起動ごとの GPU の時間を測る (起動ごとに計算パスを分け、前後にタイムスタンプを書く)。
pub struct Profiler {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    cap: u32,
}

impl Profiler {
    pub fn new(gpu: &Gpu, cap: u32) -> Res<Profiler> {
        if !gpu.timestamps {
            return Err("このアダプタはタイムスタンプに対応していません".into());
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
        Ok(Profiler { qs, resolve, cap })
    }

    /// プログラムを 1 回流し、(ラベル, µs) を返す (コピーは「copy」)。
    pub fn run(&self, gpu: &Gpu, prog: &Program) -> Res<Vec<(String, f64)>> {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        let mut labels = Vec::new();
        for op in &prog.ops {
            match op {
                Op::Copy { src, src_off, dst, dst_off, bytes } => {
                    enc.copy_buffer_to_buffer(src, *src_off, dst, *dst_off, *bytes);
                }
                Op::Dispatch { label, pipeline, bind, groups } => {
                    let q = labels.len() as u32;
                    if q >= self.cap {
                        return Err("起動が多すぎます".into());
                    }
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                            query_set: &self.qs,
                            beginning_of_pass_write_index: Some(2 * q),
                            end_of_pass_write_index: Some(2 * q + 1),
                        }),
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                    drop(pass);
                    labels.push(label.clone());
                }
            }
        }
        let nq = 2 * labels.len() as u32;
        if nq > 0 {
            enc.resolve_query_set(&self.qs, 0..nq, &self.resolve, 0);
        }
        gpu.queue.submit([enc.finish()]);
        let ts: Vec<u64> = gpu.read(&self.resolve, 0, nq as usize)?;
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
    map: HashMap<String, wgpu::ComputePipeline>,
}

impl Pipelines {
    pub fn get(&mut self, gpu: &Gpu, label: &str, src: &str) -> Res<wgpu::ComputePipeline> {
        if let Some(p) = self.map.get(src) {
            return Ok(p.clone());
        }
        let p = gpu.pipeline(label, src)?;
        self.map.insert(src.to_string(), p.clone());
        Ok(p)
    }
}
