//! 調整用の小さな計測: 出力段の F 群と同じ形の表 (253 × 61 セルの vec4、4 × 4 の 3 次 B スプライン) を、
//! ストレージバッファから読む (`array<vec4<f32>>`) か、テクスチャから読む (`textureLoad`、rgba32float) かで比べる。
//! Adreno ではバッファの読み出しが L1 に乗らず、テクスチャの読み出しはテクスチャのキャッシュを通る、とされる (PLAN §9)。
//!
//! 使い方: `texbench [--threads N] [--rows R] [--reps K] [--wg W]`。1 スレッド = R 行の漸化式 (行ごとに表の位置が前の行の
//! 結果で決まる)。表の位置は乱数 (rand) と 1 つのセルに固定 (pin) の 2 通り。

use std::time::Instant;

use wgpu::util::DeviceExt;

const N0: u32 = 253;
const N1: u32 = 61;

fn shader(tex: bool, pin: bool, rows: u32, wg: u32) -> String {
    let decl = if tex {
        "@group(0) @binding(0) var TABT: texture_2d<f32>;"
    } else {
        "@group(0) @binding(0) var<storage, read> TAB: array<vec4<f32>>;"
    };
    let ld = |r: &str, c: &str| {
        if tex {
            format!("textureLoad(TABT, vec2<i32>(i1 - 1 + {c}, i0 - 1 + {r}), 0)")
        } else {
            format!("TAB[u32((i0 - 1 + {r}) * N1S + i1 - 1 + {c})]")
        }
    };
    let mut rowsum = Vec::new();
    for (r, wr) in ["wa.x", "wa.y", "wa.z", "wa.w"].iter().enumerate() {
        let cols: Vec<String> =
            ["wb.x", "wb.y", "wb.z", "wb.w"].iter().enumerate().map(|(c, wc)| format!("{} * {wc}", ld(&r.to_string(), &c.to_string()))).collect();
        rowsum.push(format!("{wr} * ({})", cols.join(" + ")));
    }
    let (u0, u1) = if pin {
        ("100.5 + 0.1 * fract(x)", "30.5 + 0.1 * fract(y)")
    } else {
        ("1.0 + fract(x * 0.618 + f32(r) * 0.371) * f32(N0S - 4)", "1.0 + fract(y * 0.414 + f32(r) * 0.137) * f32(N1S - 4)")
    };
    format!(
        r#"{decl}
@group(0) @binding(1) var<storage, read_write> OUT: array<f32>;
const N0S: i32 = {N0};
const N1S: i32 = {N1};
fn bw(t: f32) -> vec4<f32> {{
  let t2 = t * t;
  let t3 = t2 * t;
  let u = 1.0 - t;
  return vec4<f32>(u * u * u / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0, (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0);
}}
@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
  var x = f32(gid.x) * 0.0007;
  var y = f32(gid.x % 97u) * 0.013;
  var s = vec4<f32>(0.0);
  for (var r = 0; r < {rows}; r = r + 1) {{
    let u0 = {u0};
    let u1 = {u1};
    let i0 = clamp(i32(floor(u0)), 1, N0S - 3);
    let i1 = clamp(i32(floor(u1)), 1, N1S - 3);
    let wa = bw(clamp(u0 - f32(i0), 0.0, 1.0));
    let wb = bw(clamp(u1 - f32(i1), 0.0, 1.0));
    let acc = {acc};
    s = s + acc;
    x = x + acc.x * 0.001 + 0.0123;
    y = y + acc.y * 0.001 + 0.0071;
  }}
  OUT[gid.x] = s.x + s.y + s.z + s.w;
}}
"#,
        acc = rowsum.join("\n      + "),
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |nm: &str, d: u32| args.iter().position(|a| a == nm).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (threads, rows, reps, wg) = (get("--threads", 17030), get("--rows", 32), get("--reps", 30), get("--wg", 64));
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("アダプタ");
    println!("{}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: None,
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        required_limits: adapter.limits(),
        experimental_features: Default::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: Default::default(),
    }))
    .expect("デバイス");
    let tab: Vec<f32> = (0..(N0 * N1 * 4) as u64).map(|i| ((i.wrapping_mul(2654435761) >> 7) % 1000) as f32 * 1e-3).collect();
    let tbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tab"),
        contents: bytemuck::cast_slice(&tab),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tex = device.create_texture_with_data(
        &queue,
        &wgpu::TextureDescriptor {
            label: Some("tabt"),
            size: wgpu::Extent3d { width: N1, height: N0, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&tab),
    );
    let view = tex.create_view(&Default::default());
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: 4 * threads as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let qs = device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let period = queue.get_timestamp_period() as f64;
    let mut variants = Vec::new();
    for (tex_v, pin) in [(false, false), (true, false), (false, true), (true, true)] {
        let src = shader(tex_v, pin, rows, wg);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let res0 = if tex_v { wgpu::BindingResource::TextureView(&view) } else { tbuf.as_entire_binding() };
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: res0 },
                wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
            ],
        });
        let name = format!("{}・{}", if tex_v { "テクスチャ" } else { "バッファ" }, if pin { "固定" } else { "乱数" });
        variants.push((name, p, bg, Vec::<f64>::new()));
    }
    let groups = threads.div_ceil(wg);
    let t_start = Instant::now();
    // 調速器がクロックを上げるように、4 通りを交互に続けて回す
    for rep in 0..reps + 5 {
        for v in variants.iter_mut() {
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &qs,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                });
                pass.set_pipeline(&v.1);
                pass.set_bind_group(0, &v.2, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            enc.resolve_query_set(&qs, 0..2, &resolve, 0);
            enc.copy_buffer_to_buffer(&resolve, 0, &rb, 0, 16);
            queue.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            rb.map_async(wgpu::MapMode::Read, .., move |r| {
                let _ = tx.send(r);
            });
            device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("poll");
            rx.recv().unwrap().unwrap();
            let ts: Vec<u64> = bytemuck::cast_slice::<u8, u64>(&rb.get_mapped_range(..).unwrap()).to_vec();
            rb.unmap();
            if rep >= 5 {
                v.3.push(ts[1].wrapping_sub(ts[0]) as f64 * period * 1e-3);
            }
        }
    }
    let clk = std::fs::read_to_string("/sys/class/kgsl/kgsl-3d0/gpuclk")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|hz| format!(" [GPU のクロック {:.0} MHz]", hz / 1e6))
        .unwrap_or_default();
    println!("スレッド {threads}、行 {rows}、ワークグループ {wg}、{:.1} s{clk}", t_start.elapsed().as_secs_f64());
    for v in variants.iter_mut() {
        v.3.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = v.3[v.3.len() / 2];
        println!("  {:16} 中央値 {med:8.1} µs (最小 {:8.1})", v.0, v.3[0]);
    }
}
