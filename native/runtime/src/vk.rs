//! Vulkan を直接使う経路 (wgpu の記録と送信を通さない。PLAN §4.3)。
//!
//! wgpu にはコンピュートのコマンドバッファを使い回す手段がなく、毎フレームの記録と送信 (検証と状態の追跡) が CPU で
//! 0.4 ms ほどかかる。ここでは wgpu が作ったデバイス・キュー・バッファの生のハンドルを借りて、
//! - シェーダは wgpu と同じ設定の naga で SPIR-V にし (同じ SPIR-V になる)、パイプラインと記述子セットを自前で作る。
//! - `Program` の操作の並びを 1 本のコマンドバッファに 1 回だけ記録し (`Baked`)、毎フレームそれを送り直す。
//! - 毎フレームの書き込み (`Gpu::write`) は、map したままのステージングに写し、次の送信の前のコマンドバッファでコピーする
//!   (wgpu の write_buffer と同じ順番の意味: 書いた後の最初の送信の前に効く)。ステージングは送信ごとの区画 (`SLOTS` 個を
//!   順に) に分け、区画の中は書いた順に詰める。毎フレームの書き込みの並びは同じなので、区画とコピーの並びが同じなら
//!   コピーのコマンドバッファも前に記録したものを使い回す (記録し直しとリセットは 1 回 30 µs ほどかかる)。
//! - 読み戻し用のバッファ (MAP_READ) は作ったときに map したままにして、送信の完了 (タイムライン・セマフォ) を待って読む。
//!
//! 同期: 記録したコマンドバッファの先頭と最後に全体のメモリバリアを置く (前後の送信 (wgpu のものも) との順序と
//! 可視性)。中では、前のバリアの後に書いたバッファを読む・書く、または読んだバッファを書く起動の前にだけバリアを置く
//! (wgpu がバッファの状態の追跡で置くのと同じ所)。
//! wgpu の送信 (`Gpu::read`、作成時の初期値の書き込み) は、こちらの送信と同じキューに、こちらのロックを持って出す。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk;
use wgpu::naga;

use crate::gpu::{Op, Res, Tex};

type HalVk = wgpu::hal::api::Vulkan;

/// ステージングの大きさと区画の数 (区画の半分を超える書き込みは、その書き込みだけのバッファを作る)
const STAGING: u64 = 8 << 20;
const SLOTS: usize = 4;
const SLOT: u64 = STAGING / SLOTS as u64;
/// 区画ごとに覚えておく、書き込みのコピーのコマンドバッファの数
const CACHE: usize = 8;

fn vkerr(what: &str) -> impl Fn(vk::Result) -> String + '_ {
    move |e| format!("Vulkan {what}: {e:?}")
}

/// wgpu のバッファの VkBuffer
pub fn raw_buffer(b: &wgpu::Buffer) -> Res<vk::Buffer> {
    unsafe { b.as_hal::<HalVk>() }.map(|h| unsafe { h.raw_handle() }).ok_or_else(|| "Vulkan のバッファではありません".into())
}

/// デバイス (wgpu の Device の複製を持って、こちらの物を壊すまでデバイスを生かしておく) と送信のセマフォ。
/// 記録したプログラムとパイプラインも持つので、`Direct` (と `Gpu`) より後まで残ることがある。
struct Shared {
    dev: ash::Device,
    sem: vk::Semaphore,
    /// 済んだとわかっている送信 (待つ前にこれを見る。済んだ送信を待つ呼び出しも 10 µs ほどかかる)
    done: AtomicU64,
    _keep: wgpu::Device,
}

impl Drop for Shared {
    fn drop(&mut self) {
        unsafe { self.dev.destroy_semaphore(self.sem, None) };
    }
}

impl Shared {
    fn wait(&self, value: u64) -> Res<()> {
        if value <= self.done.load(Ordering::Acquire) {
            return Ok(());
        }
        let (s, v) = ([self.sem], [value]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v);
        unsafe { self.dev.wait_semaphores(&info, u64::MAX) }.map_err(vkerr("wait_semaphores"))?;
        self.done.fetch_max(value, Ordering::AcqRel);
        Ok(())
    }

    fn barrier(&self, cb: vk::CommandBuffer, src: (vk::PipelineStageFlags, vk::AccessFlags), dst: (vk::PipelineStageFlags, vk::AccessFlags)) {
        let mb = [vk::MemoryBarrier::default().src_access_mask(src.1).dst_access_mask(dst.1)];
        unsafe { self.dev.cmd_pipeline_barrier(cb, src.0, dst.0, vk::DependencyFlags::empty(), &mb, &[], &[]) };
    }
}

const CT: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
    vk::PipelineStageFlags::COMPUTE_SHADER.as_raw() | vk::PipelineStageFlags::TRANSFER.as_raw(),
);
const CT_W: vk::AccessFlags =
    vk::AccessFlags::from_raw(vk::AccessFlags::SHADER_WRITE.as_raw() | vk::AccessFlags::TRANSFER_WRITE.as_raw());
const CT_RW: vk::AccessFlags = vk::AccessFlags::from_raw(
    vk::AccessFlags::SHADER_READ.as_raw()
        | vk::AccessFlags::SHADER_WRITE.as_raw()
        | vk::AccessFlags::TRANSFER_READ.as_raw()
        | vk::AccessFlags::TRANSFER_WRITE.as_raw(),
);
/// 前の送信 (wgpu のものも) の後に
const LEAD: ((vk::PipelineStageFlags, vk::AccessFlags), (vk::PipelineStageFlags, vk::AccessFlags)) =
    ((vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_WRITE), (CT, CT_RW));
/// 後の送信と、ホストの読み出しの前に
const TRAIL: ((vk::PipelineStageFlags, vk::AccessFlags), (vk::PipelineStageFlags, vk::AccessFlags)) = (
    (CT, CT_W),
    (
        vk::PipelineStageFlags::from_raw(vk::PipelineStageFlags::ALL_COMMANDS.as_raw() | vk::PipelineStageFlags::HOST.as_raw()),
        vk::AccessFlags::from_raw(
            vk::AccessFlags::MEMORY_READ.as_raw() | vk::AccessFlags::MEMORY_WRITE.as_raw() | vk::AccessFlags::HOST_READ.as_raw(),
        ),
    ),
);

/// 計算パイプライン (配置はシェーダが使う束縛だけ。wgpu の自動の配置と同じ)
pub struct Pipe {
    sh: Arc<Shared>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    dsl: vk::DescriptorSetLayout,
    /// 使う束縛: (WGSL の番号, 種類, 書くか)。Vulkan の番号は並びの位置
    binds: Vec<(u32, vk::DescriptorType, bool)>,
}

impl Drop for Pipe {
    fn drop(&mut self) {
        unsafe {
            self.sh.dev.destroy_pipeline(self.pipeline, None);
            self.sh.dev.destroy_pipeline_layout(self.layout, None);
            self.sh.dev.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

enum Step {
    Dispatch { label: String, pipe: Arc<Pipe>, set: vk::DescriptorSet, groups: [u32; 3], reads: Vec<vk::Buffer>, writes: Vec<vk::Buffer> },
    Copy { src: vk::Buffer, dst: vk::Buffer, region: vk::BufferCopy },
}

/// 記録しておいたプログラム (コマンドバッファ、記述子セット、使うバッファの複製)
pub struct Baked {
    sh: Arc<Shared>,
    cmd_pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    desc_pool: vk::DescriptorPool,
    steps: Vec<Step>,
    _keep: Vec<wgpu::Buffer>,
    _keep_tex: Vec<Tex>,
    /// これを最後に送った送信 (壊す前に待つ)
    last: AtomicU64,
}

impl Drop for Baked {
    fn drop(&mut self) {
        let _ = self.sh.wait(self.last.load(Ordering::Acquire));
        unsafe {
            self.sh.dev.destroy_command_pool(self.cmd_pool, None);
            self.sh.dev.destroy_descriptor_pool(self.desc_pool, None);
        }
    }
}

/// steps をコマンドバッファに書く。ts があれば起動ごとに前後のタイムスタンプ (起動の前には必ずバリア)。
/// ts: タイムスタンプ。serial なら起動ごとにバリアを入れて 1 つずつ測る (2 つずつ)。serial でなければ本番と同じバリアで、
/// 最初の起動の前と最後の起動の後の 2 つだけ (どちらも BOTTOM_OF_PIPE: 前の仕事がすべて終わった時刻)。
fn record(sh: &Shared, cb: vk::CommandBuffer, steps: &[Step], ts: Option<vk::QueryPool>, serial: bool) -> Res<()> {
    let dev = &sh.dev;
    unsafe { dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()) }.map_err(vkerr("begin"))?;
    sh.barrier(cb, LEAD.0, LEAD.1);
    let nd = steps.iter().filter(|s| matches!(s, Step::Dispatch { .. })).count() as u32;
    if let Some(q) = ts {
        unsafe { dev.cmd_reset_query_pool(cb, q, 0, 2 * nd.max(1)) };
        if !serial {
            unsafe { dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, q, 0) };
        }
    }
    let ts_each = if serial { ts } else { None };
    let (mut written, mut read) = (HashSet::new(), HashSet::new());
    let mut cur = vk::Pipeline::null();
    let mut qi = 0u32;
    for s in steps {
        let (r, w): (&[vk::Buffer], &[vk::Buffer]) = match s {
            Step::Dispatch { reads, writes, .. } => (reads, writes),
            Step::Copy { src, dst, .. } => (std::slice::from_ref(src), std::slice::from_ref(dst)),
        };
        let hazard = r.iter().chain(w).any(|b| written.contains(b)) || w.iter().any(|b| read.contains(b));
        if hazard || (serial && ts.is_some() && matches!(s, Step::Dispatch { .. })) {
            sh.barrier(cb, (CT, CT_W), (CT, CT_RW));
            written.clear();
            read.clear();
        }
        read.extend(r.iter().copied());
        written.extend(w.iter().copied());
        match s {
            Step::Dispatch { pipe, set, groups, .. } => unsafe {
                if pipe.pipeline != cur {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    cur = pipe.pipeline;
                }
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[*set], &[]);
                if let Some(q) = ts_each {
                    dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, q, 2 * qi);
                }
                dev.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
                if let Some(q) = ts_each {
                    dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, q, 2 * qi + 1);
                    qi += 1;
                }
            },
            Step::Copy { src, dst, region } => unsafe { dev.cmd_copy_buffer(cb, *src, *dst, std::slice::from_ref(region)) },
        }
    }
    if let (Some(q), false) = (ts, serial) {
        unsafe { dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, q, 1) };
    }
    sh.barrier(cb, TRAIL.0, TRAIL.1);
    unsafe { dev.end_command_buffer(cb) }.map_err(vkerr("end"))
}

struct Ptr(*mut u8);
// map したままのステージングの先頭 (ロックの中でだけ触る)
unsafe impl Send for Ptr {}

/// まだ送っていない書き込み (ステージングの [src_off, +bytes) → dst)
struct Pend {
    src: vk::Buffer,
    src_off: u64,
    dst: vk::Buffer,
    dst_off: u64,
    bytes: u64,
}

/// 区画ごとに記録しておいた書き込みのコピー: (コピーの並び [src_off, dst, dst_off, bytes], コマンドバッファ, 書き先)
type CachedCopies = Vec<(Vec<[u64; 4]>, vk::CommandBuffer, Vec<wgpu::Buffer>)>;

pub struct State {
    pool: vk::CommandPool,
    /// 最後に送った送信の値 (タイムライン・セマフォ)
    value: u64,
    /// map したままのステージング (生かしておくだけ)
    _staging: wgpu::Buffer,
    raw_staging: vk::Buffer,
    ptr: Ptr,
    /// 今の区画と、その中の次の書き込みの位置
    slot: usize,
    head: u64,
    /// 区画ごとの最後の送信
    slot_used: [u64; SLOTS],
    cache: Vec<CachedCopies>,
    pending: Vec<Pend>,
    /// その書き込みだけのステージングを使う書き込みがある (このときはコピーを 1 回だけ記録する)
    big: bool,
    /// まだ送っていない書き込みの書き先 (と、その書き込みだけのステージング)
    pend_keep: Vec<wgpu::Buffer>,
    /// 1 回だけ記録したコマンドバッファ (送信が済んだら解放する)
    once: VecDeque<(u64, vk::CommandBuffer)>,
    /// 送信が済むまで生かしておくバッファ
    keep: VecDeque<(u64, Vec<wgpu::Buffer>)>,
    /// 書き込みで起きたエラー (次の送信で返す)
    error: Option<String>,
}

pub struct Direct {
    sh: Arc<Shared>,
    queue: vk::Queue,
    /// キューの族 (wgpu のキュー)
    qfi: u32,
    wgpu_queue: wgpu::Queue,
    opts: naga::back::spv::Options<'static>,
    /// タイムスタンプの 1 刻み (ns) と有効なビット数 (0: 使えない)
    ts_period: f64,
    ts_bits: u32,
    /// wgpu に送っていない書き込みがある (バッファを初期値つきで作った)。次の送信の前に wgpu の空の送信で流す
    dirty: AtomicBool,
    st: Mutex<State>,
    pipes: Mutex<HashMap<String, Arc<Pipe>>>,
}

impl Drop for Direct {
    fn drop(&mut self) {
        if let Ok(st) = self.st.get_mut() {
            let _ = self.sh.wait(st.value);
            unsafe { self.sh.dev.destroy_command_pool(st.pool, None) };
        }
        self.pipes.get_mut().map(|m| m.clear()).ok();
    }
}

impl Direct {
    /// wgpu のデバイスが Vulkan で、タイムライン・セマフォが使えるときだけ。
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Res<Option<Direct>> {
        let Some(hd) = (unsafe { device.as_hal::<HalVk>() }) else { return Ok(None) };
        let inst = hd.shared_instance().raw_instance();
        let pd = hd.raw_physical_device();
        let props = unsafe { inst.get_physical_device_properties(pd) };
        let api = props.api_version;
        let exts = hd.enabled_device_extensions();
        let has = |n: &std::ffi::CStr| exts.contains(&n);
        let (timeline, zero_init) = {
            let mut tl = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
            let mut zi = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default();
            let tl_ok = api >= vk::API_VERSION_1_2 || has(ash::khr::timeline_semaphore::NAME);
            let zi_ok = api >= vk::API_VERSION_1_3 || has(ash::khr::zero_initialize_workgroup_memory::NAME);
            let mut f2 = vk::PhysicalDeviceFeatures2::default();
            if tl_ok {
                f2 = f2.push_next(&mut tl);
            }
            if zi_ok {
                f2 = f2.push_next(&mut zi);
            }
            unsafe { inst.get_physical_device_features2(pd, &mut f2) };
            (tl_ok && tl.timeline_semaphore == vk::TRUE, zi_ok && zi.shader_zero_initialize_workgroup_memory == vk::TRUE)
        };
        if !timeline {
            return Ok(None);
        }
        let qfi = hd.queue_family_index();
        let qprops = unsafe { inst.get_physical_device_queue_family_properties(pd) };
        let ts_bits = qprops.get(qfi as usize).map_or(0, |q| q.timestamp_valid_bits);
        let dev = hd.raw_device().clone();
        let raw_queue = hd.raw_queue();
        drop(hd);

        // wgpu-hal (vulkan/adapter.rs の naga_options、device.rs の compile_stage) と同じ設定。
        // シェーダは範囲検査なし (`create_shader_module_trusted(…, unchecked)`) で作っているので、検査は全部外す。
        use naga::back::spv;
        let mut caps = vec![
            spv::Capability::Shader,
            spv::Capability::Matrix,
            spv::Capability::Sampled1D,
            spv::Capability::Image1D,
            spv::Capability::ImageQuery,
            spv::Capability::DerivativeControl,
            spv::Capability::StorageImageExtendedFormats,
            spv::Capability::SampledCubeArray,
            spv::Capability::SampleRateShading,
        ];
        caps.sort_by_key(|c| *c as u32);
        let mut flags = spv::WriterFlags::FORCE_POINT_SIZE;
        // Qualcomm 以外 (計算シェーダには効かない)
        flags.set(spv::WriterFlags::LABEL_VARYINGS, props.vendor_id != 0x5143);
        let opts = spv::Options {
            lang_version: if api >= vk::API_VERSION_1_3 {
                (1, 6)
            } else if api >= vk::API_VERSION_1_2 {
                (1, 5)
            } else if api >= vk::API_VERSION_1_1 {
                (1, 3)
            } else {
                (1, 0)
            },
            flags,
            capabilities: Some(caps.into_iter().collect()),
            bounds_check_policies: naga::proc::BoundsCheckPolicies {
                index: naga::proc::BoundsCheckPolicy::Unchecked,
                buffer: naga::proc::BoundsCheckPolicy::Unchecked,
                image_load: naga::proc::BoundsCheckPolicy::Unchecked,
                binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
            },
            zero_initialize_workgroup_memory: if zero_init {
                spv::ZeroInitializeWorkgroupMemoryMode::Native
            } else {
                spv::ZeroInitializeWorkgroupMemoryMode::Polyfill
            },
            force_loop_bounding: false,
            ray_query_initialization_tracking: false,
            trace_ray_argument_validation: true,
            use_storage_input_output_16: false,
            fake_missing_bindings: false,
            binding_map: Default::default(),
            debug_info: None,
            task_dispatch_limits: None,
            mesh_shader_primitive_indices_clamp: false,
            emit_int_div_checks: false,
        };

        let mut tinfo = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let sem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tinfo), None) }
            .map_err(vkerr("create_semaphore"))?;
        let sh = Arc::new(Shared { dev, sem, done: AtomicU64::new(0), _keep: device.clone() });
        let pool = unsafe {
            sh.dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(qfi),
                None,
            )
        }
        .map_err(vkerr("create_command_pool"))?;
        let (staging, raw_staging, ptr) = map_write_buffer(device, "staging", STAGING)?;
        Ok(Some(Direct {
            sh,
            queue: raw_queue,
            qfi,
            wgpu_queue: queue.clone(),
            opts,
            ts_period: props.limits.timestamp_period as f64,
            ts_bits,
            dirty: AtomicBool::new(true),
            st: Mutex::new(State {
                pool,
                value: 0,
                _staging: staging,
                raw_staging,
                ptr: Ptr(ptr),
                slot: 0,
                head: 0,
                slot_used: [0; SLOTS],
                cache: (0..SLOTS).map(|_| Vec::new()).collect(),
                pending: Vec::new(),
                big: false,
                pend_keep: Vec::new(),
                once: VecDeque::new(),
                keep: VecDeque::new(),
                error: None,
            }),
            pipes: Mutex::new(HashMap::new()),
        }))
    }

    pub fn timestamps(&self) -> bool {
        self.ts_bits > 0
    }

    /// wgpu に初期値の書き込みがたまった (バッファを初期値つきで作った)
    pub fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    fn lock(&self) -> Res<MutexGuard<'_, State>> {
        self.st.lock().map_err(|_| "Vulkan の経路の状態が壊れています".into())
    }

    /// WGSL のソースから計算パイプラインを作る (ソースごとに 1 回)。
    pub fn pipeline(&self, label: &str, src: &str) -> Res<Arc<Pipe>> {
        if let Some(p) = self.pipes.lock().map_err(|_| "パイプラインの表が壊れています")?.get(src) {
            return Ok(p.clone());
        }
        let p = Arc::new(self.compile(label, src)?);
        self.pipes.lock().map_err(|_| "パイプラインの表が壊れています")?.insert(src.to_string(), p.clone());
        Ok(p)
    }

    fn compile(&self, label: &str, src: &str) -> Res<Pipe> {
        let numbered = || src.lines().enumerate().map(|(i, l)| format!("{:4} {l}\n", i + 1)).collect::<String>();
        let module = naga::front::wgsl::parse_str(src)
            .map_err(|e| format!("シェーダ {label}: {}\n---- source ----\n{}", e.emit_to_string(src), numbered()))?;
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map_err(|e| format!("シェーダ {label}: {}\n---- source ----\n{}", e.emit_to_string(src), numbered()))?;
        let ep = module
            .entry_points
            .iter()
            .position(|e| e.name == "main" && e.stage == naga::ShaderStage::Compute)
            .ok_or_else(|| format!("シェーダ {label}: 計算シェーダの main がありません"))?;
        let epi = info.get_entry_point(ep);
        let mut binds = Vec::new();
        for (h, var) in module.global_variables.iter() {
            let Some(rb) = &var.binding else { continue };
            if epi[h].is_empty() {
                continue;
            }
            if rb.group != 0 {
                return Err(format!("シェーダ {label}: 束縛のグループは 0 だけ"));
            }
            let (ty, w) = match var.space {
                naga::AddressSpace::Storage { access } => {
                    (vk::DescriptorType::STORAGE_BUFFER, access.contains(naga::StorageAccess::STORE))
                }
                naga::AddressSpace::Uniform => (vk::DescriptorType::UNIFORM_BUFFER, false),
                // 読むだけのテクスチャ (`textureLoad`、標本器なし)
                naga::AddressSpace::Handle
                    if matches!(
                        module.types[var.ty].inner,
                        naga::TypeInner::Image { class: naga::ImageClass::Sampled { multi: false, .. }, arrayed: false, .. }
                    ) =>
                {
                    (vk::DescriptorType::SAMPLED_IMAGE, false)
                }
                _ => return Err(format!("シェーダ {label}: バッファと読むだけのテクスチャ以外の束縛")),
            };
            binds.push((rb.binding, ty, w));
        }
        binds.sort_by_key(|b| b.0);
        // wgpu-hal と同じく、Vulkan の束縛の番号は使う束縛を順に詰めた番号 (i) にする
        let mut opts = self.opts.clone();
        for (i, &(b, _, _)) in binds.iter().enumerate() {
            opts.binding_map.insert(
                naga::ResourceBinding { group: 0, binding: b },
                naga::back::spv::BindingInfo { descriptor_set: 0, binding: i as u32, binding_array_size: None },
            );
        }
        let popts = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
        let spv = naga::back::spv::write_vec(&module, &info, &opts, Some(&popts))
            .map_err(|e| format!("シェーダ {label}: SPIR-V: {e}"))?;
        let dev = &self.sh.dev;
        unsafe {
            let sm = dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None)
                .map_err(vkerr("create_shader_module"))?;
            let lb: Vec<vk::DescriptorSetLayoutBinding> = binds
                .iter()
                .enumerate()
                .map(|(i, &(_, ty, _))| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i as u32)
                        .descriptor_type(ty)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl = dev
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb), None)
                .map_err(vkerr("create_descriptor_set_layout"))?;
            let sets = [dsl];
            let layout = dev
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None)
                .map_err(vkerr("create_pipeline_layout"))?;
            let name = c"main";
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(name);
            let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
            let r = dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            dev.destroy_shader_module(sm, None);
            let pipeline = r.map_err(|(_, e)| format!("シェーダ {label}: create_compute_pipelines: {e:?}"))?[0];
            Ok(Pipe { sh: self.sh.clone(), pipeline, layout, dsl, binds })
        }
    }

    /// 操作の並びを 1 本のコマンドバッファに記録する。
    pub fn bake(&self, ops: &[Op]) -> Res<Baked> {
        let dev = &self.sh.dev;
        let mut keep: Vec<wgpu::Buffer> = Vec::new();
        let mut keep_tex: Vec<Tex> = Vec::new();
        let (mut n_sets, mut n_st, mut n_un, mut n_img) = (0u32, 0u32, 0u32, 0u32);
        for op in ops {
            if let Op::Dispatch { pipe, .. } = op {
                n_sets += 1;
                for &(_, ty, _) in &pipe.vk()?.binds {
                    match ty {
                        vk::DescriptorType::UNIFORM_BUFFER => n_un += 1,
                        vk::DescriptorType::SAMPLED_IMAGE => n_img += 1,
                        _ => n_st += 1,
                    }
                }
            }
        }
        let mut sizes = Vec::new();
        if n_st > 0 {
            sizes.push(vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: n_st });
        }
        if n_un > 0 {
            sizes.push(vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: n_un });
        }
        if n_img > 0 {
            sizes.push(vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: n_img });
        }
        if sizes.is_empty() {
            sizes.push(vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 });
        }
        let desc_pool = unsafe {
            dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(n_sets.max(1)).pool_sizes(&sizes), None)
        }
        .map_err(vkerr("create_descriptor_pool"))?;
        let cmd_pool = match unsafe {
            dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.qfi), None)
        } {
            Ok(p) => p,
            Err(e) => {
                unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
                return Err(vkerr("create_command_pool")(e));
            }
        };
        // ここから先のエラーは Baked の Drop で片付ける
        let mut baked =
            Baked { sh: self.sh.clone(), cmd_pool, cb: vk::CommandBuffer::null(), desc_pool, steps: Vec::new(), _keep: Vec::new(), _keep_tex: Vec::new(), last: AtomicU64::new(0) };
        let layouts: Vec<vk::DescriptorSetLayout> =
            ops.iter().filter_map(|op| if let Op::Dispatch { pipe, .. } = op { pipe.vk().ok().map(|p| p.dsl) } else { None }).collect();
        let sets = if layouts.is_empty() {
            Vec::new()
        } else {
            unsafe { dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&layouts)) }
                .map_err(vkerr("allocate_descriptor_sets"))?
        };
        let mut infos: Vec<vk::DescriptorBufferInfo> = Vec::new();
        let mut img_infos: Vec<vk::DescriptorImageInfo> = Vec::new();
        // (記述子セット, 番号, 種類, infos か img_infos の位置)
        let mut targets: Vec<(vk::DescriptorSet, u32, vk::DescriptorType, usize)> = Vec::new();
        let mut si = 0;
        for op in ops {
            match op {
                Op::Dispatch { label, pipe, buffers, textures, groups, .. } => {
                    let p = pipe.vk()?.clone();
                    let set = sets[si];
                    si += 1;
                    let (mut reads, mut writes) = (Vec::new(), Vec::new());
                    for (i, &(b, ty, w)) in p.binds.iter().enumerate() {
                        if ty == vk::DescriptorType::SAMPLED_IMAGE {
                            // テクスチャはバッファの後ろの番号。読むだけで、作ったときから書かないのでバリアは要らない
                            // (配置は `Gpu::table_tex` が wgpu で SHADER_READ_ONLY_OPTIMAL にしてある)
                            let t = (b as usize)
                                .checked_sub(buffers.len())
                                .and_then(|j| textures.get(j))
                                .ok_or_else(|| format!("{label}: 束縛 {b} のテクスチャがありません"))?;
                            let view = unsafe { t.view.as_hal::<HalVk>() }
                                .map(|h| unsafe { h.raw_handle() })
                                .ok_or("Vulkan のテクスチャではありません")?;
                            targets.push((set, i as u32, ty, img_infos.len()));
                            img_infos.push(vk::DescriptorImageInfo {
                                sampler: vk::Sampler::null(),
                                image_view: view,
                                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            });
                            keep_tex.push(t.clone());
                            continue;
                        }
                        let buf = buffers.get(b as usize).ok_or_else(|| format!("{label}: 束縛 {b} のバッファがありません"))?;
                        let raw = raw_buffer(buf)?;
                        targets.push((set, i as u32, ty, infos.len()));
                        infos.push(vk::DescriptorBufferInfo { buffer: raw, offset: 0, range: buf.size() });
                        reads.push(raw);
                        if w {
                            writes.push(raw);
                        }
                        keep.push(buf.clone());
                    }
                    baked.steps.push(Step::Dispatch { label: label.clone(), pipe: p, set, groups: *groups, reads, writes });
                }
                Op::Copy { src, src_off, dst, dst_off, bytes } => {
                    baked.steps.push(Step::Copy {
                        src: raw_buffer(src)?,
                        dst: raw_buffer(dst)?,
                        region: vk::BufferCopy { src_offset: *src_off, dst_offset: *dst_off, size: *bytes },
                    });
                    keep.push(src.clone());
                    keep.push(dst.clone());
                }
            }
        }
        let writes: Vec<vk::WriteDescriptorSet> = targets
            .iter()
            .map(|&(set, b, ty, j)| {
                let w = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b).descriptor_type(ty);
                if ty == vk::DescriptorType::SAMPLED_IMAGE {
                    w.image_info(std::slice::from_ref(&img_infos[j]))
                } else {
                    w.buffer_info(std::slice::from_ref(&infos[j]))
                }
            })
            .collect();
        if !writes.is_empty() {
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }
        baked._keep = keep;
        baked._keep_tex = keep_tex;
        baked.cb = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )
        }
        .map_err(vkerr("allocate_command_buffers"))?[0];
        record(&self.sh, baked.cb, &baked.steps, None, false)?;
        Ok(baked)
    }

    /// dst の off バイト目から bytes を書く (次の送信の前に効く)。エラーは次の送信で返す。
    pub fn write(&self, dst: &wgpu::Buffer, off: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let Ok(mut st) = self.st.lock() else { return };
        if let Err(e) = self.write_locked(&mut st, dst, off, bytes) {
            st.error.get_or_insert(e);
        }
    }

    fn write_locked(&self, st: &mut State, dst: &wgpu::Buffer, off: u64, bytes: &[u8]) -> Res<()> {
        let n = bytes.len() as u64;
        let n4 = n.next_multiple_of(4);
        let raw_dst = raw_buffer(dst)?;
        if n4 > SLOT / 2 {
            // 大きな書き込み (作るときだけ): その書き込みだけのステージング
            let (b, raw, ptr) = map_write_buffer(&self.sh._keep, "staging-big", n4)?;
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
            st.pending.push(Pend { src: raw, src_off: 0, dst: raw_dst, dst_off: off, bytes: n });
            st.big = true;
            st.pend_keep.push(b);
            st.pend_keep.push(dst.clone());
            return Ok(());
        }
        if st.head + n4 > SLOT {
            // 区画に入りきらない: ここまでを送って次の区画へ
            self.submit_locked(st, None)?;
        }
        if st.head == 0 {
            // この区画を前に使った送信 (SLOTS 回前) のコピーが済んでから書く
            self.sh.wait(st.slot_used[st.slot])?;
        }
        let a = st.slot as u64 * SLOT + st.head;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), st.ptr.0.add(a as usize), bytes.len()) };
        st.head += n4;
        let src = st.raw_staging;
        st.pending.push(Pend { src, src_off: a, dst: raw_dst, dst_off: off, bytes: n });
        st.pend_keep.push(dst.clone());
        Ok(())
    }

    /// 書き込みのコピーをコマンドバッファに書く (前の送信の後、後の送信の前)。
    fn record_copies(&self, cb: vk::CommandBuffer, pending: &[Pend], flags: vk::CommandBufferUsageFlags) -> Res<()> {
        let dev = &self.sh.dev;
        unsafe { dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(flags)) }.map_err(vkerr("begin"))?;
        self.sh.barrier(
            cb,
            (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_WRITE),
            (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE),
        );
        // 同じ送信の前に同じ所へ 2 回書くとき (作るときの最初の画素と最初のフレームの画素など) は、間にバリアを置く
        // (バリアのないコピー同士は順序が決まらない。wgpu は write_buffer ごとに COPY_DST → COPY_DST の遷移を置く)
        let tw = (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE);
        let mut written: Vec<(vk::Buffer, u64, u64)> = Vec::with_capacity(pending.len());
        for p in pending {
            let (a, b) = (p.dst_off, p.dst_off + p.bytes);
            if written.iter().any(|&(d, x, y)| d == p.dst && a < y && x < b) {
                self.sh.barrier(cb, tw, tw);
                written.clear();
            }
            written.push((p.dst, a, b));
            let r = vk::BufferCopy { src_offset: p.src_off, dst_offset: p.dst_off, size: p.bytes };
            unsafe { dev.cmd_copy_buffer(cb, p.src, p.dst, &[r]) };
        }
        self.sh.barrier(cb, TRAIL.0, TRAIL.1);
        unsafe { dev.end_command_buffer(cb) }.map_err(vkerr("end"))
    }

    fn alloc_cb(&self, pool: vk::CommandPool) -> Res<vk::CommandBuffer> {
        let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        Ok(unsafe { self.sh.dev.allocate_command_buffers(&info) }.map_err(vkerr("allocate_command_buffers"))?[0])
    }

    /// たまった書き込みのコピーと prog を 1 回で送る。返り値は送信の値 (何も送らなければ最後の値)。
    fn submit_locked(&self, st: &mut State, prog: Option<vk::CommandBuffer>) -> Res<u64> {
        if let Some(e) = st.error.take() {
            return Err(e);
        }
        if self.dirty.swap(false, Ordering::AcqRel) {
            // wgpu にたまった初期値の書き込みを、こちらより先にキューに出す
            self.wgpu_queue.submit([]);
        }
        let dev = &self.sh.dev;
        let v = st.value + 1;
        let mut cbs = Vec::with_capacity(2);
        if !st.pending.is_empty() {
            let cb = if st.big {
                let cb = self.alloc_cb(st.pool)?;
                st.once.push_back((v, cb));
                self.record_copies(cb, &st.pending, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
                cb
            } else {
                let key: Vec<[u64; 4]> =
                    st.pending.iter().map(|p| [p.src_off, vk::Handle::as_raw(p.dst), p.dst_off, p.bytes]).collect();
                let slot = st.slot;
                match st.cache[slot].iter().position(|e| e.0 == key) {
                    Some(i) => st.cache[slot][i].1,
                    None => {
                        // この区画の前の送信は済んでいる (区画に最初に書いたときに待った)
                        if st.cache[slot].len() >= CACHE {
                            let (_, old, _) = st.cache[slot].remove(0);
                            unsafe { dev.free_command_buffers(st.pool, &[old]) };
                        }
                        let cb = self.alloc_cb(st.pool)?;
                        self.record_copies(cb, &st.pending, vk::CommandBufferUsageFlags::empty())?;
                        let dsts = st.pend_keep.clone();
                        st.cache[slot].push((key, cb, dsts));
                        cb
                    }
                }
            };
            cbs.push(cb);
        }
        if let Some(cb) = prog {
            cbs.push(cb);
        }
        if cbs.is_empty() {
            return Ok(st.value);
        }
        let (sems, vals) = ([self.sh.sem], [v]);
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let si = [vk::SubmitInfo::default().command_buffers(&cbs).signal_semaphores(&sems).push_next(&mut tsi)];
        unsafe { dev.queue_submit(self.queue, &si, vk::Fence::null()) }.map_err(vkerr("queue_submit"))?;
        st.value = v;
        if st.head > 0 {
            let slot = st.slot;
            st.slot_used[slot] = v;
            st.slot = (slot + 1) % SLOTS;
            st.head = 0;
        }
        st.pending.clear();
        st.big = false;
        let kept = std::mem::take(&mut st.pend_keep);
        if !kept.is_empty() {
            st.keep.push_back((v, kept));
        }
        let done = self.sh.done.load(Ordering::Acquire);
        while st.keep.front().is_some_and(|k| k.0 <= done) {
            st.keep.pop_front();
        }
        while let Some(&(u, cb)) = st.once.front() {
            if u > done {
                break;
            }
            unsafe { dev.free_command_buffers(st.pool, &[cb]) };
            st.once.pop_front();
        }
        Ok(v)
    }

    /// 記録したプログラムを送る (前にたまった書き込みのコピーと一緒に)。
    pub fn submit(&self, b: &Baked) -> Res<u64> {
        let mut st = self.lock()?;
        let v = self.submit_locked(&mut st, Some(b.cb))?;
        b.last.store(v, Ordering::Release);
        Ok(v)
    }

    pub fn wait(&self, value: u64) -> Res<()> {
        self.sh.wait(value)
    }

    /// 送ったものがすべて済むのを待つ。
    pub fn wait_all(&self) -> Res<()> {
        let v = self.lock()?.value;
        self.sh.wait(v)
    }

    /// wgpu で送る前: たまった書き込みを送り、すべて済むのを待って、ロックを返す (持っている間はこちらから送らない)。
    pub fn quiesce(&self) -> Res<MutexGuard<'_, State>> {
        let mut st = self.lock()?;
        let v = self.submit_locked(&mut st, None)?;
        self.sh.wait(v)?;
        Ok(st)
    }

    /// プログラムを起動ごとのタイムスタンプつきで 1 回流し、(ラベル, µs) を返す (完了を待つ)。
    /// 起動ごとの時間 [µs]。環境変数 `CSRT_PROFILE_SPAN=1` なら、本番と同じバリアで記録し、前の仕事が終わってから最後の起動が
    /// 終わるまで (起動の間のバリアの待ちと、起動が重なる分を含む全体の時間) を 1 つ ("(span)") だけ返す。
    pub fn profile(&self, b: &Baked) -> Res<Vec<(String, f64)>> {
        if self.ts_bits == 0 {
            return Err("このアダプタはタイムスタンプに対応していません".into());
        }
        let span = std::env::var("CSRT_PROFILE_SPAN").is_ok_and(|v| v == "1");
        let dev = &self.sh.dev;
        let labels: Vec<String> =
            b.steps.iter().filter_map(|s| if let Step::Dispatch { label, .. } = s { Some(label.clone()) } else { None }).collect();
        let nq = 2 * (labels.len() as u32).max(1);
        let mut st = self.lock()?;
        let qp = unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(nq), None) }
            .map_err(vkerr("create_query_pool"))?;
        let pool = st.pool;
        let res = (|| -> Res<Vec<(String, f64)>> {
            let cb = unsafe {
                dev.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
                )
            }
            .map_err(vkerr("allocate_command_buffers"))?[0];
            let r = (|| {
                record(&self.sh, cb, &b.steps, Some(qp), !span)?;
                let v = self.submit_locked(&mut st, Some(cb))?;
                self.sh.wait(v)
            })();
            unsafe { dev.free_command_buffers(pool, &[cb]) };
            r?;
            // span は 2 つだけ書く (書いていない番号を WAIT で読むと止まる)
            let mut ts = vec![0u64; if span { 2 } else { nq as usize }];
            unsafe { dev.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }
                .map_err(vkerr("get_query_pool_results"))?;
            let mask = if self.ts_bits >= 64 { u64::MAX } else { (1u64 << self.ts_bits) - 1 };
            if span {
                let t = (ts[1].wrapping_sub(ts[0]) & mask) as f64 * self.ts_period * 1e-3;
                return Ok(vec![("(span)".to_string(), t)]);
            }
            Ok(labels
                .into_iter()
                .enumerate()
                .map(|(i, l)| (l, (ts[2 * i + 1].wrapping_sub(ts[2 * i]) & mask) as f64 * self.ts_period * 1e-3))
                .collect())
        })();
        unsafe { dev.destroy_query_pool(qp, None) };
        res
    }
}

/// map したままの書き込み用のバッファ (MAP_WRITE | COPY_SRC。メモリは HOST_COHERENT)
fn map_write_buffer(device: &wgpu::Device, label: &str, bytes: u64) -> Res<(wgpu::Buffer, vk::Buffer, *mut u8)> {
    let b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let ptr = {
        let mut v = b.get_mapped_range_mut(..).map_err(|e| format!("{e:?}"))?;
        let mut w = v.slice(..);
        w.as_raw_element_ptr().as_ptr()
    };
    let raw = raw_buffer(&b)?;
    Ok((b, raw, ptr))
}
