//! One queue, one mapped host-coherent buffer. No display surface, audio or UI.
use ash::{Device, Entry, Instance, vk};
include!(concat!(env!("OUT_DIR"), "/pipelines.rs"));
use std::{
    cell::Cell,
    collections::HashMap,
    ffi::CStr,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

// 48 MiB scratch and 80 MiB resident parameters; see encoder::SPLIT.
const WORDS: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Recording,
    Poisoned,          // e.g. begin/reset/end or graph/dispatch failure
    PossiblySubmitted, // queue submit may have been accepted; never retry on panic
}
struct ExecutionState(Cell<Phase>);
impl ExecutionState {
    fn new() -> Self {
        Self(Cell::new(Phase::Idle))
    }
    fn transition(&self, from: Phase, to: Phase) {
        assert_eq!(
            self.0.get(),
            from,
            "Iris GPU is not in the required state; recreate the encoder after an interrupted execution"
        );
        self.0.set(to);
    }
    fn can_write(&self) -> bool {
        // Upload parameters/features before submitting the command buffer.
        matches!(self.0.get(), Phase::Idle | Phase::Recording)
    }
    fn can_read(&self) -> bool {
        self.0.get() == Phase::Idle
    }
    fn possibly_pending(&self) -> bool {
        self.0.get() == Phase::PossiblySubmitted
    }
}

pub struct Gpu {
    // Keep the loader alive until all Vulkan handles are destroyed.
    _api: Option<Entry>,
    execution: ExecutionState,
    inst: Instance,
    dev: Device,
    queue: vk::Queue,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    base: *mut u32,
    capacity: usize,
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipes: HashMap<&'static str, vk::Pipeline>,
    cp: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pub commands: usize,
}
impl Gpu {
    pub fn new() -> Self {
        let words = WORDS;
        let start = Instant::now();
        let bytes = words
            .checked_mul(4)
            .and_then(|b| u32::try_from(b).ok())
            .filter(|b| *b > 0)
            .expect("unsupported storage buffer size") as u64;
        // SAFETY: Windows loader is accessed by absolute path. All objects belong to
        // this instance/device, are used on one thread and live through the last fence.
        unsafe {
            let path = std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap())
                .join("System32/vulkan-1.dll");
            let api = Entry::load_from(path).unwrap();
            let app = vk::ApplicationInfo::default()
                .application_name(c"iris-lab")
                .api_version(vk::API_VERSION_1_3);
            let inst = api
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .unwrap();
            struct InstanceGuard(Option<Instance>);
            impl Drop for InstanceGuard {
                fn drop(&mut self) {
                    if let Some(instance) = self.0.take() {
                        unsafe { instance.destroy_instance(None) };
                    }
                }
            }
            let mut instance_guard = InstanceGuard(Some(inst));
            let inst = instance_guard.0.as_ref().unwrap();
            let p = inst
                .enumerate_physical_devices()
                .unwrap()
                .into_iter()
                .find(|&p| {
                    let prop = inst.get_physical_device_properties(p);
                    prop.vendor_id == 0x8086
                        && prop.api_version >= vk::API_VERSION_1_3
                        && CStr::from_ptr(prop.device_name.as_ptr())
                            .to_string_lossy()
                            .contains("Iris")
                })
                .expect("Iris device with Vulkan 1.3 required");
            let props = inst.get_physical_device_properties(p);
            eprintln!(
                "Vulkan {:?}, driver {}",
                CStr::from_ptr(props.device_name.as_ptr()),
                props.driver_version
            );
            assert!(u64::from(props.limits.max_storage_buffer_range) >= bytes);
            let mut query = vk::PhysicalDeviceVulkan13Features::default();
            inst.get_physical_device_features2(
                p,
                &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut query),
            );
            assert_eq!(query.shader_integer_dot_product, vk::TRUE);
            let q = inst
                .get_physical_device_queue_family_properties(p)
                .iter()
                .position(|x| x.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .unwrap() as u32;
            let qi = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(q)
                .queue_priorities(&[0.15])];
            let mut feat =
                vk::PhysicalDeviceVulkan13Features::default().shader_integer_dot_product(true);
            let dev = inst
                .create_device(
                    p,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&qi)
                        .push_next(&mut feat),
                    None,
                )
                .unwrap();
            let queue = dev.get_device_queue(q, 0);
            let mut g = Self {
                _api: Some(api),
                execution: ExecutionState::new(),
                inst: instance_guard.0.take().unwrap(),
                dev,
                queue,
                buf: vk::Buffer::null(),
                mem: vk::DeviceMemory::null(),
                capacity: words,
                base: std::ptr::null_mut(),
                dsl: vk::DescriptorSetLayout::null(),
                pool: vk::DescriptorPool::null(),
                set: vk::DescriptorSet::null(),
                layout: vk::PipelineLayout::null(),
                pipes: HashMap::new(),
                cp: vk::CommandPool::null(),
                cmd: vk::CommandBuffer::null(),
                fence: vk::Fence::null(),
                commands: 0,
            };
            let dev = &g.dev;
            let inst = &g.inst;
            let buf = dev
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .unwrap();
            g.buf = buf;
            let req = dev.get_buffer_memory_requirements(buf);
            let mp = inst.get_physical_device_memory_properties(p);
            let flags = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED;
            let mt = (0..mp.memory_type_count)
                .find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && mp.memory_types[i as usize].property_flags.contains(flags)
                })
                .expect("Host cached coherent memory required");
            let mem = dev
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mt),
                    None,
                )
                .unwrap();
            g.mem = mem;
            dev.bind_buffer_memory(buf, mem, 0).unwrap();
            let base = dev
                .map_memory(mem, 0, bytes, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u32>();
            g.base = base;
            let ty = vk::DescriptorType::STORAGE_BUFFER;
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let dsl = dev
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                    None,
                )
                .unwrap();
            g.dsl = dsl;
            let sizes = [vk::DescriptorPoolSize {
                ty,
                descriptor_count: 1,
            }];
            let pool = dev
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .unwrap();
            g.pool = pool;
            let layouts = [dsl];
            let set = dev
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&layouts),
                )
                .unwrap()[0];
            g.set = set;
            let bi = [vk::DescriptorBufferInfo::default().buffer(buf).range(bytes)];
            dev.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(ty)
                    .buffer_info(&bi)],
                &[],
            );
            let pc = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(64)];
            let layout = dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&pc),
                    None,
                )
                .unwrap();
            g.layout = layout;
            compile(dev, layout, &props, &mut g.pipes);
            let cp = dev
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(q)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            g.cp = cp;
            let cmd = dev
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cp)
                        .command_buffer_count(1)
                        .level(vk::CommandBufferLevel::PRIMARY),
                )
                .unwrap()[0];
            g.cmd = cmd;
            let fence = dev
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            g.fence = fence;
            eprintln!(
                "iris_vulkan_init_us={} buffer_bytes={bytes}",
                start.elapsed().as_micros()
            );
            g
        }
    }

    // SAFETY: each begin follows the previous fence. Mapped access is only
    // allowed before submission and after completion, on this one thread.
    pub fn write(&mut self, offset: usize, words: &[u32]) {
        assert!(self.execution.can_write(), "Iris GPU mapping unavailable");
        assert!(offset <= self.capacity && words.len() <= self.capacity - offset);
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), self.base.add(offset), words.len());
        }
    }
    pub fn upload(&mut self, offset: usize, v: &[f32]) {
        assert!(self.execution.can_write(), "Iris GPU mapping unavailable");
        assert!(offset <= self.capacity && v.len() <= self.capacity - offset);
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.base.add(offset).cast(), v.len()) }
    }
    pub fn download(&self, offset: usize, len: usize) -> Vec<f32> {
        assert!(self.execution.can_read(), "Iris GPU result unavailable");
        assert!(offset <= self.capacity && len <= self.capacity - offset);
        unsafe { std::slice::from_raw_parts(self.base.add(offset).cast::<f32>(), len).to_vec() }
    }
    pub fn begin(&mut self) {
        // Even a partial graph recording must not be reused. Only a complete
        // finish returns to Idle. This also guards reset after a fence timeout.
        self.execution.transition(Phase::Idle, Phase::Poisoned);
        self.commands = 0;
        unsafe {
            let d = &self.dev;
            let c = self.cmd;
            d.reset_command_buffer(c, vk::CommandBufferResetFlags::empty())
                .unwrap();
            d.begin_command_buffer(
                c,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();

            d.cmd_bind_descriptor_sets(
                c,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
        }
        self.execution.transition(Phase::Poisoned, Phase::Recording);
    }
    pub fn dispatch(&mut self, name: &'static str, grid: [usize; 3], args: &[usize]) {
        self.execution.transition(Phase::Recording, Phase::Poisoned);
        assert!(args.len() <= 16 && grid.iter().all(|v| (1..=65535).contains(v)));
        let mut data = [0u8; 64];
        for (b, &arg) in data.chunks_exact_mut(4).zip(args) {
            b.copy_from_slice(&u32::try_from(arg).unwrap().to_ne_bytes());
        }
        let d = &self.dev;
        let c = self.cmd;
        // SAFETY: all pipelines share the storage set and push constant layout.
        // Order reads and writes, including reuse of scratch between layers.
        unsafe {
            if self.commands > 0 {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                let stage = vk::PipelineStageFlags::COMPUTE_SHADER;
                d.cmd_pipeline_barrier(
                    c,
                    stage,
                    stage,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, self.pipes[name]);
            d.cmd_push_constants(c, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &data);
            d.cmd_dispatch(c, grid[0] as u32, grid[1] as u32, grid[2] as u32);
        }
        self.commands += 1;
        self.execution.transition(Phase::Poisoned, Phase::Recording);
    }
    pub fn finish(&self) {
        self.execution.transition(Phase::Recording, Phase::Poisoned);
        unsafe {
            let d = &self.dev;
            let c = self.cmd;
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(
                c,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            d.end_command_buffer(c).unwrap();
            let commands = [c];
            // Set before calling into the driver; a failed/uncertain return
            // must never make mapped memory or command reset accessible.
            self.execution
                .transition(Phase::Poisoned, Phase::PossiblySubmitted);
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&commands)],
                self.fence,
            )
            .unwrap();
            d.wait_for_fences(&[self.fence], true, 15_000_000_000)
                .expect("Iris GPU wait failed");
            self.execution
                .transition(Phase::PossiblySubmitted, Phase::Poisoned);
            d.reset_fences(&[self.fence]).unwrap();
        }
        self.execution.transition(Phase::Poisoned, Phase::Idle);
    }
}

// Driver cache is opt-in. Only use an operator-created, private local .lab directory.
// The checksum detects accidental corruption; it does not authenticate hostile files.
const MAX_CACHE: usize = 16 * 1024 * 1024;
const PREFIX: usize = 32;
const MAGIC: &[u8; 8] = b"IRISPC01";

fn checksum(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
fn local_cache_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("TINYASR_IRIS_CACHE_DIR")?)
        .canonicalize()
        .ok()?;
    use std::path::{Component, Prefix as PathPrefix};
    let local = matches!(dir.components().next(), Some(Component::Prefix(p)) if matches!(p.kind(),PathPrefix::Disk(_)|PathPrefix::VerbatimDisk(_)));
    (local && dir.is_dir() && dir.components().any(|c| c.as_os_str() == ".lab")).then_some(dir)
}
fn cache_name(p: &vk::PhysicalDeviceProperties) -> String {
    use std::fmt::Write as _;
    let mut uuid = String::new();
    for b in p.pipeline_cache_uuid {
        write!(&mut uuid, "{b:02x}").unwrap();
    }
    format!(
        "iris-v1-{:08x}-{:08x}-{:08x}-{}-{}-{SHADER_TAG:016x}.cache",
        p.vendor_id,
        p.device_id,
        p.driver_version,
        usize::BITS,
        uuid
    )
}
fn native_valid(b: &[u8], p: &vk::PhysicalDeviceProperties) -> bool {
    // VkPipelineCacheHeaderVersionOne is little-endian, 32 bytes; a header alone
    // contains no useful pipeline data. Do not guess layouts for newer versions.
    b.len() > 32
        && b.len() <= MAX_CACHE
        && b[0..4] == 32u32.to_le_bytes()
        && b[4..8] == 1u32.to_le_bytes()
        && b[8..12] == p.vendor_id.to_le_bytes()
        && b[12..16] == p.device_id.to_le_bytes()
        && b[16..32] == p.pipeline_cache_uuid
}
fn envelope(b: &[u8], driver: u32) -> [u8; PREFIX] {
    let mut h = [0u8; PREFIX];
    h[..8].copy_from_slice(MAGIC);
    h[8..16].copy_from_slice(&SHADER_TAG.to_le_bytes());
    h[16..20].copy_from_slice(&driver.to_le_bytes());
    h[20..24].copy_from_slice(&(b.len() as u32).to_le_bytes());
    h[24..32].copy_from_slice(&checksum(b).to_le_bytes());
    h
}
fn read_cache(path: &Path, props: &vk::PhysicalDeviceProperties) -> Option<Vec<u8>> {
    if !fs::symlink_metadata(path).ok()?.file_type().is_file() {
        return None;
    }
    let f = fs::File::open(path).ok()?;
    let n = usize::try_from(f.metadata().ok()?.len()).ok()?;
    if !(PREFIX + 33..=MAX_CACHE + PREFIX).contains(&n) {
        return None;
    }
    let mut header = [0; PREFIX];
    let mut f = f.take((n + 1) as u64);
    f.read_exact(&mut header).ok()?;
    let mut b = Vec::with_capacity(n - PREFIX);
    f.read_to_end(&mut b).ok()?;
    (b.len() == n - PREFIX
        && native_valid(&b, props)
        && header == envelope(&b, props.driver_version))
    .then_some(b)
}
fn save_cache(path: &Path, b: &[u8], p: &vk::PhysicalDeviceProperties) -> bool {
    if !native_valid(b, p) {
        return false;
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let temp = path.with_extension(format!(
        "{}-{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let Ok(mut f) = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
    else {
        return false;
    };
    let wrote = f
        .write_all(&envelope(b, p.driver_version))
        .and_then(|_| f.write_all(b))
        .and_then(|_| f.sync_all())
        .is_ok();
    drop(f);
    // NTFS hard-link publishes a complete file and never overwrites an existing key.
    let published = wrote && fs::hard_link(&temp, path).is_ok();
    let _ = fs::remove_file(&temp); // our own freshly created staging file only
    published
}
struct DriverCache<'a>(&'a Device, vk::PipelineCache);
impl Drop for DriverCache<'_> {
    fn drop(&mut self) {
        unsafe {
            self.0.destroy_pipeline_cache(self.1, None);
        }
    }
}
fn bounded_blob(dev: &Device, cache: vk::PipelineCache) -> Option<Vec<u8>> {
    // The driver may suggest an arbitrarily large size. Query before allocating
    // and abandon incomplete results (do not serialize a truncated cache).
    let get = dev.fp_v1_0().get_pipeline_cache_data;
    let mut n = 0usize;
    unsafe {
        if get(dev.handle(), cache, &mut n, std::ptr::null_mut()) != vk::Result::SUCCESS
            || !(33..=MAX_CACHE).contains(&n)
        {
            return None;
        }
        let mut v = vec![0u8; n];
        if get(dev.handle(), cache, &mut n, v.as_mut_ptr().cast()) != vk::Result::SUCCESS
            || n > v.len()
        {
            return None;
        }
        v.truncate(n);
        Some(v)
    }
}
fn compile(
    dev: &Device,
    layout: vk::PipelineLayout,
    props: &vk::PhysicalDeviceProperties,
    pipes: &mut HashMap<&'static str, vk::Pipeline>,
) {
    let start = Instant::now();
    let path = local_cache_dir().map(|dir| dir.join(cache_name(props)));
    let blob = path.as_ref().and_then(|path| read_cache(path, props));
    let mut used_blob = false;
    let cache = if path.is_some() {
        let info = vk::PipelineCacheCreateInfo::default();
        let seeded = blob
            .as_ref()
            .and_then(|b| unsafe { dev.create_pipeline_cache(&info.initial_data(b), None).ok() });
        used_blob = seeded.is_some();
        seeded
            .or_else(|| unsafe { dev.create_pipeline_cache(&info, None).ok() })
            .unwrap_or(vk::PipelineCache::null())
    } else {
        vk::PipelineCache::null()
    };
    let cache = DriverCache(dev, cache);
    drop(blob);
    let pipelines_start = Instant::now();
    for &(name, entry, bytes) in PIPELINES {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap();
        unsafe {
            let shader = dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(entry);
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let built = dev.create_compute_pipelines(cache.1, &ci, None);
            dev.destroy_shader_module(shader, None);
            match built {
                Ok(v) => {
                    pipes.insert(name, v[0]);
                }
                Err((partial, err)) => {
                    for pipe in partial {
                        dev.destroy_pipeline(pipe, None);
                    }
                    panic!("Iris pipeline {name}: {err:?}");
                }
            }
        }
    }
    let elapsed = pipelines_start.elapsed();
    let mut saved = false;
    if !used_blob && cache.1 != vk::PipelineCache::null() {
        if let Some(path) = path.as_ref().filter(|p| !p.exists()) {
            if let Some(b) = bounded_blob(dev, cache.1) {
                saved = save_cache(path, &b, props);
            }
        }
    }
    eprintln!(
        "iris_pipelines={} pipeline_us={} pipeline_with_cache_io_us={} cache_requested={} cache_seed_accepted={} cache_saved={}",
        pipes.len(),
        elapsed.as_micros(),
        start.elapsed().as_micros(),
        path.is_some(),
        used_blob,
        saved
    );
}

#[cfg(test)]
mod execution_tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    fn fails(f: impl FnOnce()) {
        assert!(catch_unwind(AssertUnwindSafe(f)).is_err());
    }

    #[test]
    fn successful_fence_and_reset_allow_reuse() {
        let g = ExecutionState::new();
        for _ in 0..2 {
            assert!(g.can_write() && g.can_read());
            g.transition(Phase::Idle, Phase::Poisoned);
            assert!(!g.can_read() && !g.can_write());
            g.transition(Phase::Poisoned, Phase::Recording);
            assert!(g.can_write() && !g.can_read()); // first-use uploads
            g.transition(Phase::Recording, Phase::Poisoned);
            g.transition(Phase::Poisoned, Phase::PossiblySubmitted);
            assert!(g.possibly_pending() && !g.can_write() && !g.can_read());
            g.transition(Phase::PossiblySubmitted, Phase::Poisoned);
            g.transition(Phase::Poisoned, Phase::Idle);
        }
    }

    #[test]
    fn failed_begin_or_partial_recording_cannot_restart() {
        for state in [Phase::Poisoned, Phase::Recording] {
            let g = ExecutionState::new();
            g.transition(Phase::Idle, Phase::Poisoned);
            if state == Phase::Recording {
                g.transition(Phase::Poisoned, Phase::Recording);
            }
            fails(|| g.transition(Phase::Idle, Phase::Poisoned));
            assert_eq!(g.0.get(), state);
            assert!(!g.can_read() && !g.possibly_pending());
        }
    }

    #[test]
    fn failed_submission_or_wait_never_exposes_in_flight_memory() {
        let g = ExecutionState::new();
        g.transition(Phase::Idle, Phase::Poisoned);
        g.transition(Phase::Poisoned, Phase::Recording);
        g.transition(Phase::Recording, Phase::Poisoned);
        g.transition(Phase::Poisoned, Phase::PossiblySubmitted);
        // Model a recovered panic from the driver. This is a state test, not
        // a deliberate real-device fault injection.
        fails(|| panic!("simulated fence wait failure"));
        fails(|| g.transition(Phase::Idle, Phase::Poisoned));
        fails(|| g.transition(Phase::Recording, Phase::Poisoned));
        assert!(g.possibly_pending());
        assert!(!g.can_write() && !g.can_read());
        // If the wait had succeeded but resetting the fence failed, the
        // mapping and any further command recording would remain blocked.
        g.transition(Phase::PossiblySubmitted, Phase::Poisoned);
        fails(|| g.transition(Phase::Idle, Phase::Poisoned));
        assert!(!g.can_write() && !g.can_read());
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    fn fixture() -> (vk::PhysicalDeviceProperties, Vec<u8>) {
        let mut p = vk::PhysicalDeviceProperties::default();
        p.vendor_id = 0x8086;
        p.device_id = 11;
        p.pipeline_cache_uuid = [7; 16];
        let mut b = vec![0; 40];
        b[0..4].copy_from_slice(&32u32.to_le_bytes());
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        b[8..12].copy_from_slice(&p.vendor_id.to_le_bytes());
        b[12..16].copy_from_slice(&p.device_id.to_le_bytes());
        b[16..32].copy_from_slice(&p.pipeline_cache_uuid);
        (p, b)
    }
    #[test]
    fn native_cache_header_checks() {
        let (p, b) = fixture();
        assert!(native_valid(&b, &p));
        for len in [0, 1, 31, 32] {
            assert!(!native_valid(&b[..len], &p));
        }
        for i in [0, 4, 8, 12, 16, 31] {
            let mut bad = b.clone();
            bad[i] ^= 1;
            assert!(!native_valid(&bad, &p));
        }
    }
    #[test]
    fn envelope_binds_driver_length_and_payload() {
        let (p, mut b) = fixture();
        let h = envelope(&b, p.driver_version);
        assert_ne!(h, envelope(&b, p.driver_version + 1));
        b[36] ^= 1;
        assert_ne!(h, envelope(&b, p.driver_version));
        assert_ne!(h, envelope(&b[..39], p.driver_version));
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = &self.dev;
            if self.execution.possibly_pending() {
                // A fence wait error isn't evidence of completion. Wait for
                // idle or confirmed device loss before destroying handles.
                // If even waiting for idle fails inconclusively, intentionally
                // retain the Vulkan handles and loader for process teardown.
                fn safe(result: Result<(), vk::Result>) -> bool {
                    matches!(result, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST))
                }
                if !safe(d.device_wait_idle()) && !safe(d.queue_wait_idle(self.queue)) {
                    if let Some(api) = self._api.take() {
                        std::mem::forget(api);
                    }
                    return;
                }
            }
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.cp, None);
            for (_, pipe) in self.pipes.drain() {
                d.destroy_pipeline(pipe, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.dsl, None);
            if !self.base.is_null() {
                d.unmap_memory(self.mem);
            }
            d.destroy_buffer(self.buf, None);
            d.free_memory(self.mem, None);
            d.destroy_device(None);
            self.inst.destroy_instance(None);
        }
    }
}
