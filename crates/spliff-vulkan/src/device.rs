//! One queue, one command pool, one arena. The enclosing mutex serializes submissions.
//! All offsets exposed to the kernels and callers are in u32 words.
mod profile;
#[cfg(feature = "spliff-apps")]
pub(super) mod qwen4;
mod shards;
pub(crate) use shards::ShardSets;
use ash::{vk, Device, Entry, Instance};
use spliff_core::PrivacyMode;
use std::sync::{Mutex, MutexGuard};
use std::{cell::Cell, ffi::CStr, io::Cursor, ops::Range, slice};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

pub const ARENA_WORDS: u32 = 48 << 20;
const BYTES: u64 = ARENA_WORDS as u64 * 4;
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub discrete: bool,
    pub uuid: [u8; vk::UUID_SIZE],
}

struct Adapter {
    info: VulkanDeviceInfo,
    physical: vk::PhysicalDevice,
    family: u32,
    valid_bits: u32,
    gram_wave32: bool,
}

struct Loader {
    _entry: Entry,
    instance: Instance,
}

impl Drop for Loader {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) }
    }
}

pub struct Gpu {
    _loader: Loader,
    device: Device,
    pub name: String,
    queue: vk::Queue,
    layout: vk::PipelineLayout,
    pipelines: Vec<vk::Pipeline>,
    set_layout: vk::DescriptorSetLayout,
    descriptors: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    queries: vk::QueryPool,
    profile: Option<std::cell::RefCell<profile::Profile>>,
    fence: vk::Fence,
    period: f64,
    valid_bits: u32,
    vram: Buffer,
    max_storage: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    pub int64: bool,
    staging: Buffer,
    mapped: Mapped,
    staging_end: Cell<u32>,
    arena_dirty: Cell<bool>,
    pub privacy: PrivacyMode,
}

// SAFETY: host-coherent memory has no thread affinity. The engine mutex
// protects the mapping and the queue. Mapped slices borrow the GPU exclusively.
struct Mapped(*mut u32);
unsafe impl Send for Mapped {}

#[derive(Default)]
struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl Buffer {
    unsafe fn create(
        &mut self,
        dev: &Device,
        props: &vk::PhysicalDeviceMemoryProperties,
        flags: vk::MemoryPropertyFlags,
        bytes: u64,
    ) -> Result<()> {
        use vk::BufferUsageFlags as U;
        self.handle = dev
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(bytes)
                    .usage(U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST),
                None,
            )
            .map_err(err)?;
        let req = dev.get_buffer_memory_requirements(self.handle);
        let index = (0..props.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && props.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or("no matching Vulkan memory type")?;
        self.memory = dev
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index),
                None,
            )
            .map_err(err)?;
        dev.bind_buffer_memory(self.handle, self.memory, 0)
            .map_err(err)
    }
}

// A lease serializes use of the queue and descriptors. A retained allocation
// may outlive the lease, but never the engine that owns the Vulkan device.
pub struct Lease<'a>(MutexGuard<'a, Gpu>);
impl std::ops::Deref for Lease<'_> {
    type Target = Gpu;
    fn deref(&self) -> &Gpu {
        &self.0
    }
}
impl std::ops::DerefMut for Lease<'_> {
    fn deref_mut(&mut self) -> &mut Gpu {
        &mut self.0
    }
}

pub struct Storage<'a> {
    buffer: Buffer,
    device: Device,
    words: u32,
    owner: std::marker::PhantomData<&'a Mutex<Gpu>>,
}
impl Drop for Storage<'_> {
    fn drop(&mut self) {
        // SAFETY: all submitted commands finish under the lease before
        // their buffers can be released. The engine owns the device.
        unsafe {
            self.device.destroy_buffer(self.buffer.handle, None);
            self.device.free_memory(self.buffer.memory, None);
        }
    }
}

impl<'a> Lease<'a> {
    pub fn new(gpu: &'a Mutex<Gpu>, privacy: PrivacyMode) -> Result<Self> {
        let mut guard = gpu.lock().unwrap_or_else(|e| e.into_inner());
        // A failed drop-time wipe leaves the arena dirty. Retry before reuse.
        if guard.arena_dirty.get() {
            guard.scrub()?;
        }
        guard.privacy = privacy;
        Ok(Self(guard))
    }
    pub fn storage_limit(&self) -> usize {
        self.max_storage as usize
    }
    pub fn alloc(&self, words: usize) -> Result<Storage<'a>> {
        if words == 0 || words > (self.max_storage / 4) as usize {
            return Err("unsupported storage range".into());
        }
        let mut s = Storage {
            buffer: Buffer::default(),
            device: self.device.clone(),
            words: words as u32,
            owner: std::marker::PhantomData,
        };
        unsafe {
            s.buffer.create(
                &self.device,
                &self.memory,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                words as u64 * 4,
            )?;
        }
        Ok(s)
    }
    pub fn release(&self, storage: Storage<'a>) -> Result<()> {
        if self.privacy == PrivacyMode::ZkConstantTime {
            self.wipe_buffers([(storage.buffer.handle, storage.words)])?;
        }
        Ok(())
    }
    pub fn release_all(&self, storages: Vec<Storage<'a>>) -> Result<()> {
        if self.privacy == PrivacyMode::ZkConstantTime {
            self.wipe_buffers(storages.iter().map(|s| (s.buffer.handle, s.words)))?;
        }
        Ok(())
    }
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.bind_aux(None);
        self.bind_digits(None);
        if let Err(msg) = self.scrub() {
            eprintln!("Vulkan arena scrub failed: {msg}");
        }
        if let Some(profile) = &mut self.profile {
            profile.get_mut().report();
        }
    }
}

fn err(e: vk::Result) -> String {
    format!("Vulkan {e:?}")
}

impl Loader {
    fn new() -> Result<Self> {
        // SAFETY: keep the loader alive through destruction of the instance.
        unsafe {
            let entry = Entry::load().map_err(|e| e.to_string())?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
                .map_err(err)?;
            Ok(Self {
                _entry: entry,
                instance,
            })
        }
    }

    fn adapters(&self) -> Result<Vec<Adapter>> {
        // SAFETY: all queries use handles owned by this live instance.
        unsafe {
            let instance = &self.instance;
            let mut adapters = Vec::new();
            for physical in instance.enumerate_physical_devices().map_err(err)? {
                let p = instance.get_physical_device_properties(physical);
                let discrete = p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                if (!discrete && p.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU)
                    || p.api_version < vk::API_VERSION_1_3
                    || u64::from(p.limits.max_storage_buffer_range) < BYTES
                    || p.limits.max_per_stage_descriptor_storage_buffers < 3
                    || p.limits.max_descriptor_set_storage_buffers < 3
                    || p.limits.max_compute_shared_memory_size < 16384
                    || p.limits.max_compute_work_group_invocations < 256
                {
                    continue;
                }
                let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
                let mut id = vk::PhysicalDeviceIDProperties::default();
                let mut props = vk::PhysicalDeviceVulkan13Properties::default();
                instance.get_physical_device_properties2(
                    physical,
                    &mut vk::PhysicalDeviceProperties2::default()
                        .push_next(&mut sub)
                        .push_next(&mut id)
                        .push_next(&mut props),
                );
                let mut f = vk::PhysicalDeviceVulkan13Features::default();
                instance.get_physical_device_features2(
                    physical,
                    &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f),
                );
                let compute = vk::ShaderStageFlags::COMPUTE;
                if f.shader_integer_dot_product == 0
                    || f.maintenance4 == 0
                    || f.subgroup_size_control == 0
                    || f.compute_full_subgroups == 0
                    || props.min_subgroup_size > 32
                    || props.max_subgroup_size < 32
                    || props.max_compute_workgroup_subgroups < 4
                    || !props.required_subgroup_size_stages.contains(compute)
                    || !sub.supported_stages.contains(compute)
                    || !sub.supported_operations.contains(
                        vk::SubgroupFeatureFlags::SHUFFLE | vk::SubgroupFeatureFlags::VOTE,
                    )
                {
                    continue;
                }
                use vk::MemoryPropertyFlags as M;
                let memory = instance.get_physical_device_memory_properties(physical);
                let types = &memory.memory_types[..memory.memory_type_count as usize];
                if ![
                    M::DEVICE_LOCAL,
                    M::HOST_VISIBLE | M::HOST_CACHED | M::HOST_COHERENT,
                ]
                .iter()
                .all(|&flags| types.iter().any(|ty| ty.property_flags.contains(flags)))
                {
                    continue;
                }
                let queues = instance.get_physical_device_queue_family_properties(physical);
                if let Some((family, q)) = queues.iter().enumerate().find(|(_, q)| {
                    q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.timestamp_valid_bits > 0
                }) {
                    adapters.push(Adapter {
                        info: VulkanDeviceInfo {
                            index: 0,
                            name: CStr::from_ptr(p.device_name.as_ptr())
                                .to_string_lossy()
                                .into_owned(),
                            vendor_id: p.vendor_id,
                            device_id: p.device_id,
                            discrete,
                            uuid: id.device_uuid,
                        },
                        physical,
                        family: family as u32,
                        valid_bits: q.timestamp_valid_bits,
                        gram_wave32: props.max_compute_workgroup_subgroups >= 8,
                    });
                }
            }
            // Two ICDs may expose the same Radeon. Preserve loader priority
            // for equal UUIDs and never enroll the same GPU twice.
            adapters.sort_by_key(|a| (!a.info.discrete, a.info.vendor_id != 0x1002, a.info.uuid));
            adapters.dedup_by_key(|a| a.info.uuid);
            for (i, a) in adapters.iter_mut().enumerate() {
                a.info.index = i;
            }
            Ok(adapters)
        }
    }
}

impl Gpu {
    pub fn zero_skip(&self) -> u32 {
        u32::from(self.privacy == PrivacyMode::ZkStructuralZeroSkip)
    }

    pub fn available_devices() -> Result<Vec<VulkanDeviceInfo>> {
        if SHADERS.is_empty() {
            return Ok(Vec::new());
        }
        Ok(Loader::new()?
            .adapters()?
            .into_iter()
            .map(|a| a.info)
            .collect())
    }

    pub fn open(index: usize) -> Result<Self> {
        if SHADERS.is_empty() {
            return Err("Vulkan shaders unavailable at build time".into());
        }
        let loader = Loader::new()?;
        let adapters = loader.adapters()?;
        let count = adapters.len();
        let Adapter {
            physical,
            family,
            valid_bits,
            gram_wave32,
            info,
        } = adapters.into_iter().nth(index).ok_or_else(|| {
            format!("Vulkan device index {index} out of range ({count} compatible hardware GPUs)")
        })?;
        // SAFETY: Gpu owns the device and loader through all cleanup paths.
        unsafe {
            let instance = &loader.instance;
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.0])];
            let mut features = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true)
                .maintenance4(true)
                .shader_integer_dot_product(true);
            let int64 = instance.get_physical_device_features(physical).shader_int64 != 0;
            let base = vk::PhysicalDeviceFeatures::default().shader_int64(int64);
            let memory = instance.get_physical_device_memory_properties(physical);
            let create = vk::DeviceCreateInfo::default()
                .enabled_features(&base)
                .queue_create_infos(&queues)
                .push_next(&mut features);
            let device = instance
                .create_device(physical, &create, None)
                .map_err(err)?;
            let props = instance.get_physical_device_properties(physical);
            let mut gpu = Self {
                _loader: loader,
                queue: device.get_device_queue(family, 0),
                device,
                name: info.name,
                max_storage: props.limits.max_storage_buffer_range,
                memory,
                int64,
                layout: Default::default(),
                pipelines: Vec::new(),
                set_layout: Default::default(),
                descriptors: Default::default(),
                set: Default::default(),
                pool: Default::default(),
                cmd: Default::default(),
                vram: Default::default(),
                staging: Default::default(),
                mapped: Mapped(std::ptr::null_mut()),
                staging_end: Cell::new(0),
                arena_dirty: Cell::new(false),
                privacy: PrivacyMode::default(),
                queries: Default::default(),
                profile: profile::Profile::enabled(),
                fence: Default::default(),
                period: f64::from(props.limits.timestamp_period),
                valid_bits,
            };
            gpu.setup(family, gram_wave32)?;
            gpu.fence = gpu
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(err)?;
            Ok(gpu)
        }
    }

    unsafe fn setup(&mut self, family: u32, gram_wave32: bool) -> Result<()> {
        let d = &self.device;
        use vk::MemoryPropertyFlags as M;
        self.vram.create(d, &self.memory, M::DEVICE_LOCAL, BYTES)?;
        self.staging.create(
            d,
            &self.memory,
            M::HOST_VISIBLE | M::HOST_CACHED | M::HOST_COHERENT,
            BYTES,
        )?;
        self.mapped = Mapped(
            d.map_memory(self.staging.memory, 0, BYTES, vk::MemoryMapFlags::empty())
                .map_err(err)?
                .cast(),
        );
        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let compute = vk::ShaderStageFlags::COMPUTE;
        let bindings = [0, 1, 2].map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(storage)
                .descriptor_count(1)
                .stage_flags(compute)
        });
        self.set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(err)?;
        let sets = [self.set_layout];
        let push = [vk::PushConstantRange::default()
            .size(128)
            .stage_flags(compute)];
        self.layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(&push),
                None,
            )
            .map_err(err)?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(storage)
            .descriptor_count(bindings.len() as u32)];
        self.descriptors = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .map_err(err)?;
        self.set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptors)
                    .set_layouts(&sets),
            )
            .map_err(err)?[0];
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(self.vram.handle)
            .range(BYTES)];
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .descriptor_type(storage)
                .buffer_info(&info)],
            &[],
        );
        self.bind_aux(None);
        self.bind_digits(None);
        self.pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
            .map_err(err)?;
        self.cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .command_buffer_count(1),
            )
            .map_err(err)?[0];
        self.queries = d
            .create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(self.query_count()),
                None,
            )
            .map_err(err)?;
        for (kernel, bytes) in SHADERS.iter().enumerate() {
            if !self.int64
                && matches!(
                    kernel,
                    PM60 | SPECTRUM
                        | TREE_DOT
                        | QUOTIENT_DOT
                        | RADIX_INIT
                        | RADIX_BIND
                        | RADIX_GRID
                        | DIGIT_PARTIAL
                        | DIGIT_DOT
                        | DIGIT_INIT
                        | DIGIT_HIST
                        | DIGIT_BINS
                        | DIGIT_GRID
                        | DIGIT_BIND
                        | QWEN4
                        | W0_GRAM
                        | W0_GRID
                        | W0_BIND
                        | W0_MATRIX
                        | W0_Z
                        | W0_PROJECTION
                        | W0_CONTRACT
                        | B4_ADJOINT
                )
            {
                self.pipelines.push(vk::Pipeline::null());
                continue;
            }
            let words = ash::util::read_spv(&mut Cursor::new(*bytes)).map_err(|e| e.to_string())?;
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(err)?;
            let mut wave = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(compute)
                .module(module)
                .name(c"main");
            // Gram can use the native subgroup size on devices limited
            // to four waves. All shuffle networks require full wave32.
            if kernel != GRAM_BIN1 || gram_wave32 {
                stage = stage
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut wave);
            }
            let result = d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .layout(self.layout)
                    .stage(stage)],
                None,
            );
            d.destroy_shader_module(module, None);
            match result {
                Ok(pipes) => self.pipelines.extend(pipes),
                Err((pipes, e)) => {
                    self.pipelines.extend(pipes);
                    return Err(err(e));
                }
            }
        }
        Ok(())
    }

    // Binding 1 holds the trace or retained digits between submissions.
    // Replay aliases it to the arena so both shader paths have valid buffers.
    pub fn bind_aux(&self, storage: Option<&Storage<'_>>) {
        self.bind_storage(1, storage);
    }

    // The resident range pass needs the immutable digits alongside
    // its mutable rows. Other passes leave this binding on the arena.
    pub fn bind_digits(&self, storage: Option<&Storage<'_>>) {
        self.bind_storage(2, storage);
    }

    fn bind_storage(&self, binding: u32, storage: Option<&Storage<'_>>) {
        let (buf, bytes) = storage.map_or((self.vram.handle, BYTES), |s| {
            (s.buffer.handle, 4 * u64::from(s.words))
        });
        let info = [vk::DescriptorBufferInfo::default().buffer(buf).range(bytes)];
        unsafe {
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)],
                &[],
            );
        }
    }

    pub fn store(&self, dst: &Storage<'_>, offset: u32, src: Range<u32>) {
        assert!(src.end <= ARENA_WORDS && offset as usize + src.len() <= dst.words as usize);
        self.barrier();
        let end = self.profile_start("store", src.len());
        unsafe {
            self.device.cmd_copy_buffer(
                self.cmd,
                self.vram.handle,
                dst.buffer.handle,
                &[copy(src).dst_offset(u64::from(offset) * 4)],
            );
        }
        self.profile_end(end);
    }

    pub fn load(&self, src: &Storage<'_>, range: Range<u32>, offset: u32) {
        assert!(range.end <= src.words && offset as usize + range.len() <= ARENA_WORDS as usize);
        self.barrier();
        let region = vk::BufferCopy::default()
            .src_offset(u64::from(range.start) * 4)
            .dst_offset(u64::from(offset) * 4)
            .size(range.len() as u64 * 4);
        let end = self.profile_start("load", range.len());
        unsafe {
            self.device
                .cmd_copy_buffer(self.cmd, src.buffer.handle, self.vram.handle, &[region]);
        }
        self.profile_end(end);
    }

    fn touch_staging(&self, end: u32) {
        assert!(end <= ARENA_WORDS);
        if self.privacy == PrivacyMode::ZkConstantTime {
            self.staging_end.set(self.staging_end.get().max(end));
        }
    }

    /// Streams may OR bits into their outputs and leave padding untouched.
    pub fn inputs(&mut self, range: Range<u32>) -> &mut [u32] {
        assert!(range.start <= range.end);
        self.touch_staging(range.end);
        // SAFETY: the mapping is idle, exclusively borrowed and initialized here.
        unsafe {
            let dst = self.mapped.0.add(range.start as usize);
            dst.write_bytes(0, range.len());
            slice::from_raw_parts_mut(dst, range.len())
        }
    }

    pub fn upload(&self, offset: u32, words: &[u32]) {
        assert!(offset <= ARENA_WORDS && words.len() <= (ARENA_WORDS - offset) as usize);
        self.touch_staging(offset + words.len() as u32);
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr(),
                self.mapped.0.add(offset as usize),
                words.len(),
            );
        }
    }

    /// Input digits form a dense, word-aligned byte stream.
    pub fn upload_bytes(&self, offset: u32, bytes: &[i8]) {
        assert!(bytes.len().is_multiple_of(4));
        assert!(offset <= ARENA_WORDS && bytes.len() / 4 <= (ARENA_WORDS - offset) as usize);
        self.touch_staging(offset + (bytes.len() / 4) as u32);
        // SAFETY: each byte of the checked, idle staging range is overwritten.
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.mapped.0.add(offset as usize).cast(),
                bytes.len(),
            );
        }
        #[cfg(target_endian = "big")]
        for (j, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
            self.upload(
                offset + j as u32,
                &[u32::from_le_bytes(chunk.map(|v| v as u8))],
            );
        }
    }

    /// Pack straight into staging. The input need only be aligned for i16.
    pub fn upload_digits(&self, offset: u32, digits: &[i16]) -> Result<u32> {
        let (pairs, tail) = digits.as_chunks::<2>();
        if !tail.is_empty() || offset as usize + pairs.len() > ARENA_WORDS as usize {
            return Err("unaligned or oversized digit upload".into());
        }
        let end = offset + pairs.len() as u32;
        self.touch_staging(end);
        // SAFETY: the checked destination is idle and does not alias the input.
        unsafe {
            let dst = self.mapped.0.add(offset as usize);
            for (i, &[lo, hi]) in pairs.iter().enumerate() {
                dst.add(i)
                    .write(lo as u16 as u32 | ((hi as u16 as u32) << 16));
            }
        }
        Ok(end)
    }

    pub fn upload_u64(&self, words: &[u64]) -> u32 {
        self.upload_at(0, words)
    }

    pub fn upload_e4(&self, offset: u32, values: &[spliff_core::E4]) -> u32 {
        const _: () = assert!(size_of::<spliff_core::E4>() == 32);
        // SAFETY: repr(C) E4 contains four initialized u64s without padding.
        let words = unsafe { slice::from_raw_parts(values.as_ptr().cast(), values.len() * 4) };
        self.upload_at(offset, words)
    }

    fn upload_at(&self, offset: u32, words: &[u64]) -> u32 {
        assert!(offset <= ARENA_WORDS && words.len() <= (ARENA_WORDS - offset) as usize / 2);
        let end = offset + 2 * words.len() as u32;
        self.touch_staging(end);
        // SAFETY: each checked destination pair is aligned for u32.
        unsafe {
            let dst = self.mapped.0.add(offset as usize).cast::<[u32; 2]>();
            for (i, &word) in words.iter().enumerate() {
                dst.add(i).write([word as u32, (word >> 32) as u32]);
            }
        }
        end
    }

    /// Borrow a completed download until the next use of the queue or mapping.
    pub fn read(&mut self, range: Range<u32>) -> &[u32] {
        assert!(range.start <= range.end && range.end <= ARENA_WORDS);
        unsafe { slice::from_raw_parts(self.mapped.0.add(range.start as usize), range.len()) }
    }

    pub fn begin(&self, upload: Range<u32>, clear: Range<u32>) -> Result<()> {
        if self.privacy == PrivacyMode::ZkConstantTime {
            self.arena_dirty.set(true);
        }
        unsafe {
            let d = &self.device;
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                .map_err(err)?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(err)?;
            if let Some(profile) = &self.profile {
                profile.borrow_mut().pending.clear();
            }
            d.cmd_reset_query_pool(self.cmd, self.queries, 0, self.query_count());
            if !upload.is_empty() {
                self.copy_upload(upload);
            }
            self.clear(clear);
            d.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            self.barrier();
            self.stamp(0);
        }
        Ok(())
    }

    pub fn copy_upload(&self, range: Range<u32>) {
        let end = self.profile_start("upload", range.len());
        unsafe {
            self.device.cmd_copy_buffer(
                self.cmd,
                self.staging.handle,
                self.vram.handle,
                &[copy(range)],
            );
        }
        self.profile_end(end);
    }

    pub fn copy_download(&self, range: Range<u32>) {
        self.touch_staging(range.end);
        self.barrier();
        let end = self.profile_start("readback", range.len());
        unsafe {
            self.device.cmd_copy_buffer(
                self.cmd,
                self.vram.handle,
                self.staging.handle,
                &[copy(range)],
            );
        }
        self.profile_end(end);
    }

    pub fn clear(&self, clear: Range<u32>) {
        assert!(clear.end <= ARENA_WORDS);
        self.fill_zero(self.vram.handle, clear);
    }

    fn fill_zero(&self, buffer: vk::Buffer, words: Range<u32>) {
        const CHUNK: u32 = 64 << 20;
        for start in (words.start..words.end).step_by(CHUNK as usize) {
            let count = (words.end - start).min(CHUNK);
            unsafe {
                self.device.cmd_fill_buffer(
                    self.cmd,
                    buffer,
                    u64::from(start) * 4,
                    u64::from(count) * 4,
                    0,
                );
            }
        }
    }

    pub fn dispatch(&self, kernel: usize, params: &[u32], x: u32, y: u32) {
        assert!(params.len() <= 32 && x <= 65535 && y <= 65535);
        unsafe {
            let bytes =
                slice::from_raw_parts(params.as_ptr().cast(), std::mem::size_of_val(params));
            self.device.cmd_bind_pipeline(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipelines[kernel],
            );
            self.device.cmd_push_constants(
                self.cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            let end = self.profile_dispatch(kernel);
            self.device.cmd_dispatch(self.cmd, x, y, 1);
            self.profile_end(end);
        }
    }

    pub fn barrier(&self) {
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        unsafe {
            self.device.cmd_pipeline_barrier(
                self.cmd,
                S::ALL_COMMANDS,
                S::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(A::MEMORY_WRITE)
                    .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)],
                &[],
                &[],
            );
        }
    }

    pub fn stamp(&self, i: u32) {
        unsafe {
            self.device.cmd_write_timestamp(
                self.cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.queries,
                i,
            );
        }
    }

    pub fn finish(&self, download: Range<u32>) -> Result<[f64; 3]> {
        unsafe {
            let d = &self.device;
            self.barrier();
            self.stamp(2);
            if !download.is_empty() {
                self.touch_staging(download.end);
                let end = self.profile_start("readback", download.len());
                d.cmd_copy_buffer(
                    self.cmd,
                    self.vram.handle,
                    self.staging.handle,
                    &[copy(download)],
                );
                self.profile_end(end);
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)],
                    &[],
                    &[],
                );
            }
            self.stamp(3);
            self.submit()?;
            // The fence already covers all four timestamps. A missing
            // stamp must report NOT_READY rather than wait indefinitely.
            let mut t = [0u64; 4];
            d.get_query_pool_results(self.queries, 0, &mut t, vk::QueryResultFlags::TYPE_64)
                .map_err(err)?;
            let mask = u64::MAX >> (64 - self.valid_bits);
            self.collect_profile(mask)?;
            Ok(std::array::from_fn(|i| {
                (t[i + 1].wrapping_sub(t[i]) & mask) as f64 * self.period * 1e-6
            }))
        }
    }
    fn submit(&self) -> Result<()> {
        unsafe {
            let d = &self.device;
            d.end_command_buffer(self.cmd).map_err(err)?;
            self.record_submission();
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[self.cmd])],
                self.fence,
            )
            .map_err(err)?;
            if let Err(e) = d.wait_for_fences(&[self.fence], true, u64::MAX) {
                // Even on a wait error, retire submitted work before cleanup.
                d.queue_wait_idle(self.queue).map_err(err)?;
                d.reset_fences(&[self.fence]).map_err(err)?;
                return Err(err(e));
            }
            d.reset_fences(&[self.fence]).map_err(err)
        }
    }

    fn wipe_buffers(&self, buffers: impl IntoIterator<Item = (vk::Buffer, u32)>) -> Result<()> {
        let mut buffers = buffers.into_iter().peekable();
        if buffers.peek().is_none() {
            return Ok(());
        }
        unsafe {
            let d = &self.device;
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                .map_err(err)?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(err)?;
        }
        for (buffer, words) in buffers {
            self.fill_zero(buffer, 0..words);
        }
        self.submit()
    }

    fn scrub(&self) -> Result<()> {
        // Wipe host writes even when a submission or the device wipe fails.
        let words = self.staging_end.replace(0) as usize;
        if words != 0 {
            // SAFETY: the queue is idle and the entire prefix is mapped. Volatile
            // array stores also cover gaps between disjoint transfer ranges.
            unsafe {
                let dst = self.mapped.0;
                for i in 0..words / 64 {
                    dst.cast::<[u32; 64]>().add(i).write_volatile([0; 64]);
                }
                for i in words / 64 * 64..words {
                    dst.add(i).write_volatile(0);
                }
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        }
        if self.arena_dirty.get() {
            self.wipe_buffers([(self.vram.handle, ARENA_WORDS)])?;
            self.arena_dirty.set(false);
        }
        Ok(())
    }
}

fn copy(r: Range<u32>) -> vk::BufferCopy {
    assert!(r.end <= ARENA_WORDS);
    let offset = u64::from(r.start) * 4;
    vk::BufferCopy::default()
        .src_offset(offset)
        .dst_offset(offset)
        .size(r.len() as u64 * 4)
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = &self.device;
            if let Err(e) = d.device_wait_idle() {
                eprintln!("Vulkan device wait failed during cleanup: {e:?}");
            }
            if let Err(msg) = self.scrub() {
                eprintln!("Vulkan arena scrub failed during cleanup: {msg}");
            }
            d.destroy_command_pool(self.pool, None);
            d.destroy_query_pool(self.queries, None);
            d.destroy_fence(self.fence, None);
            for &p in &self.pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            if !self.mapped.0.is_null() {
                d.unmap_memory(self.staging.memory);
            }
            for b in [&self.vram, &self.staging] {
                d.destroy_buffer(b.handle, None);
                d.free_memory(b.memory, None);
            }
            d.destroy_device(None);
        }
    }
}
