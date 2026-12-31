//! Minimal typed Objective-C bridge. New/create results are owned. Command
//! buffers and encoders are autoreleased, scoped to the calling thread's pool.
use spliff_prover::ProveError;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null_mut, NonNull};

type Id = *mut c_void;
#[repr(C)]
#[derive(Clone, Copy)]
struct Size(usize, usize, usize);

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
extern "C" {}
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}
#[link(name = "Accelerate", kind = "framework")]
extern "C" {}
#[link(name = "objc")]
extern "C" {
    fn objc_getClass(s: *const c_char) -> Id;
    fn sel_registerName(s: *const c_char) -> Id;
    fn objc_msgSend();
    fn objc_release(o: Id);
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
}

// Each invocation specifies the actual method ABI, including MTLSize by value.
macro_rules! msg {
    ($o:expr,$sel:literal => $r:ty $(, $a:expr => $t:ty)*) => {{
        let f: unsafe extern "C" fn(Id,Id,$($t),*)->$r = std::mem::transmute(objc_msgSend as *const ());
        f($o,sel_registerName(concat!($sel,"\0").as_ptr().cast()),$($a),*)
    }};
}

pub(super) struct Pool(Id);
impl Pool {
    pub fn new() -> Self {
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}

struct Object(NonNull<c_void>);
impl Drop for Object {
    fn drop(&mut self) {
        unsafe { objc_release(self.id()) }
    }
}
impl Object {
    fn id(&self) -> Id {
        self.0.as_ptr()
    }
    fn new(p: Id, what: &str, error: Id) -> Result<Self, String> {
        NonNull::new(p).map(Self).ok_or_else(|| unsafe {
            let desc = msg!(error,"localizedDescription"=>Id);
            let s = msg!(desc,"UTF8String"=>*const c_char);
            if s.is_null() {
                format!("Metal failed to create {what}")
            } else {
                format!("{what}: {}", CStr::from_ptr(s).to_string_lossy())
            }
        })
    }
}

unsafe fn string(s: &str) -> Id {
    let text = CString::new(s).unwrap();
    msg!(objc_getClass(c"NSString".as_ptr()),"stringWithUTF8String:"=>Id,text.as_ptr()=>*const c_char)
}

// Register each entry point with the fixed group size its indexing assumes.
macro_rules! kernels {
    ($($(#[$attr:meta])* $name:ident => $threads:literal),+ $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone,Copy,Debug)]
        pub(super) enum Kernel { $($(#[$attr])* $name),+ }
        const KERNELS: &[(&str, usize)] = &[$($(#[$attr])* (stringify!($name), $threads)),+];
    }
}
kernels! {
    bitslice_trace_32 => 32,
    pack_columns => 32,
    pack_cone => 32,
    b4_ntt_commit_1pass => 512,
    gram_popcount_simd => 32,
    packed_hint_rows => 128,
    packed_hint_gram => 32,
    b4_reduce => 256,
    b4_ntt_stripe => 512,
    b4_rank_stripe => 256,
    b4_finish_stripe => 256,
    compact_trace_metal => 32,
    hot_indices => 32,
    hot_gather => 32,
    unpack_hints => 32,
    compiled_table => 32,
    keccak_table => 32,
    bin1_packed => 32,
    fold_packed => 32,
    standalone_project => 32,
    standalone_fold => 32,
    pm60_forward => 32,
    pm60_dot => 128,
    pm60_reduce => 128,
    digit_encode => 128,
    digit_partial => 256,
    digit_partial_sum => 256,
    digit_coins => 128,
    digit_fold => 32,
    digit_finish => 128,
    range_pack => 32,
    range_scale => 128,
    range_missing => 32,
    range_reduce => 32,
    range_hist => 128,
    range_bins => 128,
    range_quads => 32,
    range_third => 32,
    range_low => 128,
    range_grid => 32,
    range_bind => 128,
    range_restore => 128,
    w0_codes => 32,
    w0_signed => 32,
    w0_contract => 32,
    w0_grid => 32,
    w0_bind => 128,
    gram_wires => 128,
    gram_forms => 128,
    b4_adjoint => 128,
    w0_matrix => 128,
    w0_scatter => 128,
    w0_z => 128,
    w0_projection => 128,
    w0_complete => 32,
    qwen_project => 32,
    qwen_merge => 128,
    qwen_matvec => 32,
    qwen_margins => 128,
    #[cfg(feature = "spliff-apps")]
    qwen_argmax => 128,
    #[cfg(feature = "spliff-apps")]
    qwen_scores => 32,
    #[cfg(feature = "spliff-apps")]
    qwen_softmax => 32,
    #[cfg(feature = "spliff-apps")]
    qwen_context => 128,
}

pub(super) struct Device {
    device: Object,
    queue: Object,
    pipelines: Vec<Object>,
}
// MTLDevice, MTLCommandQueue and immutable pipeline states support concurrent
// use. Encoders, writable buffers and pools are local to each invocation.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    pub fn new(source: &str) -> Result<Self, String> {
        let _pool = Pool::new();
        unsafe {
            let device = Object::new(MTLCreateSystemDefaultDevice(), "device", null_mut())?;
            let d = device.id();
            if !msg!(d,"hasUnifiedMemory"=>bool) || !msg!(d,"supportsFamily:"=>bool,5002=>usize) {
                return Err("Metal 4 with unified memory required".into());
            }
            let queue = Object::new(msg!(d,"newCommandQueue"=>Id), "queue", null_mut())?;
            let opts = Object::new(
                msg!(objc_getClass(c"MTLCompileOptions".as_ptr()),"new"=>Id),
                "compile options",
                null_mut(),
            )?;
            msg!(opts.id(),"setLanguageVersion:"=>(),4<<16=>usize);
            let mut e = null_mut();
            let lib = Object::new(
                msg!(d,"newLibraryWithSource:options:error:"=>Id,string(source)=>Id,opts.id()=>Id,&mut e=>*mut Id),
                "kernel library",
                e,
            )?;
            let mut pipelines = Vec::with_capacity(KERNELS.len());
            for &(name, threads) in KERNELS {
                let f = Object::new(
                    msg!(lib.id(),"newFunctionWithName:"=>Id,string(name)=>Id),
                    name,
                    null_mut(),
                )?;
                let mut e = null_mut();
                let state = msg!(d,"newComputePipelineStateWithFunction:error:"=>Id,f.id()=>Id,&mut e=>*mut Id);
                let pipeline = Object::new(state, name, e)?;
                if msg!(state,"threadExecutionWidth"=>usize) != 32 {
                    return Err(format!("{name} requires 32-lane SIMD groups"));
                }
                let max = msg!(state,"maxTotalThreadsPerThreadgroup"=>usize);
                if threads > max {
                    return Err(format!(
                        "{name} requires {threads} threads per group, device supports {max}"
                    ));
                }
                if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
                    let bytes = msg!(state,"staticThreadgroupMemoryLength"=>usize);
                    eprintln!("pipeline {name} threads={threads} max={max} tg_bytes={bytes}");
                }
                pipelines.push(pipeline);
            }
            Ok(Self {
                device,
                queue,
                pipelines,
            })
        }
    }

    pub fn working_set(&self) -> usize {
        unsafe { msg!(self.device.id(),"recommendedMaxWorkingSetSize"=>usize) }
    }

    pub fn job(&self, privacy: spliff_core::PrivacyMode) -> Job<'_> {
        Job {
            runtime: self,
            needs_scrub: privacy == spliff_core::PrivacyMode::ZkConstantTime,
            skip_zeros: privacy == spliff_core::PrivacyMode::ZkStructuralZeroSkip,
        }
    }
}

// A device may serve concurrent proofs. Copy the policy into each owned
// allocation so its cleanup never depends on another proof's mode.
pub(super) struct Job<'a> {
    runtime: &'a Device,
    pub needs_scrub: bool,
    pub skip_zeros: bool,
}

impl Job<'_> {
    pub fn buffer(&self, words: usize) -> Buffer {
        self.try_buffer(words).expect("Metal shared buffer")
    }
    pub fn try_buffer(&self, words: usize) -> Option<Buffer> {
        let bytes = words.max(1).checked_mul(4)?;
        if bytes > unsafe { msg!(self.runtime.device.id(),"maxBufferLength"=>usize) } {
            return None;
        }
        let raw = unsafe {
            msg!(self.runtime.device.id(),"newBufferWithLength:options:"=>Id,bytes=>usize,0=>usize)
        };
        let obj = Object(NonNull::new(raw)?);
        let ptr = unsafe { msg!(obj.id(),"contents"=>*mut u32) };
        Some(Buffer {
            _obj: obj,
            ptr: NonNull::new(ptr)?,
            words,
            owned: true,
            needs_scrub: self.needs_scrub,
        })
    }
    pub fn upload(&self, data: &[u32]) -> Buffer {
        let mut buf = self.buffer(data.len());
        buf.write(data);
        buf
    }

    /// T must have no padding. Use an owned buffer for persistent inputs
    /// and for slices that cannot be mapped as complete VM pages.
    pub unsafe fn copy_input<T>(&self, data: &[T]) -> Option<Buffer> {
        let bytes = size_of_val(data);
        let dst = self.try_buffer(bytes.div_ceil(4))?;
        dst.ptr
            .as_ptr()
            .cast::<u8>()
            .copy_from_nonoverlapping(data.as_ptr().cast(), bytes);
        Some(dst)
    }

    /// Same requirements as shared, for read-only slices without padding.
    pub unsafe fn input<T>(&self, data: &[T]) -> Option<Buffer> {
        let bytes = size_of_val(data);
        if bytes.is_multiple_of(4) {
            if let Some(buf) = self.shared(data.as_ptr().cast_mut().cast(), bytes / 4) {
                return Some(buf);
            }
        }
        self.copy_input(data)
    }

    /// Borrow page-aligned storage for a synchronous dispatch. The
    /// allocation must stay live and free of conflicting references
    /// until all commands and the buffer have been released.
    pub unsafe fn shared(&self, ptr: *mut u32, words: usize) -> Option<Buffer> {
        let bytes = words.checked_mul(4)?;
        if bytes == 0 || (ptr as usize | bytes) % 16384 != 0 {
            return None;
        }
        let raw = msg!(self.runtime.device.id(),"newBufferWithBytesNoCopy:length:options:deallocator:"=>Id,
            ptr=>*mut u32,bytes=>usize,0=>usize,null_mut()=>Id);
        Some(Buffer {
            _obj: Object(NonNull::new(raw)?),
            ptr: NonNull::new(ptr)?,
            words,
            owned: false,
            needs_scrub: false,
        })
    }

    pub fn commands<'a>(&'a self, _pool: &'a Pool) -> Commands<'a> {
        unsafe {
            let cmd = msg!(self.runtime.queue.id(),"commandBuffer"=>Id);
            assert!(!cmd.is_null());
            let enc = msg!(cmd,"computeCommandEncoder"=>Id);
            assert!(!enc.is_null());
            Commands {
                device: self.runtime,
                cmd,
                enc,
                ended: false,
            }
        }
    }
}

// SAFETY: T must have u32 alignment or greater and accept every bit
// pattern. The closure must wait for all writes before returning.
pub(super) unsafe fn output<T>(
    d: &Job<'_>,
    out: &mut [T],
    live: usize,
    stage: &str,
    dispatch: impl FnOnce(&Buffer, &Pool) -> Result<f64, ProveError>,
) -> Result<(), ProveError> {
    let n = std::mem::size_of_val(out) / 4;
    let written = std::mem::size_of_val(&out[..live]) / 4;
    let ptr = out.as_mut_ptr().cast::<u32>();
    let shared = d.shared(ptr, n);
    let copy = shared.is_none();
    let dst = match shared {
        Some(b) => b,
        None => d.try_buffer(n).ok_or(ProveError::Unsupported)?,
    };
    // Drain the autorelease pool before relinquishing borrowed storage.
    let ms = dispatch(&dst, &Pool::new())?;
    if copy {
        ptr.copy_from_nonoverlapping(dst.read(written).as_ptr(), written);
    }
    if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
        eprintln!("metal {stage} shared={} gpu_ms={ms:.3}", !copy);
    }
    Ok(())
}

pub(super) struct Buffer {
    _obj: Object,
    ptr: NonNull<u32>,
    words: usize,
    owned: bool,
    needs_scrub: bool,
}
impl Buffer {
    pub fn len(&self) -> usize {
        self.words
    }
    pub fn write(&mut self, data: &[u32]) {
        self.write_at(0, data);
    }
    pub fn write_at(&mut self, offset: usize, data: &[u32]) {
        assert!(self.owned && offset <= self.words && data.len() <= self.words - offset);
        unsafe {
            self.ptr
                .as_ptr()
                .add(offset)
                .copy_from_nonoverlapping(data.as_ptr(), data.len())
        };
    }
    /// Write a signed tree stripe, which only requires two-byte alignment.
    pub fn write_rings(&mut self, first: usize, rings: &[[i16; 64]]) {
        let capacity = self.words / 32;
        assert!(self.owned && first <= capacity && rings.len() <= capacity - first);
        // SAFETY: each ring is exactly 32 words. The source need not be u32 aligned.
        unsafe {
            self.ptr.as_ptr().cast::<[i16; 64]>().add(first)
                .copy_from_nonoverlapping(rings.as_ptr(), rings.len());
        }
    }
    /// Initialize a prefix for streams that only set the live one bits.
    pub fn cleared(&mut self, n: usize) -> &mut [u32] {
        self.cleared_range(0, n)
    }
    pub fn cleared_range(&mut self, start: usize, n: usize) -> &mut [u32] {
        assert!(self.owned && start <= self.words && n <= self.words - start);
        // SAFETY: exclusive access to owned storage, initialized before borrowing.
        unsafe {
            let ptr = self.ptr.as_ptr().add(start);
            ptr.write_bytes(0, n);
            std::slice::from_raw_parts_mut(ptr, n)
        }
    }
    /// Caller must have waited for the last GPU writer. Concurrent GPU
    /// readers are OK on unified shared storage.
    pub unsafe fn read(&self, n: usize) -> &[u32] {
        self.read_range(0, n)
    }
    /// The requested range must be initialized and all its GPU writers done.
    pub unsafe fn read_range(&self, start: usize, n: usize) -> &[u32] {
        assert!(start <= self.words && n <= self.words - start);
        std::slice::from_raw_parts(self.ptr.as_ptr().add(start), n)
    }
    /// Same synchronization requirement as read. Signed and unsigned
    /// 32-bit integers have identical alignment and accept all bit patterns.
    pub unsafe fn read_signed(&self, n: usize) -> &[i32] {
        assert!(n <= self.words);
        std::slice::from_raw_parts(self.ptr.as_ptr().cast(), n)
    }
}

/// The range must be writable, exclusively held and valid when zeroed.
/// Use volatile blocks so even a final wipe immediately before free survives.
pub(super) unsafe fn wipe(mut ptr: *mut u8, bytes: usize) {
    for _ in 0..bytes / 256 {
        ptr.cast::<[u8; 256]>().write_volatile([0; 256]);
        ptr = ptr.add(256);
    }
    for i in 0..bytes % 256 {
        ptr.add(i).write_volatile(0);
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.needs_scrub {
            // SAFETY: pending commands finish before their buffers are released.
            // Borrowed no-copy allocations remain under the caller's control.
            unsafe { wipe(self.ptr.as_ptr().cast(), self.words * 4) };
        }
    }
}

pub(super) struct Commands<'a> {
    device: &'a Device,
    cmd: Id,
    enc: Id,
    ended: bool,
}
impl<'a> Commands<'a> {
    /// Buffers must match the kernel signature and grid, and any device
    /// writes must be disjoint from active CPU references until completion.
    pub unsafe fn dispatch(&mut self, kernel: Kernel, buffers: &[&'a Buffer], groups: [usize; 3]) {
        let state = &self.device.pipelines[kernel as usize];
        let threads = KERNELS[kernel as usize].1;
        msg!(self.enc,"setComputePipelineState:"=>(),state.id()=>Id);
        for (i, b) in buffers.iter().enumerate() {
            msg!(self.enc,"setBuffer:offset:atIndex:"=>(),b._obj.id()=>Id,0=>usize,i=>usize);
        }
        let [x, y, z] = groups;
        msg!(self.enc,"dispatchThreadgroups:threadsPerThreadgroup:"=>(),Size(x,y,z)=>Size,Size(threads,1,1)=>Size);
    }
    pub fn commit(mut self) -> Pending<'a> {
        self.ended = true;
        unsafe {
            msg!(self.enc,"endEncoding"=>());
            msg!(self.cmd,"commit"=>());
        }
        Pending(self)
    }
}
impl Drop for Commands<'_> {
    fn drop(&mut self) {
        if !self.ended {
            unsafe {
                msg!(self.enc,"endEncoding"=>());
            }
        }
    }
}
pub(super) struct Pending<'a>(Commands<'a>);
impl Pending<'_> {
    pub fn wait(self) -> f64 {
        let cmd = self.0.cmd;
        // The command is autoreleased into the still-live outer pool.
        drop(self);
        unsafe { (msg!(cmd,"GPUEndTime"=>f64) - msg!(cmd,"GPUStartTime"=>f64)) * 1e3 }
    }
}
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        unsafe {
            let cmd = self.0.cmd;
            msg!(cmd,"waitUntilCompleted"=>());
            if msg!(cmd,"status"=>usize) != 4 && !std::thread::panicking() {
                let err = msg!(cmd,"error"=>Id);
                panic!(
                    "{}",
                    Object::new(null_mut(), "command execution", err)
                        .err()
                        .unwrap()
                );
            }
        }
    }
}
