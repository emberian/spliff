//! Minimal typed Objective-C bridge. New/create results are owned. Command
//! buffers and encoders are autoreleased, scoped to the calling thread's pool.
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

// Generate the host dispatch index and library entry point together.
macro_rules! kernels {
    ($($name:ident),+ $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone,Copy,Debug)]
        pub(super) enum Kernel { $($name),+ }
        const NAMES: &[&str] = &[$(stringify!($name)),+];
    }
}
kernels! {
    bitslice_trace_32,
    pack_columns,
    pack_cone,
    b4_ntt_commit_1pass,
    gram_popcount_simd,
    b4_reduce,
    b4_ntt_stripe,
    b4_rank_stripe,
    b4_finish_stripe,
    compact_trace_metal,
    hot_indices,
    hot_gather,
    compiled_table,
    bin1_packed,
    fold_packed,
    standalone_project,
    standalone_fold,
}

pub(super) struct Device {
    device: Object,
    queue: Object,
    pipelines: Vec<(Object, usize)>,
}
// MTLDevice, MTLCommandQueue and immutable pipeline states support concurrent
// use. Encoders, buffers and autorelease pools are local to each invocation.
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
            let mut pipelines = Vec::new();
            for &name in NAMES {
                let f = Object::new(
                    msg!(lib.id(),"newFunctionWithName:"=>Id,string(name)=>Id),
                    name,
                    null_mut(),
                )?;
                let state = msg!(d,"newComputePipelineStateWithFunction:error:"=>Id,f.id()=>Id,&mut e=>*mut Id);
                let pipeline = Object::new(state, name, e)?;
                if msg!(state,"threadExecutionWidth"=>usize) != 32 {
                    return Err(format!("{name} requires 32-lane SIMD groups"));
                }
                pipelines.push((pipeline, msg!(state,"maxTotalThreadsPerThreadgroup"=>usize)));
            }
            Ok(Self {
                device,
                queue,
                pipelines,
            })
        }
    }

    pub fn buffer(&self, words: usize) -> Buffer {
        let bytes = words.max(1).checked_mul(4).unwrap();
        let raw = unsafe {
            msg!(self.device.id(),"newBufferWithLength:options:"=>Id,bytes=>usize,0=>usize)
        };
        let obj = Object::new(raw, "shared buffer", null_mut()).unwrap();
        let ptr = unsafe { msg!(obj.id(),"contents"=>*mut u32) };
        Buffer {
            _obj: obj,
            ptr: NonNull::new(ptr).unwrap(),
            words,
            owned: true,
        }
    }
    pub fn upload(&self, data: &[u32]) -> Buffer {
        let mut buf = self.buffer(data.len());
        buf.write(data);
        buf
    }

    /// Borrow page-aligned storage for a synchronous dispatch. The
    /// allocation must stay live and free of conflicting references
    /// until all commands and the buffer have been released.
    pub unsafe fn shared(&self, ptr: *mut u32, words: usize) -> Option<Buffer> {
        let bytes = words.checked_mul(4)?;
        if bytes == 0 || (ptr as usize | bytes) % 16384 != 0 {
            return None;
        }
        let raw = msg!(self.device.id(),"newBufferWithBytesNoCopy:length:options:deallocator:"=>Id,
            ptr=>*mut u32,bytes=>usize,0=>usize,null_mut()=>Id);
        Some(Buffer {
            _obj: Object(NonNull::new(raw)?),
            ptr: NonNull::new(ptr)?,
            words,
            owned: false,
        })
    }

    pub fn commands<'a>(&'a self, _pool: &'a Pool) -> Commands<'a> {
        unsafe {
            let cmd = msg!(self.queue.id(),"commandBuffer"=>Id);
            assert!(!cmd.is_null());
            let enc = msg!(cmd,"computeCommandEncoder"=>Id);
            assert!(!enc.is_null());
            Commands {
                device: self,
                cmd,
                enc,
                ended: false,
            }
        }
    }
}

pub(super) struct Buffer {
    _obj: Object,
    ptr: NonNull<u32>,
    words: usize,
    owned: bool,
}
impl Buffer {
    pub fn len(&self) -> usize {
        self.words
    }
    pub fn write(&mut self, data: &[u32]) {
        assert!(data.len() <= self.words);
        unsafe {
            self.ptr
                .as_ptr()
                .copy_from_nonoverlapping(data.as_ptr(), data.len())
        };
    }
    /// Caller must have waited for the last GPU writer. Concurrent GPU
    /// readers are OK on unified shared storage.
    pub unsafe fn read(&self, n: usize) -> &[u32] {
        assert!(n <= self.words);
        std::slice::from_raw_parts(self.ptr.as_ptr(), n)
    }
    /// Zero-fill owned shared storage before release. Borrowed no-copy
    /// buffers belong to the caller and are left untouched.
    pub fn scrub(&mut self) {
        if self.owned && self.words != 0 {
            // SAFETY: owned shared buffer of `self.words` u32s with no live GPU writers.
            unsafe {
                std::ptr::write_bytes(self.ptr.as_ptr(), 0, self.words);
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
            std::hint::black_box(self.ptr.as_ptr());
        }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        self.scrub();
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
    pub unsafe fn dispatch(
        &mut self,
        kernel: Kernel,
        buffers: &[&'a Buffer],
        groups: [usize; 3],
        threads: usize,
    ) {
        let (state, max) = &self.device.pipelines[kernel as usize];
        assert!(
            threads <= *max,
            "Metal pipeline {kernel:?} supports only {max} threads"
        );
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
