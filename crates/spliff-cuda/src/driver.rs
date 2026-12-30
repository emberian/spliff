//! Minimal CUDA driver ABI. The session owns all its allocations and the module.
//! A caller must serialize access and bind the primary context on each calling thread.
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr::{null_mut, NonNull};

pub type Result<T> = std::result::Result<T, String>;
pub type DevicePtr = u64;
type Handle = *mut c_void;
type Status = c_int;

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> Handle;
    fn dlsym(handle: Handle, symbol: *const c_char) -> Handle;
    fn dlclose(handle: Handle) -> c_int;
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExA(name: *const c_char, file: Handle, flags: u32) -> Handle;
    fn GetProcAddress(handle: Handle, symbol: *const c_char) -> Handle;
    fn FreeLibrary(handle: Handle) -> c_int;
}

struct Library(#[cfg(any(unix, windows))] Handle);
impl Library {
    fn open() -> Result<Self> {
        #[cfg(unix)]
        for path in [c"libcuda.so.1", c"/usr/lib/wsl/lib/libcuda.so.1"] {
            if let Some(h) = NonNull::new(unsafe { dlopen(path.as_ptr(), 2) }) {
                return Ok(Self(h.as_ptr()));
            }
        }
        #[cfg(windows)]
        if let Some(h) = NonNull::new(unsafe {
            // LOAD_LIBRARY_SEARCH_SYSTEM32
            LoadLibraryExA(c"nvcuda.dll".as_ptr(), null_mut(), 0x800)
        }) {
            return Ok(Self(h.as_ptr()));
        }
        Err("CUDA driver unavailable".into())
    }

    fn get(&self, name: &CStr) -> Result<Handle> {
        #[cfg(unix)]
        let p = unsafe { dlsym(self.0, name.as_ptr()) };
        #[cfg(windows)]
        let p = unsafe { GetProcAddress(self.0, name.as_ptr()) };
        #[cfg(not(any(unix, windows)))]
        let p: Handle = null_mut();
        NonNull::new(p)
            .map(|p| p.as_ptr())
            .ok_or_else(|| format!("missing CUDA symbol {name:?}"))
    }
}

#[cfg(any(unix, windows))]
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            #[cfg(unix)]
            dlclose(self.0);
            #[cfg(windows)]
            FreeLibrary(self.0);
        }
    }
}

macro_rules! api {
    ($($name:ident($($t:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api {
            _lib: Library,
            $($name: unsafe extern "system" fn($($t),*) -> Status,)*
        }
        impl Api {
            fn load() -> Result<Self> {
                let lib = Library::open()?;
                Ok(Self {
                    $($name: unsafe {
                        let sym = CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).unwrap();
                        std::mem::transmute::<Handle, unsafe extern "system" fn($($t),*) -> Status>(lib.get(sym)?)
                    },)*
                    _lib: lib,
                })
            }
        }
    };
}
api! {
    cuInit(c_uint);
    cuDeviceGet(*mut c_int, c_int);
    cuDeviceGetAttribute(*mut c_int, c_int, c_int);
    cuDevicePrimaryCtxRetain(*mut Handle, c_int);
    cuDevicePrimaryCtxRelease_v2(c_int);
    cuCtxGetCurrent(*mut Handle);
    cuCtxSetCurrent(Handle);
    cuModuleLoadDataEx(*mut Handle, *const c_void, c_uint, *mut c_int, *mut Handle);
    cuModuleUnload(Handle);
    cuModuleGetFunction(*mut Handle, Handle, *const c_char);
    cuMemAlloc_v2(*mut DevicePtr, usize);
    cuMemFree_v2(DevicePtr);
    cuMemHostAlloc(*mut Handle, usize, c_uint);
    cuMemFreeHost(Handle);
    cuMemcpyHtoDAsync_v2(DevicePtr, *const c_void, usize, Handle);
    cuMemcpyDtoHAsync_v2(Handle, DevicePtr, usize, Handle);
    cuMemsetD8Async(DevicePtr, u8, usize, Handle);
    cuLaunchKernel(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut Handle, *mut Handle);
    cuStreamCreate(*mut Handle, c_uint);
    cuStreamSynchronize(Handle);
    cuStreamDestroy_v2(Handle);
    cuEventCreate(*mut Handle, c_uint);
    cuEventDestroy_v2(Handle);
    cuEventRecord(Handle, Handle);
    cuEventSynchronize(Handle);
    cuEventElapsedTime(*mut f32, Handle, Handle);
    cuStreamWaitEvent(Handle, Handle, c_uint);
    cuGetErrorName(Status, *mut *const c_char);
}

impl Api {
    fn check(&self, code: Status, name: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut reason = std::ptr::null();
        let msg = unsafe {
            if (self.cuGetErrorName)(code, &mut reason) == 0 && !reason.is_null() {
                CStr::from_ptr(reason).to_string_lossy()
            } else {
                "unknown".into()
            }
        };
        Err(format!("{name}: {msg} ({code})"))
    }
}
macro_rules! call {
    ($api:expr, $fn:ident($($arg:expr),*)) => {{
        let api = &$api;
        api.check(unsafe { (api.$fn)($($arg),*) }, stringify!($fn))
    }}
}

pub struct ContextGuard {
    previous: Handle,
    set: unsafe extern "system" fn(Handle) -> Status,
}
impl Drop for ContextGuard {
    fn drop(&mut self) {
        let code = unsafe { (self.set)(self.previous) };
        if code != 0 {
            eprintln!("CUDA context restore failed ({code})");
        }
    }
}

#[derive(Copy, Clone)]
pub struct Function(Handle);
#[derive(Copy, Clone)]
pub struct Event(Handle);
#[derive(Copy, Clone)]
pub struct Stream(Handle);

pub struct Driver {
    api: Api,
    device: c_int,
    context: Handle,
    module: Handle,
    streams: Vec<Stream>,
    events: Vec<Event>,
    /// Base address and size in bytes.
    allocations: Vec<(DevicePtr, usize)>,
    pinned: Vec<(Handle, usize)>,
    // Only a completed readback or drain permits teardown without waiting.
    pub idle: bool,
    pub needs_scrub: bool,
}

/// The device steps of giving a buffer back, so that their order can be
/// tested without a device.
pub trait Retire {
    /// Queue a zero fill of the whole allocation that starts at `ptr`.
    fn wipe(&mut self, ptr: DevicePtr) -> Result<()>;
    /// Wait until every queued fill has run.
    fn settle(&mut self) -> Result<()>;
    fn free(&mut self, ptr: DevicePtr) -> Result<()>;
}

/// Zero every buffer and wait. A failed fill does not stop the others.
/// Returns which fills were queued and whether the wait succeeded.
fn wipe_each(
    dev: &mut impl Retire,
    buffers: &[DevicePtr],
    status: &mut Result<()>,
) -> (Vec<bool>, bool) {
    let mut note = |r: Result<()>| {
        let ok = r.is_ok();
        if status.is_ok() {
            *status = r;
        }
        ok
    };
    let queued = buffers.iter().map(|&p| note(dev.wipe(p))).collect();
    let settled = note(dev.settle());
    (queued, settled)
}

/// Zero `buffers` in place. Every fill is attempted. Returns the first error.
pub fn wipe_all(dev: &mut impl Retire, buffers: &[DevicePtr]) -> Result<()> {
    let mut status = Ok(());
    wipe_each(dev, buffers, &mut status);
    status
}

/// Release idle structural-mode buffers without launching a fill or a wait.
pub fn free_all(dev: &mut impl Retire, buffers: &[DevicePtr]) -> Result<()> {
    let mut status = Ok(());
    for &ptr in buffers {
        status = status.and(dev.free(ptr));
    }
    status
}

/// Zero `buffers`, wait, then free them. Every fill and every permitted
/// free is attempted. A buffer is freed only after its fill has run: when
/// the fill or the wait fails it stays allocated, and `Driver::drop`
/// retries the wipe before releasing the context. Returns the first error.
pub fn retire(dev: &mut impl Retire, buffers: &[DevicePtr]) -> Result<()> {
    let mut status = Ok(());
    let (queued, settled) = wipe_each(dev, buffers, &mut status);
    for (&ptr, queued) in buffers.iter().zip(queued) {
        if queued && settled {
            let freed = dev.free(ptr);
            if status.is_ok() {
                status = freed;
            }
        }
    }
    status
}

pub struct Cleanup<'a>(pub &'a mut Driver, pub Stream);

impl Retire for Cleanup<'_> {
    fn wipe(&mut self, ptr: DevicePtr) -> Result<()> {
        self.0.wipe(self.1, ptr)
    }
    fn settle(&mut self) -> Result<()> {
        self.0.sync(self.1)
    }
    fn free(&mut self, ptr: DevicePtr) -> Result<()> {
        self.0.free(ptr)
    }
}

impl Driver {
    pub fn new() -> Result<Self> {
        if cfg!(target_endian = "big") {
            return Err("CUDA buffers require a little-endian host".into());
        }
        static PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ampere.ptx"));
        if PTX.len() <= 1 {
            return Err("CUDA PTX unavailable. Rebuild with nvcc or SPLIFF_CUDA_PTX".into());
        }
        let api = Api::load()?;
        let mut device = 0;
        call!(api, cuInit(0))?;
        call!(api, cuDeviceGet(&mut device, 0))?;
        let (mut major, mut minor) = (0, 0);
        call!(api, cuDeviceGetAttribute(&mut major, 75, device))?;
        call!(api, cuDeviceGetAttribute(&mut minor, 76, device))?;
        if (major, minor) < (8, 6) {
            return Err(format!(
                "sm_86 PTX requires compute capability 8.6, found {major}.{minor}"
            ));
        }
        let mut context = null_mut();
        call!(api, cuDevicePrimaryCtxRetain(&mut context, device))?;
        let mut d = Self {
            api,
            device,
            context,
            module: null_mut(),
            streams: Vec::new(),
            events: Vec::new(),
            allocations: Vec::new(),
            pinned: Vec::new(),
            idle: false,
            needs_scrub: false,
        };
        let _ctx = d.bind()?;
        call!(
            d.api,
            cuModuleLoadDataEx(
                &mut d.module,
                PTX.as_ptr().cast(),
                0,
                null_mut(),
                null_mut()
            )
        )?;
        Ok(d)
    }

    // Keep this scope guard inside the lifetime of the session.
    pub fn bind(&self) -> Result<ContextGuard> {
        let mut previous = null_mut();
        call!(self.api, cuCtxGetCurrent(&mut previous))?;
        call!(self.api, cuCtxSetCurrent(self.context))?;
        Ok(ContextGuard {
            previous,
            set: self.api.cuCtxSetCurrent,
        })
    }
    pub fn function(&self, name: &CStr) -> Result<Function> {
        let mut f = null_mut();
        call!(
            self.api,
            cuModuleGetFunction(&mut f, self.module, name.as_ptr())
        )?;
        Ok(Function(f))
    }
    pub fn stream(&mut self) -> Result<Stream> {
        let mut s = null_mut();
        call!(self.api, cuStreamCreate(&mut s, 1))?;
        self.streams.push(Stream(s));
        Ok(Stream(s))
    }
    pub fn event(&mut self) -> Result<Event> {
        let mut e = null_mut();
        call!(self.api, cuEventCreate(&mut e, 0))?;
        self.events.push(Event(e));
        Ok(Event(e))
    }
    pub fn alloc(&mut self, bytes: usize) -> Result<DevicePtr> {
        let mut p = 0;
        call!(self.api, cuMemAlloc_v2(&mut p, bytes))?;
        self.allocations.push((p, bytes));
        Ok(p)
    }
    /// Release a proof-local buffer after its last stream operation.
    /// On driver failure it stays registered for session teardown.
    /// The contents are not cleared here: see `retire`.
    fn free(&mut self, ptr: DevicePtr) -> Result<()> {
        let i = self
            .allocations
            .iter()
            .position(|&(p, _)| p == ptr)
            .ok_or("unknown allocation")?;
        call!(self.api, cuMemFree_v2(ptr))?;
        self.allocations.swap_remove(i);
        Ok(())
    }
    /// Queue a zero fill of the whole allocation that starts at `ptr`.
    fn wipe(&self, s: Stream, ptr: DevicePtr) -> Result<()> {
        let &(_, bytes) = self
            .allocations
            .iter()
            .find(|&&(p, _)| p == ptr)
            .ok_or("unknown allocation")?;
        self.clear(s, ptr, bytes)
    }
    /// Zero every pinned host page after all DMA has completed.
    pub fn wipe_pinned(&self) {
        for &(p, bytes) in &self.pinned {
            // The pages are released through the driver, never by Rust,
            // so this store cannot be elided as dead.
            unsafe {
                std::ptr::write_bytes(p.cast::<u8>(), 0, bytes);
            }
        }
    }
    pub fn pin(&mut self, bytes: usize) -> Result<*mut u32> {
        let mut p = null_mut();
        call!(self.api, cuMemHostAlloc(&mut p, bytes, 0))?;
        self.pinned.push((p, bytes));
        unsafe {
            std::ptr::write_bytes(p.cast::<u8>(), 0, bytes);
        }
        Ok(p.cast())
    }
    pub fn record(&self, e: Event, s: Stream) -> Result<()> {
        call!(self.api, cuEventRecord(e.0, s.0))
    }
    pub fn wait(&self, s: Stream, e: Event) -> Result<()> {
        call!(self.api, cuStreamWaitEvent(s.0, e.0, 0))
    }
    pub fn elapsed(&self, a: Event, b: Event) -> Result<f64> {
        let mut ms = 0.0;
        call!(self.api, cuEventElapsedTime(&mut ms, a.0, b.0))?;
        Ok(ms as f64)
    }
    pub fn sync(&self, s: Stream) -> Result<()> {
        call!(self.api, cuStreamSynchronize(s.0))
    }
    pub fn sync_event(&self, e: Event) -> Result<()> {
        call!(self.api, cuEventSynchronize(e.0))
    }
    pub fn drain(&self) -> Result<()> {
        let mut status = Ok(());
        for &s in &self.streams {
            status = status.and(self.sync(s));
        }
        status
    }
    pub fn clear(&self, s: Stream, p: DevicePtr, bytes: usize) -> Result<()> {
        call!(self.api, cuMemsetD8Async(p, 0, bytes, s.0))
    }
    // Pointers are into session-owned allocations. No pinned range may be reused
    // until its last transfer has completed on the corresponding stream.
    pub unsafe fn upload(
        &self,
        s: Stream,
        p: DevicePtr,
        h: *const u32,
        words: usize,
    ) -> Result<()> {
        call!(self.api, cuMemcpyHtoDAsync_v2(p, h.cast(), words * 4, s.0))
    }
    pub unsafe fn download(
        &self,
        s: Stream,
        h: *mut u32,
        p: DevicePtr,
        words: usize,
    ) -> Result<()> {
        call!(self.api, cuMemcpyDtoHAsync_v2(h.cast(), p, words * 4, s.0))
    }
    pub unsafe fn launch(
        &self,
        f: Function,
        s: Stream,
        grid: [u32; 3],
        threads: u32,
        args: &mut [Handle],
    ) -> Result<()> {
        call!(
            self.api,
            cuLaunchKernel(
                f.0,
                grid[0],
                grid[1],
                grid[2],
                threads,
                1,
                1,
                0,
                s.0,
                args.as_mut_ptr(),
                null_mut()
            )
        )
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        let mut status = self.bind().and_then(|_ctx| {
            let drained = if self.idle { Ok(()) } else { self.drain() };
            let scrub = self.needs_scrub;
            let stream = self.streams.first().copied().unwrap_or(Stream(null_mut()));
            let buffers: Vec<_> = self.allocations.iter().map(|&(p, _)| p).collect();
            let mut cleanup = Cleanup(self, stream);
            // If draining failed, a pending writer could undo a fill. Leave
            // those allocations to the context instead of freeing them.
            let drained_ok = drained.is_ok();
            let mut result = if !scrub {
                drained.and_then(|()| free_all(&mut cleanup, &buffers))
            } else if drained_ok {
                retire(&mut cleanup, &buffers)
            } else {
                drained.and(wipe_all(&mut cleanup, &buffers))
            };
            // A stream may have reported an earlier asynchronous error.
            // Retry the wait before touching any pinned page in that case.
            let host_idle = drained_ok || self.drain().is_ok();
            if host_idle && scrub {
                self.wipe_pinned();
            }
            for e in &self.events {
                result = result.and(call!(self.api, cuEventDestroy_v2(e.0)));
            }
            for s in &self.streams {
                result = result.and(call!(self.api, cuStreamDestroy_v2(s.0)));
            }
            if host_idle {
                for &(p, _) in &self.pinned {
                    result = result.and(call!(self.api, cuMemFreeHost(p)));
                }
            }
            if !self.module.is_null() {
                result = result.and(call!(self.api, cuModuleUnload(self.module)));
            }
            result
        });
        status = status.and(call!(self.api, cuDevicePrimaryCtxRelease_v2(self.device)));
        if let Err(msg) = status {
            eprintln!("CUDA driver teardown failed: {msg}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Mock {
        log: Vec<String>,
        fail: Vec<&'static str>,
    }
    impl Mock {
        fn step(&mut self, name: String) -> Result<()> {
            let failed = self.fail.iter().any(|f| *f == name);
            self.log.push(name.clone());
            if failed {
                Err(name)
            } else {
                Ok(())
            }
        }
    }
    impl Retire for Mock {
        fn wipe(&mut self, ptr: DevicePtr) -> Result<()> {
            self.step(format!("wipe {ptr}"))
        }
        fn settle(&mut self) -> Result<()> {
            self.step("settle".into())
        }
        fn free(&mut self, ptr: DevicePtr) -> Result<()> {
            self.step(format!("free {ptr}"))
        }
    }

    #[test]
    fn structural_cleanup_only_frees_and_attempts_every_buffer() {
        let mut dev = Mock {
            fail: vec!["free 2"],
            ..Default::default()
        };
        assert_eq!(free_all(&mut dev, &[1, 2, 3]), Err("free 2".into()));
        assert_eq!(dev.log, ["free 1", "free 2", "free 3"]);
    }

    #[test]
    fn retire_zeroes_everything_before_the_first_free() {
        let mut dev = Mock::default();
        assert_eq!(retire(&mut dev, &[1, 2, 3]), Ok(()));
        assert_eq!(
            dev.log,
            ["wipe 1", "wipe 2", "wipe 3", "settle", "free 1", "free 2", "free 3"]
        );
    }

    #[test]
    fn a_failed_step_never_stops_the_others() {
        let mut dev = Mock {
            fail: vec!["wipe 2", "free 1"],
            ..Default::default()
        };
        // Buffer 2 was not zeroed, so it is kept for teardown. The failed
        // free of buffer 1 does not stop buffer 3.
        assert_eq!(retire(&mut dev, &[1, 2, 3]), Err("wipe 2".into()));
        assert_eq!(
            dev.log,
            ["wipe 1", "wipe 2", "wipe 3", "settle", "free 1", "free 3"]
        );
    }

    #[test]
    fn nothing_is_freed_when_the_fills_did_not_run() {
        let mut dev = Mock {
            fail: vec!["settle"],
            ..Default::default()
        };
        assert_eq!(retire(&mut dev, &[1, 2]), Err("settle".into()));
        assert_eq!(dev.log, ["wipe 1", "wipe 2", "settle"]);
    }

    #[test]
    fn wipe_all_attempts_every_fill_and_frees_nothing() {
        let mut dev = Mock {
            fail: vec!["wipe 1"],
            ..Default::default()
        };
        assert_eq!(wipe_all(&mut dev, &[1, 2, 3]), Err("wipe 1".into()));
        assert_eq!(dev.log, ["wipe 1", "wipe 2", "wipe 3", "settle"]);
    }
}
