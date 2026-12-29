//! 16384-byte Apple Silicon page-aligned zero-copy buffers (`MTLResourceStorageModeShared`),
//! exclusive `flock` benchmark lock on `.benchmark.lock`, and peak RSS memory reporting.

use std::fs::OpenOptions;
use std::ops::{Deref, DerefMut};
use std::os::unix::io::AsRawFd;
use std::ptr::NonNull;
use std::slice;

pub const APPLE_PAGE_SIZE: usize = 16384;

const LOCK_EX: i32 = 2;
const LOCK_UN: i32 = 8;
const RUSAGE_SELF: i32 = 0;

#[repr(C)]
struct TimeVal {
    tv_sec: i64,
    tv_usec: i64,
}

#[repr(C)]
struct RUsage {
    ru_utime: TimeVal,
    ru_stime: TimeVal,
    ru_maxrss: i64,
    ru_ixrss: i64,
    ru_idrss: i64,
    ru_isrss: i64,
    ru_minflt: i64,
    ru_majflt: i64,
    ru_nswap: i64,
    ru_inblock: i64,
    ru_oublock: i64,
    ru_msgsnd: i64,
    ru_msgrcv: i64,
    ru_nsignals: i64,
    ru_nvcsw: i64,
    ru_nivcsw: i64,
}

extern "C" {
    fn posix_memalign(memptr: *mut *mut core::ffi::c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut core::ffi::c_void);
    fn flock(fd: i32, operation: i32) -> i32;
    fn getrusage(who: i32, r_usage: *mut RUsage) -> i32;
}

/// Exclusive `flock` guard ensuring uncontended M2 Max CPU + 38-core Metal GPU benchmarks.
pub struct BenchFlockGuard {
    file: std::fs::File,
}

impl BenchFlockGuard {
    pub fn acquire(path: &str) -> Self {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(path)
            .expect("Failed to open .benchmark.lock");
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
        assert_eq!(rc, 0, "flock(LOCK_EX) failed on {}", path);
        Self { file }
    }
}

impl Drop for BenchFlockGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

/// Returns peak resident set size (RSS) in MiB (on macOS `ru_maxrss` is reported in bytes).
pub fn peak_rss_mib() -> f64 {
    let mut usage: RUsage = unsafe { core::mem::zeroed() };
    let rc = unsafe { getrusage(RUSAGE_SELF, &mut usage) };
    if rc == 0 {
        (usage.ru_maxrss as f64) / (1024.0 * 1024.0)
    } else {
        0.0
    }
}

pub struct AlignedBuf<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    alloc_bytes: usize,
}

unsafe impl<T: Copy + Send> Send for AlignedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedBuf<T> {}

impl<T: Copy> AlignedBuf<T> {
    pub fn new_zeroed(len: usize) -> Self {
        let elem_size = core::mem::size_of::<T>();
        assert!(elem_size > 0);
        let raw_bytes = len
            .checked_mul(elem_size)
            .expect("AlignedBuf size overflow");
        let alloc_bytes = if raw_bytes == 0 {
            APPLE_PAGE_SIZE
        } else {
            raw_bytes
                .checked_next_multiple_of(APPLE_PAGE_SIZE)
                .expect("page alignment overflow")
        };
        let mut raw_ptr: *mut core::ffi::c_void = core::ptr::null_mut();
        let rc = unsafe { posix_memalign(&mut raw_ptr, APPLE_PAGE_SIZE, alloc_bytes) };
        assert_eq!(rc, 0, "posix_memalign failed with code {}", rc);
        assert!(!raw_ptr.is_null());
        unsafe {
            core::ptr::write_bytes(raw_ptr as *mut u8, 0, alloc_bytes);
        }
        Self {
            ptr: NonNull::new(raw_ptr as *mut T).unwrap(),
            len,
            alloc_bytes,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn alloc_bytes(&self) -> usize {
        self.alloc_bytes
    }

    #[inline]
    pub fn as_mut_void(&mut self) -> *mut core::ffi::c_void {
        self.ptr.as_ptr() as *mut core::ffi::c_void
    }

    #[inline]
    pub fn as_const_void(&self) -> *const core::ffi::c_void {
        self.ptr.as_ptr() as *const core::ffi::c_void
    }
}

impl<T: Copy> Deref for AlignedBuf<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> DerefMut for AlignedBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        unsafe {
            free(self.ptr.as_ptr() as *mut core::ffi::c_void);
        }
    }
}
