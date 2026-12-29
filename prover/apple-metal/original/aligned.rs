//! 16384-byte Apple Silicon VM page-aligned buffer for zero-copy Metal `MTLResourceStorageModeShared`
//! (`newBufferWithBytesNoCopy`) and 128-bit ARM64 NEON vector loads.

use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;

pub const APPLE_PAGE_SIZE: usize = 16384;

extern "C" {
    fn posix_memalign(memptr: *mut *mut core::ffi::c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut core::ffi::c_void);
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
        let raw_bytes = len.checked_mul(elem_size).expect("AlignedBuf size overflow");
        let alloc_bytes = if raw_bytes == 0 {
            APPLE_PAGE_SIZE
        } else {
            (raw_bytes + APPLE_PAGE_SIZE - 1) & !(APPLE_PAGE_SIZE - 1)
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
