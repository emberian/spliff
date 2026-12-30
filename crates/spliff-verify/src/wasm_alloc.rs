//! Shared single-threaded zero-import wasm32 allocator.
use core::{
    alloc::{GlobalAlloc, Layout},
    arch::wasm32,
    cell::UnsafeCell,
    ptr,
};

struct WasmAlloc {
    free: UnsafeCell<[*mut usize; 32]>,
    bump: UnsafeCell<usize>,
    limit: UnsafeCell<usize>,
}
unsafe impl Sync for WasmAlloc {}

#[global_allocator]
static ALLOC: WasmAlloc = WasmAlloc {
    free: UnsafeCell::new([ptr::null_mut(); 32]),
    bump: UnsafeCell::new(0),
    limit: UnsafeCell::new(0),
};

// A free block can later hold an E4 or Slot8, irrespective of its
// original layout. Reject unsupported requests before rounding up.
#[inline]
fn class_for(layout: Layout) -> Option<(usize, usize)> {
    if layout.size() > 1 << 30 || layout.align() > 64 {
        return None;
    }
    let size = layout
        .size()
        .max(layout.align())
        .max(16)
        .next_power_of_two();
    Some((size.trailing_zeros() as usize - 4, size))
}

unsafe impl GlobalAlloc for WasmAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some((cls, size)) = class_for(layout) else {
            return ptr::null_mut();
        };
        let free = &mut *self.free.get();
        let head = free[cls];
        if !head.is_null() {
            free[cls] = *head as *mut usize;
            return head as *mut u8;
        }
        let bump = &mut *self.bump.get();
        let limit = &mut *self.limit.get();
        if *bump == 0 {
            let Some(bytes) = wasm32::memory_size(0).checked_mul(65536) else {
                return ptr::null_mut();
            };
            *bump = bytes;
            *limit = bytes;
        }
        let mask = size.min(64) - 1;
        let mut aligned = match bump.checked_add(mask).map(|n| n & !mask) {
            Some(a) => a,
            None => return ptr::null_mut(),
        };
        let mut end = match aligned.checked_add(size) {
            Some(e) => e,
            None => return ptr::null_mut(),
        };
        if end > *limit {
            let Some(current_limit) = wasm32::memory_size(0).checked_mul(65536) else {
                return ptr::null_mut();
            };
            if current_limit > *limit {
                *bump = current_limit;
                *limit = current_limit;
                aligned = match bump.checked_add(mask).map(|n| n & !mask) {
                    Some(a) => a,
                    None => return ptr::null_mut(),
                };
                end = match aligned.checked_add(size) {
                    Some(e) => e,
                    None => return ptr::null_mut(),
                };
            }
            let need = (end - *limit).div_ceil(65536);
            let prev_pages = wasm32::memory_grow(0, need);
            if prev_pages == usize::MAX {
                return ptr::null_mut();
            }
            let Some(prev_bytes) = prev_pages.checked_mul(65536) else {
                return ptr::null_mut();
            };
            let Some(new_limit) = prev_pages
                .checked_add(need)
                .and_then(|pages| pages.checked_mul(65536))
            else {
                return ptr::null_mut();
            };
            if prev_bytes > *limit {
                aligned = match prev_bytes.checked_add(mask).map(|n| n & !mask) {
                    Some(a) => a,
                    None => return ptr::null_mut(),
                };
                end = match aligned.checked_add(size) {
                    Some(e) => e,
                    None => return ptr::null_mut(),
                };
                if end > new_limit {
                    return ptr::null_mut();
                }
            }
            *limit = new_limit;
        }
        *bump = end;
        aligned as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let Some((cls, _)) = class_for(layout) else {
            return;
        };
        let free = &mut *self.free.get();
        let node = ptr as *mut usize;
        *node = free[cls] as usize;
        free[cls] = node;
    }
}

#[cfg(not(feature = "std"))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    wasm32::unreachable()
}
