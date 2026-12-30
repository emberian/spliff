//! Zero-import `#![no_std]` single-threaded Wasm host interface for `scripts/bench_wasm_verify.mjs`.
//! Eliminates `std::thread_local!`, `dlmalloc`, and `std::panicking` formatting tables to stay `< 48 KiB`.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![cfg_attr(target_arch = "wasm32", no_main)]
#![cfg(target_arch = "wasm32")]

extern crate alloc;

use alloc::vec::Vec;
use core::{
    alloc::{GlobalAlloc, Layout},
    arch::wasm32,
    cell::UnsafeCell,
    ptr,
};
use spliff_core::SrelBundle;
use spliff_verify::VerifierKey;

// Segregated power-of-two free-list allocator (`32` classes: 16 B .. 32 GiB) over Wasm linear memory.
// Zero host imports, O(1) alloc/dealloc, ~500 B of Wasm code!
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

#[inline]
fn class_for(layout: Layout) -> (usize, usize) {
    let size = layout.size().max(layout.align()).max(16).next_power_of_two();
    let cls = (size.trailing_zeros() as usize).saturating_sub(4).min(31);
    (cls, 16usize << cls)
}

unsafe impl GlobalAlloc for WasmAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let (cls, size) = class_for(layout);
        let free = &mut *self.free.get();
        let head = free[cls];
        if !head.is_null() {
            free[cls] = *head as *mut usize;
            return head as *mut u8;
        }
        let bump = &mut *self.bump.get();
        let limit = &mut *self.limit.get();
        if *bump == 0 {
            let pages = wasm32::memory_size(0);
            *bump = pages << 16;
            *limit = *bump;
        }
        let align = layout.align().max(16);
        let aligned = (*bump + align - 1) & !(align - 1);
        let end = match aligned.checked_add(size) {
            Some(e) => e,
            None => return ptr::null_mut(),
        };
        if end > *limit {
            let need = (end - *limit).div_ceil(65536);
            if wasm32::memory_grow(0, need) == usize::MAX {
                return ptr::null_mut();
            }
            *limit += need << 16;
        }
        *bump = end;
        aligned as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let (cls, _) = class_for(layout);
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

struct Cell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for Cell<T> {}

static INPUT: Cell<Vec<u8>> = Cell(UnsafeCell::new(Vec::new()));
static KEY: Cell<Option<VerifierKey>> = Cell(UnsafeCell::new(None));

#[no_mangle]
pub extern "C" fn input_buffer(len: usize) -> *mut u8 {
    unsafe {
        let input = &mut *INPUT.0.get();
        input.resize(len, 0);
        input.as_mut_ptr()
    }
}

#[no_mangle]
pub extern "C" fn prepare() -> bool {
    unsafe {
        let input = &*INPUT.0.get();
        let vk = SrelBundle::decode_single_table_for_verify(input).map(|(srel, digest)| {
            let large = srel.tables[0].num_wires as usize > 512;
            let vk = VerifierKey::from_srel_with_digest(srel, digest);
            if large {
                vk.warm_folded();
            }
            vk
        });
        let ok = vk.is_some();
        *KEY.0.get() = vk;
        ok
    }
}

#[no_mangle]
pub extern "C" fn verify(statement_len: usize) -> bool {
    unsafe {
        let Some(vk) = (&*KEY.0.get()).as_ref() else {
            return false;
        };
        let input = &*INPUT.0.get();
        input
            .split_at_checked(statement_len)
            .is_some_and(|(statement, proof)| vk.verify_single_table(statement, proof))
    }
}
