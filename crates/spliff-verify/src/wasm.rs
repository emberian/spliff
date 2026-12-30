//! Zero-import `#![no_std]` single-threaded wasm32 ABI.
#[cfg(not(feature = "wasm-folded"))]
use crate::VerifierKey as Prepared;
use alloc::vec::Vec;
use core::cell::UnsafeCell;

#[cfg(not(feature = "std"))]
mod alloc_impl {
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

    #[inline]
    fn class_for(layout: Layout) -> (usize, usize) {
        let size = layout
            .size()
            .max(layout.align())
            .max(16)
            .next_power_of_two();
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

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        wasm32::unreachable()
    }
}

struct Cell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for Cell<T> {}

static BUF: Cell<Vec<u8>> = Cell(UnsafeCell::new(Vec::new()));
static KEY: Cell<Option<Prepared>> = Cell(UnsafeCell::new(None));

#[no_mangle]
pub extern "C" fn alloc_buf(len: usize) -> *mut u8 {
    unsafe {
        let v = &mut *BUF.0.get();
        // A full slot has roughly 81 MiB of canonical tables and fixed links.
        if len > 128 << 20 || v.try_reserve(len.saturating_sub(v.len())).is_err() {
            return core::ptr::null_mut();
        }
        v.resize(len, 0);
        v.as_mut_ptr()
    }
}

fn view(buf: &[u8], addr: usize, len: usize) -> Option<&[u8]> {
    let start = addr.checked_sub(buf.as_ptr() as usize)?;
    buf.get(start..start.checked_add(len)?)
}

#[no_mangle]
pub extern "C" fn init_vk(addr: usize, len: usize) -> bool {
    unsafe {
        let key = &mut *KEY.0.get();
        let buf = &*BUF.0.get();
        *key = view(buf, addr, len).and_then(prepare);
        key.is_some()
    }
}

#[no_mangle]
pub extern "C" fn verify_receipt(stmt: usize, n: usize, proof: usize, m: usize) -> bool {
    unsafe {
        let key = &*KEY.0.get();
        let buf = &*BUF.0.get();
        let (Some(vk), Some(s), Some(p)) = (key.as_ref(), view(buf, stmt, n), view(buf, proof, m))
        else {
            return false;
        };
        vk.verify(s, p)
    }
}

#[cfg(not(feature = "wasm-folded"))]
fn prepare(bytes: &[u8]) -> Option<Prepared> {
    let srel = spliff_core::SrelBundle::decode(bytes)?;
    // The decoder accepts canonical encodings only. Keep a single copy
    // of the wire bytes in linear memory while preparing large keys.
    Some(Prepared::from_srel_with_digest(
        srel,
        *blake3::hash(bytes).as_bytes(),
    ))
}

#[cfg(feature = "wasm-folded")]
struct Prepared {
    binding: crate::cascade::FoldBinding,
    key: Vec<spliff_core::Ring60>,
}
#[cfg(feature = "wasm-folded")]
impl Prepared {
    fn verify(&self, s: &[u8], p: &[u8]) -> bool {
        self.binding.check(&self.key, s, p).is_some()
    }
}

#[cfg(feature = "wasm-folded")]
fn prepare(bytes: &[u8]) -> Option<Prepared> {
    let binding = crate::cascade::FoldBinding::from_bytes(bytes)?;
    let key = crate::terminal::expand(
        &binding.vk_digest,
        crate::cascade::LEAF + crate::terminal::BLIND - spliff_core::PM60_RANK,
    );
    Some(Prepared { binding, key })
}
