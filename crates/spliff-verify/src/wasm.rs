//! Zero-import `#![no_std]` single-threaded wasm32 ABI.
#[cfg(not(feature = "wasm-folded"))]
use crate::VerifierKey as Prepared;
use alloc::vec::Vec;
use core::cell::UnsafeCell;

#[cfg(not(feature = "std"))]
#[path = "wasm_alloc.rs"]
mod alloc_impl;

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
