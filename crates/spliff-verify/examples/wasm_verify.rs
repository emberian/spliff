//! Zero-import `#![no_std]` single-threaded Wasm host interface for `scripts/bench_wasm_verify.mjs`.
//! Eliminates `std::thread_local!`, `dlmalloc`, and `std::panicking` formatting tables to stay `< 48 KiB`.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![cfg_attr(target_arch = "wasm32", no_main)]
#![cfg(target_arch = "wasm32")]

extern crate alloc;

use alloc::vec::Vec;
use core::cell::UnsafeCell;
use spliff_core::SrelBundle;
use spliff_verify::VerifierKey;

#[cfg(not(feature = "wasm"))]
#[path = "../src/wasm_alloc.rs"]
mod alloc_impl;

struct Cell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for Cell<T> {}

static INPUT: Cell<Vec<u8>> = Cell(UnsafeCell::new(Vec::new()));
static KEY: Cell<Option<VerifierKey>> = Cell(UnsafeCell::new(None));

#[no_mangle]
pub extern "C" fn input_buffer(len: usize) -> *mut u8 {
    unsafe {
        let input = &mut *INPUT.0.get();
        if input.try_reserve(len.saturating_sub(input.len())).is_err() {
            return core::ptr::null_mut();
        }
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

/// The active row count the receipt was checked against, or zero if it
/// was rejected. An accepted receipt has at least one row.
#[no_mangle]
pub extern "C" fn verify_rows(statement_len: usize) -> u64 {
    unsafe {
        let Some(vk) = (&*KEY.0.get()).as_ref() else {
            return 0;
        };
        let input = &*INPUT.0.get();
        input
            .split_at_checked(statement_len)
            .and_then(|(statement, proof)| vk.verify_single_table_rows(statement, proof))
            .unwrap_or(0)
    }
}
