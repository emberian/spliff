//! Single-threaded benchmark ABI. The fixture supplies a trusted relation,
//! a pinned compact profile and five expected u64 words, separately from
//! the untrusted receipt. No host calls occur during verification.
#[path = "../../crates/spliff-apps/src/pq_pickles/wire.rs"]
pub mod wire;

use spliff_core::SrelBundle;
use spliff_verify::{TerminalProfile, VerifierKey};
use std::cell::RefCell;
use wire::{PqPicklesChainReceipt, State};

thread_local! {
    static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static VK: RefCell<Option<VerifierKey>> = const { RefCell::new(None) };
}

#[no_mangle]
pub extern "C" fn input(len: usize) -> *mut u8 {
    BUF.with_borrow_mut(|v| {
        v.resize(len, 0);
        v.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn prepare() -> bool {
    let key = BUF.with_borrow(|v| SrelBundle::decode(v).map(VerifierKey::from_srel));
    let ok = key.is_some();
    VK.set(key);
    ok
}

#[no_mangle]
pub extern "C" fn verify() -> bool {
    VK.with_borrow(|key| {
        BUF.with_borrow(|v| {
            let Some((expected, bytes)) = v.split_at_checked(40) else {
                return false;
            };
            let (Some(vk), Some(tip)) = (key.as_ref(), PqPicklesChainReceipt::from_bytes(bytes))
            else {
                return false;
            };
            let w = |i: usize| u64::from_le_bytes(expected[i * 8..i * 8 + 8].try_into().unwrap());
            let start = State {
                debit: w(0),
                credit: w(1),
            };
            let end = State {
                debit: w(2),
                credit: w(3),
            };
            tip.check(vk, TerminalProfile::CompactZk, start, end, w(4), None)
                .is_some()
        })
    })
}
