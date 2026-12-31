//! Zero-import resident key adapter, including generated product keys and REP3 tag 5.
use spliff_apps::recursion::key;
use spliff_core::{SrelBundle, TerminalProfile};
use spliff_verify::VerifierKey;
use std::cell::RefCell;

thread_local! {
    static INPUT:RefCell<Vec<u8>>=const {RefCell::new(Vec::new())};
    static KEY:RefCell<Option<VerifierKey>>=const {RefCell::new(None)};
}

#[no_mangle]
pub extern "C" fn input(n: usize) -> *mut u8 {
    INPUT.with_borrow_mut(|v| {
        v.resize(n, 0);
        v.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn prepare() -> bool {
    INPUT.with_borrow(|b| {
        let vk = if b.starts_with(b"SRPG") {
            key::decode_receipt_keys(b).and_then(|mut keys| keys.pop())
        } else {
            SrelBundle::decode(b).map(VerifierKey::from_srel)
        };
        let ok = vk.is_some();
        KEY.set(vk);
        ok
    })
}

#[no_mangle]
pub extern "C" fn verify(n: usize, tag: u8) -> bool {
    let Some(profile) =
        TerminalProfile::from_tag(tag).or_else(|| TerminalProfile::from_co_spliff_tag(tag))
    else {
        return false;
    };
    KEY.with_borrow(|vk| {
        INPUT.with_borrow(|b| {
            b.split_at_checked(n)
                .is_some_and(|(s, p)| vk.as_ref().is_some_and(|k| k.verify_hiding(s, p, profile)))
        })
    })
}
