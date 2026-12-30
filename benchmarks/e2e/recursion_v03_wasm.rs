//! Single-threaded, zero-import benchmark adapter for the full linked
//! verifier. The harness supplies trusted keys and ordered tags separately.
#[path = "../../crates/spliff-apps/src/recursion/wire.rs"]
mod wire;
use spliff_core::SrelBundle;
use spliff_verify::{TerminalProfile, VerifierKey};
use std::cell::RefCell;
use wire::Digest;

thread_local! {
    static INPUT:RefCell<Vec<u8>>=const {RefCell::new(Vec::new())};
    static KEYS:RefCell<Vec<VerifierKey>>=const {RefCell::new(Vec::new())};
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
        let Some(s) = SrelBundle::decode(b) else {
            return false;
        };
        let vk = VerifierKey::from_srel_with_digest(s, *blake3::hash(b).as_bytes());
        vk.warm_folded();
        KEYS.with_borrow_mut(|keys| keys.push(vk));
        true
    })
}

fn check(keys: &[VerifierKey], b: &[u8], n: usize, extra: usize, first: usize) -> Option<bool> {
    let profile = TerminalProfile::CompactZk;
    let (vk, b) = b.split_first_chunk::<32>()?;
    let (tags, b) = b.split_at_checked(n)?;
    let (meta, b) = b.split_at_checked(extra)?;
    let (step, matrix) = b.split_at_checked(first)?;
    match keys {
        [key] if meta.is_empty() && matrix.is_empty() => {
            let d = tags.iter().fold([0; 32], |d, &tag| {
                wire::combine(d, *blake3::hash(&[tag]).as_bytes())
            });
            Some(key.verify_with_profile(&[*vk, d].concat(), step, profile))
        }
        [a, c] => {
            let (digests, tail) = meta.as_chunks::<32>();
            if !tail.is_empty() {
                return None;
            }
            let (links, ctx) = digests.split_at_checked(n)?;
            let history: Option<[Digest; 2]> = if ctx.is_empty() {
                None
            } else {
                Some(ctx.try_into().ok()?)
            };
            if n == 1 && history.is_some_and(|h| h[0] != [0; 32]) {
                return None;
            }
            Some(wire::verify_split(
                [a, c],
                profile,
                *vk,
                tags,
                links,
                history,
                [step, matrix],
            ))
        }
        _ => None,
    }
}

#[no_mangle]
pub extern "C" fn verify(n: usize, extra: usize, first: usize) -> bool {
    KEYS.with_borrow(|keys| INPUT.with_borrow(|b| check(keys, b, n, extra, first) == Some(true)))
}
