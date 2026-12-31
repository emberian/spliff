//! Single-threaded, zero-import benchmark adapter for the full linked
//! verifier. The harness supplies trusted keys and ordered tags separately.
#[path = "../../crates/spliff-apps/src/recursion/wire.rs"]
mod wire;
use spliff_apps::recursion::key;
use spliff_verify::{TerminalProfile, VerifierKey};
use std::cell::RefCell;
pub use wire::Head;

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
        let Some(prepared) = key::decode_receipt_keys(b) else {
            return false;
        };
        for key in &prepared {
            key.warm_folded();
        }
        KEYS.with_borrow_mut(|keys| *keys = prepared);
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
            Some(key.verify_with_profile(
                &key::framed_statement(&key.srel, &[*vk, d].concat())?,
                step,
                profile,
            ))
        }
        [a, c] => {
            let (digests, tail) = meta.as_chunks::<32>();
            if !tail.is_empty() {
                return None;
            }
            if digests.len() == n {
                let proofs = [step, matrix];
                return Some(wire::verify_split(
                    [a, c],
                    profile,
                    *vk,
                    tags,
                    digests,
                    proofs,
                ));
            }
            // One extension: link, state after, then the head it extends.
            let (&[link, state, step_chain, matrix_chain, before, heights], &[tag]) =
                (digests, tags)
            else {
                return None;
            };
            let depth = u64::from_le_bytes(heights[..8].try_into().unwrap());
            let head = Head {
                depth,
                program: (depth != 0).then_some(a.vk_digest),
                step: step_chain,
                matrix: matrix_chain,
                state: before,
            };
            if head.heights()? != heights {
                return None;
            }
            let proofs = [step, matrix];
            Some(
                wire::verify_extension([a, c], profile, *vk, &head, &[tag], link, state, proofs)
                    .is_some(),
            )
        }
        _ => None,
    }
}

#[no_mangle]
pub extern "C" fn verify(n: usize, extra: usize, first: usize) -> bool {
    KEYS.with_borrow(|keys| INPUT.with_borrow(|b| check(keys, b, n, extra, first) == Some(true)))
}
