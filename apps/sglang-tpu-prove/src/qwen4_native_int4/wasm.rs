use crate::{
    model::Model,
    terminal::{Verifier, LIMIT, PROBES},
};
use std::cell::RefCell;
const MAX: usize = 41 + 40 * 256 * 32;
thread_local! {
    static IO:RefCell<Vec<u8>>=RefCell::new(vec![0;MAX]);
    static KEY:RefCell<Option<Verifier>>=const{RefCell::new(None)};
}
#[no_mangle]
pub extern "C" fn q4_buffer() -> *mut u8 {
    IO.with_borrow_mut(|b| b.as_mut_ptr())
}
#[no_mangle]
pub extern "C" fn q4_probe(i: usize) -> usize {
    PROBES.get(i).copied().unwrap_or(usize::MAX)
}
#[no_mangle]
pub extern "C" fn q4_prepare(len: usize) -> bool {
    let reader = IO.with_borrow(|b| Model::parse(b.get(..len)?).ok().map(Verifier::new));
    let ok = reader.is_some();
    KEY.set(reader);
    ok
}
// Place request, optional schedule and proof consecutively in q4_buffer.
// Verification reads the current buffer on each call.
#[no_mangle]
pub extern "C" fn q4_verify(schedule: usize, size: usize) -> bool {
    if schedule > 40 * 512 || size > LIMIT {
        return false;
    }
    KEY.with_borrow(|k| {
        k.as_ref().is_some_and(|v| {
            IO.with_borrow(|b| {
                let end = 272 + schedule;
                v.check(
                    &b[..272],
                    (schedule != 0).then_some(&b[272..end]),
                    &b[end..end + size],
                )
            })
        })
    })
}
