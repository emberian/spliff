//! Direct matrix limits and ring arithmetic shared by the opening and accumulators.
use spliff_core::field::*;

/// One direct column can hold 208 data rings, irrespective of table count.
pub const MULTI: usize = 13_312;
pub const SINGLE: usize = MULTI;

pub const fn coordinate_limit(_tables: usize) -> usize {
    MULTI
}

pub fn add_product(a: &Ring60, c: &Ring60, b: &Ring60) -> Ring60 {
    let v = inner60(core::slice::from_ref(c), core::slice::from_ref(b));
    core::array::from_fn(|i| add60(a[i], v[i]))
}
