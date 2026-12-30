//! Scalar arithmetic for the 36-bit slot field.
pub const Q: u64 = (1 << 36) - 303;
pub const OMEGA: u64 = 56092626265;
pub const MASK: u64 = (1 << 36) - 1;
#[inline(always)]
pub fn red(x: u64) -> u64 {
    if x >= Q {
        x - Q
    } else {
        x
    }
}
#[inline(always)]
pub fn reduce(x: u64) -> u64 {
    let x = (x & MASK) + 303 * (x >> 36);
    red((x & MASK) + 303 * (x >> 36))
}
#[inline(always)]
pub fn mul(a: u64, b: u64) -> u64 {
    let x = (a & 0x3ffff) * b;
    let y = (a >> 18) * b;
    reduce(x + ((y & 0x3ffff) << 18) + 303 * (y >> 18))
}
