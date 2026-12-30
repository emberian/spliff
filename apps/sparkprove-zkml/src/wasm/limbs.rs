//! Split products modulo 2^61 - 49663, shared with the reference tests.
use crate::field::red;
// Each lane accumulates at most 512 products of 32 by 21 bits.
// The shifts are 0, 32, 21, 53, 42 and 74. Fold 2^74 as 2^13*49663,
// splitting its coefficient before the shift so no sum needs u128.
#[inline(always)]
pub fn finish([a, b, c, d, e, f]: [u64; 6]) -> u64 {
    const M: u64 = (1 << 61) - 1;
    let lo = (a & M) + ((b << 32) & M) + ((c << 21) & M) + ((d << 53) & M) + ((e << 42) & M);
    let hi = (a >> 61)
        + (b >> 29)
        + (c >> 40)
        + (d >> 8)
        + (e >> 19)
        + ((f << 13) & M)
        + (f >> 48) * 49663;
    let t = (hi >> 45) * 49663;
    let x =
        (lo & M) + ((lo >> 61) + (hi & ((1 << 45) - 1)) + (t >> 16)) * 49663 + ((t & 65535) << 45);
    red((x & M) + (x >> 61) * 49663)
}

// Wasm has no high-half i64 multiply. Accumulate the polynomial
// product at radix 2^31, and split the fold by 49663 at bit 45.
// Even for three products, low < 3*2^62, mid < 6*2^61, high < 3*2^60.
#[inline(always)]
pub fn product<const N: usize>(x: [u64; N], y: [u64; N]) -> u64 {
    const M: u64 = (1 << 61) - 1;
    let (mut lo, mut mid, mut hi) = (0, 0u64, 0);
    for i in 0..N {
        let (a, b) = (x[i] & 0x7fffffff, x[i] >> 31);
        let (c, d) = (y[i] & 0x7fffffff, y[i] >> 31);
        lo += a * c;
        if N == 3 {
            // In a cubic product the same splits occur in all three
            // outputs. One mixed multiplication suffices per term.
            mid = mid.wrapping_add((a + b) * (c + d));
        } else {
            mid += a * d + b * c;
        }
        hi += b * d;
    }
    if N == 3 {
        mid = mid.wrapping_sub(lo).wrapping_sub(hi);
    }
    let q = (lo >> 61) + (mid >> 30) + (hi << 1);
    let upper = (q >> 45) * 49663;
    let v = (lo & M)
        + ((mid & 0x3fffffff) << 31)
        + (q & ((1 << 45) - 1)) * 49663
        + ((upper & 65535) << 45)
        + (upper >> 16) * 49663;
    red((v & M) + (v >> 61) * 49663)
}
