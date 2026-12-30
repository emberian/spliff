//! Check the exact table entries used by the integer gates at compile time.
//! Enclose exp(-n/16) using the alternating series at -n/256, then square
//! four times. All divisions round outwards, including the Taylor terms.
use crate::positive_cone::{EXP_TABLE, SILU_TABLE};

const UNIT: u128 = 1 << 48;

const fn exp_negative(n: u128) -> (u128, u128) {
    assert!(n <= 255);
    let (mut lo, mut hi) = (UNIT, UNIT);
    let (mut left, mut right) = (UNIT, UNIT);
    let mut k = 1;
    while k <= 17 {
        left = left * n / (256 * k);
        right = (right * n).div_ceil(256 * k);
        if k % 2 == 1 {
            lo -= right;
            // The degree-16 partial sum is an upper bound.
            if k < 17 {
                hi -= left;
            }
        } else {
            lo += left;
            hi += right;
        }
        k += 1;
    }
    let mut i = 0;
    while i < 4 {
        lo = lo * lo / UNIT;
        hi = (hi * hi).div_ceil(UNIT);
        i += 1;
    }
    (lo, hi)
}

// Prove strict inequalities on both sides of each rounding bin. Entries
// clamped to one need only the upper inequality.
const fn check() {
    let mut i = 0;
    while i < 256 {
        let (lo, hi) = exp_negative(255 - i as u128);
        let e = EXP_TABLE[i] as u128;
        assert!(e >= 1 && e <= 4096);
        assert!(e == 1 || (2 * e - 1) * UNIT < 8192 * lo);
        assert!(8192 * hi < (2 * e + 1) * UNIT);

        let x = i as i128 - 128;
        let (lo, hi) = exp_negative(x.unsigned_abs());
        let y = SILU_TABLE[i] as i128;
        let mut j = 0;
        while j < 2 {
            let t = if j == 0 { lo } else { hi } as i128;
            let den = UNIT as i128 + t;
            let num = x * if x < 0 { t } else { UNIT as i128 };
            assert!((2 * y - 1) * den < 2 * num && 2 * num < (2 * y + 1) * den);
            j += 1;
        }
        i += 1;
    }
}
const _: () = check();
