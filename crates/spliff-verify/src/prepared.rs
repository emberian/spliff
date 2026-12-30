//! Inverse transform for native accelerator output. Keep the independent
//! forward transform as a reference for the device's frequency order.
use spliff_core::field::*;

pub(crate) type Freq = [u64; 2 * PM60_D];

const fn roots(inverse: bool) -> [Twiddle60; 8] {
    let mut w = [Twiddle60::new(0); 8];
    let mut i = 0;
    while i < 8 {
        let exponent = if inverse { 16 - i as u64 } else { i as u64 };
        w[i] = Twiddle60::new(pow60(ZETA16, exponent));
        i += 1;
    }
    w
}
const FW: [Twiddle60; 8] = roots(false);
const IV: [Twiddle60; 8] = roots(true);

#[inline(always)]
fn step<const N: usize>(r: &mut [u64; 16], inv: bool) {
    for k in (0..16).step_by(2 * N) {
        for j in 0..N {
            let a = r[k + j];
            let b = r[k + j + N];
            let i = j * 8 / N;
            if inv {
                let v = if i == 0 {
                    b
                } else {
                    canon60(IV[i].mul_lazy(b))
                };
                r[k + j] = add60(a, v);
                r[k + j + N] = sub60(a, v);
            } else {
                r[k + j] = add60(a, b);
                r[k + j + N] = if i == 0 {
                    sub60(a, b)
                } else {
                    canon60(FW[i].mul_lazy(a + P60 - b))
                };
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn forward(a: &Ring60) -> Freq {
    let mut out = [0; 128];
    for i in 0..8 {
        let mut x = [0; 16];
        for j in 0..8 {
            let u = a[8 * i + j];
            x[j] = u;
            x[j + 8] = canon60(FW[j].mul_lazy(u));
        }
        step::<4>(&mut x, false);
        step::<2>(&mut x, false);
        step::<1>(&mut x, false);
        out[i * 16..i * 16 + 16].copy_from_slice(&x);
    }
    out
}

// Decimation in time consumes the same bit-reversed order. Fold the
// high coefficients first, then divide exactly by 16 using P = 1 mod 16.
pub(crate) fn inverse(mut a: Freq) -> Ring60 {
    let mut out = [0; 64];
    for (slot, (x, &t)) in out
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(a.as_chunks_mut::<16>().0.iter_mut().zip(&TWISTS))
    {
        step::<1>(x, true);
        step::<2>(x, true);
        step::<4>(x, true);
        step::<8>(x, true);
        for j in 0..8 {
            let v = add60(x[j], mul60(x[j + 8], t));
            slot[j] = (v + (v.wrapping_neg() & 15) * P60) >> 4;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_key_matches_slot_products_and_rejects_stale_rows() {
        use crate::terminal::{map, TerminalKey};
        const COLS: usize = 64;
        let mut slots = TerminalKey::from(crate::terminal::expand(&[47; 32], COLS));
        let z = crate::terminal::expand(&[31; 32], 5);
        for n in [1, 17, 32, 38, COLS] {
            let secret = &z[..n + PM60_RANK];
            assert_eq!(slots.map(secret, PM60_RANK), map(&slots, secret, PM60_RANK));
        }
        assert!(slots.map(&z[..COLS + PM60_RANK + 1], PM60_RANK).is_none());
        let before = slots.map(&z[..41], PM60_RANK).unwrap();
        assert_eq!(Some(&before), map(&slots, &z[..41], PM60_RANK).as_ref());
        slots[COLS][31] ^= 1;
        let after = slots.map(&z[..41], PM60_RANK).unwrap();
        assert_ne!(before, after);
        assert_eq!(Some(&after), map(&slots, &z[..41], PM60_RANK).as_ref());
    }
}
