//! Prepared native matrix rows. Each Slot8 product is an ordinary
//! degree-14 convolution until the last twist. Evaluate both polynomials
//! at the 16 powers of ZETA16 and perform one inverse transform per slot
//! *after* summing the columns. All 16 evaluations are over the base field.
use alloc::vec::Vec;
use spliff_core::field::*;

// Bound extra storage to 2.25 MiB per prepared key. Every pointwise
// sum fits in 128 bits (96 < 256).
const COLUMNS: usize = 96;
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

// Decimation in frequency. The upper eight coefficients are zero.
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

fn dot(key: &[Freq], z: &[Freq]) -> Ring60 {
    debug_assert_eq!(key.len(), z.len());
    debug_assert!(z.len() <= COLUMNS);
    let mut f = [0u64; 128];
    for k in (0..128).step_by(8) {
        let mut acc = [0u128; 8];
        for (a, b) in key.iter().zip(z) {
            for j in 0..8 {
                acc[j] += a[k + j] as u128 * b[k + j] as u128;
            }
        }
        for j in 0..8 {
            f[k + j] = red128_p60(acc[j]);
        }
    }
    inverse(f)
}

pub(crate) struct Prepared {
    stride: usize,
    spectra: Vec<Freq>,
}

impl Prepared {
    pub(crate) fn new(slots: &[Ring60]) -> Option<Self> {
        let cols = slots.len() / PM60_RANK;
        let stride = cols.min(COLUMNS);
        if stride == 0 || slots.len() != cols * PM60_RANK {
            return None;
        }
        let mut spectra = Vec::with_capacity(stride * PM60_RANK);
        for row in slots.chunks_exact(cols) {
            spectra.extend(row[..stride].iter().map(forward));
        }
        Some(Self { stride, spectra })
    }

    pub(crate) fn response(&self, z: &[Ring60]) -> Option<Vec<Freq>> {
        (z.len() <= self.stride).then(|| z.iter().map(forward).collect())
    }

    pub(crate) fn product(&self, i: usize, input: &[Freq]) -> Ring60 {
        let start = i * self.stride;
        dot(&self.spectra[start..start + input.len()], input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_slot_products_and_rejects_stale_rows() {
        use crate::terminal::{map, TerminalKey};
        let mut slots = TerminalKey::from(crate::terminal::expand(&[47; 32], COLUMNS + 1));
        let key = Prepared::new(&slots).unwrap();
        let z = crate::terminal::expand(&[31; 32], 5);
        for n in [1, 17, 32, 38, 86, COLUMNS] {
            let input = key.response(&z[..n]).unwrap();
            for (i, r) in slots.chunks_exact(COLUMNS + 1).enumerate() {
                assert_eq!(key.product(i, &input), inner60(&r[..n], &z[..n]));
            }
        }
        let max = [P60 - 1; PM60_D];
        assert_eq!(
            dot(&[forward(&max); COLUMNS], &[forward(&max); COLUMNS]),
            inner60(&[max; COLUMNS], &[max; COLUMNS])
        );
        assert!(key.response(&z[..COLUMNS + 1]).is_none());
        let before = slots.map(&z[..41], PM60_RANK).unwrap();
        assert_eq!(Some(&before), map(&slots, &z[..41], PM60_RANK).as_ref());
        slots[COLUMNS + 1][31] ^= 1;
        let after = slots.map(&z[..41], PM60_RANK).unwrap();
        assert_ne!(before, after);
        assert_eq!(Some(&after), map(&slots, &z[..41], PM60_RANK).as_ref());
    }
}
