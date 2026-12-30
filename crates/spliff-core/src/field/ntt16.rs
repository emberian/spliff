//! Zero-padded convolution in the eight PM60 slots. Products have degree
//! at most 14, so a cyclic transform of length 16 recovers them exactly.
use super::{div8_lazy, Ring60, Twiddle60, FWD, INV, P60, PM60_D, TWISTS};

/// Eight consecutive slots evaluated at the powers of ZETA16 in
/// bit-reversed order. Canonical residues keep a 256-term dot exact.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub type Spectrum = [u64; 2 * PM60_D];
/// Pairs of canonical evaluations packed as `[lo0, lo1, hi0, hi1]`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub type Spectrum = [core::arch::wasm32::v128; PM60_D];
pub const MAX_COLUMNS: usize = 256;
type Points = [u64; 2 * PM60_D];

// Splitting X^(2N) - w² into X^N ± w uses the same bit-reversed
// twiddles as transform_ring60, starting here with the cyclic root 1.
#[inline(always)]
fn stage<const N: usize, const INVERSE: bool>(a: &mut [u64; 16]) {
    for i in 0..8 / N {
        for j in i * 2 * N..i * 2 * N + N {
            let (x, y) = (a[j], a[j + N]);
            if INVERSE {
                // Inputs to successive stages are below P, 2P, 4P.
                let d = x + N as u64 * P60 - y;
                a[j] = x + y;
                a[j + N] = if i == 0 { d } else { INV[i].mul_lazy(d) };
            } else {
                // Only the first block has w = 1. Its bound doubles
                // each time. All other blocks grow by at most 2P.
                let (t, bias) = if i == 0 {
                    (y, (4 / N) as u64 * P60)
                } else {
                    (FWD[i].mul_lazy(y), 2 * P60)
                };
                a[j] = x + t;
                a[j + N] = x + bias - t;
            }
        }
    }
}

// Both outputs have a multiple of eight lanes. A single fold is
// enough for every u64, including the lazy sums in the inverse.
#[inline]
fn normalize<const N: usize>(values: &mut [u64; N]) {
    const {
        assert!(N % 8 == 0);
    }
    #[cfg(target_arch = "x86_64")]
    if super::x86::avx2() {
        // SAFETY: AVX2 available and N is a multiple of four.
        return unsafe { x86::normalize(values) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is enabled and every chunk contains a full pair.
        unsafe {
            let mask = vdupq_n_u64((1 << 60) - 1);
            let p = vdupq_n_u64(P60);
            for pair in values.as_chunks_mut::<2>().0 {
                let x = vld1q_u64(pair.as_ptr());
                let high = vmovn_u64(vshrq_n_u64::<60>(x));
                let y = vmlal_n_u32(vandq_u64(x, mask), high, 399);
                vst1q_u64(
                    pair.as_mut_ptr(),
                    vsubq_u64(y, vandq_u64(p, vcgeq_u64(y, p))),
                );
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    for v in values {
        *v = super::reduce_lazy(*v);
    }
}

#[inline(always)]
fn forward_slot(x: &mut [u64; 16]) {
    // The first butterfly with eight implicit zeros just duplicates a.
    x.copy_within(..8, 8);
    stage::<4, false>(x);
    stage::<2, false>(x);
    stage::<1, false>(x);
}

/// Transform 64 binary coefficients straight into the pointwise dot format.
/// All loads and loop bounds are independent of the coefficient bits.
#[cfg(not(target_family = "wasm"))]
pub fn forward_binary(word: u64) -> Spectrum {
    // Split at X^16 = v, -v, w, -w. Here v² = u, w = uv, w² = -u and w³ = v.
    // Masking these constants fuses the first two negacyclic stages.
    let (u, v, w) = (FWD[1].0, FWD[2].0, FWD[3].0);
    let mut out = [0; 2 * PM60_D];
    for i in 0..16 {
        let bits = word >> i;
        let a = bits & 1;
        let b = ((bits >> 16) & 1).wrapping_neg();
        let c = ((bits >> 32) & 1).wrapping_neg();
        let d = ((bits >> 48) & 1).wrapping_neg();
        let even = a + (u & c);
        let odd = (v & b) + (w & d);
        out[i] = even + odd;
        out[32 + i] = even + 2 * P60 - odd;
        let even = a + ((P60 - u) & c);
        let odd = (w & b) + (v & d);
        out[64 + i] = even + odd;
        out[96 + i] = even + 2 * P60 - odd;
    }
    // Each half is below 4P. Finish the split into degree-seven slots
    // in place and immediately consume both in the cyclic butterflies.
    for (pair, root) in out.as_chunks_mut::<32>().0.iter_mut().zip(&FWD[4..]) {
        let [lo, hi] = pair.as_chunks_mut::<16>().0 else {
            unreachable!()
        };
        for i in 0..8 {
            let a = lo[i];
            let t = root.mul_lazy(lo[i + 8]);
            lo[i] = super::reduce_lazy(a + t);
            hi[i] = super::reduce_lazy(a + 2 * P60 - t);
        }
        forward_slot(lo);
        forward_slot(hi);
    }
    normalize(&mut out);
    out
}

/// Evaluate each canonical degree-seven slot at the sixteen cyclic roots.
pub fn forward(a: &Ring60) -> Spectrum {
    let mut out = [0; 2 * PM60_D];
    for (slot, x) in a.chunks_exact(8).zip(out.as_chunks_mut::<16>().0) {
        x[..8].copy_from_slice(slot);
        forward_slot(x);
    }
    normalize(&mut out);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let out = crate::wasm::pack_spectrum(&out);
    out
}

// (twist - 1) / 16 in the base field. P = 1 mod 16.
const FOLD: [Twiddle60; 8] = {
    let mut w = [Twiddle60::new(0); 8];
    let mut i = 0;
    while i < 8 {
        let v = TWISTS[i] - 1;
        w[i] = Twiddle60::new((v + (v.wrapping_neg() & 15) * P60) >> 4);
        i += 1;
    }
    w
};

fn inverse(mut f: Points) -> Ring60 {
    let mut out = [0; PM60_D];
    for ((slot, x), w) in out
        .chunks_exact_mut(8)
        .zip(f.as_chunks_mut::<16>().0)
        .zip(FOLD)
    {
        stage::<1, true>(x);
        stage::<2, true>(x);
        stage::<4, true>(x);
        // Fuse the last butterfly, normalization and X^8 = twist:
        // ((a+b) + twist*(a-b))/16 = a/8 + (twist-1)*(a-b)/16.
        // a,b < 8P, hence a + 8P - b < 16P. Both terms are below 2P.
        for j in 0..8 {
            let a = x[j];
            let lo = div8_lazy(a);
            let hi = if j == 7 {
                0 // degree 15 is zero
            } else {
                w.mul_lazy(a + 8 * P60 - x[j + 8])
            };
            slot[j] = lo + hi;
        }
    }
    normalize(&mut out);
    out
}

/// Multiply a row and a vector supplied as matching, contiguous column
/// blocks. Up to 256 products below 2^120 fit before a single reduction.
/// Wider rows merge reduced blocks in the same evaluation order.
pub fn dot<'a>(blocks: impl Iterator<Item = (&'a [Spectrum], &'a [Spectrum])>) -> Ring60 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use crate::wasm::Pointwise;
    let mut acc = Pointwise::new();
    let mut n = 0;
    let mut carry = None;
    for (mut row, mut input) in blocks {
        assert_eq!(row.len(), input.len());
        while !row.is_empty() {
            if n == MAX_COLUMNS {
                carry = Some(merge(acc.reduce(), carry));
                acc = Pointwise::new();
                n = 0;
            }
            let take = row.len().min(MAX_COLUMNS - n);
            acc.add(&row[..take], &input[..take]);
            n += take;
            row = &row[take..];
            input = &input[take..];
        }
    }
    inverse(merge(acc.reduce(), carry))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
struct Pointwise([u128; 2 * PM60_D]);

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
impl Pointwise {
    fn new() -> Self {
        Self([0; 2 * PM60_D])
    }

    fn add(&mut self, row: &[Spectrum], input: &[Spectrum]) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: dispatch once per block, including OS vector state.
        unsafe {
            if super::x86::ifma() {
                return x86::ifma(self, row, input);
            }
            if super::x86::avx2() {
                return x86::avx2(self, row, input);
            }
        }
        self.scalar(row, input)
    }

    fn scalar(&mut self, row: &[Spectrum], input: &[Spectrum]) {
        // Finish a 32 KiB pair of blocks before advancing. This bounds
        // the stride-1024 walks without reducing the sums early.
        for (xs, ys) in row.chunks(16).zip(input.chunks(16)) {
            for (i, group) in self.0.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut acc = *group;
                for (a, b) in xs.iter().zip(ys) {
                    let a = &a.as_chunks::<8>().0[i];
                    let b = &b.as_chunks::<8>().0[i];
                    for k in 0..8 {
                        acc[k] += super::wide_mul(a[k], b[k]);
                    }
                }
                *group = acc;
            }
        }
    }

    fn reduce(&self) -> Points {
        self.0.map(super::red128_p60)
    }
}

fn merge(mut f: Points, carry: Option<Points>) -> Points {
    if let Some(prev) = carry {
        for (v, x) in f.iter_mut().zip(prev) {
            *v = super::add60(*v, x);
        }
    }
    f
}

#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn binary_spectrum_matches_slot_transform() {
        let mut word = 0x7a73_aa59_d825_2de7u64;
        let random = (0..128).map(|_| {
            word ^= word << 13;
            word ^= word >> 7;
            word ^= word << 17;
            word
        });
        for x in [0, u64::MAX]
            .into_iter()
            .chain((0..64).map(|i| 1u64 << i))
            .chain(random)
        {
            let mut slots = core::array::from_fn(|i| (x >> i) & 1);
            super::super::transform_ring60(&mut slots, false);
            assert_eq!(forward_binary(x), forward(&slots));
        }
    }

    #[test]
    fn pointwise_1000_full_blocks() {
        let mut seed = 0x3ac4_340a_5298_670d_u64;
        let mut a = vec![[0; 128]; MAX_COLUMNS];
        let mut b = a.clone();
        for trial in 0..1000 {
            for value in a.iter_mut().chain(&mut b).flatten() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *value = seed % P60;
            }
            // Test tight bounds and multiple adds to nonzero accumulators.
            a[0][0] = P60 - 1;
            let mut expected = Pointwise::new();
            expected.scalar(&a, &b);
            let check = |add: fn(&mut Pointwise, &[Spectrum], &[Spectrum])| {
                let mut acc = Pointwise::new();
                let size = if trial % 2 == 0 { MAX_COLUMNS } else { 63 };
                for (x, y) in a.chunks(size).zip(b.chunks(size)) {
                    add(&mut acc, x, y);
                }
                assert_eq!(acc.0, expected.0);
            };
            check(Pointwise::add);
            #[cfg(target_arch = "x86_64")]
            if super::super::x86::ifma() && super::super::x86::avx2() {
                // SAFETY: explicitly exercise the lower tier on IFMA hosts too.
                check(|acc, x, y| unsafe { x86::avx2(acc, x, y) });
            }
        }
        a.fill([P60 - 1; 128]);
        let mut acc = Pointwise::new();
        acc.add(&a, &a);
        assert_eq!(
            acc.0,
            [MAX_COLUMNS as u128 * u128::from(P60 - 1).pow(2); 128]
        );
    }
}
