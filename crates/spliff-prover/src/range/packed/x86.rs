//! Fixed multipliers for the structural range histogram and its six binds.
use super::{BucketSum, E4, PLANES, WIDTH};
use spliff_core::field::{mul60, P60, ZETA16};
use std::arch::x86_64::*;

const _: () = assert!(PLANES == 8 && WIDTH == 64);

// Each biased digit is in 0..=3. The first two reductions produce
// nibbles and bytes, so neither saturating instruction can clamp.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn encode_avx2(ring: &[i8; WIDTH * PLANES]) -> [u16; WIDTH] {
    let mut out = [0; WIDTH];
    for (src, dst) in ring
        .as_chunks::<128>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<16>().0)
    {
        let pack = |i: usize| {
            let x = _mm256_loadu_si256(src.as_ptr().add(32 * i).cast());
            let x = _mm256_add_epi8(x, _mm256_set1_epi8(2));
            let pairs = _mm256_maddubs_epi16(x, _mm256_set1_epi16(0x0401));
            _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x0010_0001))
        };
        let a = _mm256_packus_epi32(pack(0), pack(1));
        let b = _mm256_packus_epi32(pack(2), pack(3));
        // Both packs act independently on 128-bit halves.
        let bytes = _mm256_permutevar8x32_epi32(
            _mm256_packus_epi16(a, b),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7),
        );
        _mm256_storeu_si256(dst.as_mut_ptr().cast(), bytes);
    }
    out
}

#[target_feature(enable = "avx512bw")]
pub(super) unsafe fn encode_avx512(ring: &[i8; WIDTH * PLANES]) -> [u16; WIDTH] {
    let mut out = [0; WIDTH];
    for (src, dst) in ring
        .as_chunks::<64>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<8>().0)
    {
        let x = _mm512_loadu_si512(src.as_ptr().cast());
        let x = _mm512_add_epi8(x, _mm512_set1_epi8(2));
        let pairs = _mm512_maddubs_epi16(x, _mm512_set1_epi16(0x0401));
        let bytes = _mm512_madd_epi16(pairs, _mm512_set1_epi32(0x0010_0001));
        _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm512_cvtepi32_epi8(bytes));
    }
    out
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn scatter(
    hist: &mut [BucketSum],
    counts: &mut [u8],
    codes: &[u16; WIDTH],
    l: &[E4; WIDTH],
    eq: &[E4; WIDTH],
) {
    // Preserve update order for repeated codes, including the carry at 16.
    for (k, &id) in codes.iter().enumerate() {
        let bucket = &mut hist[id as usize];
        for (dst, w) in bucket.0.iter_mut().zip([&l[k], &eq[k]]) {
            let p = dst.as_mut_ptr().cast();
            let v = _mm256_loadu_si256(w.0.as_ptr().cast());
            _mm256_storeu_si256(p, _mm256_add_epi64(_mm256_loadu_si256(p), v));
        }
        bucket.carry(&mut counts[id as usize]);
    }
}

// For output limb j, input limb i multiplies b[3+j-i]. Negative
// powers wrap with T^4 = ZETA16. Precompute that twist and every
// digit shift modulo P once per table. The hot loop only needs two
// small integer dot products per output limb, with no cross terms.
const MASK: u64 = (1 << 30) - 1;
#[repr(align(64))]
struct Block<const D: usize, const L: usize>([[[[u64; L]; 2]; 7]; D]);

fn prepare<const D: usize, const L: usize>(values: &[E4]) -> Vec<Block<D, L>> {
    assert!(values.len().is_multiple_of(L));
    values
        .as_chunks::<L>()
        .0
        .iter()
        .map(|group| {
            let mut block = Block([[[[0; L]; 2]; 7]; D]);
            for (lane, &E4([a, b, c, d])) in group.iter().enumerate() {
                let coeff = [
                    mul60(b, ZETA16),
                    mul60(c, ZETA16),
                    mul60(d, ZETA16),
                    a,
                    b,
                    c,
                    d,
                ];
                for (i, plane) in block.0.iter_mut().enumerate() {
                    for (dst, v) in plane.iter_mut().zip(coeff) {
                        let y = mul60(v, 1 << (i * (60 / D)));
                        dst[0][lane] = y & MASK;
                        dst[1][lane] = y >> 30;
                    }
                }
            }
            block
        })
        .collect()
}

pub(super) struct Table(Kernel);
enum Kernel {
    Four(Vec<Block<2, 4>>),
    Eight(Vec<Block<3, 8>>),
}

impl Table {
    pub(super) fn new(values: &[E4]) -> Option<Self> {
        if values.len().is_multiple_of(8) && is_x86_feature_detected!("avx512ifma") {
            Some(Self(Kernel::Eight(prepare(values))))
        } else if values.len().is_multiple_of(4) && is_x86_feature_detected!("avx2") {
            Some(Self(Kernel::Four(prepare(values))))
        } else {
            None
        }
    }

    pub(super) fn fill(&self, row: E4, dst: &mut [E4]) {
        // SAFETY: the private kernel tag is set after ISA detection.
        unsafe {
            match &self.0 {
                Kernel::Four(t) => four(t, row, dst),
                Kernel::Eight(t) => eight(t, row, dst),
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn four(table: &[Block<2, 4>], row: E4, dst: &mut [E4]) {
    let digits = row.0.map(|x| {
        [
            _mm256_set1_epi64x((x & MASK) as i64),
            _mm256_set1_epi64x((x >> 30) as i64),
        ]
    });
    let p = _mm256_set1_epi64x(P60 as i64);
    let mask = _mm256_set1_epi64x((1 << 60) - 1);
    for (block, out) in table.iter().zip(dst.as_chunks_mut::<4>().0) {
        let mut limbs = [_mm256_setzero_si256(); 4];
        for (j, limb) in limbs.iter_mut().enumerate() {
            let mut lo = _mm256_setzero_si256();
            let mut mid = _mm256_setzero_si256();
            for (i, xs) in digits.iter().enumerate() {
                for (x, plane) in xs.iter().zip(&block.0) {
                    let [a, b] = &plane[3 + j - i];
                    lo = _mm256_add_epi64(
                        lo,
                        _mm256_mul_epu32(*x, _mm256_loadu_si256(a.as_ptr().cast())),
                    );
                    mid = _mm256_add_epi64(
                        mid,
                        _mm256_mul_epu32(*x, _mm256_loadu_si256(b.as_ptr().cast())),
                    );
                }
            }
            // lo, mid < 8 * 2^60. Split mid at bit 32, so both parts
            // fit VPMULUDQ and 2^(32+30) = 4 * 399 mod P. The sum
            // is below 2^63 + 2^62 + 2^42, safe for one final fold.
            let upper = _mm256_mul_epu32(_mm256_srli_epi64::<32>(mid), _mm256_set1_epi64x(4 * 399));
            let lower =
                _mm256_slli_epi64::<30>(_mm256_and_si256(mid, _mm256_set1_epi64x(0xffff_ffff)));
            let sum = _mm256_add_epi64(lo, _mm256_add_epi64(lower, upper));
            let top = _mm256_mul_epu32(_mm256_srli_epi64::<60>(sum), _mm256_set1_epi64x(399));
            let r = _mm256_add_epi64(_mm256_and_si256(sum, mask), top);
            *limb = _mm256_sub_epi64(r, _mm256_andnot_si256(_mm256_cmpgt_epi64(p, r), p));
        }
        // Transpose four limb vectors back to four aligned E4 values.
        let [a, b, c, d] = limbs;
        let (x, y) = (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
        let (u, v) = (_mm256_unpacklo_epi64(c, d), _mm256_unpackhi_epi64(c, d));
        *out = core::mem::transmute([
            _mm256_permute2x128_si256::<0x20>(x, u),
            _mm256_permute2x128_si256::<0x20>(y, v),
            _mm256_permute2x128_si256::<0x31>(x, u),
            _mm256_permute2x128_si256::<0x31>(y, v),
        ]);
    }
}

#[target_feature(enable = "avx512ifma")]
unsafe fn eight(table: &[Block<3, 8>], row: E4, dst: &mut [E4]) {
    let digits = row
        .0
        .map(|x| [0, 20, 40].map(|i| _mm512_set1_epi64(((x >> i) & 0xfffff_u64) as i64)));
    let p = _mm512_set1_epi64(P60 as i64);
    let mask = _mm512_set1_epi64((1 << 60) - 1);
    let small = _mm512_set1_epi64(399);
    for (block, out) in table.iter().zip(dst.as_chunks_mut::<8>().0) {
        let mut limbs = [_mm512_setzero_si512(); 4];
        for (j, limb) in limbs.iter_mut().enumerate() {
            let mut lo = _mm512_setzero_si512();
            let mut mid = _mm512_setzero_si512();
            // Every product has 20+30 bits, so low IFMA is exact. Both
            // sums are below 12 * 2^50 and mid >> 30 fits 24 bits.
            for (i, xs) in digits.iter().enumerate() {
                for (x, plane) in xs.iter().zip(&block.0) {
                    let [a, b] = &plane[3 + j - i];
                    lo = _mm512_madd52lo_epu64(lo, *x, _mm512_loadu_si512(a.as_ptr().cast()));
                    mid = _mm512_madd52lo_epu64(mid, *x, _mm512_loadu_si512(b.as_ptr().cast()));
                }
            }
            let lower = _mm512_and_si512(_mm512_slli_epi64::<30>(mid), mask);
            let sum = _mm512_madd52lo_epu64(
                _mm512_add_epi64(lo, lower),
                _mm512_srli_epi64::<30>(mid),
                small,
            );
            *limb = _mm512_mask_sub_epi64(sum, _mm512_cmpge_epu64_mask(sum, p), sum, p);
        }
        let [a, b, c, d] = limbs;
        let (x, y) = (_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
        let (u, v) = (_mm512_unpacklo_epi64(c, d), _mm512_unpackhi_epi64(c, d));
        let first = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let last = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        let even = _mm512_permutex2var_epi64(x, first, u);
        let odd = _mm512_permutex2var_epi64(y, first, v);
        let high_even = _mm512_permutex2var_epi64(x, last, u);
        let high_odd = _mm512_permutex2var_epi64(y, last, v);
        *out = core::mem::transmute([
            _mm512_shuffle_i64x2::<0x44>(even, odd),
            _mm512_shuffle_i64x2::<0xee>(even, odd),
            _mm512_shuffle_i64x2::<0x44>(high_even, high_odd),
            _mm512_shuffle_i64x2::<0xee>(high_even, high_odd),
        ]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::packed::{code, encode, Weights};

    #[test]
    fn every_code_in_lane_order() {
        for start in (0..=u16::MAX).step_by(WIDTH) {
            let ring = core::array::from_fn(|i| {
                let id = start + (i / PLANES) as u16;
                ((id >> (2 * (i % PLANES))) & 3) as i8 - 2
            });
            let want = core::array::from_fn(|k| code(&ring[k * PLANES..][..PLANES]) as u16);
            assert_eq!(encode(&ring), want);
            if is_x86_feature_detected!("avx2") {
                // SAFETY: test the lower tier even when dispatch prefers AVX-512.
                assert_eq!(unsafe { encode_avx2(&ring) }, want);
            }
        }
    }

    #[test]
    fn fixed_products_match_extension_multiplication() {
        let mut seed = 119u64;
        let mut random = || {
            E4(core::array::from_fn(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                seed % P60
            }))
        };
        let edges = [
            E4::ZERO,
            E4::ONE,
            E4([P60 - 1; 4]),
            E4([MASK, MASK + 1, P60 - 1, 1 << 59]),
            E4([0, 1, 1 << 20, (1 << 40) - 1]),
        ];
        let mut values: [_; WIDTH] = core::array::from_fn(|_| random());
        values[..edges.len()].copy_from_slice(&edges);
        for width in [1, 2, 4, 8, 16, 32, 64] {
            let values = &values[..width];
            let weights = Weights::new(values);
            let avx2 = (width >= 4 && is_x86_feature_detected!("avx2"))
                .then(|| Table(Kernel::Four(prepare(values))));
            let mut got = vec![E4::ZERO; width];
            for x in edges.into_iter().chain((0..128).map(|_| random())) {
                let want: Vec<_> = values.iter().map(|&y| x.mul(y)).collect();
                weights.fill(x, &mut got);
                assert_eq!(got, want);
                if let Some(table) = &avx2 {
                    table.fill(x, &mut got);
                    assert_eq!(got, want);
                }
            }
        }
    }

    #[test]
    fn scatter_carries_and_repeated_codes() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut got = [BucketSum::default(); 5];
        let mut counts = [0; 5];
        let mut want = [[E4::ZERO; 2]; 5];
        let l = [E4([P60 - 1; 4]); WIDTH];
        let eq = core::array::from_fn(|i| E4([0, i as u64, P60 - 1, P60 / 2]));
        for i in 0..32 {
            let codes = core::array::from_fn(|k| ((k * i) % 5) as u16);
            // SAFETY: AVX2 is available. Repeated ids may cross a carry in one ring.
            unsafe { scatter(&mut got, &mut counts, &codes, &l, &eq) };
            for (k, &id) in codes.iter().enumerate() {
                crate::range::merge(&mut want[id as usize], [l[k], eq[k]]);
            }
            assert_eq!(got.map(BucketSum::finish), want);
        }
    }
}
