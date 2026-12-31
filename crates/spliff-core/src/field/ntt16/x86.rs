//! Register-blocked, exact pointwise sums. The two input slices have
//! matching lengths and at most MAX_COLUMNS canonical spectra in total.
use super::{Pointwise, Spectrum};
use core::arch::x86_64::*;

#[target_feature(enable = "avx512ifma,avx512dq")]
pub(super) unsafe fn ifma(dst: &mut Pointwise, row: &[Spectrum], input: &[Spectrum]) {
    // Base 2^52. The low and middle sums have <= 256 and <= 768
    // digits respectively. High products use at most 8+8 bits.
    for (i, out) in dst.0.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let mut sums = [[_mm512_setzero_si512(); 3]; 4];
        for (a, b) in row.iter().zip(input) {
            for (j, [lo, mid, hi]) in sums.iter_mut().enumerate() {
                // SAFETY: 32*i + 8*j + 8 <= 128, unaligned loads.
                let load = |s: &Spectrum| unsafe {
                    _mm512_loadu_si512(s.as_ptr().add(i * 32 + j * 8).cast())
                };
                let (x, y) = (load(a), load(b));
                let (u, v) = (_mm512_srli_epi64::<52>(x), _mm512_srli_epi64::<52>(y));
                *lo = _mm512_madd52lo_epu64(*lo, x, y);
                *mid = _mm512_madd52hi_epu64(*mid, x, y);
                *mid = _mm512_madd52lo_epu64(*mid, u, y);
                *mid = _mm512_madd52lo_epu64(*mid, x, v);
                *hi = _mm512_madd52hi_epu64(*hi, u, y);
                *hi = _mm512_madd52hi_epu64(*hi, x, v);
                *hi = _mm512_madd52lo_epu64(*hi, u, v);
            }
        }
        for (part, [lo, mid, hi]) in out.as_chunks_mut::<8>().0.iter_mut().zip(sums) {
            // Carry out of digit zero, then add the existing 128-bit
            // accumulators as two packed vectors, with unsigned carry.
            let mid = _mm512_add_epi64(mid, _mm512_srli_epi64::<52>(lo));
            let lo = _mm512_or_si512(
                _mm512_and_si512(lo, _mm512_set1_epi64((1 << 52) - 1)),
                _mm512_slli_epi64::<52>(mid),
            );
            let hi = _mm512_add_epi64(_mm512_srli_epi64::<12>(mid), _mm512_slli_epi64::<40>(hi));
            // SAFETY: each half of part consists of four little-endian u128s.
            unsafe {
                let ptr = part.as_mut_ptr().cast::<__m512i>();
                let a = _mm512_loadu_si512(ptr);
                let b = _mm512_loadu_si512(ptr.add(1));
                let old_lo =
                    _mm512_permutex2var_epi64(a, _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), b);
                let old_hi =
                    _mm512_permutex2var_epi64(a, _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), b);
                let sum = _mm512_add_epi64(old_lo, lo);
                let carry = _mm512_cmplt_epu64_mask(sum, lo);
                let high = _mm512_add_epi64(old_hi, hi);
                let high = _mm512_mask_sub_epi64(high, carry, high, _mm512_set1_epi64(-1));
                _mm512_storeu_si512(
                    ptr,
                    _mm512_permutex2var_epi64(
                        sum,
                        _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11),
                        high,
                    ),
                );
                _mm512_storeu_si512(
                    ptr.add(1),
                    _mm512_permutex2var_epi64(
                        sum,
                        _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15),
                        high,
                    ),
                );
            }
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2(dst: &mut Pointwise, row: &[Spectrum], input: &[Spectrum]) {
    // The mixed sum is < 2 * 8 * 2^60 = 2^64. Defer carry
    // propagation until after eight columns, including a short tail.
    let mask = _mm256_set1_epi64x((1 << 30) - 1);
    for (xs, ys) in row.chunks(8).zip(input.chunks(8)) {
        for (i, out) in dst.0.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let mut sums = [[_mm256_setzero_si256(); 3]; 2];
            for (a, b) in xs.iter().zip(ys) {
                for (j, [lo, delta, hi]) in sums.iter_mut().enumerate() {
                    // SAFETY: 8*i + 4*j + 4 <= 128, unaligned loads.
                    let load = |s: &Spectrum| unsafe {
                        _mm256_loadu_si256(s.as_ptr().add(i * 8 + j * 4).cast())
                    };
                    let (x, y) = (load(a), load(b));
                    let (u, v) = (_mm256_srli_epi64::<30>(x), _mm256_srli_epi64::<30>(y));
                    let (x, y) = (_mm256_and_si256(x, mask), _mm256_and_si256(y, mask));
                    *lo = _mm256_add_epi64(*lo, _mm256_mul_epu32(x, y));
                    // Each difference of two 30-bit digits fits a signed dword.
                    let d = _mm256_mul_epi32(_mm256_sub_epi32(x, u), _mm256_sub_epi32(y, v));
                    *delta = _mm256_add_epi64(*delta, d);
                    *hi = _mm256_add_epi64(*hi, _mm256_mul_epu32(u, v));
                }
            }
            for (part, [lo, delta, hi]) in out.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
                // Recover the mixed sum modulo 2^64. Carry in radix 2^60
                // before extracting lanes so each scalar addition is one u128.
                let mid = _mm256_sub_epi64(_mm256_add_epi64(lo, hi), delta);
                let lo = _mm256_add_epi64(lo, _mm256_slli_epi64::<30>(_mm256_and_si256(mid, mask)));
                let hi = _mm256_add_epi64(hi, _mm256_srli_epi64::<30>(mid));
                let hi = _mm256_add_epi64(hi, _mm256_srli_epi64::<60>(lo));
                let lo = _mm256_and_si256(lo, _mm256_set1_epi64x((1 << 60) - 1));
                // SAFETY: the vectors have four u64 lanes each.
                let [lo, hi] = [lo, hi].map(|v| unsafe { core::mem::transmute::<_, [u64; 4]>(v) });
                for j in 0..4 {
                    part[j] += u128::from(lo[j]) | (u128::from(hi[j]) << 60);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn normalize_avx2<const DIV8: bool>(v: &mut [u64]) {
    let mask = _mm256_set1_epi64x((1 << 60) - 1);
    let p = _mm256_set1_epi64x(super::P60 as i64);
    // The caller supplies whole eight-word slots. Keep two independent
    // vectors in flight across the multiply and the borrow correction.
    for slot in v.as_chunks_mut::<8>().0 {
        for group in slot.as_chunks_mut::<4>().0 {
            // SAFETY: each chunk is exactly one unaligned vector.
            unsafe {
                let ptr = group.as_mut_ptr().cast();
                let a = _mm256_loadu_si256(ptr);
                let r = if DIV8 {
                    // For k = a mod 8, (a - kP)/8 = (a >> 3) + 50k - k*2^57.
                    // Both sides of the subtraction fit i64. Since a < 8P,
                    // the difference is in (-P,P), needing just one borrow fix.
                    let k = _mm256_and_si256(a, _mm256_set1_epi64x(7));
                    let hi = _mm256_slli_epi64::<57>(k);
                    let lo = _mm256_add_epi64(
                        _mm256_srli_epi64::<3>(a),
                        _mm256_mul_epu32(k, _mm256_set1_epi64x(50)),
                    );
                    let borrow = _mm256_cmpgt_epi64(hi, lo);
                    _mm256_add_epi64(_mm256_sub_epi64(lo, hi), _mm256_and_si256(borrow, p))
                } else {
                    let top = _mm256_mul_epu32(_mm256_srli_epi64::<60>(a), _mm256_set1_epi64x(399));
                    let r = _mm256_add_epi64(_mm256_and_si256(a, mask), top);
                    _mm256_sub_epi64(r, _mm256_andnot_si256(_mm256_cmpgt_epi64(p, r), p))
                };
                _mm256_storeu_si256(ptr, r);
            }
        }
    }
}

#[inline]
pub(super) fn avx512f() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx512f")
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn normalize_avx512<const DIV8: bool>(v: &mut [u64]) {
    let p = _mm512_set1_epi64(super::P60 as i64);
    let small = _mm512_set1_epi64(399);
    for group in v.as_chunks_mut::<8>().0 {
        // SAFETY: the chunk contains eight words, no alignment required.
        unsafe {
            let ptr = group.as_mut_ptr().cast();
            let a = _mm512_loadu_si512(ptr);
            let r = if DIV8 {
                let k = _mm512_and_si512(a, _mm512_set1_epi64(7));
                let hi = _mm512_slli_epi64::<57>(k);
                let lo = _mm512_add_epi64(
                    _mm512_srli_epi64::<3>(a),
                    _mm512_mul_epu32(k, _mm512_set1_epi64(50)),
                );
                let diff = _mm512_sub_epi64(lo, hi);
                _mm512_mask_add_epi64(diff, _mm512_cmplt_epu64_mask(lo, hi), diff, p)
            } else {
                let top = _mm512_mul_epu32(_mm512_srli_epi64::<60>(a), small);
                let r =
                    _mm512_add_epi64(_mm512_and_si512(a, _mm512_set1_epi64((1 << 60) - 1)), top);
                _mm512_mask_sub_epi64(r, _mm512_cmpge_epu64_mask(r, p), r, p)
            };
            _mm512_storeu_si512(ptr, r);
        }
    }
}
