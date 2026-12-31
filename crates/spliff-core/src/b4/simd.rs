//! Shoup butterflies for half-widths 128 down to 4. For any x < 2P,
//! min(x, x-P mod 2^32) reduces x without a signed comparison.
use super::{stages, N};

#[cfg(target_arch = "aarch64")]
pub(super) fn wide<const P: u32, const INV: bool>(a: &mut [u32; N], roots: &[[u32; 2]; N]) {
    use core::arch::aarch64::*;
    // SAFETY: NEON is enabled and every half is a multiple of four words.
    unsafe {
        let p = vdupq_n_u32(P);
        let reduce = |x| vminq_u32(x, vsubq_u32(x, p));
        stages::<INV>(a, roots, 0..6, |lo, hi, [w, quotient]| {
            let mul = |x| {
                let l = vmull_n_u32(vget_low_u32(x), quotient);
                let h = vmull_high_n_u32(x, quotient);
                let q = vuzp2q_u32(vreinterpretq_u32_u64(l), vreinterpretq_u32_u64(h));
                reduce(vmlsq_u32(vmulq_n_u32(x, w), q, p))
            };
            for (x, y) in lo
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(hi.as_chunks_mut::<4>().0)
            {
                let u = vld1q_u32(x.as_ptr());
                let v = vld1q_u32(y.as_ptr());
                let b = if INV { v } else { mul(v) };
                let d = vsubq_u32(vaddq_u32(u, p), b);
                vst1q_u32(x.as_mut_ptr(), reduce(vaddq_u32(u, b)));
                vst1q_u32(y.as_mut_ptr(), if INV { mul(d) } else { reduce(d) });
            }
        });
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) fn wide<const P: u32, const INV: bool>(a: &mut [u32; N], roots: &[[u32; 2]; N]) {
    use core::arch::wasm32::*;
    let p = u32x4_splat(P);
    let reduce = |x| u32x4_min(x, i32x4_sub(x, p));
    stages::<INV>(a, roots, 0..6, |lo, hi, [w, quotient]| {
        let mul = |x| {
            let q = u32x4_splat(quotient);
            let l = i64x2_extmul_low_u32x4(x, q);
            let h = i64x2_extmul_high_u32x4(x, q);
            let q = i32x4_shuffle::<1, 3, 5, 7>(l, h);
            reduce(i32x4_sub(i32x4_mul(x, u32x4_splat(w)), i32x4_mul(q, p)))
        };
        for (x, y) in lo
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(hi.as_chunks_mut::<4>().0)
        {
            // SAFETY: each chunk contains one unaligned 128-bit vector.
            unsafe {
                let u = v128_load(x.as_ptr().cast());
                let v = v128_load(y.as_ptr().cast());
                let b = if INV { v } else { mul(v) };
                let d = i32x4_sub(i32x4_add(u, p), b);
                v128_store(x.as_mut_ptr().cast(), reduce(i32x4_add(u, b)));
                v128_store(y.as_mut_ptr().cast(), if INV { mul(d) } else { reduce(d) });
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn wide<const P: u32, const INV: bool>(a: &mut [u32; N], roots: &[[u32; 2]; N]) {
    use core::arch::x86_64::*;
    let p = _mm256_set1_epi32(P as i32);
    let reduce = |x| _mm256_min_epu32(x, _mm256_sub_epi32(x, p));
    let butterfly = |u, v, w, quotient| {
        let mul = |x| {
            // Both words of each 64-bit lane share a quotient.
            let even = _mm256_mul_epu32(x, quotient);
            let odd = _mm256_mul_epu32(_mm256_srli_epi64::<32>(x), quotient);
            let q = _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(even), odd);
            reduce(_mm256_sub_epi32(
                _mm256_mullo_epi32(x, w),
                _mm256_mullo_epi32(q, p),
            ))
        };
        let b = if INV { v } else { mul(v) };
        let d = _mm256_sub_epi32(_mm256_add_epi32(u, p), b);
        (
            reduce(_mm256_add_epi32(u, b)),
            if INV { mul(d) } else { reduce(d) },
        )
    };
    let fours = |a: &mut [u32; N]| {
        // At half = 4, pack two groups and their distinct roots together.
        for (pair, ws) in a
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(roots[32..64].as_chunks::<2>().0)
        {
            let splat = |i: usize| {
                _mm256_set_m128i(
                    _mm_set1_epi32(ws[1][i] as i32),
                    _mm_set1_epi32(ws[0][i] as i32),
                )
            };
            // SAFETY: the two adjacent unaligned vectors span exactly 16 words.
            unsafe {
                let ptr = pair.as_mut_ptr().cast::<__m256i>();
                let l = _mm256_loadu_si256(ptr);
                let h = _mm256_loadu_si256(ptr.add(1));
                let x = _mm256_permute2x128_si256::<0x20>(l, h);
                let y = _mm256_permute2x128_si256::<0x31>(l, h);
                let (x, y) = butterfly(x, y, splat(0), splat(1));
                _mm256_storeu_si256(ptr, _mm256_permute2x128_si256::<0x20>(x, y));
                _mm256_storeu_si256(ptr.add(1), _mm256_permute2x128_si256::<0x31>(x, y));
            }
        }
    };
    if INV {
        fours(a);
    }
    stages::<INV>(a, roots, 0..5, |lo, hi, [w, quotient]| {
        let w = _mm256_set1_epi32(w as i32);
        let q = _mm256_set1_epi32(quotient as i32);
        for (x, y) in lo
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(hi.as_chunks_mut::<8>().0)
        {
            // SAFETY: each chunk holds one full unaligned AVX2 vector.
            unsafe {
                let u = _mm256_loadu_si256(x.as_ptr().cast());
                let v = _mm256_loadu_si256(y.as_ptr().cast());
                let (u, v) = butterfly(u, v, w, q);
                _mm256_storeu_si256(x.as_mut_ptr().cast(), u);
                _mm256_storeu_si256(y.as_mut_ptr().cast(), v);
            }
        }
    });
    if !INV {
        fours(a);
    }
}
