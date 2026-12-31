//! One coefficient per vector, with lanes spanning independent slots.
//! Transpose at the boundaries to preserve the contiguous Spectrum layout.
use super::{Points, Twiddle60, FWD, INV, P60};

#[inline(always)]
fn butterflies<const INVERSE: bool, V: Copy>(
    x: &mut [V; 16],
    splat: impl Fn(u64) -> V,
    add: impl Fn(V, V) -> V,
    sub: impl Fn(V, V) -> V,
    mul: impl Fn(Twiddle60, V) -> V,
) {
    // Splitting X^(2N) - w² into X^N ± w uses the same bit-reversed
    // roots as transform_ring60, starting here with the cyclic root 1.
    macro_rules! stage {
        ($n:literal) => {{
            for i in 0..8 / $n {
                for j in i * 2 * $n..i * 2 * $n + $n {
                    let (a, b) = (x[j], x[j + $n]);
                    if INVERSE {
                        // Successive inputs are below P, 2P, 4P.
                        let d = sub(add(a, splat($n * P60)), b);
                        x[j] = add(a, b);
                        x[j + $n] = if i == 0 { d } else { mul(INV[i], d) };
                    } else {
                        // The first block doubles its bound. All other
                        // blocks grow by at most 2P per stage.
                        let (t, bias) = if i == 0 {
                            (b, (4 / $n) * P60)
                        } else {
                            (mul(FWD[i], b), 2 * P60)
                        };
                        x[j] = add(a, t);
                        x[j + $n] = sub(add(a, splat(bias)), t);
                    }
                }
            }
        }};
    }
    if INVERSE {
        stage!(1);
        stage!(2);
        stage!(4);
    } else {
        // Zero padding duplicates the first eight coefficients. Consume
        // both copies at width four with roots 1 and ZETA16^4.
        for j in 0..4 {
            let (a, b) = (x[j], x[j + 4]);
            let t = mul(FWD[1], b);
            x[j] = add(a, b);
            x[j + 4] = sub(add(a, splat(P60)), b);
            x[j + 8] = add(a, t);
            x[j + 12] = sub(add(a, splat(2 * P60)), t);
        }
        stage!(2);
        stage!(1);
    }
}

#[inline]
pub(super) fn transform<const INVERSE: bool>(f: &mut Points) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: test CPU features and OS vector state once per ring.
    unsafe {
        if super::super::x86::ifma() {
            return x86::ifma::<INVERSE>(f);
        }
        if super::x86::avx512f() {
            return x86::avx512::<INVERSE>(f);
        }
        if super::super::x86::avx2() {
            return x86::avx2::<INVERSE>(f);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled at compile time.
    unsafe {
        neon::<INVERSE>(f)
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    wasm::<INVERSE>(f);
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    scalar::<INVERSE>(f);
}

#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
fn scalar<const INVERSE: bool>(f: &mut Points) {
    for x in f.as_chunks_mut::<16>().0 {
        butterflies::<INVERSE, _>(x, |a| a, |a, b| a + b, |a, b| a - b, Twiddle60::mul_lazy);
    }
}

// Keep the vector types and the target-feature boundary local to each
// kernel. Each square transpose is its own inverse.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
    target_arch = "x86_64"
))]
macro_rules! batches {
    ($f:ident, $inv:ident, $n:literal, $v:ty, $transpose:ident,
     $splat:expr, $add:expr, $sub:expr, $mul:expr) => {{
        for rows in $f.as_chunks_mut::<16>().0.as_chunks_mut::<$n>().0 {
            let mut cols = [$splat(0); 16];
            let width = if $inv { 16 } else { 8 };
            for j in (0..width).step_by($n) {
                let tile: [[u64; $n]; $n] =
                    core::array::from_fn(|i| rows[i].as_chunks::<$n>().0[j / $n]);
                // SAFETY: each row has exactly one vector's bits. All
                // bit patterns are valid and no pointer alignment is assumed.
                let tile = unsafe { core::mem::transmute::<_, [$v; $n]>(tile) };
                cols[j..j + $n].copy_from_slice(&$transpose(tile));
            }
            butterflies::<$inv, _>(&mut cols, $splat, $add, $sub, $mul);
            for (j, tile) in cols.as_chunks::<$n>().0.iter().enumerate() {
                let tile = $transpose(*tile);
                // SAFETY: reverse the same value conversion as above.
                let tile = unsafe { core::mem::transmute::<_, [[u64; $n]; $n]>(tile) };
                for i in 0..$n {
                    rows[i].as_chunks_mut::<$n>().0[j] = tile[i];
                }
            }
        }
    }};
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn neon<const INVERSE: bool>(f: &mut Points) {
    use core::arch::aarch64::*;
    let transpose = |[a, b]: [uint64x2_t; 2]| [vzip1q_u64(a, b), vzip2q_u64(a, b)];
    // NEON has no 64-bit widening multiply. Use MUL/UMULH for each
    // Shoup product while the sums and differences stay in NEON.
    let mul = |w: Twiddle60, v| {
        let lo = w.mul_lazy(vgetq_lane_u64::<0>(v));
        let hi = w.mul_lazy(vgetq_lane_u64::<1>(v));
        vsetq_lane_u64::<1>(hi, vdupq_n_u64(lo))
    };
    batches!(
        f,
        INVERSE,
        2,
        uint64x2_t,
        transpose,
        |x| vdupq_n_u64(x),
        |x, y| vaddq_u64(x, y),
        |x, y| vsubq_u64(x, y),
        mul
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn wasm<const INVERSE: bool>(f: &mut Points) {
    use core::arch::wasm32::*;
    let transpose = |[a, b]: [v128; 2]| [i64x2_shuffle::<0, 2>(a, b), i64x2_shuffle::<1, 3>(a, b)];
    batches!(
        f,
        INVERSE,
        2,
        v128,
        transpose,
        |x| u64x2_splat(x),
        |x, y| i64x2_add(x, y),
        |x, y| i64x2_sub(x, y),
        Twiddle60::mul_lazy_wasm
    );
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use crate::field::x86::{
        mul_lazy_avx2, mul_lazy_avx512, mul_lazy_ifma, transpose4, transpose8,
    };
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2<const INVERSE: bool>(f: &mut Points) {
        batches!(
            f,
            INVERSE,
            4,
            __m256i,
            transpose4,
            |x| _mm256_set1_epi64x(x as i64),
            |x, y| _mm256_add_epi64(x, y),
            |x, y| _mm256_sub_epi64(x, y),
            |w, x| mul_lazy_avx2(w, x)
        );
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn avx512<const INVERSE: bool>(f: &mut Points) {
        batches!(
            f,
            INVERSE,
            8,
            __m512i,
            transpose8,
            |x| _mm512_set1_epi64(x as i64),
            |x, y| _mm512_add_epi64(x, y),
            |x, y| _mm512_sub_epi64(x, y),
            |w, x| mul_lazy_avx512(w, x)
        );
    }

    #[target_feature(enable = "avx512ifma,avx512dq")]
    pub(super) unsafe fn ifma<const INVERSE: bool>(f: &mut Points) {
        batches!(
            f,
            INVERSE,
            8,
            __m512i,
            transpose8,
            |x| _mm512_set1_epi64(x as i64),
            |x, y| _mm512_add_epi64(x, y),
            |x, y| _mm512_sub_epi64(x, y),
            |w, x| mul_lazy_ifma(w, x)
        );
    }
}

#[test]
fn slot_lanes_match_scalar() {
    fn check<const INVERSE: bool>(input: Points) {
        let mut expected = input;
        scalar::<INVERSE>(&mut expected);
        let mut got = input;
        transform::<INVERSE>(&mut got);
        assert_eq!(got, expected);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: exercise the lower tiers on hosts with IFMA too.
        unsafe {
            if super::super::x86::avx2() {
                got = input;
                x86::avx2::<INVERSE>(&mut got);
                assert_eq!(got, expected);
            }
            if super::x86::avx512f() {
                got = input;
                x86::avx512::<INVERSE>(&mut got);
                assert_eq!(got, expected);
            }
        }
    }
    let mut seed = 0xf11d_bfd5_25c2_c661u64;
    for _ in 0..32 {
        let input = core::array::from_fn(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            match i % 7 {
                0 => 0,
                1 => P60 - 1,
                _ => seed % P60,
            }
        });
        check::<false>(input);
        check::<true>(input);
    }
}
