//! Four slots per AVX2 vector or all eight per IFMA vector. A no_std
//! build can opt in with target features and has no runtime dependency.
use super::*;
use core::arch::x86_64::*;

#[inline]
pub(crate) fn avx2() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

#[inline]
pub(super) fn ifma() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512ifma") && std::is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512ifma",
            target_feature = "avx512dq"
        ))
    }
}

// Keep the three uncarried digits in vectors until the end of the
// tile. Only then reconstruct the wrapping u128 Karatsuba leaves.
macro_rules! inner {
    ($a:expr, $b:expr, $lanes:literal, $bits:literal, $zero:expr, $load:ident, $mac:ident) => {{
        let mut out = [0; PM60_D];
        for (xs, ys) in $a.chunks(INNER_TILE).zip($b.chunks(INNER_TILE)) {
            for i in (0..PM60_SLOTS).step_by($lanes) {
                let mut acc = [[$zero; 3]; 27];
                for (x, y) in xs.iter().zip(ys) {
                    let u = $load(x, i);
                    let v = $load(y, i);
                    for k in 0..27 {
                        $mac(&mut acc[k], u[k], v[k]);
                    }
                }
                for lane in 0..$lanes {
                    let p = core::array::from_fn(|k| {
                        let [l, m, h] = acc[k].map(|v| {
                            // SAFETY: the vector has exactly $lanes u64 lanes.
                            let words: [u64; $lanes] = unsafe { core::mem::transmute(v) };
                            u128::from(words[lane])
                        });
                        W((l + (m << $bits)).wrapping_add(h << (2 * $bits)))
                    });
                    accumulate(&mut out, i + lane, p);
                }
            }
        }
        out
    }};
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn transpose4([a, b, c, d]: [__m256i; 4]) -> [__m256i; 4] {
    let l = _mm256_unpacklo_epi64(a, b);
    let h = _mm256_unpackhi_epi64(a, b);
    let m = _mm256_unpacklo_epi64(c, d);
    let n = _mm256_unpackhi_epi64(c, d);
    [
        _mm256_permute2x128_si256::<0x20>(l, m),
        _mm256_permute2x128_si256::<0x20>(h, n),
        _mm256_permute2x128_si256::<0x31>(l, m),
        _mm256_permute2x128_si256::<0x31>(h, n),
    ]
}

// Group the even or odd 128-bit pairs in four rows, then join both groups.
#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn transpose8(rows: [__m512i; 8]) -> [__m512i; 8] {
    let mut v = [_mm512_setzero_si512(); 8];
    for parity in 0..2 {
        let pair = |i: usize| {
            if parity == 0 {
                _mm512_unpacklo_epi64(rows[i], rows[i + 1])
            } else {
                _mm512_unpackhi_epi64(rows[i], rows[i + 1])
            }
        };
        let (a, b, c, d) = (pair(0), pair(2), pair(4), pair(6));
        let lo = _mm512_shuffle_i64x2::<0x88>(a, b);
        let hi = _mm512_shuffle_i64x2::<0x88>(c, d);
        v[parity] = _mm512_shuffle_i64x2::<0x88>(lo, hi);
        v[parity + 4] = _mm512_shuffle_i64x2::<0xdd>(lo, hi);
        let lo = _mm512_shuffle_i64x2::<0xdd>(a, b);
        let hi = _mm512_shuffle_i64x2::<0xdd>(c, d);
        v[parity + 2] = _mm512_shuffle_i64x2::<0x88>(lo, hi);
        v[parity + 6] = _mm512_shuffle_i64x2::<0xdd>(lo, hi);
    }
    v
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn inner_avx2(a: &[Ring60], b: &[Ring60]) -> Ring60 {
    let zero = _mm256_setzero_si256();
    let load = |x: &Ring60, i: usize| {
        let mut v = [zero; 8];
        for j in [0, 4] {
            // SAFETY: i is 0 or 4. The last load ends at word 63.
            let row =
                |k: usize| unsafe { _mm256_loadu_si256(x.as_ptr().add((i + k) * 8 + j).cast()) };
            v[j..j + 4].copy_from_slice(&transpose4(core::array::from_fn(row)));
        }
        eval8(v, |x, y| _mm256_add_epi64(x, y))
    };
    // Inputs <2^63, so both mixed products and the low carry fit
    // together in u64. Only the top digit wraps over 32 columns.
    let mac = |acc: &mut [__m256i; 3], x, y| {
        let shr = |v| _mm256_srli_epi64::<32>(v);
        let digit = |v| _mm256_and_si256(v, _mm256_set1_epi64x(0xffff_ffff));
        let (xh, yh) = (shr(x), shr(y));
        let lo = _mm256_mul_epu32(x, y);
        let mixed = _mm256_add_epi64(_mm256_mul_epu32(xh, y), _mm256_mul_epu32(x, yh));
        let m = _mm256_add_epi64(mixed, shr(lo));
        let hi = _mm256_add_epi64(_mm256_mul_epu32(xh, yh), shr(m));
        acc[0] = _mm256_add_epi64(acc[0], digit(lo));
        acc[1] = _mm256_add_epi64(acc[1], digit(m));
        acc[2] = _mm256_add_epi64(acc[2], hi);
    };
    inner!(a, b, 4, 32, zero, load, mac)
}

#[target_feature(enable = "avx512ifma")]
pub(super) unsafe fn inner_ifma(a: &[Ring60], b: &[Ring60]) -> Ring60 {
    let zero = _mm512_setzero_si512();
    let load = |x: &Ring60, _: usize| {
        let row = |i: usize| {
            // SAFETY: each of the eight slots contains eight u64s.
            unsafe { _mm512_loadu_si512(x.as_ptr().add(8 * i).cast()) }
        };
        let v = transpose8(core::array::from_fn(row));
        eval8(v, |x, y| _mm512_add_epi64(x, y))
    };
    // Base 2^52. Each middle digit sums at most 3 * 32 52-bit
    // values. The high-by-high product needs only 22 bits.
    let mac = |acc: &mut [__m512i; 3], x, y| {
        let (xh, yh) = (_mm512_srli_epi64::<52>(x), _mm512_srli_epi64::<52>(y));
        acc[0] = _mm512_madd52lo_epu64(acc[0], x, y);
        let m = _mm512_madd52hi_epu64(acc[1], x, y);
        let m = _mm512_madd52lo_epu64(m, xh, y);
        acc[1] = _mm512_madd52lo_epu64(m, x, yh);
        let h = _mm512_madd52hi_epu64(acc[2], xh, y);
        let h = _mm512_madd52hi_epu64(h, x, yh);
        acc[2] = _mm512_madd52lo_epu64(h, xh, yh);
    };
    inner!(a, b, 8, 52, zero, load, mac)
}

// Both kernels use the same Shoup convention and lazy bounds as stage().
// Keep target-feature transitions outside the butterfly loops.
macro_rules! transform {
    ($x:ident, $inverse:ident, $lanes:literal, $vector:ty, $splat:ident, $add:ident, $sub:ident, $mul:ident) => {{
        // The stage sizes and group counts are fixed. Give LLVM the
        // offsets directly, without dynamic division or slice iterators
        // that cross a target-feature boundary.
        let (chunks, _) = $x.as_chunks_mut::<$lanes>();
        macro_rules! stage {
            ($n:literal, $inv:literal) => {{
                let roots = if $inv { &INV } else { &FWD };
                let bias = $splat((if $inv { $n / 8 } else { 2 }) as i64 * P60 as i64);
                let half = $n / $lanes;
                for i in 0..32 / $n {
                    let w = roots[32 / $n + i];
                    for j in 0..half {
                        let left = 2 * i * half + j;
                        let right = left + half;
                        // SAFETY: fixed-size arrays and their vectors have equal
                        // sizes. Value conversions require no pointer alignment.
                        unsafe {
                            let a = core::mem::transmute::<[u64; $lanes], $vector>(chunks[left]);
                            let b = core::mem::transmute::<[u64; $lanes], $vector>(chunks[right]);
                            let (u, v) = if $inv {
                                ($add(a, b), $mul(w, $sub($add(a, bias), b)))
                            } else {
                                let t = $mul(w, b);
                                ($add(a, t), $sub($add(a, bias), t))
                            };
                            chunks[left] = core::mem::transmute::<$vector, [u64; $lanes]>(u);
                            chunks[right] = core::mem::transmute::<$vector, [u64; $lanes]>(v);
                        }
                    }
                }
            }};
        }
        if $inverse {
            stage!(8, true);
            stage!(16, true);
            stage!(32, true);
        } else {
            stage!(32, false);
            stage!(16, false);
            stage!(8, false);
        }
    }};
}

// AVX2 and AVX-512F both have widening u32 products.
macro_rules! shoup32 {
    ($name:ident, $isa:literal, $vec:ty, $shr:ident, $shl:ident, $splat:ident, $word:ident,
     $mul:ident, $add:ident, $sub:ident, $and:ident) => {
        #[inline]
        #[target_feature(enable = $isa)]
        pub(super) fn $name(w: Twiddle60, x: $vec) -> $vec {
            let hi = |v| $shr::<32>(v);
            let lo = |v| $and(v, $splat(0xffff_ffff));
            let y = $word(w.1 as i32);
            let yh = $word((w.1 >> 32) as i32);
            // High half of x * floor(2^64 w / P). Sum three 32-bit pieces
            // before carrying. Summing full cross products could overflow,
            // and LLVM turns the serial carry idiom in high64 into scalar MULs.
            let m = $mul(hi(x), y);
            let t = $mul(x, yh);
            let middle = $add(hi($mul(x, y)), $add(lo(m), lo(t)));
            let q = $add($add($mul(hi(x), yh), hi(middle)), $add(hi(m), hi(t)));

            // x*w - q*P = x*w + 399*q - (q << 60) modulo 2^64.
            // Combine all three cross terms before the single shift.
            let k = $splat(w.0 as i64);
            let small = $splat(399);
            let cross = $add($mul(hi(x), k), $mul(x, hi(k)));
            let cross = $add(cross, $mul(hi(q), small));
            let low = $add($mul(x, k), $mul(q, small));
            $add($sub(low, $shl::<60>(q)), $shl::<32>(cross))
        }
    };
}

shoup32!(
    mul_lazy_avx2,
    "avx2",
    __m256i,
    _mm256_srli_epi64,
    _mm256_slli_epi64,
    _mm256_set1_epi64x,
    _mm256_set1_epi32,
    _mm256_mul_epu32,
    _mm256_add_epi64,
    _mm256_sub_epi64,
    _mm256_and_si256
);
shoup32!(
    mul_lazy_avx512,
    "avx512f",
    __m512i,
    _mm512_srli_epi64,
    _mm512_slli_epi64,
    _mm512_set1_epi64,
    _mm512_set1_epi32,
    _mm512_mul_epu32,
    _mm512_add_epi64,
    _mm512_sub_epi64,
    _mm512_and_si512
);

#[target_feature(enable = "avx2")]
pub(super) unsafe fn transform_avx2(x: &mut Ring60, inverse: bool) {
    transform!(
        x,
        inverse,
        4,
        __m256i,
        _mm256_set1_epi64x,
        _mm256_add_epi64,
        _mm256_sub_epi64,
        mul_lazy_avx2
    );
}

#[test]
fn avx2_shoup_full_words() {
    if !avx2() {
        return;
    }
    for w in FWD.into_iter().chain(INV).chain([Twiddle60::new(P60 - 1)]) {
        for x in [
            [0, 1, P60 - 1, P60],
            [u32::MAX as u64, 1 << 32, 8 * P60 - 1, u64::MAX],
            [u64::MAX - 1, u64::MAX << 32, 1 << 63, (1 << 63) - 1],
        ] {
            // SAFETY: AVX2 is present and the vectors have four u64 lanes.
            let got: [u64; 4] =
                unsafe { core::mem::transmute(mul_lazy_avx2(w, core::mem::transmute(x))) };
            assert_eq!(got, x.map(|z| w.mul_lazy(z)));
        }
    }
}

#[inline]
#[target_feature(enable = "avx512ifma,avx512dq")]
pub(super) fn mul_lazy_ifma(w: Twiddle60, x: __m512i) -> __m512i {
    let y = _mm512_set1_epi64(w.1 as i64);
    let xh = _mm512_srli_epi64::<52>(x);
    let yh = _mm512_srli_epi64::<52>(y);
    // For full u64 arguments, the two mixed products have 12-bit
    // high digits. Include the uncarried middle digit in bits 64..127.
    let m = _mm512_madd52hi_epu64(_mm512_setzero_si512(), x, y);
    let m = _mm512_madd52lo_epu64(m, xh, y);
    let m = _mm512_madd52lo_epu64(m, x, yh);
    let h = _mm512_madd52lo_epu64(_mm512_setzero_si512(), xh, yh);
    let h = _mm512_madd52hi_epu64(h, xh, y);
    let h = _mm512_madd52hi_epu64(h, x, yh);
    let q = _mm512_add_epi64(_mm512_srli_epi64::<12>(m), _mm512_slli_epi64::<40>(h));
    _mm512_sub_epi64(
        _mm512_mullo_epi64(x, _mm512_set1_epi64(w.0 as i64)),
        _mm512_mullo_epi64(q, _mm512_set1_epi64(P60 as i64)),
    )
}

#[target_feature(enable = "avx512ifma,avx512dq")]
pub(super) unsafe fn transform_ifma(x: &mut Ring60, inverse: bool) {
    transform!(
        x,
        inverse,
        8,
        __m512i,
        _mm512_set1_epi64,
        _mm512_add_epi64,
        _mm512_sub_epi64,
        mul_lazy_ifma
    );
}
