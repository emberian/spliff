//! Host kernels for B4 lookup and tensor projection.
use spliff_core::{field::signed60, E4};

// N=2 folds two scalar leaves. N=4 folds the linear and constant
// coefficients of two adjacent (pole + a)(pole + b) products.
#[inline(always)]
fn coefficients<const N: usize>(digits: &[i16]) -> [i32; N] {
    let mut out = [0; N];
    if N == 2 {
        out[0] = digits[0].into();
        out[1] = digits[1].into();
    } else {
        for (dst, pair) in out.chunks_exact_mut(2).zip(digits.chunks_exact(2)) {
            let (a, b) = (i32::from(pair[0]), i32::from(pair[1]));
            dst[0] = a + b;
            dst[1] = a * b;
        }
    }
    out
}

pub(super) fn weighted<const N: usize>(digits: &[i16], weights: &[E4]) -> [E4; N] {
    let digits = &digits[..N * weights.len()];
    if weights.len() == 1 {
        // The first round has the empty equality polynomial.
        debug_assert_eq!(weights[0], E4::ONE);
        return coefficients::<N>(digits).map(|v| E4::from_scalar(signed60(v.into())));
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: checked above. Each E4 has four canonical 60-bit limbs.
        return unsafe { weighted_avx2(digits, weights) };
    }
    scalar(digits, weights)
}

fn scalar<const N: usize>(digits: &[i16], weights: &[E4]) -> [E4; N] {
    let mut sums = [[0i128; 4]; N];
    for (x, d) in weights.iter().zip(digits.chunks_exact(N)) {
        for (sum, v) in sums.iter_mut().zip(coefficients::<N>(d)) {
            for (s, limb) in sum.iter_mut().zip(x.0) {
                *s += i128::from(v) * i128::from(limb);
            }
        }
    }
    sums.map(|s| E4(s.map(signed60)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weighted_avx2<const N: usize>(digits: &[i16], weights: &[E4]) -> [E4; N] {
    use std::arch::x86_64::*;
    let mut sums = [[0i128; 4]; N];
    // Split at 30 bits for four simultaneous signed widening products.
    // Even i16::MIN squared gives 8 * 2^30 * (2^30 - 1) < 2^63.
    for (ws, ds) in weights.chunks(8).zip(digits.chunks(8 * N)) {
        let mut acc = [[_mm256_setzero_si256(); 2]; N];
        for (w, d) in ws.iter().zip(ds.chunks_exact(N)) {
            // SAFETY: an E4 contains exactly four initialized u64s.
            let x = unsafe { _mm256_loadu_si256(w.0.as_ptr().cast()) };
            let lo = _mm256_and_si256(x, _mm256_set1_epi64x((1 << 30) - 1));
            let hi = _mm256_srli_epi64::<30>(x);
            for ([a, b], v) in acc.iter_mut().zip(coefficients::<N>(d)) {
                let v = _mm256_set1_epi32(v);
                *a = _mm256_add_epi64(*a, _mm256_mul_epi32(lo, v));
                *b = _mm256_add_epi64(*b, _mm256_mul_epi32(hi, v));
            }
        }
        for (sum, lanes) in sums.iter_mut().zip(acc) {
            // SAFETY: both representations are two vectors of four i64 lanes.
            let [lo, hi]: [[i64; 4]; 2] = unsafe { std::mem::transmute(lanes) };
            for i in 0..4 {
                sum[i] += i128::from(lo[i]) + (i128::from(hi[i]) << 30);
            }
        }
    }
    sums.map(|s| E4(s.map(signed60)))
}

pub(super) type Update = fn(&mut [i32], &[u64], u64, u64);

pub(super) fn select_update() -> Update {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vpopcntdq")
        {
            // SAFETY: both CPU and OS support the vector popcount.
            return |y, x, live, neg| unsafe { vector(y, x, live, neg) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
            // SAFETY: both features were detected above.
            return |y, x, live, neg| unsafe { avx2(y, x, live, neg) };
        }
    }
    update
}

// popcount((x xor neg) & live) - popcount(neg) is the signed dot.
// The bias is shared across all columns and removed once per panel.
#[inline(always)]
fn update(dst: &mut [i32], src: &[u64], live: u64, neg: u64) {
    for (y, &x) in dst.iter_mut().zip(src) {
        *y += ((x ^ neg) & live).count_ones() as i32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn vector(dst: &mut [i32], src: &[u64], live: u64, neg: u64) {
    update(dst, src, live, neg)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn avx2(dst: &mut [i32], src: &[u64], live: u64, neg: u64) {
    use std::arch::x86_64::*;
    let n = src.len().min(dst.len()) / 8 * 8;
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let nibble = _mm256_set1_epi8(15);
    for (y, x) in dst[..n].chunks_exact_mut(8).zip(src[..n].chunks_exact(8)) {
        // SAFETY: each slice has eight words, loaded and stored unaligned.
        unsafe {
            let count = |i| {
                let v = _mm256_loadu_si256(x.as_ptr().add(i).cast());
                let v = _mm256_and_si256(
                    _mm256_xor_si256(v, _mm256_set1_epi64x(neg as i64)),
                    _mm256_set1_epi64x(live as i64),
                );
                let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, nibble));
                let hi =
                    _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble));
                _mm256_sad_epu8(_mm256_add_epi8(hi, lo), _mm256_setzero_si256())
            };
            let a = _mm256_shuffle_ps::<0x88>(
                _mm256_castsi256_ps(count(0)),
                _mm256_castsi256_ps(count(4)),
            );
            let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_castps_si256(a));
            let old = _mm256_loadu_si256(y.as_ptr().cast());
            _mm256_storeu_si256(y.as_mut_ptr().cast(), _mm256_add_epi32(old, packed));
        }
    }
    update(&mut dst[n..], &src[n..], live, neg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::field::P60;

    #[test]
    fn signed_leaf_products_and_tails() {
        for n in [1, 2, 7, 8, 9, 16, 32, 64] {
            let mut w = vec![E4([P60 - 1, 1, 1 << 30, (1 << 30) - 1]); n];
            if n == 1 {
                w[0] = E4::ONE;
            }
            for d in [vec![i16::MIN; n * 4], [i16::MAX, -8, 21, -16384].repeat(n)] {
                assert_eq!(weighted::<2>(&d, &w), scalar::<2>(&d, &w));
                assert_eq!(weighted::<4>(&d, &w), scalar::<4>(&d, &w));
            }
        }
    }

    #[test]
    fn signed_projection_with_bias() {
        let x: Vec<_> = (0..37u64)
            .map(|i| i.wrapping_mul(0x9e3779b97f4a7c15))
            .collect();
        for (pos, neg) in [(0, u64::MAX), (0x15551, 0xaa0a), (!0x345, 0x345)] {
            let mut got = vec![11; x.len()];
            select_update()(&mut got, &x, pos | neg, neg);
            for (&v, &word) in got.iter().zip(&x) {
                assert_eq!(
                    v - neg.count_ones() as i32,
                    11 + (word & pos).count_ones() as i32 - (word & neg).count_ones() as i32
                );
            }
        }
    }
}
