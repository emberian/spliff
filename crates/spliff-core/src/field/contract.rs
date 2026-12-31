//! Scalar extension of a row of base-field rings. All four coordinates
//! use the same row, with one constant E4 weight per 64 consecutive words.
use super::{red128_p60, Ring60, E4, PM60_D};

type Output = [Ring60; 4];

// 256*(P-1)² + (P-1) fits in u128, including the previous tile.
const TILE: usize = super::ntt16::MAX_COLUMNS;

/// Return the four component planes of `sum_j row[j] * weights[j]`.
/// Both slices must have equal length and contain canonical residues.
pub fn contract_e4(row: &[Ring60], weights: &[E4]) -> Output {
    assert_eq!(row.len(), weights.len());
    #[cfg(target_arch = "x86_64")]
    // SAFETY: dispatch includes OS support for the register state.
    unsafe {
        if super::x86::ifma() {
            return x86::ifma(row, weights);
        }
        if super::x86::avx2() {
            return x86::avx2(row, weights);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if row.len() >= 32 {
        return neon(row, weights);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return simd128(row, weights);
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    scalar(row, weights)
}

#[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
fn scalar(row: &[Ring60], weights: &[E4]) -> Output {
    let mut out = [[0; PM60_D]; 4];
    // Each pair of coordinates revisits the same 512-byte-stride rows.
    // Limit the working set to 16 KiB of rings and 1 KiB of weights.
    const BLOCK: usize = 32;
    const { assert!(BLOCK <= TILE) };
    for (xs, ws) in row.chunks(BLOCK).zip(weights.chunks(BLOCK)) {
        // Eight independent widening products per iteration.
        for i in (0..PM60_D).step_by(2) {
            let mut acc = [[0u128; 2]; 4];
            for (x, w) in xs.iter().zip(ws) {
                for j in 0..4 {
                    for k in 0..2 {
                        acc[j][k] += super::wide_mul(x[i + k], w.0[j]);
                    }
                }
            }
            for j in 0..4 {
                for k in 0..2 {
                    out[j][i + k] = red128_p60(acc[j][k] + u128::from(out[j][i + k]));
                }
            }
        }
    }
    out
}

// Split the four weights once per row. Each broadcast lane feeds a
// pair of adjacent key coefficients. Eight products fit in each outer
// sum, and the mixed sum has at most 16 products strictly below 2^60.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn neon(row: &[Ring60], weights: &[E4]) -> Output {
    use core::arch::aarch64::*;
    const BLOCK: usize = 128;
    const MASK: u64 = (1 << 30) - 1;
    let mut out = [[0; PM60_D]; 4];
    let mut split = [[0u32; 8]; BLOCK];
    for (xs, ws) in row.chunks(BLOCK).zip(weights.chunks(BLOCK)) {
        for (pack, w) in split.iter_mut().zip(ws) {
            for k in 0..4 {
                pack[k] = (w.0[k] & MASK) as u32;
                pack[k + 4] = (w.0[k] >> 30) as u32;
            }
        }
        for i in (0..PM60_D).step_by(2) {
            // SAFETY: NEON is enabled. Each x has a pair at i, and each
            // packed weight contains two disjoint groups of four u32s.
            unsafe {
                let mut acc = [[vdupq_n_u64(0); 4]; 4];
                for (rows, coeffs) in xs.chunks(8).zip(split.chunks(8)) {
                    let mut sums = [[vdupq_n_u64(0); 3]; 4];
                    for (x, w) in rows.iter().zip(coeffs) {
                        let v = vld1q_u64(x.as_ptr().add(i));
                        let a = vand_u32(vmovn_u64(v), vdup_n_u32(MASK as u32));
                        let h = vshrn_n_u64::<30>(v);
                        let b = vld1q_u32(w.as_ptr());
                        let g = vld1q_u32(w.as_ptr().add(4));
                        macro_rules! product {
                            ($j:literal) => {{
                                let [lo, mid, hi] = &mut sums[$j];
                                *lo = vmlal_laneq_u32::<$j>(*lo, a, b);
                                *mid = vmlal_laneq_u32::<$j>(*mid, a, g);
                                *mid = vmlal_laneq_u32::<$j>(*mid, h, b);
                                *hi = vmlal_laneq_u32::<$j>(*hi, h, g);
                            }};
                        }
                        product!(0);
                        product!(1);
                        product!(2);
                        product!(3);
                    }
                    // Split before adding another group. Each uncarried
                    // digit grows by < 2^35 per group, for at most 16 groups.
                    let mask = vdupq_n_u64(MASK);
                    for (dst, [lo, mid, hi]) in acc.iter_mut().zip(sums) {
                        dst[0] = vaddq_u64(dst[0], vandq_u64(lo, mask));
                        dst[1] = vaddq_u64(vsraq_n_u64::<30>(dst[1], lo), vandq_u64(mid, mask));
                        dst[2] = vaddq_u64(vsraq_n_u64::<30>(dst[2], mid), vandq_u64(hi, mask));
                        dst[3] = vsraq_n_u64::<30>(dst[3], hi);
                    }
                }
                for (plane, digits) in out.iter_mut().zip(acc) {
                    let [a, b, c, d] = digits.map(|v| core::mem::transmute::<_, [u64; 2]>(v));
                    for k in 0..2 {
                        let t = a[k] as u128
                            + ((b[k] as u128) << 30)
                            + ((c[k] as u128) << 60)
                            + ((d[k] as u128) << 90);
                        plane[i + k] = red128_p60(t + u128::from(plane[i + k]));
                    }
                }
            }
        }
    }
    out
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn simd128(row: &[Ring60], weights: &[E4]) -> Output {
    use core::arch::wasm32::*;
    const MASK: u64 = (1 << 30) - 1;
    let mut out = [[0; PM60_D]; 4];
    let zero = i64x2_splat(0);
    let mask = u64x2_splat(MASK);
    let mut factors = [[(zero, zero); 4]; 8];
    for (xs, ws) in row.chunks(TILE).zip(weights.chunks(TILE)) {
        let mut sums = [[[zero; 4]; 4]; PM60_D / 2];
        for (block, weights) in xs.chunks(8).zip(ws.chunks(8)) {
            for (dst, w) in factors.iter_mut().zip(weights) {
                *dst = w.0.map(|v| {
                    let a = u32x4_splat((v & MASK) as u32);
                    let b = u32x4_splat((v >> 30) as u32);
                    (i64x2_shuffle::<0, 2>(a, b), i64x2_shuffle::<0, 2>(b, a))
                });
            }
            for (i, dst) in sums.iter_mut().enumerate() {
                // Eight terms per half, at most sixteen products < 2^60
                // in the mixed sum. No carry checks in the inner loop.
                let mut dots = [[zero; 3]; 4];
                for (x, w) in block.iter().zip(&factors) {
                    // SAFETY: 2*i and 2*i+1 are in x. Unaligned loads are allowed.
                    let v = unsafe { v128_load(x.as_ptr().add(2 * i).cast()) };
                    let a = i32x4_shuffle::<0, 2, 4, 6>(v128_and(v, mask), u64x2_shr(v, 30));
                    for (dot, &(b, c)) in dots.iter_mut().zip(w) {
                        dot[0] = i64x2_add(dot[0], i64x2_extmul_low_u32x4(a, b));
                        let mixed =
                            i64x2_add(i64x2_extmul_low_u32x4(a, c), i64x2_extmul_high_u32x4(a, c));
                        dot[1] = i64x2_add(dot[1], mixed);
                        dot[2] = i64x2_add(dot[2], i64x2_extmul_high_u32x4(a, b));
                    }
                }
                // Each uncarried digit grows by < 2^35 per group, for
                // at most 32 groups. Recompose once per tile.
                for (s, [lo, mid, hi]) in dst.iter_mut().zip(dots) {
                    s[0] = i64x2_add(s[0], v128_and(lo, mask));
                    s[1] = i64x2_add(s[1], i64x2_add(u64x2_shr(lo, 30), v128_and(mid, mask)));
                    s[2] = i64x2_add(s[2], i64x2_add(u64x2_shr(mid, 30), v128_and(hi, mask)));
                    s[3] = i64x2_add(s[3], u64x2_shr(hi, 30));
                }
            }
        }
        for (i, group) in sums.into_iter().enumerate() {
            for (plane, values) in out.iter_mut().zip(group) {
                // SAFETY: a v128 holds two consecutive u64 lanes.
                let [a, b, c, d] =
                    values.map(|v| unsafe { core::mem::transmute::<_, [u64; 2]>(v) });
                for k in 0..2 {
                    let t = a[k] as u128
                        + ((b[k] as u128) << 30)
                        + ((c[k] as u128) << 60)
                        + ((d[k] as u128) << 90);
                    plane[2 * i + k] = red128_p60(t + u128::from(plane[2 * i + k]));
                }
            }
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512ifma,avx512dq")]
    pub(super) unsafe fn ifma(row: &[Ring60], weights: &[E4]) -> Output {
        let mut out = [[0; PM60_D]; 4];
        for (xs, ws) in row.chunks(TILE).zip(weights.chunks(TILE)) {
            for i in (0..PM60_D).step_by(8) {
                let mut sums = [[_mm512_setzero_si512(); 3]; 4];
                for (x, w) in xs.iter().zip(ws) {
                    // SAFETY: i ranges from 0 through 56 in steps of 8.
                    let a = unsafe { _mm512_loadu_si512(x.as_ptr().add(i).cast()) };
                    let h = _mm512_srli_epi64::<52>(a);
                    for (j, [lo, mid, hi]) in sums.iter_mut().enumerate() {
                        let b = _mm512_set1_epi64(w.0[j] as i64);
                        let g = _mm512_srli_epi64::<52>(b);
                        // The middle digit sums at most 3*256 52-bit
                        // terms. Each high limb of an operand has 8 bits.
                        *lo = _mm512_madd52lo_epu64(*lo, a, b);
                        *mid = _mm512_madd52hi_epu64(*mid, a, b);
                        *mid = _mm512_madd52lo_epu64(*mid, h, b);
                        *mid = _mm512_madd52lo_epu64(*mid, a, g);
                        *hi = _mm512_madd52hi_epu64(*hi, h, b);
                        *hi = _mm512_madd52hi_epu64(*hi, a, g);
                        *hi = _mm512_madd52lo_epu64(*hi, h, g);
                    }
                }
                for (plane, digits) in out.iter_mut().zip(sums) {
                    // SAFETY: each vector holds eight independent u64 lanes.
                    let [lo, mid, hi] =
                        digits.map(|v| unsafe { core::mem::transmute::<_, [u64; 8]>(v) });
                    for k in 0..8 {
                        let t = lo[k] as u128 + ((mid[k] as u128) << 52) + ((hi[k] as u128) << 104);
                        plane[i + k] = red128_p60(t + u128::from(plane[i + k]));
                    }
                }
            }
        }
        out
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2(row: &[Ring60], weights: &[E4]) -> Output {
        let mut out = [[0; PM60_D]; 4];
        let mask = _mm256_set1_epi64x((1 << 30) - 1);
        for (xs, ws) in row.chunks(TILE).zip(weights.chunks(TILE)) {
            // Put both radix-2^30 digits in separate dwords once per
            // weight. A broadcast then feeds all three products.
            let mut split = [[0u64; 4]; TILE];
            for (r, w) in split.iter_mut().zip(ws) {
                *r = w.0.map(|v| (v & 0x3fff_ffff) | ((v >> 30) << 32));
            }
            for i in (0..PM60_D).step_by(4) {
                let mut acc = [[_mm256_setzero_si256(); 4]; 4];
                for (block, coeffs) in xs.chunks(8).zip(split.chunks(8)) {
                    let mut sums = [[_mm256_setzero_si256(); 3]; 4];
                    for (x, w) in block.iter().zip(coeffs) {
                        // SAFETY: i ranges from 0 through 60 in steps of 4.
                        let a = unsafe { _mm256_loadu_si256(x.as_ptr().add(i).cast()) };
                        let h = _mm256_srli_epi64::<30>(a);
                        let a = _mm256_and_si256(a, mask);
                        let d = _mm256_sub_epi32(a, h);
                        for (j, [lo, delta, hi]) in sums.iter_mut().enumerate() {
                            let b = _mm256_set1_epi64x(w[j] as i64);
                            let g = _mm256_srli_epi64::<32>(b);

                            *lo = _mm256_add_epi64(*lo, _mm256_mul_epu32(a, b));
                            *hi = _mm256_add_epi64(*hi, _mm256_mul_epu32(h, g));
                            *delta = _mm256_add_epi64(
                                *delta,
                                _mm256_mul_epi32(d, _mm256_sub_epi32(b, g)),
                            );
                        }
                    }
                    for (dst, [lo, delta, hi]) in acc.iter_mut().zip(sums) {
                        // (a-h)(b-g) = ab+hg-ag-hb. Recover the mixed
                        // sum modulo 2^64. It is < 2*8*2^60, hence exact.
                        let mid = _mm256_sub_epi64(_mm256_add_epi64(lo, hi), delta);
                        // Retain four uncarried digits in vectors until
                        // the end of the tile. Each of 32 additions is
                        // below 2^35, including the mixed digit carry.
                        dst[0] = _mm256_add_epi64(dst[0], _mm256_and_si256(lo, mask));
                        dst[1] = _mm256_add_epi64(
                            dst[1],
                            _mm256_add_epi64(
                                _mm256_srli_epi64::<30>(lo),
                                _mm256_and_si256(mid, mask),
                            ),
                        );
                        dst[2] = _mm256_add_epi64(
                            dst[2],
                            _mm256_add_epi64(
                                _mm256_srli_epi64::<30>(mid),
                                _mm256_and_si256(hi, mask),
                            ),
                        );
                        dst[3] = _mm256_add_epi64(dst[3], _mm256_srli_epi64::<30>(hi));
                    }
                }
                for (plane, sums) in out.iter_mut().zip(acc) {
                    // SAFETY: four independent u64 lanes per vector.
                    let [a, b, c, d] =
                        sums.map(|v| unsafe { core::mem::transmute::<_, [u64; 4]>(v) });
                    for k in 0..4 {
                        let x = a[k] as u128
                            + ((b[k] as u128) << 30)
                            + ((c[k] as u128) << 60)
                            + ((d[k] as u128) << 90);
                        plane[i + k] = red128_p60(x + u128::from(plane[i + k]));
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::P60;
    use alloc::vec;

    #[test]
    fn contraction_boundaries() {
        let mut rng = blake3::Hasher::new_keyed(&[7; 32]).finalize_xof();
        let mut word = || {
            let mut b = [0; 8];
            rng.fill(&mut b);
            u64::from_le_bytes(b) % P60
        };
        let mut xs = vec![[0; PM60_D]; 2048];
        let mut ws = vec![E4::ZERO; xs.len()];
        for (i, (x, w)) in xs.iter_mut().zip(&mut ws).enumerate() {
            *x = core::array::from_fn(|_| word());
            x[..4].copy_from_slice(&[0, (1 << 30) - 1, P60 - 1, 1 << 52]);
            *w = E4([
                word(),
                P60 - 1,
                1 << 30,
                if i % 2 == 0 { 0 } else { word() },
            ]);
        }
        for n in [0, 1, 7, 8, 9, 31, 32, 33, 63, 127, 128, 255, 256, 257, 1024, 2048] {
            let (x, w) = (&xs[..n], &ws[..n]);
            let mut want = [[0; PM60_D]; 4];
            for (ring, weight) in x.iter().zip(w) {
                for (plane, factor) in want.iter_mut().zip(weight.0) {
                    for (v, &a) in plane.iter_mut().zip(ring) {
                        let t = u128::from(*v) + u128::from(a) * u128::from(factor);
                        *v = (t % u128::from(P60)) as u64;
                    }
                }
            }
            assert_eq!(scalar(x, w), want);
            assert_eq!(contract_e4(x, w), want);
            #[cfg(target_arch = "x86_64")]
            if super::super::x86::avx2() {
                // SAFETY: also exercise AVX2 when IFMA wins dispatch.
                assert_eq!(unsafe { x86::avx2(x, w) }, want);
            }
        }
    }
}
