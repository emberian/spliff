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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn simd128(row: &[Ring60], weights: &[E4]) -> Output {
    use crate::wasm::{lane_sum, mac_packed};
    use core::arch::wasm32::*;
    let mut out = [[0; PM60_D]; 4];
    for (xs, ws) in row.chunks(TILE).zip(weights.chunks(TILE)) {
        let mut sums = [[[i64x2_splat(0); 3]; 4]; PM60_D / 2];
        for (x, w) in xs.iter().zip(ws) {
            let factors = w.0.map(|s| {
                let lo = u32x4_splat(s as u32);
                let hi = u32x4_splat((s >> 32) as u32);
                (i64x2_shuffle::<0, 2>(lo, hi), i64x2_shuffle::<0, 2>(hi, lo))
            });
            for (pair, dst) in x.as_chunks::<2>().0.iter().zip(&mut sums) {
                // SAFETY: each pair has exactly 16 bytes, unaligned loads are allowed.
                let v = unsafe { v128_load(pair.as_ptr().cast()) };
                let packed = i32x4_shuffle::<0, 2, 1, 3>(v, v);
                for j in 0..4 {
                    mac_packed(&mut dst[j], packed, factors[j].0, factors[j].1);
                }
            }
        }
        for (i, group) in sums.into_iter().enumerate() {
            for j in 0..4 {
                for k in 0..2 {
                    let dst = &mut out[j][2 * i + k];
                    *dst = red128_p60(lane_sum(group[j], k) + u128::from(*dst));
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
