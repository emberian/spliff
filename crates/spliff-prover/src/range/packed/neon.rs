//! Pack signed digits and multiply a row by the fixed range weights.
use super::{E4, PLANES, WIDTH};
use spliff_core::field::{mul60, P60, ZETA16};
use std::arch::aarch64::*;

const _: () = assert!(PLANES == 8 && WIDTH == 64);

pub(super) fn encode_neon(ring: &[i8; WIDTH * PLANES]) -> [u16; WIDTH] {
    let mut out = [0; WIDTH];
    for (src, dst) in ring
        .as_chunks::<64>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<8>().0)
    {
        // SAFETY: LD4 reads 16 groups of four digits. Each group makes
        // one byte, so the store writes exactly eight consecutive codes.
        unsafe {
            let int8x16x4_t(a, b, c, d) = vld4q_s8(src.as_ptr());
            let bias = |x| vreinterpretq_u8_s8(vaddq_s8(x, vdupq_n_s8(2)));
            let pair = |x, y| vsliq_n_u8::<2>(bias(x), bias(y));
            let bytes = vsliq_n_u8::<4>(pair(a, b), pair(c, d));
            #[cfg(target_endian = "big")]
            let bytes = vrev16q_u8(bytes);
            vst1q_u16(dst.as_mut_ptr(), vreinterpretq_u16_u8(bytes));
        }
    }
    out
}

const MASK: u64 = (1 << 30) - 1;

// The four lanes are the four output components of one E4. For row
// component i, the window starting at 3-i already includes T^4 = ZETA16
// on wrapped terms. Pre-shift the second plane for the high row digit.
#[repr(align(16))]
struct Block([[[u32; 7]; 2]; 2]);

pub(super) struct Table(Vec<Block>);

impl Table {
    pub(super) fn new(values: &[E4]) -> Self {
        let blocks = values
            .iter()
            .map(|&E4([a, b, c, d])| {
                let coeff = [
                    mul60(b, ZETA16),
                    mul60(c, ZETA16),
                    mul60(d, ZETA16),
                    a,
                    b,
                    c,
                    d,
                ];
                Block([coeff, coeff.map(|x| mul60(x, 1 << 30))].map(|v| {
                    [v.map(|x| (x & MASK) as u32), v.map(|x| (x >> 30) as u32)]
                }))
            })
            .collect();
        Self(blocks)
    }

    pub(super) fn fill(&self, row: E4, dst: &mut [E4]) {
        let dst = &mut dst[..self.0.len()];
        // SAFETY: i is in 0..4, so each four-lane load lies in 0..7.
        // The two stores cover the low and high pairs of one E4.
        unsafe {
            let digits = row.0.map(|x| {
                [vdupq_n_u32((x & MASK) as u32), vdupq_n_u32((x >> 30) as u32)]
            });
            for (block, out) in self.0.iter().zip(dst) {
                let mut lo = [vdupq_n_u64(0); 2];
                let mut mid = [vdupq_n_u64(0); 2];
                for (i, xs) in digits.iter().enumerate() {
                    for (&x, [a, b]) in xs.iter().zip(&block.0) {
                        let a = vld1q_u32(a.as_ptr().add(3 - i));
                        let b = vld1q_u32(b.as_ptr().add(3 - i));
                        lo[0] = vmlal_u32(lo[0], vget_low_u32(a), vget_low_u32(x));
                        lo[1] = vmlal_high_u32(lo[1], a, x);
                        mid[0] = vmlal_u32(mid[0], vget_low_u32(b), vget_low_u32(x));
                        mid[1] = vmlal_high_u32(mid[1], b, x);
                    }
                }
                for k in 0..2 {
                    // Each sum is below 8 * 2^60. Split mid at bit 32:
                    // 2^(32+30) = 4 * 399 mod P60, and the three terms
                    // together are below 2^63 + 2^62 + 2^42.
                    let lower = vshll_n_u32::<30>(vmovn_u64(mid[k]));
                    let upper = vmull_n_u32(vshrn_n_u64::<32>(mid[k]), 4 * 399);
                    let sum = vaddq_u64(lo[k], vaddq_u64(lower, upper));
                    let top = vmovn_u64(vshrq_n_u64::<60>(sum));
                    let r = vmlal_n_u32(vandq_u64(sum, vdupq_n_u64((1 << 60) - 1)), top, 399);
                    let p = vdupq_n_u64(P60);
                    let value = vsubq_u64(r, vandq_u64(vcgeq_u64(r, p), p));
                    vst1q_u64(out.0.as_mut_ptr().add(2 * k), value);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::packed::{code, encode, merge, scatter, BucketSum, Weights};
    use spliff_core::Transcript;

    #[test]
    fn every_code_in_lane_order() {
        for start in (0..=u16::MAX).step_by(WIDTH) {
            let ring = core::array::from_fn(|i| {
                let id = start + (i / PLANES) as u16;
                ((id >> (2 * (i % PLANES))) & 3) as i8 - 2
            });
            let want = core::array::from_fn(|k| code(&ring[k * PLANES..][..PLANES]) as u16);
            assert_eq!(encode(&ring), want);
        }
    }

    #[test]
    fn fixed_products_match_extension_multiplication() {
        let mut tr = Transcript::cascade();
        let edges = [
            E4::ZERO,
            E4::ONE,
            E4([P60 - 1; 4]),
            E4([MASK, MASK + 1, P60 - 1, 1 << 59]),
            E4([0, 1, 1 << 20, (1 << 40) - 1]),
        ];
        let mut values: [_; WIDTH] = core::array::from_fn(|_| tr.draw_e4(b"weight"));
        values[..edges.len()].copy_from_slice(&edges);
        for width in [1, 2, 4, 8, 16, 32, 64] {
            let weights = Weights::new(&values[..width]);
            for x in edges.into_iter().chain((0..128).map(|_| tr.draw_e4(b"row"))) {
                let mut got = [E4::ONE; WIDTH];
                weights.fill(x, &mut got);
                for i in 0..width {
                    assert_eq!(got[i], x.mul(values[i]));
                }
                assert!(got[width..].iter().all(|&v| v == E4::ONE));
            }
        }
    }

    #[test]
    fn scatter_carries_and_repeated_codes() {
        let mut got = [BucketSum::default(); 5];
        let mut counts = [0; 5];
        let mut want = [[E4::ZERO; 2]; 5];
        let l = [E4([P60 - 1; 4]); WIDTH];
        let eq = core::array::from_fn(|i| E4([0, i as u64, P60 - 1, P60 / 2]));
        for i in 0..32 {
            let codes = core::array::from_fn(|k| ((k * i) % 5) as u16);
            scatter(&mut got, &mut counts, &codes, &l, &eq);
            for (k, &id) in codes.iter().enumerate() {
                merge(&mut want[id as usize], [l[k], eq[k]]);
            }
            assert_eq!(got.map(BucketSum::finish), want);
        }
    }
}
