//! Pair two independent slots for Karatsuba evaluation. AArch64 has
//! scalar 64x64 -> 128 (mul/umulh), but no equivalent NEON operation.
use super::*;
use core::arch::aarch64::*;

#[inline]
pub(super) fn normalize<const DIV8: bool>(values: &mut [u64]) {
    // SAFETY: NEON is enabled and each chunk contains a full pair.
    unsafe {
        let p = vdupq_n_u64(P60);
        for pair in values.as_chunks_mut::<2>().0 {
            let x = vld1q_u64(pair.as_ptr());
            let y = if DIV8 {
                // k = -x mod 8. Form x + kP using a shift and a widening
                // multiply-subtract. Even x + k*2^60 stays below 2^64.
                let k = vandq_u64(vsubq_u64(vdupq_n_u64(0), x), vdupq_n_u64(7));
                let t = vaddq_u64(x, vshlq_n_u64::<60>(k));
                vshrq_n_u64::<3>(vmlsl_n_u32(t, vmovn_u64(k), 399))
            } else {
                let lo = vandq_u64(x, vdupq_n_u64((1 << 60) - 1));
                vmlal_n_u32(lo, vmovn_u64(vshrq_n_u64::<60>(x)), 399)
            };
            vst1q_u64(pair.as_mut_ptr(), vsubq_u64(y, vandq_u64(p, vcgeq_u64(y, p))));
        }
    }
}

#[inline(always)]
fn eval(v: &[u64; 16]) -> [uint64x2_t; 27] {
    // SAFETY: the two disjoint slots each provide four unaligned pairs.
    unsafe {
        let mut cols = [vdupq_n_u64(0); 8];
        for i in (0..8).step_by(2) {
            let a = vld1q_u64(v.as_ptr().add(i));
            let b = vld1q_u64(v.as_ptr().add(8 + i));
            cols[i] = vzip1q_u64(a, b);
            cols[i + 1] = vzip2q_u64(a, b);
        }
        eval8(cols, |a, b| vaddq_u64(a, b))
    }
}

pub(super) fn inner(a: &[Ring60], b: &[Ring60]) -> Ring60 {
    let mut out = [0; PM60_D];
    for (xs, ys) in a.chunks(INNER_TILE).zip(b.chunks(INNER_TILE)) {
        for pair in 0..PM60_SLOTS / 2 {
            let mut acc = [[W(0u128); 27]; 2];
            // Limit each pass to ten independent u128 accumulators.
            // With all 54 live, register spills dominate the loop.
            macro_rules! part {
                ($first:expr, $end:expr) => {
                    for (x, y) in xs.iter().zip(ys) {
                        let u = eval(&x.as_chunks::<16>().0[pair]);
                        let v = eval(&y.as_chunks::<16>().0[pair]);
                        for k in $first..$end {
                            // SAFETY: this module requires NEON. Both lanes are present.
                            let (x, y) = unsafe {
                                (
                                    [vgetq_lane_u64::<0>(u[k]), vgetq_lane_u64::<1>(u[k])],
                                    [vgetq_lane_u64::<0>(v[k]), vgetq_lane_u64::<1>(v[k])],
                                )
                            };
                            acc[0][k] += W(x[0] as u128 * y[0] as u128);
                            acc[1][k] += W(x[1] as u128 * y[1] as u128);
                        }
                    }
                };
            }
            part!(0, 4);
            part!(4, 9);
            part!(9, 13);
            part!(13, 18);
            part!(18, 22);
            part!(22, 27);
            for (lane, p) in acc.into_iter().enumerate() {
                accumulate(&mut out, 2 * pair + lane, p);
            }
        }
    }
    out
}
