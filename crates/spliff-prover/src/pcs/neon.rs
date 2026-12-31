//! Negacyclic products in coefficient order. A sliding window into [-c,c]
//! supplies the wraparound sign without splitting the inner loop.
use super::*;
use std::arch::aarch64::*;

pub(super) struct Coin {
    small: [i16; 128],
    full: [i32; 128],
}

impl Coin {
    pub(super) fn new(c: &[i32; 64]) -> Self {
        // Both the tensor and quinary schedules have |c| <= 256.
        debug_assert!(c.iter().all(|x| x.unsigned_abs() <= 256));
        let full = core::array::from_fn(|i| if i < 64 { -c[i] } else { c[i - 64] });
        Self {
            small: full.map(|x| x as i16),
            full,
        }
    }

    #[inline]
    pub(super) fn product(&self, x: &[i32; 64], sparse: bool) -> [i64; 64] {
        let mut out = [0; 64];
        // SAFETY: NEON is enabled. Each window starts in 1..=64
        // and contains 64 contiguous entries in the doubled coin.
        unsafe {
            if sparse && x.iter().all(|&v| i16::try_from(v).is_ok()) {
                // 64 * 256 * 32768 = 2^29 fits a signed 32-bit lane.
                let mut sums = [vdupq_n_s32(0); 16];
                for (i, &v) in x.iter().enumerate() {
                    let c = self.small.as_ptr().add(64 - i);
                    let digit = vdup_n_s16(v as i16);
                    for (k, sum) in sums.iter_mut().enumerate() {
                        *sum = vmlal_s16(*sum, vld1_s16(c.add(4 * k)), digit);
                    }
                }
                for (dst, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
                    vst1q_s64(dst.as_mut_ptr(), vmovl_s32(vget_low_s32(s)));
                    vst1q_s64(dst.as_mut_ptr().add(2), vmovl_high_s32(s));
                }
            } else {
                // Process one half at a time to keep all sums in registers.
                // Dense mode never tests the witness for narrowing or zero.
                for (half, dst) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let mut sums = [vdupq_n_s64(0); 16];
                    for (i, &v) in x.iter().enumerate() {
                        let c = self.full.as_ptr().add(64 - i + 32 * half);
                        let digit = vdup_n_s32(v);
                        for (k, sum) in sums.iter_mut().enumerate() {
                            *sum = vmlal_s32(*sum, vld1_s32(c.add(2 * k)), digit);
                        }
                    }
                    for (k, s) in sums.into_iter().enumerate() {
                        vst1q_s64(dst.as_mut_ptr().add(2 * k), s);
                    }
                }
            }
        }
        out
    }
}

#[cfg(target_feature = "dotprod")]
pub(super) fn fold_digits(
    coins: &[[i8; 64]],
    width: usize,
    digits: &[i8],
    repeated: &[bool],
    privacy: PrivacyMode,
) -> zeroize::Zeroizing<Vec<[i64; 64]>> {
    let sparse = skips_zero_rings(privacy);
    let rings = digits.as_chunks::<64>().0;
    debug_assert!(width.is_multiple_of(16));
    debug_assert_eq!(rings.len().div_ceil(width), coins.len());
    debug_assert!(digits.len().is_multiple_of(64));
    // Complete blocks of encoded logical zeros consist of one repeated
    // polynomial, not the zero polynomial. Fold their coins once.
    let mut combined = [0i32; 64];
    let mut shared = [0i32; 64];
    let mut live = Vec::with_capacity(coins.len());
    for (j, c) in coins.iter().enumerate() {
        let start = j * width;
        if sparse && repeated.get(j) == Some(&true) {
            for (a, &b) in combined.iter_mut().zip(c) {
                *a += i32::from(b);
            }
            shared = rings[start].map(i32::from);
            continue;
        }
        // For four adjacent x coefficients, output t needs the four
        // consecutive (descending) signed rotations starting at t-i.
        let packed: [[i8; 4]; 128] = core::array::from_fn(|i| {
            core::array::from_fn(|k| {
                let t = i.wrapping_sub(k);
                if t & 64 == 0 {
                    -c[t & 63]
                } else {
                    c[t & 63]
                }
            })
        });
        live.push((start, packed));
    }
    let offset = negacyclic_mul_i32_i32(&combined, &shared);
    // Even across the whole fold, 65536 * 64 * 2 * 2 = 2^24.
    const _: () = assert!(spliff_verify::pcs::layers::MAX_BLOCKS * 64 * 4 < i32::MAX as usize);
    let mut folded = zeroize::Zeroizing::new(vec![[0i64; 64]; width]);
    folded
        .par_chunks_mut(16)
        .enumerate()
        .for_each(|(tile, out)| {
            let mut sums = [[0i32; 64]; 16];
            for (start, packed) in &live {
                let first = start + tile * 16;
                if first >= rings.len() {
                    break;
                }
                for (dst, x) in sums.iter_mut().zip(&rings[first..]) {
                    if sparse && *x == [0; 64] {
                        continue;
                    }
                    #[cfg(test)]
                    ops::add(&ops::PRODUCTS, 1);
                    add_digits(dst, x, packed);
                }
            }
            for (dst, s) in out.iter_mut().zip(sums) {
                *dst = core::array::from_fn(|i| offset[i] + i64::from(s[i]));
            }
        });
    folded
}

#[cfg(target_feature = "dotprod")]
#[inline]
fn add_digits(dst: &mut [i32; 64], x: &[i8; 64], packed: &[[i8; 4]; 128]) {
    // SAFETY: each load reads four packed rotations. Starting at
    // 64-i for i in 0,4,..,60, the last rotation is at most 127.
    unsafe {
        let mut sums: [_; 16] = core::array::from_fn(|k| vld1q_s32(dst.as_ptr().add(4 * k)));
        for (i, word) in x.as_chunks::<4>().0.iter().enumerate() {
            let v = vreinterpretq_s8_s32(vdupq_n_s32(i32::from_ne_bytes(word.map(|v| v as u8))));
            let c = packed.as_ptr().add(64 - 4 * i);
            for (k, sum) in sums.iter_mut().enumerate() {
                *sum = vdotq_s32(*sum, vld1q_s8(c.add(4 * k).cast()), v);
            }
        }
        for (k, sum) in sums.into_iter().enumerate() {
            vst1q_s32(dst.as_mut_ptr().add(4 * k), sum);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_fold_matches_schoolbook() {
        let mut tr = Transcript::cascade();
        for _ in 0..32 {
            let c = core::array::from_fn(|i| match i {
                0 => 256,
                63 => -256,
                _ => (tr.draw_u64_p60(b"coin") % 513) as i32 - 256,
            });
            let coin = Coin::new(&c);
            let narrow = core::array::from_fn(|i| match i {
                0 => -32768,
                63 => 32767,
                _ => i32::from(tr.draw_u64_p60(b"narrow") as i16),
            });
            let full = core::array::from_fn(|i| match i {
                0 => i32::MIN,
                63 => i32::MAX,
                _ => tr.draw_u64_p60(b"full") as i32,
            });
            for x in [narrow, full] {
                let want = negacyclic_mul_i32_i32(&c, &x);
                assert_eq!(coin.product(&x, false), want);
                assert_eq!(coin.product(&x, true), want);
            }
        }
    }

    #[cfg(target_feature = "dotprod")]
    #[test]
    fn digit_fold_repeated_zeros_and_ragged_tail() {
        check_digit_fold(PCS_BLOCK);
        check_digit_fold(PCS_BLOCK / 2);
    }

    #[cfg(target_feature = "dotprod")]
    fn check_digit_fold(width: usize) {
        let mut tr = Transcript::cascade();
        let coins = spliff_verify::pcs::layers::fold_challenges(&mut tr, b"fold", 4);
        let len = 3 * width + 19;
        let mut rings = vec![[0i8; PM60_D]; len];
        let zero = core::array::from_fn(|i| if i % 8 == 7 { 1 } else { -2 });
        rings[..width].fill(zero);
        rings[2 * width..3 * width].fill(zero);
        for i in [width, width + 63, 3 * width, len - 1] {
            rings[i] = core::array::from_fn(|_| (tr.draw_u64_p60(b"x") & 3) as i8 - 2);
        }
        let mut want = vec![[0i64; 64]; width];
        for (j, block) in rings.chunks(width).enumerate() {
            let c = coins[j].map(i32::from);
            for (row, x) in want.iter_mut().zip(block) {
                let y = negacyclic_mul_i32_i32(&c, &x.map(i32::from));
                for (a, b) in row.iter_mut().zip(y) {
                    *a += b;
                }
            }
        }
        for (mode, work) in [
            (PrivacyMode::ZkStructuralZeroSkip, 4),
            (PrivacyMode::ZkConstantTime, len as u64),
        ] {
            let (got, counts) = ops::count(|| {
                fold_digits(
                    &coins,
                    width,
                    rings.as_flattened(),
                    &[true, false, true],
                    mode,
                )
            });
            assert_eq!(*got, want);
            assert_eq!(counts[2], work);
        }
    }
}
