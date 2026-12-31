//! Radix-four layer kernels. The public coins are quinary and each
//! witness byte is a signed two-bit digit, including the narrow top plane.
use super::*;
use crate::folded::Weight;
use spliff_verify::pcs::layers::MAX_WIDTH;
use std::arch::x86_64::*;
use zeroize::Zeroizing;

#[derive(Clone, Copy)]
enum Kernel {
    Avx2,
    Avx512,
}

impl Kernel {
    fn detect() -> Option<Self> {
        if is_x86_feature_detected!("avx512bw") {
            Some(Self::Avx512)
        } else if is_x86_feature_detected!("avx2") {
            Some(Self::Avx2)
        } else {
            None
        }
    }
}

// Each pair of adjacent digits contributes to all 64 coefficients.
// VPMADDUBSW wants one unsigned operand. Bias each digit by 2 and
// subtract 2 * c * (1 + Y + ... + Y^63) once per product.
struct Coin {
    pairs: [[i8; 2]; 128],
    correction: [i16; 64],
}

impl Coin {
    fn new(c: &[i8; 64]) -> Self {
        debug_assert!(c.iter().all(|v| v.unsigned_abs() <= 2));
        let at = |i: usize| if i & 64 == 0 { -c[i & 63] } else { c[i & 63] };
        let pairs = core::array::from_fn(|i| [at(i), at(i.wrapping_sub(1))]);
        // At output k the terms up to c[k] have positive sign. The
        // remaining ones wrap modulo Y^64 + 1 and have negative sign.
        let mut bias = 2 * c.iter().map(|&v| i16::from(v)).sum::<i16>();
        let correction = c.map(|v| {
            bias -= 4 * i16::from(v);
            bias
        });
        Self { pairs, correction }
    }
}

pub(super) fn fold_digits(
    coins: &[[i8; 64]],
    width: usize,
    digits: &[i8],
    repeated: &[bool],
    privacy: PrivacyMode,
) -> Option<Zeroizing<Vec<[i64; 64]>>> {
    let kernel = Kernel::detect()?;
    let (rings, tail) = digits.as_chunks::<64>();
    assert!(tail.is_empty());
    Some(fold(kernel, coins, width, rings, repeated, privacy))
}

fn fold(
    kernel: Kernel,
    coins: &[[i8; 64]],
    width: usize,
    rings: &[[i8; 64]],
    repeated: &[bool],
    privacy: PrivacyMode,
) -> Zeroizing<Vec<[i64; 64]>> {
    // Across all blocks the bound is 65536 * 64 * 2 * 2 = 2^24.
    use spliff_verify::pcs::layers::MAX_BLOCKS;
    const _: () = assert!(MAX_BLOCKS * 64 * 4 < i32::MAX as usize);
    assert!(coins.len() <= MAX_BLOCKS);
    assert_eq!(rings.len().div_ceil(width), coins.len());
    let sparse = skips_zero_rings(privacy);
    let mut live = Vec::with_capacity(coins.len());
    let mut combined = [0i32; 64];
    let mut shared = None;
    for (j, (c, block)) in coins.iter().zip(rings.chunks(width)).enumerate() {
        // Complete repeated blocks encode the same logical zero. Its
        // polynomial is nonzero, so retain the sum of their challenges.
        if sparse && block.len() == width && repeated.get(j) == Some(&true) {
            shared = Some(&block[0]);
            for (x, &v) in combined.iter_mut().zip(c) {
                *x += i32::from(v);
            }
        } else {
            live.push((block, Coin::new(c)));
        }
    }
    let offset = shared.map_or([0; 64], |x| {
        negacyclic_mul_i32_i32(&combined, &x.map(i32::from))
    });
    let mut folded = Zeroizing::new(vec![[0i64; 64]; width]);
    folded
        .par_chunks_mut(16)
        .enumerate()
        .for_each(|(tile, out)| {
            let mut sums = [[0i32; 64]; 16];
            for (block, coin) in &live {
                let Some(rows) = block.get(tile * 16..) else {
                    break;
                };
                for (dst, x) in sums.iter_mut().zip(rows) {
                    // SAFETY: the kernel is selected by runtime CPU detection.
                    unsafe {
                        match kernel {
                            Kernel::Avx2 => fold_avx2(dst, x, coin, sparse),
                            Kernel::Avx512 => fold_avx512(dst, x, coin, sparse),
                        }
                    }
                }
            }
            for (dst, sum) in out.iter_mut().zip(sums) {
                *dst = core::array::from_fn(|k| offset[k] + i64::from(sum[k]));
            }
        });
    folded
}

// Each signed pair sum is at most 12 in magnitude, and even including
// the correction the running sum is bounded by 256 + 64 * 3 * 2.
// Widen to i32 only when adding the completed ring to the tile.
#[target_feature(enable = "avx2")]
fn fold_avx2(dst: &mut [i32; 64], x: &[i8; 64], coin: &Coin, sparse: bool) {
    // SAFETY: two unaligned loads cover x. At pair i the coin window
    // spans [64 - 2*i, 128 - 2*i), in bounds for all 32 pairs.
    unsafe {
        let lo = _mm256_loadu_si256(x.as_ptr().cast());
        let hi = _mm256_loadu_si256(x.as_ptr().add(32).cast());
        if sparse {
            let both = _mm256_or_si256(lo, hi);
            if _mm256_testz_si256(both, both) != 0 {
                return;
            }
        }
        #[cfg(test)]
        ops::add(&ops::PRODUCTS, 1);
        let biased = [lo, hi].map(|v| _mm256_add_epi8(v, _mm256_set1_epi8(2)));
        let words: [i16; 32] = core::mem::transmute(biased);
        let mut sums: [__m256i; 4] = core::mem::transmute(coin.correction);
        for (i, pair) in words.into_iter().enumerate() {
            let d = _mm256_set1_epi16(pair);
            let c = coin.pairs.as_ptr().add(64 - 2 * i);
            for (k, sum) in sums.iter_mut().enumerate() {
                let v = _mm256_loadu_si256(c.add(k * 16).cast());
                *sum = _mm256_add_epi16(*sum, _mm256_maddubs_epi16(d, v));
            }
        }
        let halves: [__m128i; 8] = core::mem::transmute(sums);
        for (a, s) in dst.as_chunks_mut::<8>().0.iter_mut().zip(halves) {
            let p = a.as_mut_ptr().cast();
            _mm256_storeu_si256(
                p,
                _mm256_add_epi32(_mm256_loadu_si256(p), _mm256_cvtepi16_epi32(s)),
            );
        }
    }
}

#[target_feature(enable = "avx512bw")]
fn fold_avx512(dst: &mut [i32; 64], x: &[i8; 64], coin: &Coin, sparse: bool) {
    // SAFETY: the same windows as fold_avx2, in two 32-pair loads.
    unsafe {
        let x = _mm512_loadu_si512(x.as_ptr().cast());
        if sparse && _mm512_test_epi64_mask(x, x) == 0 {
            return;
        }
        #[cfg(test)]
        ops::add(&ops::PRODUCTS, 1);
        let words: [i16; 32] = core::mem::transmute(_mm512_add_epi8(x, _mm512_set1_epi8(2)));
        let mut sums: [__m512i; 2] = core::mem::transmute(coin.correction);
        for (i, pair) in words.into_iter().enumerate() {
            let d = _mm512_set1_epi16(pair);
            let c = coin.pairs.as_ptr().add(64 - 2 * i);
            for (k, sum) in sums.iter_mut().enumerate() {
                let v = _mm512_loadu_si512(c.add(k * 32).cast());
                *sum = _mm512_add_epi16(*sum, _mm512_maddubs_epi16(d, v));
            }
        }
        let halves: [__m256i; 4] = core::mem::transmute(sums);
        for (a, s) in dst.as_chunks_mut::<16>().0.iter_mut().zip(halves) {
            let p = a.as_mut_ptr().cast();
            _mm512_storeu_si512(
                p,
                _mm512_add_epi32(_mm512_loadu_si512(p), _mm512_cvtepi16_epi32(s)),
            );
        }
    }
}

// Split each E4 component into four 15-bit limbs. A dword contains
// the same limb of two consecutive weights for VPMADDWD. Even a full
// block of -2 digits fits a signed dword without intermediate carries.
const _: () = assert!(MAX_WIDTH * 2 * 32767 < i32::MAX as usize);
type Pair = [i32; 16];

pub(super) struct Weights {
    kernel: Kernel,
    pairs: Vec<Pair>,
}

impl Weights {
    pub(super) fn new(row: &[E4]) -> Option<Self> {
        Some(Self::pack(Kernel::detect()?, row))
    }

    fn pack(kernel: Kernel, row: &[E4]) -> Self {
        assert!(row.len() <= MAX_WIDTH);
        let pairs = row
            .chunks(2)
            .map(|w| {
                let a = w[0];
                let b = w.get(1).copied().unwrap_or(E4::ZERO);
                core::array::from_fn(|i| {
                    let limb = |x: E4| ((x.0[i % 4] >> (15 * (i / 4))) & 32767) as i32;
                    limb(a) | (limb(b) << 16)
                })
            })
            .collect();
        Self { kernel, pairs }
    }
}

pub(super) fn digit_partial(
    weights: &Weights,
    rings: &[[i8; 64]],
    privacy: PrivacyMode,
) -> [E4; 64] {
    let sparse = skips_zero_rings(privacy);
    let mut sums = [[0i32; 64]; 16];
    for (w, rows) in weights.pairs.iter().zip(rings.chunks(2)) {
        let a = &rows[0];
        let b = rows.get(1).unwrap_or(&[0; 64]);
        if sparse && *a == [0; 64] && *b == [0; 64] {
            continue;
        }
        #[cfg(test)]
        ops::add(&ops::PARTIALS, rows.len() as u64);
        // SAFETY: Weights::new records the detected instruction set.
        unsafe {
            match weights.kernel {
                Kernel::Avx2 => partial_avx2(&mut sums, w, a, b),
                Kernel::Avx512 => partial_avx512(&mut sums, w, a, b),
            }
        }
    }
    // Recombine into the usual eight 30-bit half-sums before reduction.
    core::array::from_fn(|k| {
        Weight::finish(core::array::from_fn(|i| {
            let j = i % 4 + (i / 4) * 8;
            i64::from(sums[j][k]) + (i64::from(sums[j + 4][k]) << 15)
        }))
    })
}

// Interleave two rows once and keep all 64 pairs in registers. Each
// public weight pair then contributes to one contiguous plane of sums.
#[inline]
#[target_feature(enable = "avx2")]
fn digit_pairs(a: &[i8; 64], b: &[i8; 64]) -> [__m256i; 8] {
    core::array::from_fn(|i| {
        // SAFETY: the eight 8-byte reads exactly cover each input.
        unsafe {
            let x = _mm_loadl_epi64(a.as_ptr().add(8 * i).cast());
            let y = _mm_loadl_epi64(b.as_ptr().add(8 * i).cast());
            _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(x, y))
        }
    })
}

#[target_feature(enable = "avx2")]
fn partial_avx2(sums: &mut [[i32; 64]; 16], w: &Pair, a: &[i8; 64], b: &[i8; 64]) {
    let digits = digit_pairs(a, b);
    for (sum, &weight) in sums.iter_mut().zip(w) {
        let pair = _mm256_set1_epi32(weight);
        // SAFETY: both representations contain exactly 64 i32 lanes.
        let mut v: [__m256i; 8] = unsafe { core::mem::transmute(*sum) };
        for i in 0..8 {
            v[i] = _mm256_add_epi32(v[i], _mm256_madd_epi16(digits[i], pair));
        }
        *sum = unsafe { core::mem::transmute(v) };
    }
}

#[target_feature(enable = "avx512bw")]
fn partial_avx512(sums: &mut [[i32; 64]; 16], w: &Pair, a: &[i8; 64], b: &[i8; 64]) {
    // SAFETY: both representations contain exactly 64 pairs of i16.
    let digits: [__m512i; 4] = unsafe { core::mem::transmute(digit_pairs(a, b)) };
    for (sum, &weight) in sums.iter_mut().zip(w) {
        let pair = _mm512_set1_epi32(weight);
        // SAFETY: both representations contain exactly 64 i32 lanes.
        let mut v: [__m512i; 4] = unsafe { core::mem::transmute(*sum) };
        for i in 0..4 {
            v[i] = _mm512_add_epi32(v[i], _mm512_madd_epi16(digits[i], pair));
        }
        *sum = unsafe { core::mem::transmute(v) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_verify::pcs::{draw_e4_vec, layers::fold_challenges};

    const MODES: [PrivacyMode; 2] = [
        PrivacyMode::ZkStructuralZeroSkip,
        PrivacyMode::ZkConstantTime,
    ];

    // Exercise AVX2 even on machines that dispatch to AVX-512.
    fn kernels() -> impl Iterator<Item = Kernel> {
        [
            is_x86_feature_detected!("avx2").then_some(Kernel::Avx2),
            is_x86_feature_detected!("avx512bw").then_some(Kernel::Avx512),
        ]
        .into_iter()
        .flatten()
    }

    #[test]
    fn digit_partials_match_i128() {
        let mut tr = Transcript::cascade();
        let mut row = draw_e4_vec(&mut tr, b"weight", MAX_WIDTH);
        row[..32].fill(E4([P60 - 1; 4]));
        row[32] = E4([0, 32767, 1 << 30, 1 << 45]);
        let rings: Vec<_> = (0..MAX_WIDTH)
            .map(|i| match i {
                0..32 => [-2; 64],
                _ if i % 7 < 2 => [0; 64],
                _ => core::array::from_fn(|_| (tr.draw_u64_p60(b"d") & 3) as i8 - 2),
            })
            .collect();
        for n in [
            0, 1, 2, 3, 31, 32, 33, 127, 128, 129, 1023, 2047, 2048, 4096, 8191, MAX_WIDTH,
        ] {
            for mode in MODES {
                let want = block_partial(&row, rings[..n].iter().map(|r| r.map(i32::from)), mode);
                for kernel in kernels() {
                    for weights in [&row[..n], &row[..]] {
                        let packed = Weights::pack(kernel, weights);
                        assert_eq!(digit_partial(&packed, &rings[..n], mode), want);
                    }
                }
            }
        }
    }

    #[test]
    fn full_block_extremes_and_zero_work() {
        let row = vec![E4([P60 - 1; 4]); MAX_WIDTH];
        for kernel in kernels() {
            let packed = Weights::pack(kernel, &row);
            for mode in MODES {
                for d in [-2i8, -1, 0, 1] {
                    let rings = vec![[d; 64]; MAX_WIDTH];
                    let (got, counts) = ops::count(|| digit_partial(&packed, &rings, mode));
                    let expected = signed60(-i128::from(d) * MAX_WIDTH as i128);
                    assert_eq!(got, [E4([expected; 4]); 64]);
                    let skip = d == 0 && skips_zero_rings(mode);
                    assert_eq!(counts[1], if skip { 0 } else { MAX_WIDTH as u64 });
                }
            }
        }
    }

    #[test]
    fn digit_folds_match_wide_with_repeats_and_tails() {
        let mut tr = Transcript::cascade();
        for (width, len) in [
            (1usize, 1usize),
            (7, 16),
            (16, 64),
            (33, 149),
            (1024, 3091),
            (2048, 8191),
        ] {
            let coins = fold_challenges(&mut tr, b"fold", len.div_ceil(width));
            let wide: Vec<_> = coins.iter().map(|c| c.map(i32::from)).collect();
            let repeated: Vec<_> = (0..len / width).map(|j| j % 2 == 0).collect();
            let zero = core::array::from_fn(|k| if k % 8 == 7 { 1 } else { -2 });
            let rings: Vec<_> = (0..len)
                .map(|i| {
                    if repeated.get(i / width) == Some(&true) {
                        zero
                    } else if i % 3 == 0 {
                        [0; 64]
                    } else {
                        core::array::from_fn(|_| (tr.draw_u64_p60(b"x") & 3) as i8 - 2)
                    }
                })
                .collect();
            for mode in MODES {
                let want = fold_blocks(&wide, width, len, &|i| rings[i].map(i32::from), mode);
                let work = if skips_zero_rings(mode) {
                    rings
                        .iter()
                        .enumerate()
                        .filter(|(i, x)| repeated.get(i / width) != Some(&true) && **x != [0; 64])
                        .count()
                } else {
                    len
                };
                for kernel in kernels() {
                    let (got, counts) =
                        ops::count(|| fold(kernel, &coins, width, &rings, &repeated, mode));
                    assert_eq!(*got, *want);
                    assert_eq!(counts[2], work as u64);
                }
            }
        }
    }

    #[test]
    fn fold_wrap_sign_and_wide_accumulation() {
        // Y^63 * Y = -1. A second case overflows i16 across coins.
        let mut c = [0; 64];
        c[63] = -2;
        let mut x = [0; 64];
        x[1] = -2;
        let mut want = [0; 64];
        want[0] = -4;
        for mode in MODES {
            for kernel in kernels() {
                assert_eq!(fold(kernel, &[c], 1, &[x], &[], mode)[0], want);
                let got = fold(kernel, &[[2; 64]; 257], 1, &[[-2; 64]; 257], &[], mode);
                assert_eq!(
                    got[0],
                    core::array::from_fn(|k| -4 * 257 * (2 * k as i64 - 62))
                );
            }
        }
    }
}
