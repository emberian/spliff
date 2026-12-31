//! Exact left projection of a signed byte matrix by a public E4 vector.
//! Store W by input channel, so each column of the mathematical matrix
//! is contiguous. A prepared vector can be shared by a whole expert bank.
use rayon::prelude::*;
use spliff_core::{field::signed60, E4};

/// Convert an output-major GGUF matrix to contiguous output channels per
/// input. The bounded tiles also cover non-square, unaligned tail blocks.
pub fn input_major(src: &[i8], inputs: usize, dst: &mut [i8]) {
    assert!(inputs > 0 && src.len().is_multiple_of(inputs) && src.len() == dst.len());
    let rows = src.len() / inputs;
    if rows == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if inputs.is_multiple_of(32) && rows.is_multiple_of(16) && crate::Isa::avx2() {
        // SAFETY: complete 16-row, 32-column tiles, with the same
        // validated extent in both layouts. Neither slice needs alignment.
        return unsafe { x86::transpose(src, inputs, rows, dst) };
    }
    #[cfg(target_arch = "aarch64")]
    if inputs.is_multiple_of(16)
        && rows.is_multiple_of(16)
        && crate::Isa::detect() == crate::Isa::Neon
    {
        // SAFETY: NEON is available and both layouts contain complete
        // 16-by-16 tiles. The loads and stores allow unaligned slices.
        return unsafe { neon::transpose(src, inputs, rows, dst) };
    }
    for (i, block) in dst.chunks_mut(32 * rows).enumerate() {
        for j in (0..rows).step_by(64) {
            let live = (rows - j).min(64);
            for (k, col) in block.chunks_exact_mut(rows).enumerate() {
                let offset = j * inputs + 32 * i + k;
                for (v, row) in col[j..j + live]
                    .iter_mut()
                    .zip(src[offset..].chunks(inputs))
                {
                    *v = row[0];
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
pub use neon::IntegerFold;
#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
pub use x86::IntegerFold;

// Each of the 32 digit positions gets two adjacent rows for VPMADDWD
// or four for SDOT / VPDPBUSD. Digit 7 absorbs the final carry because
// each canonical limb has at most 60 significant bits.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn balanced<const N: usize>(r: &[E4]) -> Vec<[[i8; 16]; N]> {
    const { assert!(N == 4 || N == 8) };
    r.chunks_exact(N / 2)
        .map(|rows| {
            let mut block = [[0; 16]; N];
            for (i, row) in rows.iter().enumerate() {
                for (limb, &value) in row.0.iter().enumerate() {
                    let mut x = value as i64;
                    for d in 0..8 {
                        let digit = x as i8;
                        block.as_flattened_mut()[(8 * limb + d) * (N / 2) + i] = digit;
                        x = (x - i64::from(digit)) >> 8;
                    }
                    debug_assert_eq!(x, 0);
                }
            }
            block
        })
        .collect()
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn reconstruct(bytes: [i32; 8]) -> u64 {
    signed60(
        bytes
            .into_iter()
            .rev()
            .fold(0i128, |n, x| (n << 8) + i128::from(x)),
    )
}

pub struct WeightFold {
    r: Vec<E4>,
    #[cfg(target_arch = "aarch64")]
    digits: Vec<[[i8; 16]; 8]>,
    #[cfg(target_arch = "x86_64")]
    digits: Option<x86::Digits>,
}

impl WeightFold {
    pub fn new(r: &[E4]) -> Self {
        // Even if every byte is -128, each digit dot product fits i32.
        assert!(!r.is_empty() && r.len() <= i32::MAX as usize / (128 * 128));
        assert!(r.iter().all(|x| x.0.iter().all(|&v| v < spliff_core::P60)));
        Self {
            r: r.to_vec(),
            #[cfg(target_arch = "aarch64")]
            digits: balanced::<8>(r),
            #[cfg(target_arch = "x86_64")]
            digits: x86::Digits::new(r),
        }
    }

    /// All experts use the same output dimension. No rounding, floating
    /// point conversion or truncation of the challenge is involved.
    pub fn apply(&self, weights: &[i8]) -> Vec<E4> {
        let rows = self.r.len();
        assert!(weights.len().is_multiple_of(rows));
        let mut out = vec![E4::ZERO; weights.len() / rows];
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        if rows.is_multiple_of(4)
            && crate::accelerate::weight_projection(&self.digits, weights, &mut out)
        {
            return out;
        }
        out.par_chunks_mut(64)
            .zip(weights.par_chunks(64 * rows))
            .for_each(|(dst, w)| {
                #[cfg(target_arch = "aarch64")]
                if crate::Isa::dotprod() && rows.is_multiple_of(4) {
                    // SAFETY: runtime feature check, and four rows per
                    // digit block exactly cover each column.
                    return unsafe { project(&self.digits, w, dst) };
                }
                #[cfg(target_arch = "x86_64")]
                if let Some(digits) = &self.digits {
                    return digits.project(&self.r, w, dst);
                }
                for (v, col) in dst.iter_mut().zip(w.chunks_exact(rows)) {
                    *v = scalar(&self.r, col);
                }
            });
        out
    }
}

fn scalar(r: &[E4], col: &[i8]) -> E4 {
    let mut acc = [0i128; 4];
    for (x, &y) in r.iter().zip(col) {
        for (a, &v) in acc.iter_mut().zip(&x.0) {
            *a += i128::from(v) * i128::from(y);
        }
    }
    E4(acc.map(signed60))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn project(digits: &[[[i8; 16]; 8]], w: &[i8], dst: &mut [E4]) {
    use std::arch::aarch64::*;
    let rows = digits.len() * 4;
    // Load each challenge vector once per pair of weight columns.
    for (pair, cols) in dst.chunks_mut(2).zip(w.chunks(rows * 2)) {
        let mut acc = [[vdupq_n_s32(0); 8]; 2];
        let a = cols.as_ptr();
        let b = a.add(cols.len() - rows);
        for (i, block) in digits.iter().enumerate() {
            let broadcast = |p: *const i8| {
                let bytes = p.add(i * 4).cast::<i32>().read_unaligned();
                vreinterpretq_s8_s32(vdupq_n_s32(bytes))
            };
            let (x, y) = (broadcast(a), broadcast(b));
            for j in 0..8 {
                let d = vld1q_s8(block[j].as_ptr());
                acc[0][j] = vdotq_s32(acc[0][j], d, x);
                acc[1][j] = vdotq_s32(acc[1][j], d, y);
            }
        }
        for (value, sums) in pair.iter_mut().zip(acc) {
            for (limb, halves) in value.0.iter_mut().zip(sums.chunks_exact(2)) {
                let mut bytes = [0i32; 8];
                vst1q_s32(bytes.as_mut_ptr(), halves[0]);
                vst1q_s32(bytes.as_mut_ptr().add(4), halves[1]);
                *limb = reconstruct(bytes);
            }
        }
    }
}

#[test]
fn row_major_strips_cover_tail_channels() {
    for (inputs, outputs) in [
        (3, 1),
        (16, 16),
        (31, 63),
        (32, 16),
        (32, 64),
        (48, 80),
        (65, 129),
        (96, 48),
        (2048, 512),
    ] {
        let src: Vec<_> = (0..inputs * outputs)
            .map(|i| (i * 7 + i / inputs) as i8)
            .collect();
        let mut dst = vec![0; src.len()];
        input_major(&src, inputs, &mut dst);
        for i in 0..inputs {
            for j in 0..outputs {
                assert_eq!(dst[i * outputs + j], src[j * inputs + i]);
            }
        }
    }
}

#[test]
fn signed_columns_match_field_products() {
    use spliff_core::P60;
    for n in [1, 4, 13, 16, 20, 28, 256, 512, 1024, 2048] {
        let mut seed = 7u64;
        let r: Vec<_> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                E4([seed % P60, P60 - 1, 0x0808_8080_8080_8080, 0])
            })
            .collect();
        let w: Vec<_> = (0..n * 129)
            .map(|i| if i < n { -128 } else { (i * 97 + i / n) as i8 })
            .collect();
        let v = WeightFold::new(&r).apply(&w);
        assert_eq!(v.len(), 129);
        for (x, col) in v.iter().zip(w.chunks_exact(n)) {
            let expected = r
                .iter()
                .zip(col)
                .fold(E4::ZERO, |s, (r, &w)| s.add(r.scale(signed60(w.into()))));
            assert_eq!(*x, expected);
        }
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
#[test]
fn expert_strips_match_scalar_including_last_half_strip() {
    use spliff_core::P60;
    for (k, n) in [(256, 2048), (1024, 4096), (2048, 4608)] {
        let mut r: Vec<_> = (0..k)
            .map(|i| {
                E4([
                    128,
                    P60 - 1,
                    (i as u64 * 65537) << 21,
                    0x0808_8080_8080_8080,
                ])
            })
            .collect();
        r[0].0[0] = 129;
        let mut w: Vec<_> = (0..n * k).map(|i| (97 * i + i / k) as i8).collect();
        // The low digit of the first dot at K=2048 is 2^25 - 255,
        // an odd integer that could not round-trip through f32.
        w[..k].fill(-128);
        w[0] = -127;
        w[k..2 * k].fill(127);
        let fold = WeightFold::new(&r);
        let got = fold.apply(&w);
        for (&value, col) in got.iter().zip(w.chunks_exact(k)) {
            assert_eq!(value, scalar(&r, col));
        }
    }
}

#[test]
#[ignore = "release microbenchmark"]
fn bench_weight_fold() {
    use std::{hint::black_box, time::Instant};
    let mut tr = spliff_core::Transcript::cascade();
    let r: Vec<_> = (0..2048).map(|_| tr.draw_e4(b"row")).collect();
    let w: Vec<_> = (0..2048 * 4096)
        .map(|i| (i * 97 + i / 2048) as i8)
        .collect();
    let fold = WeightFold::new(&r);
    let run = |simd| {
        if simd {
            return fold.apply(&w);
        }
        let mut out = vec![E4::ZERO; w.len() / r.len()];
        out.par_chunks_mut(64)
            .zip(w.par_chunks(64 * r.len()))
            .for_each(|(dst, weights)| {
                for (v, col) in dst.iter_mut().zip(weights.chunks_exact(r.len())) {
                    *v = scalar(&r, col);
                }
            });
        out
    };
    assert_eq!(run(false), run(true));
    for i in 0..9 {
        for simd in [i % 2 == 0, i % 2 != 0] {
            let start = Instant::now();
            black_box(run(simd));
            eprintln!("simd={simd} fold_us={}", start.elapsed().as_micros());
        }
    }
}
