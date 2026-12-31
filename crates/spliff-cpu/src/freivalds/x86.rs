use super::{balanced, reconstruct, scalar, E4};
use spliff_verify::links::fold::{Row, TAU};
use std::arch::x86_64::*;

// Two independent 16 by 16 transposes in the halves of each YMM.
// Load rows in four-bit reversed order. Each unpack restores one bit
// of the row index and moves a column bit into the register index.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn transpose(src: &[i8], inputs: usize, rows: usize, dst: &mut [i8]) {
    for (i, columns) in dst.chunks_exact_mut(32 * rows).enumerate() {
        for j in (0..rows).step_by(16) {
            let mut x = [_mm256_setzero_si256(); 16];
            for (reg, r) in x
                .iter_mut()
                .zip([0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15])
            {
                *reg = _mm256_loadu_si256(src.as_ptr().add((j + r) * inputs + 32 * i).cast());
            }
            macro_rules! unpack {
                ($lo:ident, $hi:ident) => {{
                    let prev = x;
                    for k in 0..8 {
                        x[2 * k] = $lo(prev[k], prev[k + 8]);
                        x[2 * k + 1] = $hi(prev[k], prev[k + 8]);
                    }
                }};
            }
            unpack!(_mm256_unpacklo_epi8, _mm256_unpackhi_epi8);
            unpack!(_mm256_unpacklo_epi16, _mm256_unpackhi_epi16);
            unpack!(_mm256_unpacklo_epi32, _mm256_unpackhi_epi32);
            unpack!(_mm256_unpacklo_epi64, _mm256_unpackhi_epi64);
            for (k, v) in x.into_iter().enumerate() {
                let p = columns.as_mut_ptr().add(k * rows + j);
                _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(v));
                _mm_storeu_si128(p.add(16 * rows).cast(), _mm256_extracti128_si256::<1>(v));
            }
        }
    }
}

pub(super) enum Digits {
    Pairs(Vec<[[i8; 16]; 4]>),
    Quads(Vec<[[i8; 16]; 8]>, [i32; 32]),
}

fn vnni() -> bool {
    is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw")
}

impl Digits {
    pub(super) fn new(r: &[E4]) -> Option<Self> {
        if r.len() >= 4 && vnni() {
            Some(Self::quads(r))
        } else if r.len() >= 2 && crate::Isa::avx2() {
            Some(Self::Pairs(balanced(r)))
        } else {
            None
        }
    }

    fn quads(r: &[E4]) -> Self {
        let digits = balanced::<8>(r);
        // Bias the weights, so the correction is shared by all columns.
        // VPDPBUSD adds modulo 2^32. Only the corrected sum needs to fit i32.
        let mut bias = [0i32; 32];
        for block in &digits {
            for (sum, d) in bias.iter_mut().zip(block.as_flattened().chunks_exact(4)) {
                *sum -= 128 * d.iter().map(|&x| i32::from(x)).sum::<i32>();
            }
        }
        Self::Quads(digits, bias)
    }

    pub(super) fn project(&self, r: &[E4], w: &[i8], dst: &mut [E4]) {
        let rows = r.len();
        assert_eq!(w.len(), dst.len() * rows);
        // SAFETY: constructors check the ISA. The kernel uses only full
        // groups of rows and every output has one complete column in w.
        let done = unsafe {
            match self {
                Self::Pairs(d) => {
                    assert!(crate::Isa::avx2() && d.len() == rows / 2);
                    pairs(d, rows, w, dst);
                    d.len() * 2
                }
                Self::Quads(d, bias) => {
                    assert!(vnni() && d.len() == rows / 4);
                    quads(d, bias, rows, w, dst);
                    d.len() * 4
                }
            }
        };
        if done < rows {
            for (v, col) in dst.iter_mut().zip(w.chunks_exact(rows)) {
                *v = v.add(scalar(&r[done..], &col[done..]));
            }
        }
    }
}

// Two columns share the sign extension. Each i32 lane accumulates
// one digit. Even (-128)*(-128) twice is exact in VPMADDWD.
#[target_feature(enable = "avx2")]
unsafe fn pairs(digits: &[[[i8; 16]; 4]], rows: usize, w: &[i8], dst: &mut [E4]) {
    for (out, cols) in dst.chunks_mut(2).zip(w.chunks(2 * rows)) {
        let mut acc = [[_mm256_setzero_si256(); 4]; 2];
        for (i, block) in digits.iter().enumerate() {
            let broadcast = |offset: usize| {
                let pair = cols
                    .as_ptr()
                    .add(offset + 2 * i)
                    .cast::<i16>()
                    .read_unaligned();
                _mm256_cvtepi8_epi16(_mm_set1_epi16(pair))
            };
            // Duplicate the first column for an unpaired final output.
            let (a, b) = (broadcast(0), broadcast(cols.len() - rows));
            for j in 0..4 {
                let d = _mm256_cvtepi8_epi16(_mm_loadu_si128(block[j].as_ptr().cast()));
                acc[0][j] = _mm256_add_epi32(acc[0][j], _mm256_madd_epi16(d, a));
                acc[1][j] = _mm256_add_epi32(acc[1][j], _mm256_madd_epi16(d, b));
            }
        }
        for (v, sums) in out.iter_mut().zip(acc) {
            // SAFETY: the four vectors contain exactly 32 signed dwords.
            let limbs: [[i32; 8]; 4] = core::mem::transmute(sums);
            *v = E4(limbs.map(reconstruct));
        }
    }
}

#[target_feature(enable = "avx512vnni,avx512bw")]
unsafe fn quads(digits: &[[[i8; 16]; 8]], bias: &[i32; 32], rows: usize, w: &[i8], dst: &mut [E4]) {
    let init: [__m512i; 2] = core::mem::transmute(*bias);
    for (out, cols) in dst.chunks_mut(4).zip(w.chunks(4 * rows)) {
        let mut acc = [init; 4];
        let offsets: [_; 4] = core::array::from_fn(|j| (j * rows).min(cols.len() - rows));
        for (i, block) in digits.iter().enumerate() {
            // SAFETY: four rows per block, two complete 64-byte vectors.
            let d: [__m512i; 2] = core::mem::transmute(*block);
            for j in 0..4 {
                let bytes = cols
                    .as_ptr()
                    .add(offsets[j] + 4 * i)
                    .cast::<i32>()
                    .read_unaligned();
                let x = _mm512_set1_epi32(bytes ^ (0x8080_8080u32 as i32));
                acc[j][0] = _mm512_dpbusd_epi32(acc[j][0], x, d[0]);
                acc[j][1] = _mm512_dpbusd_epi32(acc[j][1], x, d[1]);
            }
        }
        for (v, sums) in out.iter_mut().zip(acc) {
            let limbs: [[i32; 8]; 4] = core::mem::transmute(sums);
            *v = E4(limbs.map(reconstruct));
        }
    }
}

#[test]
fn byte_cross_product_and_accumulator_bounds() {
    use spliff_core::P60;
    let check = |r: &[E4], w: &[i8]| {
        let want: Vec<_> = w.chunks_exact(r.len()).map(|c| scalar(r, c)).collect();
        let run = |digits: Digits| {
            let mut out = vec![E4::ZERO; want.len()];
            digits.project(r, w, &mut out);
            assert_eq!(out, want);
        };
        if crate::Isa::avx2() {
            run(Digits::Pairs(balanced(r)));
        }
        if vnni() {
            run(Digits::quads(r));
        }
    };
    // Across columns every low digit meets every signed weight. The
    // non-multiple of four also exercises the scalar tail.
    let r: Vec<_> = (0..259)
        .map(|i| E4([i, P60 - 1, 0x0808_8080_8080_8080, 128]))
        .collect();
    let w: Vec<_> = (0..257)
        .flat_map(|i| (0..r.len()).map(move |j| (j + i) as i8))
        .collect();
    check(&r, &w);
    for n in [4, 131071] {
        let r = vec![E4([128, P60 - 1, 127, 0]); n];
        let w: Vec<_> = [-128, 127, 0]
            .into_iter()
            .flat_map(|x| std::iter::repeat_n(x, n))
            .collect();
        check(&r, &w);
    }
}

/// Signed challenge rows for the integer input fold of a dense panel.
pub struct IntegerFold<'a>(&'a [Row]);

impl<'a> IntegerFold<'a> {
    pub fn new(alpha: &'a [Row]) -> Option<Self> {
        (crate::Isa::avx2()
            && (1..=65536).contains(&alpha.len())
            && alpha
                .as_flattened()
                .iter()
                .all(|&a| i8::try_from(a).is_ok()))
        .then_some(Self(alpha))
    }

    /// Every sum has magnitude at most 65536 * 128 * 128.
    pub fn bytes(&self, x: &[i8], stride: usize, dst: &mut [[i32; TAU]; 64]) {
        assert!(stride >= 64 && x.len() >= 64 && self.0.len() - 1 <= (x.len() - 64) / stride);
        // SAFETY: construction checks AVX2 and the slice covers every row.
        unsafe { contract_bytes(x, stride, self.0, dst) }
    }
}

// Interleave adjacent rows for eight independent VPMADDWD dots and
// keep half of the 18 challenges in registers at a time.
#[target_feature(enable = "avx2")]
unsafe fn contract_bytes(x: &[i8], stride: usize, alpha: &[Row], dst: &mut [[i32; TAU]; 64]) {
    const HALF: usize = TAU / 2;
    const { assert!(TAU % 2 == 0) };
    for (block, tile) in dst.chunks_exact_mut(8).enumerate() {
        for start in [0, HALF] {
            let mut sums = [_mm256_setzero_si256(); HALF];
            for (i, rows) in alpha.chunks(2).enumerate() {
                let load = |row: usize| {
                    let bytes = &x[row * stride + block * 8..][..8];
                    _mm_loadl_epi64(bytes.as_ptr().cast())
                };
                let a = load(2 * i);
                let b = if rows.len() == 2 {
                    load(2 * i + 1)
                } else {
                    _mm_setzero_si128()
                };
                let data = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(a, b));
                let second = rows.last().unwrap();
                for (j, sum) in sums.iter_mut().enumerate() {
                    let k = start + j;
                    let pair = i32::from(rows[0][k] as u16) | (i32::from(second[k]) << 16);
                    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(data, _mm256_set1_epi32(pair)));
                }
            }
            for (j, sum) in sums.into_iter().enumerate() {
                let lanes: [i32; 8] = core::mem::transmute(sum);
                for (dst, value) in tile.iter_mut().zip(lanes) {
                    dst[start + j] = value;
                }
            }
        }
    }
}
