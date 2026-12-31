//! Packed integer products. Columns of W/V and sign planes of J are
//! contiguous, least significant bit first. No lookup is indexed by W.
use super::Isa;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(test)]
pub(super) fn counts(isa: Isa, a: &[u32], b: &[u32], stride: usize) -> Vec<i32> {
    let mut out = Vec::new();
    counts_into(isa, a, b, stride, &mut out);
    out
}

#[cfg(test)]
pub(super) fn signed_counts(
    isa: Isa,
    diff: &[u32],
    neg: &[u32],
    bias: &[i32],
    b: &[u32],
    stride: usize,
) -> Vec<i32> {
    let mut out = Vec::new();
    signed_counts_into(isa, diff, neg, bias, b, stride, &mut out);
    out
}

/// Signed binary projection via `popcount((w ^ neg) & diff) - bias`,
/// where `diff = pos ^ neg` and `bias = popcount(neg & diff)`.
pub(super) fn signed_counts_into(
    isa: Isa,
    diff: &[u32],
    neg: &[u32],
    bias: &[i32],
    b: &[u32],
    stride: usize,
    out: &mut Vec<i32>,
) {
    assert!(
        stride > 0
            && diff.len() == neg.len()
            && diff.len().is_multiple_of(stride)
            && b.len().is_multiple_of(stride)
    );
    let (m, n) = (diff.len() / stride, b.len() / stride);
    assert_eq!(bias.len(), m);
    out.resize(m.checked_mul(n).expect("projection size"), 0);
    if m == 0 || n == 0 {
        return;
    }
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Zen => unsafe { zen_signed(diff, neg, bias, b, stride, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 | Isa::Alder => unsafe { avx2_signed(diff, neg, bias, b, stride, out) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon if Isa::dotprod() => unsafe {
            neon_signed_dotprod(diff, neg, bias, b, stride, out)
        },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => unsafe { neon_signed(diff, neg, bias, b, stride, out) },
        Isa::Scalar => {
            for (i, ((d, neg_row), &row_bias)) in diff
                .chunks_exact(stride)
                .zip(neg.chunks_exact(stride))
                .zip(bias)
                .enumerate()
            {
                for (j, y) in b.chunks_exact(stride).enumerate() {
                    let sum: i32 = d
                        .iter()
                        .zip(neg_row)
                        .zip(y)
                        .map(|((&d, &ng), &w)| ((w ^ ng) & d).count_ones() as i32)
                        .sum();
                    out[i * n + j] = sum - row_bias;
                }
            }
        }
    }
}

// Compact each column once. Both operands alias so the SIMD kernel
// computes only the upper triangle, including on the compact path.
pub(super) fn gram_into(
    isa: Isa,
    v: &[u32],
    stride: usize,
    words: &[usize],
    packed: &mut Vec<u32>,
    out: &mut Vec<i32>,
) {
    if words.is_empty() {
        return counts_into(isa, v, v, stride, out);
    }
    packed.clear();
    packed.reserve(v.len() / stride * words.len());
    for col in v.chunks_exact(stride) {
        packed.extend(words.iter().map(|&i| col[i]));
    }
    counts_into(isa, packed, packed, words.len(), out);
}

pub(super) fn counts_into(isa: Isa, a: &[u32], b: &[u32], stride: usize, out: &mut Vec<i32>) {
    assert!(stride > 0 && a.len().is_multiple_of(stride) && b.len().is_multiple_of(stride));
    let (m, n) = (a.len() / stride, b.len() / stride);
    out.resize(m.checked_mul(n).expect("product size"), 0);
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Zen => unsafe { zen(a, b, stride, out) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 | Isa::Alder => unsafe { avx2(a, b, stride, out) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon if Isa::dotprod() => unsafe { neon_dotprod(a, b, stride, out) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => unsafe { neon(a, b, stride, out) },
        Isa::Scalar => {
            for (i, x) in a.chunks_exact(stride).enumerate() {
                for (j, y) in b.chunks_exact(stride).enumerate() {
                    if std::ptr::eq(a, b) && j < i {
                        continue;
                    }
                    out[i * n + j] = x
                        .iter()
                        .zip(y)
                        .map(|(x, y)| (x & y).count_ones() as i32)
                        .sum()
                }
            }
        }
    }
    if std::ptr::eq(a, b) {
        for i in 0..n {
            for j in 0..i {
                out[i * n + j] = out[j * n + i];
            }
        }
    }
}

// Keep one tile of independent products in registers. For Gram skip
// whole tiles below the diagonal. The shared epilogue mirrors it exactly.
// Clamping the fringe addresses removes bounds tests from the word loop.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! tiles {
    ($a:ident, $b:ident, $stride:ident, $out:ident, $rows:literal, $cols:literal,
     |$x:ident,$y:ident| $body:block) => {{
        let (m, n) = ($a.len() / $stride, $b.len() / $stride);
        let symmetric = std::ptr::eq($a, $b);
        // Keep complete microtiles in a block, including 3-wide AVX2.
        let block = 32 / $cols * $cols;
        for first in (0..n).step_by(block) {
            for i in (0..m).step_by($rows) {
                if symmetric && first + block <= i {
                    break;
                }
                let $x: [*const u32; $rows] =
                    std::array::from_fn(|r| $a.as_ptr().add((i + r).min(m - 1) * $stride));
                for j in (first..n.min(first + block)).step_by($cols) {
                    if symmetric && j + $cols <= i {
                        continue;
                    }
                    let $y: [*const u32; $cols] =
                        std::array::from_fn(|c| $b.as_ptr().add((j + c).min(n - 1) * $stride));
                    let values: [[i32; $cols]; $rows] = $body;
                    for (r, row) in values.iter().take(m - i).enumerate() {
                        let len = (n - j).min($cols);
                        let dst = (i + r) * n + j;
                        $out[dst..dst + len].copy_from_slice(&row[..len]);
                    }
                }
            }
        }
    }};
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! signed_tiles {
    ($diff:ident, $neg:ident, $bias:ident, $b:ident, $stride:ident, $out:ident,
     $rows:literal, $cols:literal, $width:expr, |$d:ident,$n:ident,$y:ident| $body:block) => {{
        let (m, cols) = ($diff.len() / $stride, $b.len() / $stride);
        let block = $width / $cols * $cols;
        for first in (0..cols).step_by(block) {
            for i in (0..m).step_by($rows) {
                let $d: [*const u32; $rows] =
                    std::array::from_fn(|r| $diff.as_ptr().add((i + r).min(m - 1) * $stride));
                let $n: [*const u32; $rows] =
                    std::array::from_fn(|r| $neg.as_ptr().add((i + r).min(m - 1) * $stride));
                for j in (first..cols.min(first + block)).step_by($cols) {
                    let $y: [*const u32; $cols] =
                        std::array::from_fn(|c| $b.as_ptr().add((j + c).min(cols - 1) * $stride));
                    let values: [[i32; $cols]; $rows] = $body;
                    for (r, row) in values.iter().take(m - i).enumerate() {
                        let row_bias = $bias[i + r];
                        let len = (cols - j).min($cols);
                        let dst = &mut $out[(i + r) * cols + j..][..len];
                        for (dst, &val) in dst.iter_mut().zip(&row[..len]) {
                            *dst = val - row_bias;
                        }
                    }
                }
            }
        }
    }};
}

// Load the last one to three words without touching the next column.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_tail(p: *const u32, len: usize) -> uint8x16_t {
    let zero = vdupq_n_u32(0);
    let v = if len == 1 {
        vld1q_lane_u32::<0>(p, zero)
    } else {
        let pair = vcombine_u32(vld1_u32(p), vget_high_u32(zero));
        if len == 3 {
            vld1q_lane_u32::<2>(p.add(2), pair)
        } else {
            pair
        }
    };
    vreinterpretq_u8_u32(v)
}

// Both NEON paths accumulate directly into sixteen 32-bit vectors.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon(a: &[u32], b: &[u32], stride: usize, out: &mut [i32]) {
    tiles!(a, b, stride, out, 4, 4, |x, y| {
        neon_tile::<false>(x, y, stride)
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_dotprod(a: &[u32], b: &[u32], stride: usize, out: &mut [i32]) {
    tiles!(a, b, stride, out, 4, 4, |x, y| {
        neon_tile::<true>(x, y, stride)
    });
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_tile<const DOT: bool>(
    x: [*const u32; 4],
    y: [*const u32; 4],
    stride: usize,
) -> [[i32; 4]; 4] {
    let full = stride / 4 * 4;
    let mut sums = [[vdupq_n_u32(0); 4]; 4];
    for k in (0..full).step_by(4) {
        let right = y.map(|p| vld1q_u8(p.add(k).cast()));
        for r in 0..4 {
            let left = vld1q_u8(x[r].add(k).cast());
            for c in 0..4 {
                let counts = vcntq_u8(vandq_u8(left, right[c]));
                // Dot with ones to sum four byte counts per lane.
                sums[r][c] = if DOT {
                    vdotq_u32(sums[r][c], counts, vdupq_n_u8(1))
                } else {
                    vpadalq_u16(sums[r][c], vpaddlq_u8(counts))
                };
            }
        }
    }
    if full != stride {
        let load = |p: *const u32| neon_tail(p.add(full), stride - full);
        let right = y.map(load);
        for r in 0..4 {
            let left = load(x[r]);
            for c in 0..4 {
                let counts = vcntq_u8(vandq_u8(left, right[c]));
                sums[r][c] = vpadalq_u16(sums[r][c], vpaddlq_u8(counts));
            }
        }
    }
    sums.map(|row| row.map(|v| vaddvq_u32(v) as i32))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_signed(
    diff: &[u32],
    neg: &[u32],
    bias: &[i32],
    b: &[u32],
    stride: usize,
    out: &mut [i32],
) {
    signed_tiles!(diff, neg, bias, b, stride, out, 4, 4, 32, |d, n, y| {
        neon_signed_tile::<false>(d, n, y, stride)
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_signed_dotprod(
    diff: &[u32],
    neg: &[u32],
    bias: &[i32],
    b: &[u32],
    stride: usize,
    out: &mut [i32],
) {
    signed_tiles!(diff, neg, bias, b, stride, out, 4, 4, 32, |d, n, y| {
        neon_signed_tile::<true>(d, n, y, stride)
    });
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_signed_tile<const DOT: bool>(
    d: [*const u32; 4],
    n: [*const u32; 4],
    y: [*const u32; 4],
    stride: usize,
) -> [[i32; 4]; 4] {
    let full = stride / 4 * 4;
    let mut sums = [[vdupq_n_u32(0); 4]; 4];
    for k in (0..full).step_by(4) {
        let right = y.map(|p| vld1q_u8(p.add(k).cast()));
        for r in 0..4 {
            let diff = vld1q_u8(d[r].add(k).cast());
            let neg = vld1q_u8(n[r].add(k).cast());
            for c in 0..4 {
                let counts = vcntq_u8(vandq_u8(veorq_u8(right[c], neg), diff));
                sums[r][c] = if DOT {
                    vdotq_u32(sums[r][c], counts, vdupq_n_u8(1))
                } else {
                    vpadalq_u16(sums[r][c], vpaddlq_u8(counts))
                };
            }
        }
    }
    if full != stride {
        let load = |p: *const u32| neon_tail(p.add(full), stride - full);
        let right = y.map(load);
        for r in 0..4 {
            let (diff, neg) = (load(d[r]), load(n[r]));
            for c in 0..4 {
                let counts = vcntq_u8(vandq_u8(veorq_u8(right[c], neg), diff));
                sums[r][c] = vpadalq_u16(sums[r][c], vpaddlq_u8(counts));
            }
        }
    }
    sums.map(|row| row.map(|v| vaddvq_u32(v) as i32))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_tail_mask(len: usize) -> __m256i {
    _mm256_cmpgt_epi32(
        _mm256_set1_epi32(len as i32),
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_tail_count(v: __m256i, lut: __m256i) -> __m256i {
    let mask = _mm256_set1_epi8(15);
    let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, mask));
    let hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask));
    _mm256_sad_epu8(_mm256_add_epi8(lo, hi), _mm256_setzero_si256())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(a: &[u32], b: &[u32], stride: usize, out: &mut [i32]) {
    tiles!(a, b, stride, out, 3, 3, |x, y| { avx2_tile(x, y, stride) });
}

// Separate x86 tile functions keep row clamping and address generation
// out of the word loop, even with a full set of live accumulators.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn avx2_tile(x: [*const u32; 3], y: [*const u32; 3], stride: usize) -> [[i32; 3]; 3] {
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    static NIBBLE: [u8; 32] = [15; 32];
    let zero = _mm256_setzero_si256();
    let full = stride / 8 * 8;
    let mut total = [[zero; 3]; 3];
    // 31 * 8 = 248. Widen only at block boundaries.
    for base in (0..full).step_by(31 * 8) {
        let mut bytes = [[zero; 3]; 3];
        for k in (base..full.min(base + 31 * 8)).step_by(8) {
            let right = y.map(|p| _mm256_loadu_si256(p.add(k).cast()));
            for r in 0..3 {
                let left = _mm256_loadu_si256(x[r].add(k).cast());
                // Reuse the split across all three intersections. The
                // zero low nibbles in hi prevent bits crossing bytes
                // in the 16-bit shift. Nine sums + three right + lo +
                // hi + LUT leave one temporary. Keep the mask as a
                // read-only 32-byte memory operand to avoid spilling.
                let (lo, hi): (__m256i, __m256i);
                std::arch::asm!(
                    "vpand {lo}, {x}, ymmword ptr [rip + {mask}]",
                    "vpxor {x}, {x}, {lo}",
                    mask = sym NIBBLE,
                    x = inout(ymm_reg) left => hi, lo = out(ymm_reg) lo,
                    options(pure, readonly, nostack, preserves_flags)
                );
                for c in 0..3 {
                    std::arch::asm!(
                        "vpand {t}, {lo}, {y}",
                        "vpshufb {t}, {lut}, {t}",
                        "vpaddb {sum}, {sum}, {t}",
                        "vpand {t}, {hi}, {y}",
                        "vpsrlw {t}, {t}, 4",
                        "vpshufb {t}, {lut}, {t}",
                        "vpaddb {sum}, {sum}, {t}",
                        lo = in(ymm_reg) lo, hi = in(ymm_reg) hi,
                        y = in(ymm_reg) right[c], lut = in(ymm_reg) lut,
                        sum = inout(ymm_reg) bytes[r][c], t = out(ymm_reg) _,
                        options(pure, nomem, nostack, preserves_flags)
                    );
                }
            }
        }
        for r in 0..3 {
            for c in 0..3 {
                total[r][c] = _mm256_add_epi64(total[r][c], _mm256_sad_epu8(bytes[r][c], zero));
            }
        }
    }
    if full != stride {
        let mask = avx2_tail_mask(stride - full);
        let load = |p: *const u32| _mm256_maskload_epi32(p.add(full).cast(), mask);
        let right = y.map(load);
        for r in 0..3 {
            let left = load(x[r]);
            for c in 0..3 {
                let tail = avx2_tail_count(_mm256_and_si256(left, right[c]), lut);
                total[r][c] = _mm256_add_epi64(total[r][c], tail);
            }
        }
    }
    total.map(|row| {
        row.map(|v| {
            std::mem::transmute::<__m256i, [u64; 4]>(v)
                .into_iter()
                .sum::<u64>() as i32
        })
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_signed(
    diff: &[u32],
    neg: &[u32],
    bias: &[i32],
    b: &[u32],
    stride: usize,
    out: &mut [i32],
) {
    signed_tiles!(diff, neg, bias, b, stride, out, 2, 3, 32, |d, n, y| {
        avx2_signed_tile(d, n, y, stride)
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn avx2_signed_tile(
    d: [*const u32; 2],
    n: [*const u32; 2],
    y: [*const u32; 3],
    stride: usize,
) -> [[i32; 3]; 2] {
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let nibble = _mm256_set1_epi8(15);
    let zero = _mm256_setzero_si256();
    let full = stride / 8 * 8;
    let mut total = [[zero; 3]; 2];
    // 31 * 8 = 248. Widen only at block boundaries.
    for base in (0..full).step_by(31 * 8) {
        let mut bytes = [[zero; 3]; 2];
        for k in (base..full.min(base + 31 * 8)).step_by(8) {
            let right = y.map(|p| _mm256_loadu_si256(p.add(k).cast()));
            for r in 0..2 {
                let diff = _mm256_loadu_si256(d[r].add(k).cast());
                let neg = _mm256_loadu_si256(n[r].add(k).cast());
                for c in 0..3 {
                    let v = _mm256_and_si256(_mm256_xor_si256(right[c], neg), diff);
                    let lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, nibble));
                    let hi = _mm256_shuffle_epi8(
                        lut,
                        _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble),
                    );
                    bytes[r][c] = _mm256_add_epi8(bytes[r][c], _mm256_add_epi8(lo, hi));
                }
            }
        }
        for r in 0..2 {
            for c in 0..3 {
                total[r][c] = _mm256_add_epi64(total[r][c], _mm256_sad_epu8(bytes[r][c], zero));
            }
        }
    }
    if full != stride {
        let mask = avx2_tail_mask(stride - full);
        let load = |p: *const u32| _mm256_maskload_epi32(p.add(full).cast(), mask);
        let right = y.map(load);
        for r in 0..2 {
            let (diff, neg) = (load(d[r]), load(n[r]));
            for c in 0..3 {
                let v = _mm256_and_si256(_mm256_xor_si256(right[c], neg), diff);
                total[r][c] = _mm256_add_epi64(total[r][c], avx2_tail_count(v, lut));
            }
        }
    }
    total.map(|row| {
        row.map(|v| {
            std::mem::transmute::<__m256i, [u64; 4]>(v)
                .into_iter()
                .sum::<u64>() as i32
        })
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn zen(a: &[u32], b: &[u32], stride: usize, out: &mut [i32]) {
    tiles!(a, b, stride, out, 6, 4, |x, y| { zen_tile(x, y, stride) });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
#[inline(never)]
unsafe fn zen_tile(x: [*const u32; 6], y: [*const u32; 4], stride: usize) -> [[i32; 4]; 6] {
    let full = stride / 16 * 16;
    let tail = (1u16 << (stride % 16)) - 1;
    // Keep 24 accumulators and four right vectors, streaming one left vector at a time.
    let mut sums = [[_mm512_setzero_si512(); 4]; 6];
    // The only masked load is the optional final short vector.
    macro_rules! step {
        ($load:expr) => {{
            let load = $load;
            let right = y.map(load);
            for r in 0..6 {
                let left = load(x[r]);
                for c in 0..4 {
                    sums[r][c] = _mm512_add_epi64(
                        sums[r][c],
                        _mm512_popcnt_epi64(_mm512_and_si512(left, right[c])),
                    );
                }
            }
        }};
    }
    for k in (0..full).step_by(16) {
        step!(|p: *const u32| _mm512_loadu_si512(p.add(k).cast()));
    }
    if tail != 0 {
        step!(|p: *const u32| _mm512_maskz_loadu_epi32(tail, p.add(full).cast()));
    }
    sums.map(|row| row.map(|sum| _mm512_reduce_add_epi64(sum) as i32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn zen_signed(
    diff: &[u32],
    neg: &[u32],
    bias: &[i32],
    b: &[u32],
    stride: usize,
    out: &mut [i32],
) {
    // Two pointers per sign row plus four columns fit in registers.
    // Reuse up to 512 KiB of W per sweep of the two sign planes.
    let width = (128 * 1024 / stride).clamp(4, 64);
    signed_tiles!(diff, neg, bias, b, stride, out, 4, 4, width, |d, n, y| {
        zen_signed_tile(d, n, y, stride)
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
#[inline(never)]
unsafe fn zen_signed_tile(
    d: [*const u32; 4],
    n: [*const u32; 4],
    y: [*const u32; 4],
    stride: usize,
) -> [[i32; 4]; 4] {
    let full = stride / 16 * 16;
    let tail = (1u16 << (stride % 16)) - 1;
    let mut sums = [[_mm512_setzero_si512(); 4]; 4];
    macro_rules! step {
        ($load:expr) => {{
            let load = $load;
            let right = y.map(load);
            for r in 0..4 {
                let diff = load(d[r]);
                let neg = load(n[r]);
                for c in 0..4 {
                    // 0x28 = (A ^ B) & C for A = right[c], B = neg, C = diff.
                    sums[r][c] = _mm512_add_epi64(
                        sums[r][c],
                        _mm512_popcnt_epi64(_mm512_ternarylogic_epi64::<0x28>(right[c], neg, diff)),
                    );
                }
            }
        }};
    }
    for k in (0..full).step_by(16) {
        step!(|p: *const u32| _mm512_loadu_si512(p.add(k).cast()));
    }
    if tail != 0 {
        step!(|p: *const u32| _mm512_maskz_loadu_epi32(tail, p.add(full).cast()));
    }
    sums.map(|row| row.map(|sum| _mm512_reduce_add_epi64(sum) as i32))
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(super) fn fold(isa: Isa, w: &[u32], stride: usize, alpha: &[i8]) -> Vec<i32> {
    let mut z = Vec::new();
    fold_into(isa, w, stride, alpha, &mut z);
    z
}

pub(super) fn fold_into(isa: Isa, w: &[u32], stride: usize, alpha: &[i8], z: &mut Vec<i32>) {
    assert!(stride != 0 && alpha.len() <= i32::MAX as usize / 128);
    assert_eq!(Some(w.len()), stride.checked_mul(alpha.len()));
    z.resize(stride.checked_mul(32).expect("fold size"), 0);
    // Wider accelerator panels still use the bounded SIMD weight scratch.
    if alpha.len() > crate::panel::K {
        z.fill(0);
        let mut part = zeroize::Zeroizing::new(Vec::new());
        for (cols, weights) in w
            .chunks(stride * crate::panel::K)
            .zip(alpha.chunks(crate::panel::K))
        {
            fold_into(isa, cols, stride, weights, &mut part);
            for (dst, &v) in z.iter_mut().zip(part.iter()) {
                *dst += v;
            }
        }
        return;
    }
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Zen => unsafe { fold_zen(w, stride, alpha, z) },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => unsafe { fold_avx2(w, stride, alpha, z) },
        #[cfg(target_arch = "x86_64")]
        Isa::Alder => unsafe { fold_alder(w, stride, alpha, z) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon if Isa::dotprod() => unsafe { fold_neon_dotprod(w, stride, alpha, z) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => unsafe { fold_neon_widen(w, stride, alpha, z) },
        Isa::Scalar => {
            z.fill(0);
            for (x, &a) in w.chunks_exact(stride).zip(alpha) {
                for (chunk, &bits) in z.chunks_exact_mut(32).zip(x) {
                    for (i, v) in chunk.iter_mut().enumerate() {
                        *v += ((bits >> i) & 1) as i32 * a as i32;
                    }
                }
            }
        }
    }
}

// Pack signed coefficients only once. The zero-weight tail can read
// any real column. Each pointer covers exactly stride words, and w
// stays borrowed for the duration of the SIMD loop.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
type FoldGroup = ([*const u32; 4], i32);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn fold_groups<'a>(
    w: &[u32],
    stride: usize,
    a: &[i8],
    groups: &'a mut [FoldGroup],
) -> &'a [FoldGroup] {
    let groups = &mut groups[..a.len().div_ceil(4)];
    for (g, (dst, values)) in groups.iter_mut().zip(a.chunks(4)).enumerate() {
        let mut weights = [0; 4];
        let mut columns = [w.as_ptr(); 4];
        for (j, &value) in values.iter().enumerate() {
            weights[j] = value as u8;
            columns[j] = w[(4 * g + j) * stride..].as_ptr();
        }
        *dst = (columns, i32::from_ne_bytes(weights));
    }
    groups
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn fold_neon_dotprod(w: &[u32], stride: usize, a: &[i8], z: &mut [i32]) {
    fold_neon_grouped::<true>(w, stride, a, z);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fold_neon_widen(w: &[u32], stride: usize, a: &[i8], z: &mut [i32]) {
    fold_neon_grouped::<false>(w, stride, a, z);
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_neon_grouped<const DOT: bool>(w: &[u32], stride: usize, a: &[i8], z: &mut [i32]) {
    let mut storage = [([w.as_ptr(); 4], 0); crate::panel::K.div_ceil(4)];
    let groups = fold_groups(w, stride, a, &mut storage);
    let order = vld1q_u8([0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15].as_ptr());
    for (word, dst) in z.chunks_exact_mut(32).enumerate() {
        let mut sums = [vdupq_n_s32(0); 8];
        for &(columns, weights) in groups {
            // One load per column. TBL groups corresponding bytes from
            // four columns so each lane uses all four coefficients.
            let x = columns.map(|p| (*p.add(word)).to_le());
            let bytes = vqtbl1q_u8(vreinterpretq_u8_u32(vld1q_u32(x.as_ptr())), order);
            let coeff = vreinterpretq_s8_s32(vdupq_n_s32(weights));
            for (i, sum) in sums.iter_mut().enumerate() {
                let plane = vshlq_u8(bytes, vdupq_n_s8(-(i as i8)));
                let bits = vreinterpretq_s8_u8(vandq_u8(plane, vdupq_n_u8(1)));
                *sum = if DOT {
                    vdotq_s32(*sum, bits, coeff)
                } else {
                    let lo = vmull_s8(vget_low_s8(bits), vget_low_s8(coeff));
                    let hi = vmull_high_s8(bits, coeff);
                    let dots = vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi));
                    vaddq_s32(*sum, dots)
                };
            }
        }
        // sums[i] contains bits i, i+8, i+16 and i+24.
        for (i, s) in sums.chunks_exact(4).enumerate() {
            let v = int32x4x4_t(s[0], s[1], s[2], s[3]);
            let p = dst.as_mut_ptr().add(i * 4);
            vst4q_lane_s32::<0>(p, v);
            vst4q_lane_s32::<1>(p.add(8), v);
            vst4q_lane_s32::<2>(p.add(16), v);
            vst4q_lane_s32::<3>(p.add(24), v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn fold_zen(w: &[u32], stride: usize, a: &[i8], z: &mut [i32]) {
    let mut storage = [([w.as_ptr(); 4], 0); crate::panel::K.div_ceil(4)];
    let groups = fold_groups(w, stride, a, &mut storage);
    for (word, dst) in z.chunks_exact_mut(32).enumerate() {
        let mut lo = _mm512_setzero_si512();
        let mut hi = _mm512_setzero_si512();
        for &(columns, weights) in groups {
            let [x, y, u, v] = columns.map(|ptr| *ptr.add(word));
            // Two byte weights per 16-bit lane. Each mask consumes the
            // whole witness word. Unpack interleaves within 128-bit lanes.
            let pair = |x, y| {
                _mm512_or_si512(
                    _mm512_maskz_set1_epi16(x, 1),
                    _mm512_maskz_set1_epi16(y, 256),
                )
            };
            let (ab, cd) = (pair(x, y), pair(u, v));
            let k = _mm512_set1_epi32(weights);
            lo = _mm512_dpbusd_epi32(lo, _mm512_unpacklo_epi16(ab, cd), k);
            hi = _mm512_dpbusd_epi32(hi, _mm512_unpackhi_epi16(ab, cd), k);
        }
        // Undo the 128-bit interleave once, outside the dot products.
        let first = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
        let second = _mm512_add_epi32(first, _mm512_set1_epi32(8));
        _mm512_storeu_si512(
            dst.as_mut_ptr().cast(),
            _mm512_permutex2var_epi32(lo, first, hi),
        );
        _mm512_storeu_si512(
            dst.as_mut_ptr().add(16).cast(),
            _mm512_permutex2var_epi32(lo, second, hi),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn fold_alder(w: &[u32], stride: usize, a: &[i8], z: &mut [i32]) {
    fold_256::<true>(w, stride, a, z)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fold_avx2(w: &[u32], stride: usize, a: &[i8], z: &mut [i32]) {
    fold_256::<false>(w, stride, a, z)
}

// Inline into the matching target-feature wrapper so VNNI does not
// require a call inside the packed-word loop.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fold_256<const VNNI: bool>(w: &[u32], stride: usize, a: &[i8], z: &mut [i32]) {
    let mut storage = [([w.as_ptr(); 4], 0); crate::panel::K.div_ceil(4)];
    let groups = fold_groups(w, stride, a, &mut storage);
    let shifts = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let transpose = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    for (word, dst) in z.chunks_exact_mut(32).enumerate() {
        let mut sums = [_mm256_setzero_si256(); 4];
        for &(columns, weights) in groups {
            let [x, y, u, v] = columns.map(|p| *p.add(word) as i32);
            let bytes = _mm_shuffle_epi8(_mm_setr_epi32(x, y, u, v), transpose);
            let packed = _mm256_broadcastsi128_si256(bytes);
            let k = _mm256_set1_epi32(weights);
            for (j, sum) in sums.iter_mut().enumerate() {
                let plane = _mm256_permutevar8x32_epi32(packed, _mm256_set1_epi32(j as i32));
                let bits = _mm256_and_si256(
                    _mm256_srlv_epi32(plane, shifts),
                    _mm256_set1_epi32(0x01010101),
                );
                *sum = if VNNI {
                    _mm256_dpbusd_avx_epi32(*sum, bits, k)
                } else {
                    // Two signed bytes times bits have magnitude <= 256.
                    let pairs = _mm256_maddubs_epi16(bits, k);
                    _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
                };
            }
        }
        for (i, sum) in sums.into_iter().enumerate() {
            _mm256_storeu_si256(dst.as_mut_ptr().add(8 * i).cast(), sum);
        }
    }
}

#[cfg(test)]
#[test]
fn wide_weighted_columns() {
    let stride = 5;
    for cols in [129, 256, 1023, 1024] {
        let weights: Vec<i8> = (0..cols).map(|i| (83 * i + 19) as i8).collect();
        let bits: Vec<_> = (0..stride * cols)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
            .collect();
        // Compute directly so the reference does not share the chunking.
        let mut want = vec![0i32; 32 * stride];
        for (&alpha, row) in weights.iter().zip(bits.chunks_exact(stride)) {
            for (i, z) in want.iter_mut().enumerate() {
                *z += i32::from(alpha) * ((row[i / 32] >> (i % 32)) & 1) as i32;
            }
        }
        for isa in crate::tests::isas() {
            assert_eq!(fold(isa, &bits, stride, &weights), want);
        }
    }
}

#[cfg(test)]
#[test]
fn packed_product_tiles_and_byte_overflow_boundary() {
    let variants = crate::tests::isas();
    // Straddle 31 AVX2 vectors, the NEON and AVX-512 tails,
    // and the right-hand block boundary with a non-square tile.
    for stride in [
        1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 123, 124, 125, 128, 247, 248, 249, 256, 1904,
    ] {
        let mut data = vec![u32::MAX; (7 + 65) * stride];
        for varied in [false, true] {
            if varied {
                for (i, x) in data.iter_mut().enumerate() {
                    *x = (i as u32)
                        .wrapping_mul(0x97db3799)
                        .rotate_left((i % 31) as u32);
                }
            }
            let (a, b) = data.split_at(7 * stride);
            let weights: Vec<_> = (0..65).map(|i| (128 + 121 * i) as i8).collect();
            let expected = fold(Isa::Scalar, b, stride, &weights);
            #[cfg(target_arch = "aarch64")]
            if variants.contains(&Isa::Neon) {
                let mut plain = vec![0; expected.len()];
                unsafe { fold_neon_widen(b, stride, &weights, &mut plain) };
                assert_eq!(plain, expected);
            }
            for &v in &variants {
                assert!(
                    fold(v, b, stride, &weights) == expected,
                    "{v:?} fold stride {stride}"
                );
            }
            for left in [a, b] {
                let reference = counts(Isa::Scalar, left, b, stride);
                #[cfg(target_arch = "aarch64")]
                if variants.contains(&Isa::Neon) {
                    // Force the widening fallback. Pass distinct buffers
                    // so the raw kernel computes both triangles (Gram
                    // mirroring normally happens in counts).
                    let mut plain = vec![0; reference.len()];
                    let right = b.to_vec();
                    unsafe { neon(left, &right, stride, &mut plain) };
                    assert_eq!(plain, reference);
                }
                for &v in &variants {
                    assert_eq!(
                        counts(v, left, b, stride),
                        reference,
                        "{v:?} stride {stride}"
                    );
                }
            }
            let pos = a;
            let neg = &b[..7 * stride];
            let mut diff = Vec::with_capacity(pos.len());
            let mut bias = Vec::with_capacity(7);
            for (p_row, n_row) in pos.chunks_exact(stride).zip(neg.chunks_exact(stride)) {
                let mut acc = 0u32;
                for (&p, &n) in p_row.iter().zip(n_row) {
                    let d = p ^ n;
                    diff.push(d);
                    acc += (d & n).count_ones();
                }
                bias.push(acc as i32);
            }
            let pos_ref = counts(Isa::Scalar, pos, b, stride);
            let neg_ref = counts(Isa::Scalar, neg, b, stride);
            let signed_ref: Vec<i32> = pos_ref.iter().zip(&neg_ref).map(|(x, y)| x - y).collect();
            #[cfg(target_arch = "aarch64")]
            if variants.contains(&Isa::Neon) {
                let mut plain = vec![0; signed_ref.len()];
                unsafe { neon_signed(&diff, neg, &bias, b, stride, &mut plain) };
                assert_eq!(plain, signed_ref);
            }
            for &v in &variants {
                assert_eq!(
                    signed_counts(v, &diff, neg, &bias, b, stride),
                    signed_ref,
                    "{v:?} signed stride {stride}"
                );
            }
        }
    }
}
