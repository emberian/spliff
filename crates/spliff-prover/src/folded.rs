//! Universal Standalone Zero-Replay `SPLF60` Prover (`columns = 3`).
//!
//! Not hiding: the tree roots are deterministic commitments to the witness images and the
//! sumcheck values are unmasked linear combinations of the witness. Only the last opening is
//! masked by the terminal profile. `VerifierKey::masks_transcript` reports this per receipt.
//!
//! Works for every `.srel` bundle (`1` to `19+` tables, `1` to `65,536+` rows, linked or unlinked)
//! with ZERO `FoldBinding` replay and ZERO explicit `SPLL60` dumps:
//! - Parallel `u64` bit-sliced forward evaluator (`64` rows/word, enforces `TableSpec::check_schedule` `B-5`)
//! - Resident CUDA or parallel CPU byte-table contraction for `A_s1 * W`
//! - Exact 3-way All-`Bin1` `TensorBin1` projection (`R = 1024`, `< 2^-197` CLT-free clearing)
//! - Global positive-cone `u64`-popcount Gram `G = V^T V` (lower triangle)
//! - Optional `Hotwire` / multi-chunk `Shout` / `Twist` link sumchecks
//! - Stage-2 `E4` Gram sumcheck + batched `(V4), (V5), (V8), V8-pad, links` + tree consistency
//! - Recursive `PM60` PCS folding (`pcs::prove_layers`) -> 3-tie-ring Whiteout/SHUTTLE/StatLhlZk terminal!

use crate::{
    b4_folded,
    links::twist::{Sparse as SparseTwist, Twist},
    pcs::{decomp_u60, eval_rings_e4, layers, E4Sink, PcsTree, ProductGrid},
    terminal, FusedTableEngine, ProveError, TableInputStream,
};
use rayon::prelude::*;
use spliff_core::{
    field::*, wire::TIES, BitSliceOp, OneHotChunkSpec as Chunk, PrivacyMode, Ring60,
    SpliffProof, SrelBundle, TableFoldSummary, TerminalProfile, Transcript, E4,
};
use spliff_verify::{
    folded::{
        build_leaf_terminal_rows, draw_link_weights, linear_port_table, link_target, transpose_v_spec,
        FoldedLayout, G_DIGITS, G_OFFSET, G_POWERS, S1_BLOCK, S1_GAMMA, S1_RANK, Y_BASE, Y_HALF,
        Z_BASE, Z_HALF,
    },
    links::{
        fold::{alpha as draw_alpha, Layout, Row, TAU},
        protocol::{self, Channel, Factor, Index, Query, Target, Term, Work},
    },
    pcs::{
        e4_sc_next, AlignedSeg, TreeCheckParams, DIGIT_OFFSET, DIGIT_POWERS, PCS_BLOCK, PCS_DIGITS,
        PCS_RANK, PCS_ULO_RINGS, W_POWERS,
    },
    tensor_bin1::{eq_e4, TensorBin1, R as BIN1_R},
    VerifierKey,
};

/// Multiply coefficient-order `Ring60` by `X^shift` modulo `X^64 + 1`.
#[inline]
fn mul_x_pow(a: &Ring60, shift: usize) -> Ring60 {
    let mut out = [0u64; PM60_D];
    for i in 0..PM60_D - shift {
        out[shift + i] = a[i];
    }
    for i in 0..shift {
        out[i] = sub60(0, a[PM60_D - shift + i]);
    }
    out
}

/// Build an L2-resident `256`-entry 8-bit M4R byte table (`128 KiB`) for `a * (b0 + b1*X + ... + b7*X^7)`
/// in coefficient order modulo `(X^64 + 1, P60)` using only `255` additions (zero multiplies!).
#[inline(always)]
fn build_m4r_byte_table(a: &Ring60) -> Vec<Ring60> {
    let mut tab = vec![[0u64; PM60_D]; 256];
    for bit in 0..8usize {
        let shifted = mul_x_pow(a, bit);
        let step = 1usize << bit;
        for m in 0..step {
            let (lo, hi) = tab.split_at_mut(step);
            let src = &lo[m];
            let dst = &mut hi[m];
            for i in 0..PM60_D {
                dst[i] = add60(src[i], shifted[i]);
            }
        }
    }
    tab
}

/// Contract binary rows against one coefficient-order key row. Select
/// the vector width once for the entire tile, including table generation.
/// Only for `ZkStructuralZeroSkip`: zero columns, words and bytes of the
/// witness are skipped and the table is indexed by witness bytes.
fn m4r_commit_tile(
    a_coeff: &[Ring60],
    row_words: &[u64],
    row_stride: usize,
    start_col: usize,
    cols: usize,
    tile_len: usize,
) -> Vec<Ring60> {
    let tile = M4rTile {
        a_coeff: &a_coeff[..cols],
        row_words,
        row_stride,
        start_col,
        tile_len,
    };
    #[cfg(target_arch = "x86_64")]
    // SAFETY: both feature checks include OS support for the register state.
    unsafe {
        if std::is_x86_feature_detected!("avx512f") {
            return tile.avx512();
        }
        if std::is_x86_feature_detected!("avx2") {
            return tile.avx2();
        }
    }
    tile.commit()
}

struct M4rTile<'a> {
    a_coeff: &'a [Ring60],
    row_words: &'a [u64],
    row_stride: usize,
    start_col: usize,
    tile_len: usize,
}

impl M4rTile<'_> {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn avx512(self) -> Vec<Ring60> {
        self.commit()
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(self) -> Vec<Ring60> {
        self.commit()
    }

    #[inline(always)]
    fn commit(self) -> Vec<Ring60> {
        let mut out = vec![[0; PM60_D]; self.tile_len];
        for (c, a) in self.a_coeff.iter().enumerate() {
            let column = |r: usize| self.row_words[r * self.row_stride + self.start_col + c];
            if (0..self.tile_len).all(|r| column(r) == 0) {
                continue;
            }
            let table = build_m4r_byte_table(a);
            for (r, dst) in out.iter_mut().enumerate() {
                let word = column(r);
                if word == 0 {
                    continue;
                }
                #[cfg(test)]
                crate::pcs::ops::add(&crate::pcs::ops::IMAGE_WORDS, 1);
                // Accumulate X^(8g) times a byte product in one contiguous
                // 64-lane range. Defer X^64 = -1 until all eight additions.
                let mut sum = [0u64; 2 * PM60_D];
                for (g, byte) in word.to_le_bytes().into_iter().enumerate() {
                    if byte != 0 {
                        let src = &table[byte as usize];
                        for (x, &y) in sum[8 * g..][..PM60_D].iter_mut().zip(src) {
                            *x += y;
                        }
                    }
                }
                // At most seven bytes wrap, so the bias covers every
                // negative coefficient. The positive part including dst
                // and bias is strictly below (8 + 1 + 7)P < 2^64.
                for i in 0..PM60_D {
                    let x = dst[i] + 7 * P60 + sum[i] - sum[i + PM60_D];
                    dst[i] = canon60((x & ((1 << 60) - 1)) + (x >> 60) * 399);
                }
            }
        }
        out
    }
}

/// Stage-1 key for the masked contraction, `[column][rank]`. Entry `63 + m`
/// is the coefficient of `X^m` for `m >= 0` and minus the coefficient of
/// `X^(64 + m)` for `m < 0`. Bit `j` of a word then adds entries
/// `63 - j..127 - j` to coefficients `0..64`, the wrap `X^64 = -1` included.
struct MaskedKey {
    rings: Vec<[u64; 2 * PM60_D]>,
}

/// Rows contracted against one key column while it is cache resident.
const MASKED_TILE: usize = 16;

impl MaskedKey {
    fn new(key: &[Ring60], cols: usize) -> Self {
        let rings = (0..cols * S1_RANK)
            .into_par_iter()
            .map(|i| {
                let a = &key[i % S1_RANK * S1_BLOCK + i / S1_RANK];
                core::array::from_fn(|n| match n {
                    0..=62 => sub60(0, a[n + 1]),
                    63..=126 => a[n - 63],
                    _ => 0,
                })
            })
            .collect();
        Self { rings }
    }

    /// `out[r][k] = sum_c key[k][c] * word(r, start + c)`. Every bit of
    /// every word selects its key ring through a mask, so the operations
    /// and the addresses read depend only on `cols` and `out.len()`.
    fn commit_tile(
        &self,
        words: &[u64],
        stride: usize,
        start: usize,
        cols: usize,
        out: &mut [[Ring60; S1_RANK]],
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature check includes OS support for the register state.
            return unsafe { self.tile_avx2(words, stride, start, cols, out) };
        }
        self.tile(words, stride, start, cols, out, add_masked)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn tile_avx2(
        &self,
        words: &[u64],
        stride: usize,
        start: usize,
        cols: usize,
        out: &mut [[Ring60; S1_RANK]],
    ) {
        self.tile(words, stride, start, cols, out, |sum, ext, masks| {
            // SAFETY: this closure is only built with AVX2 enabled.
            unsafe { add_masked_avx2(sum, ext, masks) }
        })
    }

    #[inline(always)]
    fn tile(
        &self,
        words: &[u64],
        stride: usize,
        start: usize,
        cols: usize,
        out: &mut [[Ring60; S1_RANK]],
        add: impl Fn(&mut [u64; PM60_D], &[u64; 2 * PM60_D], &[u64; PM60_D]),
    ) {
        #[cfg(test)]
        crate::pcs::ops::add(&crate::pcs::ops::IMAGE_WORDS, (cols * out.len()) as u64);
        let mut acc = vec![[[0u64; PM60_D]; S1_RANK]; out.len()];
        for (c, key) in self.rings.chunks_exact(S1_RANK).take(cols).enumerate() {
            for (r, sums) in acc.iter_mut().enumerate() {
                let word = words[r * stride + start + c];
                let masks = core::array::from_fn(|j| ((word >> j) & 1).wrapping_neg());
                for (sum, ext) in sums.iter_mut().zip(key) {
                    add(sum, ext, &masks);
                }
            }
        }
        for (dst, sums) in out.iter_mut().zip(acc) {
            // Each lane is below 2^60 + 2^13 < 2 P60. Subtract P60 and add
            // it back under the sign mask.
            *dst = sums.map(|ring| {
                ring.map(|x| {
                    let d = x.wrapping_sub(P60);
                    d.wrapping_add(P60 & ((d as i64 >> 63) as u64))
                })
            });
        }
    }

    /// All rank planes of one table, `images[(sb * S1_RANK + k) * rows + u]`.
    fn images(&self, src: &[u64], stride: usize, rows: usize, images: &mut [Ring60]) {
        // Rows are contracted for all ranks at once and then scattered
        // into the planes. Bound that scratch to 24 MiB.
        const BAND: usize = 4096;
        let mut band = vec![[[0u64; PM60_D]; S1_RANK]; BAND.min(rows)];
        for (sb, planes) in images.chunks_exact_mut(S1_RANK * rows).enumerate() {
            let start = sb * S1_BLOCK;
            let cols = S1_BLOCK.min(stride - start);
            for first in (0..rows).step_by(BAND) {
                let n = BAND.min(rows - first);
                band[..n]
                    .par_chunks_mut(MASKED_TILE)
                    .enumerate()
                    .for_each(|(tile, out)| {
                        let words = &src[(first + tile * MASKED_TILE) * stride..];
                        self.commit_tile(words, stride, start, cols, out);
                    });
                planes
                    .par_chunks_mut(rows)
                    .enumerate()
                    .for_each(|(k, plane)| {
                        for (dst, row) in plane[first..first + n].iter_mut().zip(&band) {
                            *dst = row[k];
                        }
                    });
            }
        }
    }
}

/// `sum += ext * word`, where `masks[j]` is all ones iff bit `j` of the
/// word is set. Every lane is below `2^60 + 2^13` on entry and on exit.
#[inline(always)]
fn add_masked(sum: &mut [u64; PM60_D], ext: &[u64; 2 * PM60_D], masks: &[u64; PM60_D]) {
    const LOW: u64 = (1 << 60) - 1;
    for (b, lanes) in sum.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut s = *lanes;
        for (g, byte) in masks.as_chunks::<8>().0.iter().enumerate() {
            for (t, &m) in byte.iter().enumerate() {
                let src = &ext[63 + 8 * b - (8 * g + t)..][..8];
                for (x, &y) in s.iter_mut().zip(src) {
                    *x += y & m;
                }
            }
            // Eight terms below 2^60 and a carry below 2^61 fit u64.
            // 2^60 = 399 mod P60 folds the top four bits back.
            for x in &mut s {
                *x = (*x & LOW) + (*x >> 60) * 399;
            }
        }
        *lanes = s;
    }
}

/// `add_masked` with sixteen lanes in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_masked_avx2(
    sum: &mut [u64; PM60_D],
    ext: &[u64; 2 * PM60_D],
    masks: &[u64; PM60_D],
) {
    use std::arch::x86_64::*;
    let low = _mm256_set1_epi64x((1 << 60) - 1);
    let fold = _mm256_set1_epi64x(399);
    for b in 0..4 {
        // SAFETY: lanes 16b..16b+16 of `sum`, and `ext[63 + 16b - j..]`
        // for j < 64 and 16 lanes ends at most at index 127.
        let p = sum.as_mut_ptr().add(16 * b).cast::<__m256i>();
        let mut s: [__m256i; 4] = core::array::from_fn(|l| _mm256_loadu_si256(p.add(l)));
        for (g, group) in masks.chunks(14).enumerate() {
            for (t, &m) in group.iter().enumerate() {
                let m = _mm256_set1_epi64x(m as i64);
                let src = ext.as_ptr().add(63 + 16 * b - (14 * g + t)).cast::<__m256i>();
                for (l, x) in s.iter_mut().enumerate() {
                    *x = _mm256_add_epi64(*x, _mm256_and_si256(m, _mm256_loadu_si256(src.add(l))));
                }
            }
            // Fourteen terms below 2^60 and a carry below 2^60 + 2^13
            // stay under 2^64. The high part is below 16.
            for x in &mut s {
                let high = _mm256_srli_epi64(*x, 60);
                *x = _mm256_add_epi64(_mm256_and_si256(*x, low), _mm256_mul_epu32(high, fold));
            }
        }
        for (l, x) in s.into_iter().enumerate() {
            _mm256_storeu_si256(p.add(l), x);
        }
    }
}

#[inline]
fn decomp_z_181(v: i16) -> Option<[i32; 2]> {
    let x = i64::from(v);
    let shifted = x + Z_HALF + Z_HALF * (Z_BASE as i64);
    if shifted < 0 || shifted >= (Z_BASE * Z_BASE) as i64 {
        return None;
    }
    Some([
        (shifted % (Z_BASE as i64)) as i32 - Z_HALF as i32,
        (shifted / (Z_BASE as i64)) as i32 - Z_HALF as i32,
    ])
}

#[inline]
fn decomp_y_1024(v: i32) -> Option<[i32; 2]> {
    let x = i64::from(v);
    let shifted = x + Y_HALF + Y_HALF * (Y_BASE as i64);
    if shifted < 0 || shifted >= (Y_BASE * Y_BASE) as i64 {
        return None;
    }
    Some([
        (shifted & 1023) as i32 - Y_HALF as i32,
        ((shifted >> 10) & 1023) as i32 - Y_HALF as i32,
    ])
}

#[inline]
fn decomp_g_u64(v: u64) -> Option<[i32; G_DIGITS]> {
    (v < P60 / 2).then(|| decomp_u60(v))
}

/// Two disjoint masks per 64 consecutive Bin1 entries.
pub fn bin1_masks(j: &TensorBin1) -> Vec<[u64; 2]> {
    j.b3.chunks_exact(64)
        .map(|row| {
            let mut masks = [0; 2];
            for (i, &bit) in row.iter().enumerate() {
                if bit != 0 {
                    masks[usize::from(bit < 0)] |= 1u64 << i;
                }
            }
            masks
        })
        .collect()
}

#[inline]
fn j_entry(j: &TensorBin1, r: usize, x: u64) -> i8 {
    let hi = (x >> (j.l3 + j.l2)) as usize;
    let mid = (x >> j.l3) as usize & ((1 << j.l2) - 1);
    let lo = x as usize & ((1 << j.l3) - 1);
    j.s1[(r << j.l1) | hi] * j.s2[(r << j.l2) | mid] * j.b3[(r << j.l3) | lo]
}

/// Compact bit-packed witness: `w_bits[t][p * K + a][w_ring]: u64` (`64` wires per `u64`!).
struct PackedWitness<'a> {
    s: &'a SrelBundle,
    l: &'a Layout,
    fl: &'a FoldedLayout,
    /// Per table `t`: `p_cnt[t] * k` rows, each `w_rings[t]` `u64` words (padded columns zeroed).
    tables: Vec<Vec<u64>>,
    /// Host link copies use a projection of the word columns. Each
    /// entry maps a physical word index to its position in a packed row.
    link_map: Option<Vec<Vec<usize>>>,
}

impl<'a> PackedWitness<'a> {
    #[inline]
    fn row_words(&self, t: usize, p: usize, a: usize) -> &[u64] {
        let wr = self.fl.w_rings[t];
        let off = (p * self.fl.k + a) * wr;
        &self.tables[t][off..off + wr]
    }

    #[inline]
    fn link_row(&self, t: usize, u: usize) -> impl Fn(usize) -> u64 + '_ {
        let map = self.link_map.as_ref().map(|m| &m[t]);
        let wr = if map.is_some() {
            self.tables[t].len() / (self.fl.p_cnt[t] * self.fl.k)
        } else {
            self.fl.w_rings[t]
        };
        let row = &self.tables[t][u * wr..][..wr];
        move |i| row[map.map_or(i, |m| m[i])]
    }

    #[inline]
    fn wire_bit(&self, t: usize, u: usize, w: usize) -> u8 {
        ((self.link_row(t, u)(w / 64) >> (w % 64)) & 1) as u8
    }

    fn address(&self, t: usize, u: usize, ptr: &[Chunk]) -> Option<u64> {
        let word = self.link_row(t, u);
        let mut addr = 0u64;
        for c in ptr.iter().rev() {
            let width = 1usize << c.log_width;
            let base = c.base_wire as usize;
            let (col, shift) = (base / 64, base % 64);
            // The width is a power of two. A wide digit consists only of
            // full slices. Never read the next word for a contained digit.
            let bits = width.min(64);
            let mask = u64::MAX >> (64 - bits);
            let mut found = None;
            for i in 0..width.div_ceil(64) {
                let mut x = word(col + i) >> shift;
                if shift + bits > 64 {
                    x |= word(col + i + 1) << (64 - shift);
                }
                x &= mask;
                if x != 0 {
                    if found.is_some() || x.count_ones() != 1 {
                        return None;
                    }
                    found = Some((i * 64) as u64 + u64::from(x.trailing_zeros()));
                }
            }
            addr = (addr << c.log_width) + found?;
        }
        Some(addr)
    }

    /// Accelerated trace builder delegating table evaluation to `engine.trace_table` when supported.
    fn build_with_engine(
        engine: &dyn FusedTableEngine,
        s: &'a SrelBundle,
        l: &'a Layout,
        fl: &'a FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> Result<Self, ProveError> {
        let mut tables = Vec::with_capacity(s.tables.len());
        let mut pub_bit_off = 0usize;
        for (t, (spec, &stream)) in s.tables.iter().zip(streams).enumerate() {
            if !spec.check_schedule() {
                return Err(ProveError::InvalidRow);
            }
            let nw = spec.num_wires as usize;
            let pt = spec.public_ties as usize;
            let nt = fl.n[t];
            let wr = fl.w_rings[t];
            let mut packed = vec![0u64; fl.p_cnt[t] * fl.k * wr];
            let mut next = 0usize;
            engine.trace_table(spec, stream, privacy, &mut |rows, pack, words| {
                if rows == 0 || rows > nt - next || !(1..=64).contains(&pack) {
                    return Err(ProveError::Layout);
                }
                let stride = (nw * pack).div_ceil(256) * 8;
                if words.len() != rows.div_ceil(pack) * stride {
                    return Err(ProveError::Layout);
                }
                #[inline(always)]
                fn read_bits_u64(words: &[u32], bit_off: usize, nbits: usize) -> u64 {
                    let idx = bit_off / 32;
                    let sh = bit_off % 32;
                    let w0 = words.get(idx).copied().unwrap_or(0) as u64;
                    let w1 = words.get(idx + 1).copied().unwrap_or(0) as u64;
                    let w2 = if sh != 0 {
                        words.get(idx + 2).copied().unwrap_or(0) as u64
                    } else {
                        0
                    };
                    let val =
                        ((w0 | (w1 << 32)) >> sh) | (if sh != 0 { w2 << (64 - sh) } else { 0 });
                    if nbits >= 64 {
                        val
                    } else {
                        val & ((1u64 << nbits) - 1)
                    }
                }
                packed[next * wr..(next + rows) * wr]
                    .par_chunks_mut(wr)
                    .enumerate()
                    .try_for_each(|(r, dst)| -> Result<(), ProveError> {
                        let u = next + r;
                        let src = (r / pack) * stride * 32 + (r % pack) * nw;
                        for (wi, out_word) in dst.iter_mut().enumerate() {
                            let w_base = wi * 64;
                            if w_base < nw {
                                *out_word =
                                    read_bits_u64(words, src + w_base, (nw - w_base).min(64));
                            }
                        }
                        for i in 0..pt {
                            let bit = ((dst[(2 + i) / 64] >> ((2 + i) % 64)) & 1) as u8;
                            let sidx = pub_bit_off + u * pt + i;
                            let sbit = (statement[sidx / 8] >> (sidx % 8)) & 1;
                            if bit != sbit {
                                return Err(ProveError::InvalidRow);
                            }
                        }
                        for c in &l.chunks[t] {
                            let mut b = c.base_wire as usize;
                            let end = b + (1usize << c.log_width);
                            let mut ones = 0u32;
                            while b < end {
                                let take = (end - b).min(64 - (b % 64));
                                let mask = if take == 64 {
                                    u64::MAX
                                } else {
                                    (1u64 << take) - 1
                                };
                                ones += ((dst[b / 64] >> (b % 64)) & mask).count_ones();
                                b += take;
                            }
                            if ones != 1 {
                                return Err(ProveError::InvalidRow);
                            }
                        }
                        for &(_, c, limit) in l.windows.iter().filter(|x| x.0 == t) {
                            let mut b = c.base_wire as usize + limit;
                            let end = c.base_wire as usize + (1usize << c.log_width);
                            while b < end {
                                let take = (end - b).min(64 - (b % 64));
                                let mask = if take == 64 {
                                    u64::MAX
                                } else {
                                    (1u64 << take) - 1
                                };
                                if ((dst[b / 64] >> (b % 64)) & mask) != 0 {
                                    return Err(ProveError::InvalidRow);
                                }
                                b += take;
                            }
                        }
                        for g in &spec.constraints {
                            if !g.is_linear() {
                                continue;
                            }
                            let mut lhs = 0i64;
                            for (ix, coeff) in g.coefficients() {
                                let bit = (dst[ix as usize / 64] >> (ix as usize % 64)) & 1;
                                lhs += coeff * bit as i64;
                            }
                            if lhs != 0 {
                                return Err(ProveError::InvalidRow);
                            }
                        }
                        Ok(())
                    })?;
                next += rows;
                Ok(())
            })?;
            if next != nt {
                return Err(ProveError::Layout);
            }
            pub_bit_off += nt * pt;
            tables.push(packed);
        }
        Ok(Self {
            s,
            l,
            fl,
            tables,
            link_map: None,
        })
    }

    /// Parallel `u64` bit-sliced forward evaluator (`64` rows per `u64` word via `rayon`!)
    /// enforcing `TableSpec::check_schedule` (`B-5`), statement public-tie parity, and one-hot/matrix checks.
    fn build(
        s: &'a SrelBundle,
        l: &'a Layout,
        fl: &'a FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
    ) -> Result<Self, ProveError> {
        let mut tables = Vec::with_capacity(s.tables.len());
        let mut pub_bit_off = 0usize;

        for (t, (spec, &stream)) in s.tables.iter().zip(streams).enumerate() {
            if !spec.check_schedule() {
                return Err(ProveError::InvalidRow);
            }
            let nw = spec.num_wires as usize;
            let pt = spec.public_ties as usize;
            let nh = spec.num_hints as usize;
            let nt = fl.n[t];
            let wr = fl.w_rings[t];
            let total_slots = fl.p_cnt[t] * fl.k;
            let mut packed = vec![0u64; total_slots * wr];

            // Process in chunks of up to 4096 rows (multiples of 64) in parallel across 64-row blocks!
            let batch_rows = 4096usize;
            let pw = pt.div_ceil(32);
            for start in (0..nt).step_by(batch_rows) {
                let count = (nt - start).min(batch_rows);
                let pitch = count.div_ceil(32);
                let mut pub_words = vec![0u32; count * pw];
                let mut hint_planes = vec![0u32; nh * pitch];
                stream.fill_batch(start as u64, count, &mut pub_words, &mut hint_planes);

                // Verify public ties match `statement` AND evaluate 64 rows at a time in parallel!
                let blocks64 = count.div_ceil(64);
                let block_results: Result<Vec<Vec<u64>>, ProveError> = (0..blocks64)
                    .into_par_iter()
                    .map(|b| {
                        let r0 = b * 64;
                        let len = (count - r0).min(64);
                        let live_mask: u64 = if len == 64 {
                            u64::MAX
                        } else {
                            (1u64 << len) - 1
                        };

                        // Wire planes `wp[0..nw]`, 64 rows per u64!
                        let mut wp = vec![0u64; nw];
                        wp[0] = 0;
                        wp[1] = live_mask;

                        // Load public ties and check exact agreement with `statement`!
                        for i in 0..pt {
                            let mut lane = 0u64;
                            for r in 0..len {
                                let row = r0 + r;
                                let bit = (pub_words[row * pw + i / 32] >> (i % 32)) & 1;
                                let stmt_bit_idx = pub_bit_off + (start + row) * pt + i;
                                let sbit = (statement[stmt_bit_idx / 8] >> (stmt_bit_idx % 8)) & 1;
                                if bit as u8 != sbit {
                                    return Err(ProveError::InvalidRow);
                                }
                                lane |= u64::from(bit) << r;
                            }
                            wp[2 + i] = lane;
                        }

                        // Load hints (64 rows = two consecutive u32 words per plane!).
                        let w32 = r0 / 32;
                        let mut hp = vec![0u64; nh];
                        for h in 0..nh {
                            let lo = u64::from(hint_planes[h * pitch + w32]);
                            let hi = if w32 + 1 < pitch {
                                u64::from(hint_planes[h * pitch + w32 + 1])
                            } else {
                                0
                            };
                            hp[h] = (lo | (hi << 32)) & live_mask;
                        }

                        // Straight-line bit-sliced forward schedule (64 rows in parallel per instruction!).
                        for op in &spec.forward_schedule {
                            match *op {
                                BitSliceOp::Hint { dst, hint_idx } => {
                                    wp[dst as usize] = hp[hint_idx as usize] & live_mask;
                                }
                                BitSliceOp::And { dst, a, b } => {
                                    wp[dst as usize] = wp[a as usize] & wp[b as usize];
                                }
                                BitSliceOp::Xor { dst, a, b } => {
                                    wp[dst as usize] = wp[a as usize] ^ wp[b as usize];
                                }
                                BitSliceOp::Not { dst, a } => {
                                    wp[dst as usize] = live_mask ^ wp[a as usize];
                                }
                                BitSliceOp::Maj3 { dst, a, b, c } => {
                                    let (wa, wb, wc) =
                                        (wp[a as usize], wp[b as usize], wp[c as usize]);
                                    wp[dst as usize] = (wa & wb) ^ ((wa ^ wb) & wc);
                                }
                                BitSliceOp::PopCount { dst, ref inputs } => {
                                    let bits = spliff_core::srel::popcount_planes(
                                        inputs,
                                        0,
                                        |i| wp[i as usize],
                                        |a, b, c| (a ^ b ^ c, (a & b) ^ ((a ^ b) & c)),
                                    );
                                    let n =
                                        spliff_core::srel::popcount_width(inputs.len()).unwrap();
                                    wp[dst as usize..][..n].copy_from_slice(&bits[..n]);
                                }
                                BitSliceOp::SkipAdd {
                                    dst_lo,
                                    dst_hi,
                                    inputs,
                                } => {
                                    let [a, b, c, d, e, f, g] = inputs.map(|ix| wp[ix as usize]);
                                    let maj = |x: u64, y: u64, z: u64| (x & y) ^ ((x ^ y) & z);
                                    let x = maj(a, b, c);
                                    let y = maj(d, e, f);
                                    let z = maj(a ^ b ^ c, d ^ e ^ f, g);
                                    wp[dst_lo as usize] = x ^ y ^ z;
                                    wp[dst_hi as usize] = maj(x, y, z);
                                }
                            }
                        }

                        // Verify one-hot chunks, windows, and constraints on all `len` rows!
                        for c in &l.chunks[t] {
                            let base = c.base_wire as usize;
                            let width = 1usize << c.log_width;
                            let mut seen = 0u64;
                            let mut dup = 0u64;
                            for v in 0..width {
                                let wv = wp[base + v];
                                dup |= seen & wv;
                                seen |= wv;
                            }
                            if seen != live_mask || dup != 0 {
                                return Err(ProveError::InvalidRow);
                            }
                        }
                        for &(_, c, limit) in l.windows.iter().filter(|x| x.0 == t) {
                            let base = c.base_wire as usize;
                            for v in limit..(1usize << c.log_width) {
                                if wp[base + v] != 0 {
                                    return Err(ProveError::InvalidRow);
                                }
                            }
                        }
                        // Check the same Boolean planes used by Gram. Linear
                        // constraints also allow wide, shifted coefficients.
                        for g in &spec.constraints {
                            if !g.is_linear() {
                                crate::binary::virtual_bits(g, &wp, |_| {})
                                    .ok_or(ProveError::InvalidRow)?;
                                continue;
                            }
                            if !crate::binary::linear_zero(g, &wp) {
                                return Err(ProveError::InvalidRow);
                            }
                        }

                        // Transpose `wp[0..nw]` (plane-major) -> row-major `[r * wr + w/64]` (`len * wr` u64s)!
                        let mut out = vec![0u64; len * wr];
                        for (j, src) in wp.chunks(64).enumerate() {
                            let mut tile = [0; 64];
                            tile[..src.len()].copy_from_slice(src);
                            crate::binary::transpose(&mut tile);
                            for (row, word) in out.chunks_exact_mut(wr).zip(tile) {
                                row[j] = word;
                            }
                        }
                        Ok(out)
                    })
                    .collect();

                let block_results = block_results?;
                for (b, blk) in block_results.into_iter().enumerate() {
                    let r0 = start + b * 64;
                    let len = (start + count - r0).min(64);
                    for r in 0..len {
                        let u = r0 + r;
                        let dst_off = u * wr;
                        packed[dst_off..dst_off + wr].copy_from_slice(&blk[r * wr..(r + 1) * wr]);
                    }
                }
            }
            pub_bit_off += nt * pt;
            tables.push(packed);
        }

        let pw = Self {
            s,
            l,
            fl,
            tables,
            link_map: None,
        };
        // Check Hotwire cycle bijection & state continuity if present.
        if let Some(hw) = &s.hotwire {
            let mut order = vec![None; l.total];
            for (i, (id, ptr, _, _)) in hw.regions.iter().enumerate() {
                let t = *id as usize;
                for u in 0..l.n[t] {
                    let j = usize::try_from(pw.address(t, u, ptr).ok_or(ProveError::InvalidRow)?)
                        .map_err(|_| ProveError::InvalidRow)?;
                    if order
                        .get_mut(j)
                        .ok_or(ProveError::InvalidRow)?
                        .replace((i, u))
                        .is_some()
                    {
                        return Err(ProveError::InvalidRow);
                    }
                }
            }
            for pair in order.windows(2) {
                let (a, u) = pair[0].ok_or(ProveError::InvalidRow)?;
                let (b, v) = pair[1].ok_or(ProveError::InvalidRow)?;
                let from = &hw.regions[a];
                let to = &hw.regions[b];
                if from.3.iter().zip(&to.2).any(|(&i, &j)| {
                    pw.wire_bit(from.0 as usize, u, i as usize)
                        != pw.wire_bit(to.0 as usize, v, j as usize)
                }) {
                    return Err(ProveError::InvalidRow);
                }
            }
        }
        Ok(pw)
    }

    /// Stage-1 images of every table. The values do not depend on
    /// `privacy`. Under `ZkConstantTime` each word is contracted with bit
    /// masks. `ZkStructuralZeroSkip` uses the byte tables, which skip
    /// zero witness words and are indexed by witness bytes.
    fn compute_images(&self, key: &[Ring60], privacy: PrivacyMode) -> Vec<Vec<Ring60>> {
        let fl = self.fl;
        let masked = (privacy == PrivacyMode::ZkConstantTime).then(|| {
            let widest = (0..self.tables.len()).map(|t| fl.w_rings[t] * fl.c_pack[t]);
            MaskedKey::new(key, widest.max().unwrap_or(0).min(S1_BLOCK))
        });
        (0..self.tables.len())
            .map(|t| {
                let pack = fl.c_pack[t];
                let wr = fl.w_rings[t];
                let stride = wr * pack;
                let rows = fl.c_panels(t) * fl.k;
                let packed;
                let src = if pack == 1 {
                    &self.tables[t]
                } else {
                    packed = {
                        let mut v = vec![0; rows * stride];
                        v.par_chunks_mut(stride).enumerate().for_each(|(u, dst)| {
                            for (lane, words) in dst.chunks_mut(wr).enumerate() {
                                let p = u / fl.k * pack + lane;
                                if p < fl.p_cnt[t] {
                                    words.copy_from_slice(self.row_words(t, p, u % fl.k));
                                }
                            }
                        });
                        v
                    };
                    &packed
                };
                let mut images = vec![[0; PM60_D]; fl.sb_cnt[t] * S1_RANK * rows];
                if let Some(key) = &masked {
                    key.images(src, stride, rows, &mut images);
                    return images;
                }
                images
                    .par_chunks_mut(rows)
                    .enumerate()
                    .for_each(|(i, plane)| {
                        let start = (i / S1_RANK) * S1_BLOCK;
                        let cols = S1_BLOCK.min(stride - start);
                        let a = &key[(i % S1_RANK) * S1_BLOCK..][..cols];
                        // Amortize the 128 KiB byte table over 1 MiB of output.
                        const TILE_ROWS: usize = 2048;
                        plane
                            .par_chunks_mut(TILE_ROWS)
                            .enumerate()
                            .for_each(|(tile, dst)| {
                                let words = &src[tile * TILE_ROWS * stride..];
                                dst.copy_from_slice(&m4r_commit_tile(
                                    a,
                                    words,
                                    stride,
                                    start,
                                    cols,
                                    dst.len(),
                                ));
                            });
                    });
                images
            })
            .collect()
    }

    /// Global positive-cone `u64`-popcount Gram `G = V^T V` (lower triangle `K*(K+1)/2` `u64`s)!
    fn compute_gram(&self) -> Option<Vec<u64>> {
        // Bound the auxiliary packed cone for both PM60 and B4. Count
        // the widest panel across all tables, including partial rows.
        let per_panel = self
            .fl
            .v_cnt
            .iter()
            .try_fold(0usize, |n, v| n.checked_add(*v))?;
        let band = (32 * 1024 * 1024 * 8 / self.fl.k / per_panel).max(1);
        self.gram_bands(band)
    }

    fn gram_bands(&self, band: usize) -> Option<Vec<u64>> {
        let panels = *self.fl.p_cnt.iter().max()?;
        let mut sums = self.gram_range(0, band)?;
        for p in (band..panels).step_by(band) {
            let values = self.gram_range(p, p + band)?;
            for (sum, v) in sums.iter_mut().zip(values) {
                *sum += v;
            }
        }
        Some(sums)
    }

    fn gram_range(&self, start: usize, end: usize) -> Option<Vec<u64>> {
        use crate::binary::{gram, transpose, virtual_bits, GramColumn};
        let k = self.fl.k;
        let count = self
            .fl
            .v_cnt
            .iter()
            .zip(&self.fl.p_cnt)
            .try_fold(0usize, |n, (&v, &p)| {
                n.checked_add(v.checked_mul(p.min(end) - p.min(start))?)
            })?;
        let mut cols: Vec<_> = (0..k).map(|_| GramColumn::new(count)).collect();
        for (t, spec) in self.s.tables.iter().enumerate() {
            let nw = spec.num_wires as usize;
            let part = self.fl.has_partial[t];
            let extra = self.fl.v_cnt[t] - if part { 2 * nw } else { nw };
            let lanes = if extra == 0 { 1 } else { 64 };
            let plane_len = if extra == 0 {
                0
            } else {
                nw.next_multiple_of(64)
            };
            cols.par_chunks_mut(lanes)
                .enumerate()
                .try_for_each(|(group, dst)| {
                    let mut planes = vec![0; plane_len];
                    let mut forms = Vec::with_capacity(extra);
                    for p in start..self.fl.p_cnt[t].min(end) {
                        for (lane, bits) in dst.iter_mut().enumerate() {
                            let words = self.row_words(t, p, group * lanes + lane);
                            bits.physical(words, nw, part)?;
                            for (tile, &word) in planes.chunks_exact_mut(64).zip(words) {
                                tile[lane] = word;
                            }
                        }
                        if extra == 0 {
                            continue;
                        }
                        for tile in planes.as_chunks_mut::<64>().0 {
                            tile[dst.len()..].fill(0);
                            transpose(tile);
                        }
                        forms.clear();
                        for g in spec.constraints.iter().filter(|g| !g.is_linear()) {
                            virtual_bits(g, &planes, |x| forms.push(x))?;
                        }
                        for src in forms.chunks(64) {
                            let mut tile = [0; 64];
                            tile[..src.len()].copy_from_slice(src);
                            transpose(&mut tile);
                            for (bits, word) in dst.iter_mut().zip(tile) {
                                bits.push(word, src.len());
                            }
                        }
                    }
                    Some(())
                })?;
        }
        let col_bits: Vec<_> = cols.into_iter().map(|c| c.words).collect();
        Some(gram(&col_bits))
    }

    // A 256-column partial fits i16 even for all +127. Accumulate
    // the four partials in i32 and check the narrowing conversion.
    fn compute_z_wide(&self, alpha: &[Row]) -> Result<Vec<Vec<Row>>, ProveError> {
        use crate::binary::FoldTable;
        let k = self.fl.k;
        let tables = FoldTable::build(alpha);
        let mut result = Vec::with_capacity(self.s.tables.len());
        for (t, spec) in self.s.tables.iter().enumerate() {
            let width = spec.num_wires as usize;
            let stride = self.fl.w_rings[t];
            let mut z = vec![[0; TAU]; self.fl.p_cnt[t] * width];
            z.par_chunks_mut(width)
                .enumerate()
                .try_for_each(|(p, panel)| {
                    let live = (self.fl.n[t] - p * k).min(k);
                    let data = &self.tables[t][p * k * stride..][..live * stride];
                    panel
                        .par_chunks_mut(64)
                        .enumerate()
                        .try_for_each(|(word, dst)| {
                            let mut sums = [[0i32; TAU]; 64];
                            for (chunk, weights) in data.chunks(256 * stride).zip(tables.chunks(32))
                            {
                                let mut part = [[0i16; TAU]; 64];
                                for (cols, table) in chunk.chunks(8 * stride).zip(weights) {
                                    let mut x = [0; 8];
                                    for (slot, col) in x.iter_mut().zip(cols.chunks_exact(stride)) {
                                        *slot = col[word];
                                    }
                                    table.packed(&mut part[..dst.len()], x);
                                }
                                for (sum, row) in sums.iter_mut().zip(part).take(dst.len()) {
                                    for j in 0..TAU {
                                        sum[j] += i32::from(row[j]);
                                    }
                                }
                            }
                            for (row, sum) in dst.iter_mut().zip(sums) {
                                for j in 0..TAU {
                                    row[j] = i16::try_from(sum[j])
                                        .map_err(|_| ProveError::InvalidRow)?;
                                }
                            }
                            Ok::<_, ProveError>(())
                        })
                })?;
            result.push(z);
        }
        Ok(result)
    }

    fn compute_z(&self, alpha: &[Row]) -> Vec<Vec<Row>> {
        use crate::binary::{FoldTable, TILE};
        let k = self.fl.k;
        let tables = FoldTable::build(alpha);
        let mut z_tables = Vec::with_capacity(self.s.tables.len());
        for (t, spec) in self.s.tables.iter().enumerate() {
            let nw = spec.num_wires as usize;
            let pc = self.fl.p_cnt[t];
            let wr = self.fl.w_rings[t];
            let mut z_t = vec![[0i16; TAU]; pc * nw];
            z_t.par_chunks_mut(nw).enumerate().for_each(|(p, panel_z)| {
                let live = (self.fl.n[t] - p * k).min(k);
                let panel = &self.tables[t][p * k * wr..][..live * wr];
                panel_z
                    .par_chunks_mut(TILE)
                    .enumerate()
                    .for_each(|(i, rows)| {
                        for (table, cols) in tables.iter().zip(panel.chunks(8 * wr)) {
                            for (j, dst) in rows.chunks_mut(64).enumerate() {
                                let wg = i * (TILE / 64) + j;
                                let mut x = [0; 8];
                                for (word, col) in x.iter_mut().zip(cols.chunks_exact(wr)) {
                                    *word = col[wg];
                                }
                                table.packed(dst, x);
                            }
                        }
                    });
            });
            z_tables.push(z_t);
        }
        z_tables
    }
}

mod digits;
use crate::stage1::{W0Projection, W0Source};
use digits::{c_ring, z_ring, ZDigits};

/// Public link descriptors determine exactly which words the link
/// prover can reference. The witness never selects a transfer range.
fn link_indices(s: &SrelBundle, t: usize) -> Vec<u32> {
    let mut words = Vec::new();
    let mut chunks = Vec::new();
    if let Some(hw) = &s.hotwire {
        for &binding in &hw.bindings {
            binding
                .visit(s, |spliff_core::srel::Port(i, _, w), n| {
                    if i as usize == t {
                        words.extend(w / 64..(w + n).div_ceil(64));
                    }
                })
                .expect("checked link layout");
        }
        for (id, addr, start, end) in &hw.regions {
            if *id as usize == t {
                words.push(0);
                chunks.extend_from_slice(addr);
                words.extend(start.iter().chain(end).map(|w| w / 64));
            }
        }
    }
    for rom in &s.shout_roms {
        if rom.reader_table as usize == t && rom.addr_chunks.len() > 1 {
            chunks.extend_from_slice(&rom.addr_chunks);
        }
    }
    for mem in &s.twist_memories {
        if mem.accessor_table as usize == t {
            words.push(0);
            chunks.extend_from_slice(&mem.addr_chunks);
            words.extend(mem.delta_wires.iter().map(|&(w, _)| w / 64));
        }
    }
    for c in chunks {
        let end = c.base_wire + (1u32 << c.log_width);
        words.extend(c.base_wire / 64..end.div_ceil(64));
    }
    words.sort_unstable();
    words.dedup();
    words
}

/// Exact integer Off-Diagonal Gram chain energy
/// `sum_{a = 0}^{chain_len - 2} (G[a,a] + G[a+1,a+1] - 2*G[a+1,a]) >= 0`
/// (`UnifiedProtocol.off_diag_chain_column_equality_iff`).
fn offdiag_chain_energy(g_vals: &[u64], chain_len: usize) -> i128 {
    let mut energy = 0i128;
    for a in 0..chain_len.saturating_sub(1) {
        let g_aa = i128::from(g_vals[a * (a + 1) / 2 + a]);
        let g_bb = i128::from(g_vals[(a + 1) * (a + 2) / 2 + (a + 1)]);
        let g_ba = i128::from(g_vals[(a + 1) * (a + 2) / 2 + a]);
        energy += g_aa + g_bb - 2 * g_ba;
    }
    energy
}

fn prefix_grid(v: &[[E4; 2]]) -> ProductGrid {
    let (pairs, tail) = v.as_chunks::<2>();
    let mut sums = crate::pcs::sumcheck_grid(pairs.iter().copied());
    if let Some(&[a, b]) = tail.first() {
        // Pairing the last entry with zero gives (1 - x)^2 ab.
        let value = a.mul(b);
        sums.zero = sums.zero.add(value);
        sums.two = sums.two.add(value);
    }
    sums
}

fn bind_prefix(v: &mut Vec<[E4; 2]>, x: E4) {
    bind_pairs(v, x);
    v.truncate(v.len().div_ceil(2));
}

fn bind_pairs(v: &mut [[E4; 2]], x: E4) {
    let n = v.len().div_ceil(2);
    for i in 0..n {
        let lo = v[2 * i];
        let hi = v.get(2 * i + 1).copied().unwrap_or([E4::ZERO; 2]);
        v[i] = core::array::from_fn(|j| lo[j].add(x.mul(hi[j].sub(lo[j]))));
    }
}

/// Self-contained link prover channel over `PackedWitness` (supports `Hotwire`, `Shout`, `Twist`!).
struct LinkProver<'a> {
    pw: &'a PackedWitness<'a>,
    sink: &'a mut E4Sink,
    sparse: Option<SparseTwist>,
    polys: Vec<LinkPoly>,
    columns: Vec<LinkColumn>,
    // Multiple regions may request the same single-register operand.
    registers: Vec<Option<Vec<u64>>>,
    partials: Vec<E4>,
}

impl Twist for LinkProver<'_> {
    fn twist_spec(&self, id: usize) -> (&Layout, &spliff_core::TwistMemSpec) {
        (self.pw.l, &self.pw.s.twist_memories[id])
    }
    fn twist_address(&self, t: usize, u: usize, chunks: &[Chunk]) -> Option<u64> {
        self.pw.address(t, u, chunks)
    }
    fn twist_bit(&self, t: usize, u: usize, w: usize) -> u8 {
        self.pw.wire_bit(t, u, w)
    }
}

/// A pointer chunk initially has only a handful of possible values.
/// Keep one byte per row until the first challenge halves its length.
/// This matters for the many independent 32-bit stack read points.
enum LinkColumn {
    Dense(Vec<E4>),
    Indexed(Vec<u8>, Vec<E4>),
}

impl LinkColumn {
    fn len(&self) -> usize {
        match self {
            Self::Dense(v) => v.len(),
            Self::Indexed(v, _) => v.len(),
        }
    }

    #[inline]
    fn at(&self, index: usize) -> E4 {
        match self {
            Self::Dense(v) => v[index],
            Self::Indexed(v, lookup) => lookup[usize::from(v[index])],
        }
    }

    fn bind(&mut self, x: E4) {
        let half = self.len() / 2;
        if half == 0 {
            return;
        }
        let fold = |a: E4, b: E4| if a == b { a } else { a.add(x.mul(b.sub(a))) };
        match self {
            Self::Dense(v) => {
                for i in 0..half {
                    v[i] = fold(v[2 * i], v[2 * i + 1]);
                }
                v.truncate(half);
            }
            Self::Indexed(v, lookup) => {
                let width = lookup.len();
                let mut pairs = Vec::with_capacity(width * width);
                for &hi in lookup.iter() {
                    for &lo in lookup.iter() {
                        pairs.push(fold(lo, hi));
                    }
                }
                let values = v
                    .chunks_exact(2)
                    .map(|p| pairs[usize::from(p[0]) + width * usize::from(p[1])])
                    .collect();
                *self = Self::Dense(values);
            }
        }
    }
}

struct LinkPoly {
    coeff: E4,
    cols: Vec<usize>,
}
impl LinkPoly {
    fn round(&self, degree: usize, columns: &[LinkColumn]) -> Vec<E4> {
        let n = columns[self.cols[0]].len();
        if n == 1 {
            let z = self
                .cols
                .iter()
                .fold(self.coeff, |x, &c| x.mul(columns[c].at(0)));
            return (0..=degree).map(|i| z.scale(sub60(1, i as u64))).collect();
        }
        let d = self.cols.len();
        let eval = |range: core::ops::Range<usize>| {
            if let &[a, b] = self.cols.as_slice() {
                if let (LinkColumn::Dense(x), LinkColumn::Dense(y)) = (&columns[a], &columns[b]) {
                    let rows = 2 * range.start..2 * range.end;
                    return crate::links::quadratic_grid(&x[rows.clone()], &y[rows], degree);
                }
            }
            // Long one-hot pointers often agree on most high chunks in
            // adjacent rows. A constant factor needs one multiplication,
            // and only the varying factors determine the polynomial degree.
            let mut sums: Vec<Vec<_>> = (0..=d).map(|i| vec![E4::ZERO; i + 1]).collect();
            let mut varying = Vec::with_capacity(d);
            let mut prod = vec![E4::ONE; d + 1];
            'row: for h in range {
                let mut constant = E4::ONE;
                varying.clear();
                for &id in &self.cols {
                    let c = &columns[id];
                    let a = c.at(2 * h);
                    let b = c.at(2 * h + 1);
                    if a != b {
                        varying.push((a, b.sub(a)));
                    } else if a == E4::ZERO {
                        continue 'row;
                    } else if a != E4::ONE {
                        constant = if constant == E4::ONE {
                            a
                        } else {
                            constant.mul(a)
                        };
                    }
                }
                let width = varying.len() + 1;
                let mut init = constant != E4::ONE || varying.is_empty();
                if init {
                    prod[..width].fill(constant);
                }
                for &(mut y, slope) in &varying {
                    for dst in &mut prod[..width] {
                        *dst = if init { dst.mul(y) } else { y };
                        y = y.add(slope);
                    }
                    init = true;
                }
                for (sum, &value) in sums[width - 1].iter_mut().zip(&prod) {
                    *sum = sum.add(value);
                }
            }
            let mut sum = vec![E4::ZERO; degree + 1];
            for mut grid in sums {
                if grid.iter().all(|&x| x == E4::ZERO) {
                    continue;
                }
                // Extend this degree's grid by forward differences. The
                // last difference is constant, including degree zero.
                let k = grid.len() - 1;
                for (dst, &x) in sum.iter_mut().zip(&grid) {
                    *dst = dst.add(x);
                }
                if k == degree {
                    continue;
                }
                for i in 1..=k {
                    for j in 0..=k - i {
                        grid[j] = grid[j + 1].sub(grid[j]);
                    }
                }
                for dst in &mut sum[k + 1..] {
                    for j in 1..=k {
                        grid[j] = grid[j].add(grid[j - 1]);
                    }
                    *dst = dst.add(grid[k]);
                }
            }
            sum
        };
        let mut y = if n <= 4096 {
            eval(0..n / 2)
        } else {
            (0..(n / 2).div_ceil(1024))
                .into_par_iter()
                .map(|i| eval(i * 1024..((i + 1) * 1024).min(n / 2)))
                .reduce(
                    || vec![E4::ZERO; degree + 1],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x = x.add(y);
                        }
                        a
                    },
                )
        };
        for v in &mut y {
            *v = v.mul(self.coeff);
        }
        y
    }
}

fn fill_link_rows<T: Send>(rows: &mut [T], fill: impl Fn((usize, &mut T)) + Send + Sync) {
    if rows.len() >= 4096 && rayon::current_num_threads() > 1 {
        rows.par_iter_mut()
            .enumerate()
            .with_min_len(256)
            .for_each(fill);
    } else {
        rows.iter_mut().enumerate().for_each(fill);
    }
}

impl<'a> LinkProver<'a> {
    fn values(&self, id: usize, offset: usize) -> Option<std::borrow::Cow<'_, [u64]>> {
        if let (0, Some(v)) = (offset, self.registers.get(id)?) {
            return Some(std::borrow::Cow::Borrowed(v));
        }
        self.memory(id, offset).map(std::borrow::Cow::Owned)
    }

    fn factor(&self, t: usize, f: &Factor) -> Vec<E4> {
        let n = 1 << protocol::row_log(self.pw.l, t);
        match f {
            Factor::Eq(pt) => eq_e4(pt),
            Factor::Stride(rows) => rows.dense(n),
            Factor::Select(weights) => {
                let mut v = vec![E4::ZERO; n];
                for &(i, k) in weights {
                    v[i] = v[i].add(k);
                }
                v
            }
            Factor::Pair(x, y) => eq_e4(x)
                .into_iter()
                .zip(eq_e4(y))
                .map(|(a, b)| a.mul(b))
                .collect(),
            Factor::Lt(time) => {
                let mut out = eq_e4(time);
                let mut after = E4::ZERO;
                for a in out.iter_mut().rev() {
                    let v = *a;
                    *a = after;
                    after = after.add(v);
                }
                out
            }
            Factor::Limbs(limbs) => {
                let mut v = vec![E4::ZERO; n];
                fill_link_rows(&mut v[..self.pw.l.n[t]], |(u, dst)| {
                    let word = self.pw.link_row(t, u);
                    for &(w, bits, c) in limbs {
                        let shift = w % 64;
                        let mut x = word(w / 64) >> shift;
                        if shift + bits > 64 {
                            x |= word(w / 64 + 1) << (64 - shift);
                        }
                        *dst = dst.add(c.scale(x & ((1 << bits) - 1)));
                    }
                });
                v
            }
            Factor::W(weights) => {
                let mut v = vec![E4::ZERO; n];
                fill_link_rows(&mut v[..self.pw.l.n[t]], |(u, dst)| {
                    let word = self.pw.link_row(t, u);
                    for &(w, c) in weights {
                        if word(w / 64) >> (w % 64) & 1 != 0 {
                            *dst = dst.add(c);
                        }
                    }
                });
                v
            }
        }
    }

    fn add_histogram(&self, term: &Index<'_>, hist: &mut [E4]) -> Option<()> {
        let mut weights = self.factor(term.t, &term.weight);
        let rows = weights.get_mut(..self.pw.l.n[term.t])?;
        let index = |u| usize::try_from(self.pw.address(term.t, u, term.addr)?).ok();
        let scale = |v| {
            if term.coeff == E4::ONE {
                v
            } else {
                term.coeff.mul(v)
            }
        };
        if rows.len() < 4096 || rayon::current_num_threads() == 1 {
            for (u, &v) in rows.iter().enumerate() {
                let dst = hist.get_mut(index(u)?)?;
                *dst = dst.add(scale(v));
            }
            return Some(());
        }

        // Route row indices to disjoint output ranges. The temporary
        // storage scales with live rows, even for a sparse address space.
        let jobs = rayon::current_num_threads().min(rows.len().div_ceil(512));
        let chunk = rows.len().div_ceil(jobs);
        let span = hist.len().div_ceil(jobs);
        let routes: Vec<_> = rows
            .par_chunks_mut(chunk)
            .enumerate()
            .map(|(i, group)| {
                let mut buckets = vec![Vec::new(); jobs];
                for (j, v) in group.iter_mut().enumerate() {
                    let u = i * chunk + j;
                    let addr = index(u)?;
                    if addr >= hist.len() {
                        return None;
                    }
                    buckets[addr / span].push((addr % span, u));
                    *v = scale(*v);
                }
                Some(buckets)
            })
            .collect::<Option<_>>()?;
        hist.par_chunks_mut(span).enumerate().for_each(|(i, dst)| {
            for buckets in &routes {
                for &(j, u) in &buckets[i] {
                    dst[j] = dst[j].add(rows[u]);
                }
            }
        });
        Some(())
    }

    fn histograms(&self, terms: &[Index<'_>], zeta: &[E4]) -> Option<Vec<[Vec<E4>; 2]>> {
        let cycle = eq_e4(zeta);
        let n = cycle.len();
        // Terms with the same public target can share both columns:
        // sum_i c_i H_i(x) T(x) = (sum_i c_i H_i(x)) T(x). In
        // particular all regions reading one operand lane share T.
        let mut products: Vec<[Vec<E4>; 2]> = Vec::new();
        let mut targets = Vec::new();
        for term in terms {
            let same = |target: &&Target| match (*target, &term.target) {
                (Target::Coverage, Target::Coverage)
                | (Target::Start, Target::Start)
                | (Target::End, Target::End) => true,
                (Target::Memory(i, a), Target::Memory(j, b)) => i == j && a == b,
                _ => false,
            };
            let index = targets.iter().position(same);
            let mut hist = if let Some(i) = index {
                core::mem::take(&mut products[i][0])
            } else {
                vec![E4::ZERO; n]
            };
            self.add_histogram(term, &mut hist)?;
            if let Some(i) = index {
                products[i][0] = hist;
                continue;
            }
            targets.push(&term.target);
            let mut target = vec![E4::ZERO; n];
            match &term.target {
                Target::Coverage => target.copy_from_slice(&cycle),
                Target::Start => target[1..].copy_from_slice(&cycle[1..]),
                Target::End => {
                    for i in 0..n - 1 {
                        if i + 1 != self.pw.l.total {
                            target[i] = E4::ZERO.sub(cycle[i + 1]);
                        }
                    }
                }
                Target::Rom(id, mix) => {
                    for (col, &a) in self.pw.s.shout_roms[*id].value_cols.iter().zip(mix) {
                        for (v, &w) in target.iter_mut().zip(col) {
                            *v = v.add(a.scale(signed60(w.into())));
                        }
                    }
                }
                Target::Memory(id, offset) => {
                    for (v, &x) in target.iter_mut().zip(self.values(*id, *offset)?.iter()) {
                        *v = E4::from_scalar(x);
                    }
                }
            }
            products.push([hist, target]);
        }
        Some(products)
    }

    /// Numerous virtual reads use identical pointer polynomials. Store
    /// and bind each distinct column once, retaining term order for At.
    fn products(&mut self, terms: &[Term]) -> Vec<LinkPoly> {
        let mut factors: Vec<(usize, &Factor)> = Vec::new();
        let mut polys = Vec::new();
        for term in terms {
            let mut cols = Vec::new();
            for factor in &term.factors {
                let index = factors
                    .iter()
                    .position(|&(t, prior)| {
                        t == term.t
                            && match (prior, factor) {
                                (Factor::W(a), Factor::W(b)) => a == b,
                                (Factor::Limbs(a), Factor::Limbs(b)) => a == b,
                                (Factor::Eq(a), Factor::Eq(b)) | (Factor::Lt(a), Factor::Lt(b)) => {
                                    a == b
                                }
                                (Factor::Pair(a, b), Factor::Pair(c, d)) => a == c && b == d,
                                _ => false,
                            }
                    })
                    .unwrap_or_else(|| {
                        factors.push((term.t, factor));
                        factors.len() - 1
                    });
                cols.push(index);
            }
            polys.push(LinkPoly {
                coeff: term.coeff,
                cols,
            });
        }
        self.columns = factors
            .into_par_iter()
            .map(|(t, f)| {
                let n = 1 << protocol::row_log(self.pw.l, t);
                if let Factor::W(weights) = f {
                    if n >= 4096 && weights.len() <= 4 {
                        let mut lookup = vec![E4::ZERO; 1 << weights.len()];
                        let mut codes = vec![0u8; n];
                        for (b, &(_, weight)) in weights.iter().enumerate() {
                            for i in 0..1 << b {
                                lookup[i + (1 << b)] = lookup[i].add(weight);
                            }
                        }
                        fill_link_rows(&mut codes[..self.pw.l.n[t]], |(u, code)| {
                            let word = self.pw.link_row(t, u);
                            for (b, &(wire, _)) in weights.iter().enumerate() {
                                *code |= ((word(wire / 64) >> (wire % 64)) as u8 & 1) << b;
                            }
                        });
                        return LinkColumn::Indexed(codes, lookup);
                    }
                }
                LinkColumn::Dense(self.factor(t, f))
            })
            .collect();
        polys
    }
}

impl Channel for LinkProver<'_> {
    fn value(&mut self, q: Query<'_>) -> Option<E4> {
        let v = match q {
            Query::Rom(id, j, pt) => {
                let rom = &self.pw.s.shout_roms[id];
                let t = rom.reader_table as usize;
                let mut sum = E4::ZERO;
                for (u, y) in eq_e4(pt).into_iter().take(self.pw.l.n[t]).enumerate() {
                    let addr = self.pw.address(t, u, &rom.addr_chunks)? as usize;
                    sum = sum.add(y.scale(signed60(rom.value_cols[j][addr].into())));
                }
                sum
            }
            Query::Memory(id, offset, pt) => eq_e4(pt)
                .iter()
                .zip(self.values(id, offset)?.iter())
                .fold(E4::ZERO, |a, (&x, &y)| a.add(x.scale(y))),
            Query::Virtual(i, pt) => {
                let hw = self.pw.s.hotwire.as_ref()?;
                let vr = &hw.virtual_reads[i];
                let t = vr.source_table as usize;
                let ptr = &hw.regions.iter().find(|r| r.0 == vr.source_table)?.1;
                let values = self.values(vr.target_space as usize, self.pw.l.shifts[i])?;
                let mut sum = E4::ZERO;
                for (u, y) in eq_e4(pt).into_iter().take(self.pw.l.n[t]).enumerate() {
                    let addr = self.pw.address(t, u, ptr)? as usize;
                    sum = sum.add(y.scale(*values.get(addr)?));
                }
                sum
            }
            Query::At(i, j) => self.columns.get(*self.polys.get(i)?.cols.get(j)?)?.at(0),
            Query::Partial(op, a) => {
                if a == 0 {
                    let projected;
                    let op = if let Some(maps) = &self.pw.link_map {
                        let weights = op
                            .weights
                            .iter()
                            .enumerate()
                            .map(|(t, ws)| {
                                let wr =
                                    self.pw.tables[t].len() / (self.pw.fl.p_cnt[t] * self.pw.fl.k);
                                let mut compact = vec![E4::ZERO; wr * PM60_D];
                                for (w, &x) in ws.iter().enumerate() {
                                    if x != E4::ZERO {
                                        let idx = maps[t][w / PM60_D].checked_mul(PM60_D)?;
                                        *compact.get_mut(idx + w % PM60_D)? = x;
                                    }
                                }
                                Some(compact)
                            })
                            .collect::<Option<_>>()?;
                        projected = protocol::Opening {
                            r: op.r.clone(),
                            weights,
                            z: Vec::new(),
                            z_pad: op.z_pad,
                        };
                        &projected
                    } else {
                        op
                    };
                    self.partials = crate::links::partials::packed(op, self.pw.l, &self.pw.tables);
                }
                self.partials[a]
            }
        };
        self.sink.push_e4(v);
        Some(v)
    }
    fn start(&mut self, work: Work<'_>) -> Option<()> {
        self.polys.clear();
        self.columns.clear();
        if std::env::var_os("SPLIFF_FOLDED_TIMINGS").is_some() {
            match &work {
                Work::Rows(terms) => eprintln!("folded link terms={}", terms.len()),
                Work::Index(terms, _) => eprintln!("folded link indices={}", terms.len()),
                Work::Address(i, _) => eprintln!("folded link memory={i}"),
                _ => {}
            }
        }
        self.polys = match work {
            Work::Index(terms, pt) => self
                .histograms(terms, pt)?
                .into_iter()
                .map(|pair| {
                    let i = self.columns.len();
                    self.columns.extend(pair.map(LinkColumn::Dense));
                    LinkPoly {
                        coeff: E4::ONE,
                        cols: vec![i, i + 1],
                    }
                })
                .collect(),
            Work::Address(i, reads) => {
                self.sink.reserve_e4(
                    3 * spliff_verify::links::fold::width(&self.pw.s.twist_memories[i].addr_chunks),
                );
                self.sparse = Some(self.sparse(i, reads)?);
                Vec::new()
            }
            Work::Time => {
                let (a, v) = self.sparse.take()?.time();
                self.columns = vec![LinkColumn::Dense(a), LinkColumn::Dense(v)];
                vec![LinkPoly {
                    coeff: E4::ONE,
                    cols: vec![0, 1],
                }]
            }
            Work::Rows(rows) => self.products(rows),
            Work::Projection(..) => return None,
        };
        Some(())
    }
    fn round(&mut self, d: usize) -> Option<Vec<E4>> {
        self.round_reusing(d, Vec::new())
    }
    fn round_reusing(&mut self, d: usize, mut grid: Vec<E4>) -> Option<Vec<E4>> {
        let y = if let Some(st) = &mut self.sparse {
            grid.clear();
            grid.extend(st.round());
            grid
        } else {
            self.polys
                .par_iter()
                .map(|term| term.round(d, &self.columns))
                .reduce_with(|mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x = x.add(y);
                    }
                    a
                })?
        };
        for &v in &y {
            self.sink.push_e4(v);
        }
        Some(y)
    }
    fn bind(&mut self, x: E4) {
        if let Some(st) = &mut self.sparse {
            st.bind(x);
        } else {
            for term in &mut self.polys {
                if self.columns[term.cols[0]].len() == 1 {
                    term.coeff = term.coeff.mul(E4::ONE.sub(x));
                }
            }
            self.columns.par_iter_mut().for_each(|col| col.bind(x));
        }
    }
}

mod bin1;
mod projection;
mod z_window;
use projection::Projection;

type CoeffRow = [[E4; 2]; PM60_D];

/// Split each public residue into two 30-bit limbs. The inner products
/// with signed 16-bit digits then use vectorizable 32 x 32 -> 64 MACs.
/// Each accumulator takes up to 2^16 signed 16-bit digits or 2^18
/// balanced base-181 digits.
#[derive(Clone, Copy)]
struct Weight([i32; 8]);

impl Weight {
    fn new(e: E4) -> Self {
        Self(core::array::from_fn(|i| {
            ((e.0[i % 4] >> (30 * (i / 4))) & ((1 << 30) - 1)) as i32
        }))
    }

    #[inline(always)]
    fn add(self, acc: &mut [i64; 8], digit: i32) {
        debug_assert!(i16::try_from(digit).is_ok());
        for (a, w) in acc.iter_mut().zip(self.0) {
            *a += i64::from(w) * i64::from(digit);
        }
    }

    fn finish(acc: [i64; 8]) -> E4 {
        E4(core::array::from_fn(|i| {
            let value = i128::from(acc[i]) + (i128::from(acc[i + 4]) << 30);
            // Adding a multiple of P60 makes even the most negative
            // accumulator nonnegative before pseudo-Mersenne reduction.
            red128_p60((value + (i128::from(P60) << 32)) as u128)
        }))
    }
}

/// For a separable term L(i,c) = a(i)b(c), the first six rounds
/// need only b(c) and sum_i a(i)W(i,c). W contains signed digits.
fn weighted_rings(
    entries: impl Iterator<Item = (usize, E4)>,
    read: &crate::pcs::RingReader<'_>,
) -> [E4; PM60_D] {
    let mut sums = [[0i64; 8]; PM60_D];
    let mut out = [E4::ZERO; PM60_D];
    for (n, (i, weight)) in entries.enumerate() {
        if n != 0 && n % (1 << 16) == 0 {
            for (v, sum) in out.iter_mut().zip(sums) {
                *v = v.add(Weight::finish(sum));
            }
            sums.fill([0; 8]);
        }
        let w = Weight::new(weight);
        for (acc, v) in sums.iter_mut().zip(read(i)) {
            w.add(acc, v);
        }
    }
    core::array::from_fn(|i| out[i].add(Weight::finish(sums[i])))
}

fn z_dot<T: Copy + Into<i128>>(v: &[T; TAU], weights: &[E4; TAU]) -> E4 {
    let mut limbs = [0i128; 4];
    for (&z, e) in v.iter().zip(weights) {
        let z: i128 = z.into();
        for (acc, &x) in limbs.iter_mut().zip(&e.0) {
            *acc += i128::from(x) * z;
        }
    }
    E4(limbs.map(signed60))
}

pub(crate) enum RingOp {
    /// Constant `b_coeff` on every ring in `seg` weighted by a vector of `(ring_idx, weight)`.
    Sparse {
        entries: Vec<(usize, E4)>,
        b: [E4; PM60_D],
    },
    /// Each of the `pack` consecutive panels has a separate wire basis.
    TensorZ {
        t: usize,
        pack: usize,
        panel_w: Vec<E4>,
        wire_w: Vec<E4>,
        tau_w: [E4; TAU],
        scale: E4,
    },
    /// `A_inner` matrix LHS: `base[rho][c] = sum_k eta[k] * (M(A_{k,rho})^T u)[c]`, repeated over blocks!
    MatrixBlocks {
        seg_off: usize,
        cols: usize,
        /// `(block_ring_offset_relative_to_seg_off, block_weight)`
        blocks: Vec<(usize, E4)>,
        base: Vec<[E4; PM60_D]>,
    },
}

/// Prove universal standalone zero-replay `SPLF60` (`columns = 3`) for ANY `.srel` bundle!
pub fn prove_folded_standalone(
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    prove_folded_standalone_with_engine(
        None,
        vk,
        statement,
        streams,
        PrivacyMode::ZkConstantTime,
        profile,
    )
}

/// Prove standalone SPLF60. A resident engine retains W through Alpha.
/// Other engines can render packed trace slabs for CPU contractions.
pub fn prove_folded_standalone_with_engine(
    engine: Option<&dyn FusedTableEngine>,
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    prove_with_width(engine, vk, statement, streams, privacy, profile, false, false, None)
}

/// CPU-only K=1024 experiment. Keep the same opening digit limits and
/// reject an out-of-range sum before constructing the Z commitment.
pub fn prove_folded_1024(
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    prove_with_width(
        None,
        vk,
        statement,
        streams,
        PrivacyMode::ZkConstantTime,
        profile,
        true,
        false,
        None,
    )
}

/// `claimed` replaces the digest of `statement` in the transcript and the
/// receipt. Only `prove_claiming_for_tests` passes one.
pub(crate) fn prove_with_width(
    engine: Option<&dyn FusedTableEngine>,
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
    wide: bool,
    use_b4: bool,
    claimed: Option<[u8; 32]>,
) -> Result<Vec<u8>, ProveError> {
    let s = &vk.srel;
    if streams.len() != s.tables.len() || streams.is_empty() {
        return Err(ProveError::Layout);
    }
    let active_rows: Vec<usize> = streams
        .iter()
        .map(|st| usize::try_from(st.total_rows()).map_err(|_| ProveError::Layout))
        .collect::<Result<_, _>>()?;
    let (l, b4) = if use_b4 {
        let (l, shape) = spliff_verify::b4_folded::layout(s, active_rows[0], statement)
            .ok_or(ProveError::Layout)?;
        (l, Some(shape))
    } else {
        (
            Layout::for_folded(s, active_rows.clone(), statement, wide)
                .ok_or(ProveError::Layout)?,
            None,
        )
    };
    let fl = FoldedLayout::for_schedule(s, &l, b4.as_ref()).ok_or(ProveError::Layout)?;
    let z_digits = if use_b4 { 1 } else { 2 };

    let timing = std::env::var_os("SPLIFF_FOLDED_TIMINGS").is_some();
    let start = std::time::Instant::now();
    let mut last = start;
    let mut mark = |phase: &str| {
        if timing {
            let now = std::time::Instant::now();
            eprintln!(
                "folded {phase} ms={:.3} elapsed_ms={:.3}",
                (now - last).as_secs_f64() * 1e3,
                (now - start).as_secs_f64() * 1e3
            );
            last = now;
        }
    };
    let mut resident = match engine {
        Some(eng) => match if use_b4 {
            eng.resident_b4_fold(s, &fl, streams, statement, privacy)
        } else {
            eng.resident_fold(s, &fl, streams, statement, privacy)
        } {
            Ok(state) => Some(state),
            Err(ProveError::Unsupported) => None,
            Err(err) => return Err(err),
        },
        None => None,
    };
    let pw = if let Some(state) = &mut resident {
        let mut tables = Vec::new();
        let mut maps = Vec::new();
        for t in 0..s.tables.len() {
            let indices = link_indices(s, t);
            let mut map = vec![usize::MAX; fl.w_rings[t]];
            for (slot, &i) in indices.iter().enumerate() {
                map[i as usize] = slot;
            }
            maps.push(map);
            let words = if indices.is_empty() {
                Vec::new()
            } else {
                state.link_words(t, &indices)?
            };
            if words.len() != fl.p_cnt[t] * fl.k * indices.len() {
                return Err(ProveError::Layout);
            }
            tables.push(words);
        }
        PackedWitness {
            s,
            l: &l,
            fl: &fl,
            tables,
            link_map: Some(maps),
        }
    } else if let Some(eng) = engine.filter(|e| {
        // Native CPU engines use names such as spliff-cpu-avx2. Keep
        // their trace in 64-row planes through the matrix checks.
        let name = e.name();
        !name
            .strip_prefix("spliff-")
            .unwrap_or(name)
            .starts_with("cpu")
    }) {
        PackedWitness::build_with_engine(eng, s, &l, &fl, streams, statement, privacy)
            .or_else(|err| match err {
                ProveError::Unsupported => PackedWitness::build(s, &l, &fl, streams, statement),
                _ if use_b4 => Err(err),
                _ => PackedWitness::build(s, &l, &fl, streams, statement),
            })?
    } else {
        PackedWitness::build(s, &l, &fl, streams, statement)?
    };
    if timing {
        let host_words = pw.tables.iter().map(Vec::len).sum::<usize>();
        eprintln!(
            "folded resident={} log_j={} host_w_bytes={} c_rings={} z_rings={} w0_rings={}",
            resident.is_some(),
            fl.log_j,
            8 * host_words,
            fl.c_total,
            fl.z_total,
            fl.w0_total
        );
    }
    mark("trace");
    let statement_digest = claimed.unwrap_or_else(|| *blake3::hash(statement).as_bytes());
    let mut tables: Vec<TableFoldSummary> = (0..s.tables.len())
        .map(|i| TableFoldSummary {
            table_idx: i as u16,
            active_rows: active_rows[i] as u64,
            num_panels: fl.p_cnt[i] as u32,
            pack_rows: 1,
            stage1_digest: [0u8; 32],
        })
        .collect();

    let leaf_rings = fl.terminal_rings();
    let columns = if use_b4 { 5 } else { 3 };

    let mut tr = Transcript::new(&spliff_core::transcript::BEGIN_DOMAIN, &vk.vk_digest);
    let domain = if use_b4 {
        spliff_verify::b4_folded::DOMAIN
    } else {
        spliff_verify::folded::folded_domain(wide)
    };
    tr.absorb_bytes(domain, &[profile as u8, columns]);
    tr.absorb_bytes(b"statement", &statement_digest);
    tr.absorb_u64(tables.len() as u64);
    for t in &tables {
        tr.absorb_u64(t.table_idx as u64);
        tr.absorb_u64(t.active_rows);
    }

    let mut extra_roots: Vec<Ring60> = Vec::new();
    let mut sink = E4Sink::default();

    // 1. Stage-1 `X_C` committed under `U_C` BEFORE `J`!
    let pcs_key = vk.pcs_key();
    let (images, columns_b4) = if let Some(shape) = &b4 {
        let cm = match &mut resident {
            Some(state) => b4_folded::Columns::from_images(state.b4_images()?, shape, &fl)?,
            None => b4_folded::Columns::compute(
                engine.ok_or(ProveError::Unsupported)?,
                privacy,
                &fl,
                shape,
                &pw.tables[0],
            )?,
        };
        (Vec::new(), Some(cm))
    } else {
        let key: Vec<Ring60> = (0..S1_RANK * S1_BLOCK)
            .into_par_iter()
            .map(|i| {
                let mut a = pcs_key.inner[i / S1_BLOCK * PCS_BLOCK + i % S1_BLOCK];
                transform_ring60(&mut a, true);
                a
            })
            .collect();
        mark("key");
        let images = match &mut resident {
            Some(state) => state.images(&key)?,
            None => pw.compute_images(&key, privacy),
        };
        if images.len() != s.tables.len()
            || images
                .iter()
                .enumerate()
                .any(|(t, v)| v.len() != fl.sb_cnt[t] * S1_RANK * fl.c_panels(t) * fl.k)
        {
            return Err(ProveError::Layout);
        }
        (images, None)
    };
    mark("images");
    let images = digits::split_images(images);
    let get_c = |i| match &columns_b4 {
        Some(cm) => cm.ring(i),
        None => c_ring(&fl, &images, i),
    };
    // Only full-width trees use device stripes. Never hold the session
    // through B4 lookup, which needs to acquire the engine itself.
    let retain = |len| !use_b4 && spliff_verify::pcs::block_width_for_tree(len) == PCS_BLOCK;
    if let Some(gpu) = resident.as_mut().filter(|_| retain(fl.c_total)) {
        gpu.retain_w0(W0Source::C);
    }
    let tree_c = PcsTree::commit_source(
        pcs_key,
        fl.c_total,
        &get_c,
        resident.as_deref_mut(),
        privacy,
    )?;
    extra_roots.extend_from_slice(&tree_c.root);
    tr.absorb_rings(b"folded/u-c", &tree_c.root);
    let stage1 = tr.squeeze_digest(b"folded/stage1");
    for table in &mut tables {
        table.stage1_digest = stage1;
    }

    mark("commit_c");
    // 2. Draw 3-way Tensor `Bin1` `J` and run link sumchecks (if non-linear).
    let j_mat = TensorBin1::new(&mut tr, fl.log_j).ok_or(ProveError::Layout)?;
    let link_op = if fl.non_linear {
        let mut lp = LinkProver {
            pw: &pw,
            sink: &mut sink,
            sparse: None,
            polys: Vec::new(),
            columns: Vec::new(),
            registers: s
                .twist_memories
                .iter()
                .map(|mem| {
                    if !mem.addr_chunks.is_empty() {
                        return None;
                    }
                    let mut value = 0;
                    let t = mem.accessor_table as usize;
                    Some(
                        (0..l.n[t])
                            .map(|u| {
                                let prev = value;
                                let delta = mem
                                    .delta_wires
                                    .iter()
                                    .map(|&(w, c)| {
                                        i128::from(c) * i128::from(pw.wire_bit(t, u, w as usize))
                                    })
                                    .sum::<i128>();
                                value = add60(value, signed60(delta));
                                prev
                            })
                            .collect(),
                    )
                })
                .collect(),
            partials: Vec::new(),
        };
        Some(protocol::links(s, &l, &mut tr, &mut lp).ok_or(ProveError::Sumcheck)?)
    } else {
        None
    };

    mark("links");
    // 3. Compute `Y`, global positive-cone `G`, pack `X_YGZ`, commit under `U_YGZ` BEFORE `Alpha`!
    let rounds = engine.and_then(|e| e.column_rounds());
    let (y_vals, g_vals) = match (&mut resident, rounds) {
        (Some(state), _) => state.project(&j_mat)?,
        (None, Some(device)) => device.project(&j_mat)?,
        (None, None) => {
            let (y, g) = rayon::join(
                || {
                    // Amortize unpacking and SGEMM over a wide panel. The
                    // resident and device-owned paths above keep priority.
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    if fl.k >= 64 && j_mat.l3 >= 8 {
                        return crate::accelerate::tensor(&fl, &pw.tables, &j_mat);
                    }
                    if use_b4 && j_mat.l3 >= 6 {
                        b4_folded::project(&fl, &pw.tables[0], &j_mat)
                    } else {
                        pw.compute_y(&j_mat)
                    }
                },
                || pw.compute_gram(),
            );
            (
                y.ok_or(ProveError::InvalidRow)?,
                g.ok_or(ProveError::InvalidRow)?,
            )
        }
    };
    if y_vals.len() != fl.k * BIN1_R || g_vals.len() != fl.k * (fl.k + 1) / 2 {
        return Err(ProveError::Layout);
    }
    if fl.uniform_chain >= 2 && offdiag_chain_energy(&g_vals, fl.uniform_chain) != 0 {
        return Err(ProveError::InvalidRow);
    }
    mark("project");
    let mut x_ygz = vec![[0i32; PM60_D]; fl.ygz_total];
    // Pack `Y`: `[d * y_stride_rings + a * 4 + k/64][k%64]`
    for a in 0..fl.k {
        for ki in 0..BIN1_R {
            let [d0, d1] = decomp_y_1024(y_vals[a * BIN1_R + ki]).ok_or(ProveError::InvalidRow)?;
            let r_idx = a * (BIN1_R / PM60_D) + ki / PM60_D;
            let c_idx = ki % PM60_D;
            x_ygz[fl.y_seg.offset + r_idx][c_idx] = d0;
            x_ygz[fl.y_seg.offset + fl.y_stride_rings + r_idx][c_idx] = d1;
        }
    }
    // Pack `G`: `[d * g_stride_rings + idx/64][idx%64]`
    for (idx, &gv) in g_vals.iter().enumerate() {
        let ds = decomp_g_u64(gv).ok_or(ProveError::InvalidRow)?;
        let r_idx = idx / PM60_D;
        let c_idx = idx % PM60_D;
        for d in 0..G_DIGITS {
            x_ygz[fl.g_seg.offset + d * fl.g_stride_rings + r_idx][c_idx] = ds[d];
        }
    }
    let tree_ygz = PcsTree::commit_with(pcs_key, x_ygz, privacy);
    extra_roots.extend_from_slice(&tree_ygz.root);
    tr.absorb_rings(b"folded/u-ygz", &tree_ygz.root);

    // 4. Draw `Alpha` and compute `Z` + `X_Z` -> commit under `U_Z`!
    mark("commit_yg");
    let alpha = draw_alpha(&mut tr, fl.k);
    let z_tables = match (&mut resident, rounds) {
        (Some(state), _) => state.fold(&alpha)?,
        (None, Some(device)) => device.fold(&alpha)?,
        (None, None) if wide || use_b4 => pw.compute_z_wide(&alpha)?,
        (None, None) => pw.compute_z(&alpha),
    };
    mark("fold");
    drop(pw);
    if z_tables.len() != s.tables.len()
        || z_tables.iter().enumerate().any(|(t, v)| {
            v.len() != fl.p_cnt[t] * s.tables[t].num_wires as usize
                || (use_b4
                    && v.par_iter()
                        .any(|row| row.iter().any(|&x| decomp_z_181(x).is_none())))
        })
    {
        return Err(ProveError::InvalidRow);
    }
    let responses = match (&b4, &columns_b4) {
        (Some(shape), Some(cm)) => {
            let response = b4_folded::Responses::new(
                shape,
                cm,
                &z_tables[0],
                &alpha,
                || {
                    resident
                        .as_deref_mut()
                        .ok_or(ProveError::Unsupported)?
                        .b4_contractions(&z_tables[0])
                },
            )?;
            mark("b4_quotients");
            Some((shape, response))
        }
        _ => None,
    };
    // Split and range-check each live PM60 value once. B4 uses its
    // separate response representation above.
    let z_planes = if use_b4 {
        Vec::new()
    } else {
        z_tables
            .iter()
            .zip(&s.tables)
            .map(|(z, spec)| ZDigits::new(z, spec.num_wires as usize))
            .collect::<Option<Vec<_>>>()
            .ok_or(ProveError::InvalidRow)?
    };
    // Only the B4 reader needs raw Z for later PCS layers. Keep its
    // ownership separate so PM60 can release the unfolded rows early.
    let (b4_rows, pm_rows) = if use_b4 {
        (z_tables, Vec::new())
    } else {
        (Vec::new(), z_tables)
    };
    let z_tables = if use_b4 { &b4_rows } else { &pm_rows };
    let get_z = |i| match &responses {
        Some((shape, values)) => values.ring(shape, &fl, &b4_rows[0], i),
        None => z_ring(&fl, &z_planes, i),
    };
    if let Some(gpu) = resident.as_mut().filter(|_| retain(fl.z_total)) {
        gpu.retain_w0(W0Source::Z);
    }
    let tree_z = PcsTree::commit_source(
        pcs_key,
        fl.z_total,
        &get_z,
        resident.as_deref_mut(),
        privacy,
    )?;
    let pending_w0 = resident.and_then(|gpu| gpu.finish_w0());
    // Reuse the Z block images for W0. Only the B4 schedule still
    // transports an independent Z root and its tree equations.
    if use_b4 {
        extra_roots.extend_from_slice(&tree_z.root);
        tr.absorb_rings(b"folded/u-z", &tree_z.root);
    }

    mark("commit_z");
    // W0 binds the two earlier trees and the Z input before the Gram challenges.
    let get_w0 = |i: usize| {
        for (levels, tree, ulo) in [
            (&fl.w0_c_levels, &tree_c, fl.w0_c_ulo),
            (&fl.w0_ygz_levels, &tree_ygz, fl.w0_ygz_ulo),
            (&fl.w0_z_levels, &tree_z, fl.w0_z_ulo),
        ] {
            let off = i.wrapping_sub(ulo.offset);
            if off < ulo.len {
                return tree.root_lo[off];
            }
            for (d, &(seg, len, _, _)) in levels.iter().enumerate() {
                let off = i.wrapping_sub(seg.offset);
                if off < len {
                    if d == 0 && seg.offset == fl.w0_c_levels[0].0.offset {
                        return get_c(off);
                    }
                    if d == 0 && seg.offset == fl.w0_z_levels[0].0.offset {
                        return get_z(off);
                    }
                    return tree.levels[d][off];
                }
            }
        }
        [0; PM60_D]
    };
    // W0 gets a tree with 12-bit digit levels, or column images when it is
    // short enough to be opened as a leaf.
    let w0 = if fl.w0_total > spliff_verify::pcs::layers::LEAF_MAX {
        layers::Committed::Tree(layers::Tree::commit_reusing(
            pcs_key,
            fl.w0_total,
            &get_w0,
            &[
                (fl.w0_c_levels[0].0, &tree_c),
                (fl.w0_ygz_levels[0].0, &tree_ygz),
                (fl.w0_z_levels[0].0, &tree_z),
            ],
            privacy,
        ))
    } else {
        let rings = (0..fl.w0_total).into_par_iter().map(&get_w0).collect();
        layers::Committed::commit(pcs_key, rings, privacy)
    };
    extra_roots.extend_from_slice(w0.rings());
    tr.absorb_rings(b"folded/u-0", w0.rings());

    mark("commit_w0");
    let lookup = match &b4 {
        Some(shape) => {
            let check = b4_folded::lookup(
                engine.ok_or(ProveError::Unsupported)?,
                shape,
                &fl,
                &get_w0,
                &mut tr,
                &mut sink,
            )?;
            mark("b4_range");
            Some(check)
        }
        None => None,
    };
    // 6. Stage-2 `(V6)+(V7)` Gram sumcheck in `E4`!
    let lambda: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/gram-lam"));
    let mu: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/gram-mu"));
    let gamma_diag = tr.draw_e4(b"folded/gram-diag");

    // Compute `alpha_lam`, `alpha_mu`, and exact `v_gram_start` from `G`!
    let alpha_lam: Vec<E4> = alpha
        .iter()
        .map(|row| {
            let mut acc = E4::ZERO;
            for j in 0..TAU {
                if row[j] != 0 {
                    acc = acc.add(lambda[j].scale(signed60(i128::from(row[j]))));
                }
            }
            acc
        })
        .collect();
    let alpha_mu: Vec<E4> = alpha
        .iter()
        .map(|row| {
            let mut acc = E4::ZERO;
            for j in 0..TAU {
                if row[j] != 0 {
                    acc = acc.add(mu[j].scale(signed60(i128::from(row[j]))));
                }
            }
            acc
        })
        .collect();
    let mut g_weights = Vec::with_capacity(fl.k * (fl.k + 1) / 2);
    let mut g_w_sum = E4::ZERO;
    let mut v_gram_start = E4::ZERO;
    let mut g_idx = 0usize;
    for a in 0..fl.k {
        for b in 0..=a {
            let w_ab = if a == b {
                alpha_lam[a]
                    .mul(alpha_mu[a])
                    .sub(gamma_diag.mul(alpha_lam[a]))
            } else {
                alpha_lam[a]
                    .mul(alpha_mu[b])
                    .add(alpha_lam[b].mul(alpha_mu[a]))
            };
            g_weights.push(w_ab);
            g_w_sum = g_w_sum.add(w_ab);
            v_gram_start = v_gram_start.add(w_ab.scale(g_vals[g_idx]));
            g_idx += 1;
        }
    }
    sink.push_e4(v_gram_start);
    tr.absorb_e4(&v_gram_start);

    // Bind the low V bits within each panel, then panels within each
    // table, then tables. Each segment has an implicit all-zero suffix.
    let gram_vars = fl.v_bits + fl.p_bits + fl.t_bits;
    let mut r_gram = Vec::with_capacity(gram_vars);
    let mut claim = v_gram_start;
    let mut round = |grid: ProductGrid| -> Result<E4, ProveError> {
        let [zero, two] = grid.message(claim).ok_or(ProveError::Sumcheck)?;
        sink.push_e4(zero);
        sink.push_e4(two);
        tr.absorb_e4(&zero);
        tr.absorb_e4(&two);
        let x = tr.draw_e4(b"folded/gram-sc");
        claim = e4_sc_next(claim, zero, two, x);
        r_gram.push(x);
        Ok(x)
    };
    let panels: Vec<_> = (0..s.tables.len())
        .flat_map(|t| (0..fl.p_cnt[t]).map(move |p| (t, p)))
        .collect();
    let panel = |&(t, p): &(usize, usize)| {
        let spec = &s.tables[t];
        let nw = spec.num_wires as usize;
        let z = &z_tables[t][p * nw..(p + 1) * nw];
        let mut v = Vec::with_capacity(fl.v_cnt[t]);
        let mut push = |values: [i64; TAU]| {
            let dot = |weights: &[E4; TAU]| {
                let mut acc = [0i128; 4];
                for (&x, e) in values.iter().zip(weights) {
                    for (limb, &y) in acc.iter_mut().zip(&e.0) {
                        *limb += i128::from(x) * i128::from(y);
                    }
                }
                E4(acc.map(signed60))
            };
            v.push([dot(&lambda), dot(&mu).sub(gamma_diag)]);
        };
        for wire in z {
            push(wire.map(i64::from));
            if fl.has_partial[t] {
                push(core::array::from_fn(|j| {
                    i64::from(z[1][j]) - i64::from(wire[j])
                }));
            }
        }
        for g in spec.constraints.iter().filter(|g| !g.is_linear()) {
            if let Some(product) = g.bilinear() {
                for form in product.cone_forms() {
                    let mut f = [0i64; TAU];
                    for (ix, coeff) in form {
                        for (x, &y) in f.iter_mut().zip(&z[ix as usize]) {
                            *x += coeff * i64::from(y);
                        }
                    }
                    push(f);
                }
                continue;
            }
            let mut f = [0i64; TAU];
            for (ix, coeff) in g.coefficients() {
                for (x, &y) in f.iter_mut().zip(&z[ix as usize]) {
                    *x += coeff * i64::from(y);
                }
            }
            push(f);
            if let Some((a, b)) = g.mul_pair {
                push(core::array::from_fn(|j| {
                    i64::from(z[a as usize][j]) + i64::from(z[b as usize][j]) - 2 * f[j]
                }));
            }
        }
        v
    };
    // For large cones stream early rounds, keeping the persistent table
    // below 2^26 pairs. Each worker needs just one panel of scratch.
    let mut early = Vec::new();
    while early.len() < fl.v_bits
        && (0..s.tables.len())
            .map(|t| fl.v_cnt[t].div_ceil(1 << early.len()) * fl.p_cnt[t])
            .sum::<usize>()
            > 1 << 26
    {
        let grid = panels
            .par_iter()
            .map(|tp| {
                let mut v = panel(tp);
                for &x in &early {
                    bind_prefix(&mut v, x);
                }
                prefix_grid(&v)
            })
            .reduce(ProductGrid::default, ProductGrid::add);
        early.push(round(grid)?);
    }
    let mut groups: Vec<_> = panels
        .par_iter()
        .map(|tp| {
            let mut v = panel(tp);
            for &x in &early {
                bind_prefix(&mut v, x);
            }
            if !early.is_empty() {
                v.shrink_to_fit();
            }
            v
        })
        .collect();
    for (axis, bits) in [fl.v_bits - early.len(), fl.p_bits, fl.t_bits]
        .into_iter()
        .enumerate()
    {
        for _ in 0..bits {
            let grid = groups
                .par_iter()
                .map(|v| prefix_grid(v))
                .reduce(ProductGrid::default, ProductGrid::add);
            let x = round(grid)?;
            groups.par_iter_mut().for_each(|v| bind_prefix(v, x));
        }
        if axis == 0 {
            let mut values = groups.into_iter().map(|v| v[0]);
            groups = fl
                .p_cnt
                .iter()
                .map(|&n| values.by_ref().take(n).collect())
                .collect();
        } else {
            groups = vec![groups.into_iter().map(|v| v[0]).collect()];
        }
    }
    let [val_f, val_g_raw] = groups[0][0];
    let r_gv = &r_gram[..fl.v_bits];
    let r_gp = &r_gram[fl.v_bits..fl.v_bits + fl.p_bits];
    let r_gt = &r_gram[fl.v_bits + fl.p_bits..];
    let mut ind_valid = E4::ZERO;
    for t in 0..s.tables.len() {
        ind_valid = ind_valid.add(
            spliff_verify::pcs::eq_bits_e4(r_gt, t)
                .mul(spliff_verify::folded::lt_prefix_e4(fl.p_cnt[t], r_gp))
                .mul(spliff_verify::folded::lt_prefix_e4(fl.v_cnt[t], r_gv)),
        );
    }
    let val_g = val_g_raw.add(gamma_diag.mul(ind_valid));
    sink.push_e4(val_f);
    sink.push_e4(val_g);
    tr.absorb_e4(&val_f);
    tr.absorb_e4(&val_g);

    mark("gram_sumcheck");
    // 7. Draw Stage-2 linear-check challenges (EXACT same order as verifier!).
    let r_lin_p: Vec<Vec<E4>> = (0..s.tables.len())
        .map(|t| {
            let lp = fl.p_pad[t].ilog2() as usize;
            (0..lp).map(|_| tr.draw_e4(b"folded/lin-p")).collect()
        })
        .collect();
    let gamma_lin = tr.draw_e4(b"folded/lin-eq");
    let beta_lin: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/lin-tau"));

    let r_c_p: Vec<Vec<E4>> = (0..s.tables.len())
        .map(|t| {
            let lp = (fl.p_pad[t] / fl.c_pack[t]).ilog2() as usize;
            (0..lp).map(|_| tr.draw_e4(b"folded/c-p")).collect()
        })
        .collect();
    let r_c_sb: Vec<Vec<E4>> = (0..s.tables.len())
        .map(|t| {
            let ls = fl.sb_pad[t].ilog2() as usize;
            (0..ls).map(|_| tr.draw_e4(b"folded/c-sb")).collect()
        })
        .collect();
    let eta_c: [E4; S1_RANK] = core::array::from_fn(|_| tr.draw_e4(b"folded/c-eta"));
    let r_c_u: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"folded/c-u"));
    let u_c_vec: [E4; PM60_D] = eq_e4(&r_c_u).try_into().unwrap();
    let beta_c: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/c-tau"));

    let eta_j: [E4; BIN1_R] = core::array::from_fn(|_| tr.draw_e4(b"folded/j-eta"));
    let beta_j: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/j-tau"));

    let gamma_pad = tr.draw_e4(b"folded/pad-zero");
    let beta_link = draw_link_weights(&mut tr, link_op.is_some());

    let draw_tree_params = |tr: &mut Transcript, lvls: &[(AlignedSeg, usize, usize, usize)]| {
        lvls.iter()
            .enumerate()
            .map(|(d, &(_, len, rb, mp))| {
                let m_cur = if d + 1 == lvls.len() {
                    1
                } else {
                    len.div_ceil(rb)
                };
                TreeCheckParams::draw_with_u(
                    tr,
                    if d + 1 == lvls.len() { 1 } else { mp },
                    m_cur,
                    u_c_vec,
                )
            })
            .collect::<Vec<_>>()
    };
    let c_tparams = draw_tree_params(&mut tr, &fl.w0_c_levels);
    let ygz_tparams = draw_tree_params(&mut tr, &fl.w0_ygz_levels);
    let z_tparams = if use_b4 {
        draw_tree_params(&mut tr, &fl.w0_z_levels)
    } else {
        Vec::new()
    };
    let weights = b4
        .as_ref()
        .map(|shape| spliff_verify::b4_folded::Weights::draw(&mut tr, shape.rings()));
    let gamma_0 = tr.draw_e4(b"folded/w0-batch");

    // Precompute linear port weights & RHS per table.
    let mut lin_wire_w = Vec::with_capacity(s.tables.len());
    let mut lin_rhs = Vec::with_capacity(s.tables.len());
    let mut pub_off = 0usize;
    for (t, spec) in s.tables.iter().enumerate() {
        let (ww, trhs) = linear_port_table(
            spec,
            &l,
            t,
            pub_off,
            statement,
            &alpha,
            &r_lin_p[t],
            gamma_lin,
            &beta_lin,
        );
        lin_wire_w.push(ww);
        lin_rhs.push(trhs);
        pub_off += l.n[t] * spec.public_ties as usize;
    }

    // Compute exact `target_0` and build `ops: Vec<RingOp>` for streaming 6-round coeff collapse!
    let mut target_0 = E4::ZERO;
    let mut g_pow = E4::ONE;
    let mut ops: Vec<RingOp> = Vec::new();
    let z0_off = fl.w0_z_levels[0].0.offset;
    let c0_off = fl.w0_c_levels[0].0.offset;
    let y0_off = fl.w0_ygz_levels[0].0.offset;

    let eq_gv = eq_e4(r_gv);
    let eq_gp = eq_e4(r_gp);

    // Eq 0 & Eq 1: Gram `val_f` (`lambda`) and `val_g` (`mu`) on `X_Z`:
    {
        let g_f = g_pow;
        target_0 = target_0.add(g_f.mul(val_f));
        g_pow = g_pow.mul(gamma_0);
        let g_g = g_pow;
        target_0 = target_0.add(g_g.mul(val_g));
        g_pow = g_pow.mul(gamma_0);

        let tau_comb: [E4; TAU] = core::array::from_fn(|j| g_f.mul(lambda[j]).add(g_g.mul(mu[j])));
        for (t, spec) in s.tables.iter().enumerate() {
            let wt = spliff_verify::pcs::eq_bits_e4(r_gt, t);
            let panel_w: Vec<E4> = (0..fl.p_cnt[t]).map(|p| wt.mul(eq_gp[p])).collect();
            let wire_w = transpose_v_spec(spec, fl.has_partial[t], &eq_gv[..fl.v_cnt[t]]);
            ops.push(RingOp::TensorZ {
                t,
                pack: 1,
                panel_w,
                wire_w,
                tau_w: tau_comb,
                scale: E4::ONE,
            });
        }
    }

    // Eq 2: Gram start on `G` inside `X_YGZ` (+ Eq 2b Off-Diagonal Gram chain when enabled)
    {
        target_0 = target_0.add(g_pow.mul(v_gram_start.sub(g_w_sum.scale(G_OFFSET))));
        let mut g_base = vec![[E4::ZERO; PM60_D]; fl.g_stride_rings];
        for (idx, &gw) in g_weights.iter().enumerate() {
            g_base[idx / PM60_D][idx % PM60_D] = g_pow.mul(gw);
        }
        g_pow = g_pow.mul(gamma_0);
        if fl.uniform_chain >= 2 {
            // Eq 2b (Off-Diagonal Gram chain): weights sum to 0, so `G_OFFSET` cancels identically
            // and honest target_0 contribution is 0 (`0` extra proof bytes, `0` sumcheck rounds).
            let g_off = g_pow;
            let l_chain = fl.uniform_chain;
            let two = E4::from_scalar(2);
            let neg_two = E4::from_scalar(P60 - 2);
            for a in 0..l_chain {
                let diag_idx = a * (a + 1) / 2 + a;
                let w = if a == 0 || a + 1 == l_chain {
                    E4::ONE
                } else {
                    two
                };
                let dst = &mut g_base[diag_idx / PM60_D][diag_idx % PM60_D];
                *dst = dst.add(g_off.mul(w));
                if a + 1 < l_chain {
                    let off_idx = (a + 1) * (a + 2) / 2 + a;
                    let dst_off = &mut g_base[off_idx / PM60_D][off_idx % PM60_D];
                    *dst_off = dst_off.add(g_off.mul(neg_two));
                }
            }
            g_pow = g_pow.mul(gamma_0);
        }
        let mut g_blocks = Vec::with_capacity(G_DIGITS);
        for d in 0..G_DIGITS {
            g_blocks.push((d * fl.g_stride_rings, E4::from_scalar(G_POWERS[d])));
        }
        ops.push(RingOp::MatrixBlocks {
            seg_off: y0_off + fl.g_seg.offset,
            cols: fl.g_stride_rings,
            blocks: g_blocks,
            base: g_base,
        });
    }

    // Eq 3..3+T: `(V8)` linear ports on `X_Z`
    for t in 0..s.tables.len() {
        target_0 = target_0.add(g_pow.mul(lin_rhs[t]));
        let eq_lp = eq_e4(&r_lin_p[t]);
        ops.push(RingOp::TensorZ {
            t,
            pack: 1,
            panel_w: eq_lp[..fl.p_cnt[t]].to_vec(),
            wire_w: lin_wire_w[t].clone(),
            tau_w: beta_lin,
            scale: g_pow,
        });
        g_pow = g_pow.mul(gamma_0);
    }

    // Eq (V4): `A_s1 Z - C Alpha = offset_C` per table
    let alpha_bc: Vec<E4> = alpha
        .iter()
        .map(|row| {
            let mut acc = E4::ZERO;
            for j in 0..TAU {
                if row[j] != 0 {
                    acc = acc.add(beta_c[j].scale(signed60(i128::from(row[j]))));
                }
            }
            acc
        })
        .collect();
    let sum_eta_c = eta_c.iter().fold(E4::ZERO, |a, &b| a.add(b));
    let sum_u_c = u_c_vec.iter().fold(E4::ZERO, |a, &b| a.add(b));
    let sum_alpha_bc = alpha_bc.iter().fold(E4::ZERO, |a, &b| a.add(b));
    // The stage-1 and tree checks share the same coefficient challenge.
    let adj = crate::pcs::LayerAdjoint::new(&u_c_vec);
    if let (Some(shape), Some(weights), Some(check)) = (&b4, &weights, &lookup) {
        target_0 = target_0.add(g_pow.mul(check.target));
        b4_folded::linear_ops(
            &mut ops,
            shape,
            &fl,
            check,
            weights,
            &eq_e4(&r_c_p[0]),
            &alpha_bc,
            &beta_c,
            &u_c_vec,
            g_pow,
            gamma_0,
        );
        g_pow = g_pow.mul(gamma_0).mul(gamma_0);
    } else {
        let base_s1 = adj.key_columns(pcs_key, S1_BLOCK, &eta_c);
        for t in 0..s.tables.len() {
            let eq_cp = eq_e4(&r_c_p[t]);
            let eq_csb = eq_e4(&r_c_sb[t]);
            let sp = eq_cp[..fl.c_panels(t)]
                .iter()
                .fold(E4::ZERO, |a, &b| a.add(b));
            let ssb = eq_csb[..fl.sb_cnt[t]]
                .iter()
                .fold(E4::ZERO, |a, &b| a.add(b));
            let off_c = sp
                .mul(ssb)
                .mul(sum_alpha_bc)
                .mul(sum_eta_c)
                .mul(sum_u_c)
                .scale(DIGIT_OFFSET);
            target_0 = target_0.add(g_pow.mul(off_c));

            // A uses a separate key interval for each packed panel.
            // Move its sub-block weight into the wire basis so both Z
            // digits can be contracted together like the other Z forms.
            let pack = fl.c_pack[t];
            let wpr = fl.w_pad_rings[t];
            let mut wire_w = vec![E4::ZERO; pack * wpr * PM60_D];
            for lane in 0..pack {
                for w in 0..fl.w_rings[t] {
                    let key = lane * fl.w_rings[t] + w % S1_BLOCK;
                    let start = (lane * wpr + w) * PM60_D;
                    let block = eq_csb[w / S1_BLOCK];
                    for (dst, &v) in wire_w[start..].iter_mut().zip(&base_s1[key]) {
                        *dst = v.mul(block);
                    }
                }
            }
            ops.push(RingOp::TensorZ {
                t,
                pack,
                panel_w: (0..fl.p_cnt[t]).map(|p| eq_cp[p / pack]).collect(),
                wire_w,
                tau_w: beta_c,
                scale: g_pow,
            });

            // RHS on `X_C` (negative sign!):
            let c_plane_stride = fl.c_stride(t);
            // All k columns share one panel weight. Keep the column
            // factors in the basis instead of expanding every ring.
            let mut blocks = Vec::with_capacity(S1_GAMMA * fl.c_panels(t) * fl.sb_cnt[t]);
            for k in 0..S1_RANK {
                let ek = E4::ZERO.sub(g_pow.mul(eta_c[k]));
                for d in 0..PCS_DIGITS {
                    let sd = ek.scale(DIGIT_POWERS[d]);
                    let pl_off = (4 * k + d) * c_plane_stride;
                    for p in 0..fl.c_panels(t) {
                        let wp = sd.mul(eq_cp[p]);
                        for sb in 0..fl.sb_cnt[t] {
                            let ws = wp.mul(eq_csb[sb]);
                            let base_idx = pl_off + (p * fl.sb_pad[t] + sb) * fl.k;
                            blocks.push((base_idx, ws));
                        }
                    }
                }
            }
            ops.push(RingOp::MatrixBlocks {
                seg_off: c0_off + fl.c_segs[t].offset,
                cols: fl.k,
                blocks,
                base: alpha_bc.iter().map(|a| u_c_vec.map(|v| a.mul(v))).collect(),
            });
            g_pow = g_pow.mul(gamma_0);
        }
    }
    // Eq (V5): `J Z - Y Alpha = 0`. All tables share one tensor
    // contraction and a single set of column weights.
    let j_weights = beta_j.map(|w| w.mul(g_pow));
    {
        // RHS on `Y` inside `X_YGZ` (negative!):
        let mut y_base = vec![[E4::ZERO; PM60_D]; BIN1_R / PM60_D];
        for ki in 0..BIN1_R {
            y_base[ki / PM60_D][ki % PM60_D] = E4::ZERO.sub(g_pow.mul(eta_j[ki]));
        }
        let mut y_blocks = Vec::with_capacity(2 * fl.k);
        for d in 0..2 {
            let sd = if d == 0 {
                E4::ONE
            } else {
                E4::from_scalar(Y_BASE)
            };
            for a in 0..fl.k {
                let mut ab = E4::ZERO;
                for j in 0..TAU {
                    if alpha[a][j] != 0 {
                        ab = ab.add(beta_j[j].scale(signed60(i128::from(alpha[a][j]))));
                    }
                }
                y_blocks.push((d * fl.y_stride_rings + a * (BIN1_R / PM60_D), sd.mul(ab)));
            }
        }
        ops.push(RingOp::MatrixBlocks {
            seg_off: y0_off + fl.y_seg.offset,
            cols: BIN1_R / PM60_D,
            blocks: y_blocks,
            base: y_base,
        });
        g_pow = g_pow.mul(gamma_0);
    }

    // Eq (V8-pad): padded wires & padded panels are 0 in `X_Z` (contributes 0 to honest `W_0`!)
    {
        for (t, spec) in s.tables.iter().enumerate() {
            let nw = spec.num_wires as usize;
            let w_pad = fl.w_pad_rings[t] * PM60_D;
            let eq_lp = eq_e4(&r_lin_p[t]);
            if nw < w_pad {
                let mut pad_ww = vec![E4::ZERO; w_pad];
                let mut gwp = E4::ONE;
                for w in nw..w_pad {
                    pad_ww[w] = gwp;
                    gwp = gwp.mul(gamma_pad);
                }
                ops.push(RingOp::TensorZ {
                    t,
                    pack: 1,
                    panel_w: eq_lp[..fl.p_cnt[t]].to_vec(),
                    wire_w: pad_ww,
                    tau_w: beta_lin,
                    scale: g_pow,
                });
            }
            if fl.p_cnt[t] < fl.p_pad[t] {
                let mut all_ww = vec![E4::ZERO; w_pad];
                let mut gwp = E4::ONE;
                for w in 0..w_pad {
                    all_ww[w] = gwp;
                    gwp = gwp.mul(gamma_pad);
                }
                let mut dead_pw = vec![E4::ZERO; fl.p_pad[t]];
                for p in fl.p_cnt[t]..fl.p_pad[t] {
                    dead_pw[p] = eq_lp[p];
                }
                ops.push(RingOp::TensorZ {
                    t,
                    pack: 1,
                    panel_w: dead_pw,
                    wire_w: all_ww,
                    tau_w: beta_lin,
                    scale: g_pow,
                });
            }
        }
        g_pow = g_pow.mul(gamma_0);
    }

    // Eq (Links): if non_linear
    if let Some(op) = link_op {
        let rhs_link = link_target(&alpha, &beta_link, &op.z);
        target_0 = target_0.add(g_pow.mul(rhs_link));

        // Each table contributes one outer product of panel, wire and fold weights.
        for (t, wire_w) in op.weights.into_iter().enumerate() {
            let mut panel_w = eq_e4(&op.r[fl.log_k..protocol::row_log(&l, t)]);
            panel_w.truncate(fl.p_cnt[t]);
            ops.push(RingOp::TensorZ {
                t,
                pack: 1,
                panel_w,
                wire_w,
                tau_w: beta_link,
                scale: g_pow,
            });
        }
        g_pow = g_pow.mul(gamma_0);
    }

    // Tree consistency equations for `X_C`, `X_YGZ`, `X_Z` inside `W_0`:
    for (lvls, params, root, ulo_seg) in [
        (&fl.w0_c_levels, &c_tparams, &tree_c.root, fl.w0_c_ulo),
        (
            &fl.w0_ygz_levels,
            &ygz_tparams,
            &tree_ygz.root,
            fl.w0_ygz_ulo,
        ),
        (&fl.w0_z_levels, &z_tparams, &tree_z.root, fl.w0_z_ulo),
    ] {
        for (d, tp) in params.iter().enumerate() {
            let (seg_cur, len, rb, mp) = lvls[d];
            let seg_next = lvls.get(d + 1).map(|x| x.0);
            let cols = if seg_next.is_none() { len } else { rb };
            let eq_rb = eq_e4(&tp.r_b);
            let base = adj.key_columns(pcs_key, cols, &tp.eta);
            let stride = cols.next_power_of_two();
            let blocks: Vec<(usize, E4)> = (0..tp.m_cur)
                .map(|j| (j * stride, g_pow.mul(eq_rb[j])))
                .collect();
            ops.push(RingOp::MatrixBlocks {
                seg_off: seg_cur.offset,
                cols,
                blocks,
                base,
            });
            if let Some(sn) = seg_next {
                let mut entries = Vec::with_capacity(PCS_RANK * PCS_DIGITS * tp.m_cur);
                for k in 0..PCS_RANK {
                    let ek = E4::ZERO.sub(g_pow.mul(tp.eta[k]));
                    for dig in 0..PCS_DIGITS {
                        let sd = ek.scale(DIGIT_POWERS[dig]);
                        let pl_off = sn.offset + (4 * k + dig) * mp;
                        for j in 0..tp.m_cur {
                            entries.push((pl_off + j, sd.mul(eq_rb[j])));
                        }
                    }
                }
                ops.push(RingOp::Sparse { entries, b: tp.u });
                target_0 = target_0.add(g_pow.mul(tp.rhs_const(None)));
            } else {
                let mut entries = Vec::with_capacity(PCS_ULO_RINGS);
                for k in 0..PCS_RANK {
                    let ek = E4::ZERO.sub(g_pow.mul(tp.eta[k]));
                    entries.push((ulo_seg.offset + 2 * k, ek));
                    entries.push((ulo_seg.offset + 2 * k + 1, ek.scale(W_POWERS[1])));
                }
                ops.push(RingOp::Sparse { entries, b: tp.u });
                target_0 = target_0.add(g_pow.mul(tp.rhs_const(Some(root))));
            }
            g_pow = g_pow.mul(gamma_0);
        }
    }

    // Each linear operation supplies coefficient pairs for the first
    // six rounds and a small description of its remaining ring weights.
    let s_pad = fl.w0_total.next_power_of_two();
    let chunk_size = crate::pcs::RING_CHUNK;
    let n_chunks = fl.w0_total.div_ceil(chunk_size);
    let mut sparse_by_chunk = vec![Vec::new(); n_chunks];
    let mut mat_by_chunk = crate::pcs::RingBlocks::new(fl.w0_total);
    let mut tensors: Vec<Vec<_>> = (0..s.tables.len()).map(|_| Vec::new()).collect();
    let mut z_columns = vec![vec![j_weights]; s.tables.len()];
    let mut terms: Vec<CoeffRow> = Vec::new();

    for op in ops {
        let offset = terms.len();
        match op {
            RingOp::Sparse { entries, b } => {
                let sums = entries
                    .par_chunks(chunk_size)
                    .map(|v| weighted_rings(v.iter().copied(), &get_w0))
                    .reduce(
                        || [E4::ZERO; PM60_D],
                        |a, b| core::array::from_fn(|i| a[i].add(b[i])),
                    );
                terms.push(core::array::from_fn(|i| [b[i], sums[i]]));
                for (ring, w) in entries {
                    if ring < fl.w0_total && w != E4::ZERO {
                        sparse_by_chunk[ring / chunk_size].push((ring, offset, w));
                    }
                }
            }
            RingOp::MatrixBlocks {
                seg_off,
                cols,
                blocks,
                base,
            } => {
                terms.par_extend((0..cols).into_par_iter().map(|rho| {
                    let entries = blocks.iter().map(|&(i, w)| (seg_off + i + rho, w));
                    let sums = weighted_rings(entries, &get_w0);
                    core::array::from_fn(|i| [base[rho][i], sums[i]])
                }));
                for (rel, weight) in blocks {
                    mat_by_chunk.push(seg_off + rel, cols, offset, weight);
                }
            }
            RingOp::TensorZ {
                t,
                pack,
                panel_w,
                mut wire_w,
                tau_w,
                scale,
            } => {
                let wpr = fl.w_pad_rings[t];
                let nw = s.tables[t].num_wires as usize;
                wire_w.resize(pack * wpr * PM60_D, E4::ZERO);
                let panel: Vec<_> = panel_w.iter().map(|&w| scale.mul(w)).collect();
                let digits: Vec<_> = panel
                    .iter()
                    .map(|&w| tau_w.map(|x| Weight::new(w.mul(x))))
                    .collect();
                terms.par_extend((0..pack * wpr).into_par_iter().map(|i| {
                    let first = i % wpr * PM60_D;
                    let mut row: CoeffRow =
                        core::array::from_fn(|c| [wire_w[i * PM60_D + c], E4::ZERO]);
                    if first < nw && row.iter().any(|x| x[0] != E4::ZERO) {
                        // The two planes with weights 1 and Z_BASE recover Z.
                        // Bound each partial sum even for very tall tables.
                        const PANELS: usize = (1 << 16) / TAU;
                        let lane = i / wpr;
                        for start in (lane..fl.p_cnt[t]).step_by(pack * PANELS) {
                            let mut sums = [[0i64; 8]; PM60_D];
                            let end = fl.p_cnt[t].min(start + pack * PANELS);
                            for p in (start..end).step_by(pack) {
                                if panel_w[p] == E4::ZERO {
                                    continue;
                                }
                                let z = &z_tables[t][p * nw + first..(p + 1) * nw];
                                for (acc, v) in sums.iter_mut().zip(z) {
                                    for (&d, &w) in v.iter().zip(&digits[p]) {
                                        w.add(acc, i32::from(d));
                                    }
                                }
                            }
                            for (pair, sum) in row.iter_mut().zip(sums) {
                                pair[1] = pair[1].add(Weight::finish(sum));
                            }
                        }
                    }
                    row
                }));
                // The public port and its padding checks share beta_lin.
                let column = z_columns[t]
                    .iter()
                    .position(|v| v == &tau_w)
                    .unwrap_or_else(|| {
                        z_columns[t].push(tau_w);
                        z_columns[t].len() - 1
                    });
                tensors[t].push(z_window::Basis {
                    pack,
                    panel,
                    column,
                    term: offset,
                });
            }
        }
    }
    let projection = Projection::new(&j_mat, &eta_j);
    let mut j_terms = projection.coefficients(&fl, z_tables, &j_weights);
    drop(pm_rows);
    let mut w0_claim = target_0;
    let mut r_0 = Vec::with_capacity(6 + s_pad.ilog2() as usize);
    let mut bind_round = |grid: ProductGrid, r_0: &mut Vec<E4>| -> Result<E4, ProveError> {
        let [zero, two] = grid.message(w0_claim).ok_or(ProveError::Sumcheck)?;
        sink.push_e4(zero);
        sink.push_e4(two);
        tr.absorb_e4(&zero);
        tr.absorb_e4(&two);
        let x = tr.draw_e4(b"folded/w0-sc");
        w0_claim = e4_sc_next(w0_claim, zero, two, x);
        r_0.push(x);
        Ok(x)
    };
    for round in 0..6 {
        let n = PM60_D >> round;
        let grid = terms
            .par_iter()
            .chain(j_terms.par_iter())
            .map(|v| prefix_grid(&v[..n]))
            .reduce(ProductGrid::default, ProductGrid::add);
        let x = bind_round(grid, &mut r_0)?;
        terms
            .par_iter_mut()
            .chain(j_terms.par_iter_mut())
            .for_each(|v| bind_pairs(&mut v[..n], x));
    }
    let left: Vec<_> = terms.into_iter().map(|v| v[0][0]).collect();
    let eq0_c: [E4; PM60_D] = eq_e4(&r_0).try_into().unwrap();
    let projected = match pending_w0 {
        Some(gpu) => gpu.contract(&eq0_c)?,
        None => W0Projection::default(),
    };
    if (!projected.c.is_empty() && projected.c.len() != fl.c_total)
        || (!projected.z.is_empty() && projected.z.len() != fl.z_total)
    {
        return Err(ProveError::Layout);
    }
    let j_cur = projection.complete(&fl, j_terms);
    let eq_digits = eq0_c.map(Weight::new);
    // A full aligned Z plane can be summed over columns and digits
    // until the low ring bits have been bound. B4 has additional
    // equations on these rings and uses the ordinary scatter.
    let z_table = |t: usize| z_window::ZTable {
        digits: &z_planes[t],
        projected: (!projected.z.is_empty()).then(|| {
            let seg = fl.z_segs[t];
            &projected.z[seg.offset..seg.offset + seg.len]
        }),
        wpr: fl.w_pad_rings[t],
        basis: &tensors[t],
        weights: &z_columns[t],
    };
    let mut compact = vec![None; n_chunks];
    // Aligned tree levels leave whole zero chunks between segments.
    // These remain zero until the chunk index itself is challenged.
    let mut occupied = vec![false; n_chunks];
    let mut cover = |start: usize, len: usize| {
        if len != 0 {
            occupied[start / chunk_size..(start + len).div_ceil(chunk_size)].fill(true);
        }
    };
    for (levels, ulo) in [
        (&fl.w0_c_levels, fl.w0_c_ulo),
        (&fl.w0_ygz_levels, fl.w0_ygz_ulo),
        (&fl.w0_z_levels, fl.w0_z_ulo),
    ] {
        cover(ulo.offset, ulo.len);
        for &(seg, len, _, _) in levels {
            cover(seg.offset, len);
        }
    }
    let mut active = fl.w0_total;
    for (ci, used) in occupied.iter_mut().enumerate() {
        *used |= !sparse_by_chunk[ci].is_empty() || !mat_by_chunk.is_empty(ci);
        if !*used {
            active -= chunk_size.min(fl.w0_total - ci * chunk_size);
        }
    }
    if !use_b4 {
        for (t, table) in j_cur.iter().enumerate() {
            let stride = table.len();
            if stride >= chunk_size {
                let start = z0_off + fl.z_segs[t].offset;
                debug_assert_eq!(start % chunk_size, 0);
                let first = start / chunk_size;
                let len = 2 * TAU * stride / chunk_size;
                compact[first..first + len].fill(Some(t));
                active -= (2 * TAU - z_columns[t].len()) * stride;
            }
        }
    }
    let chunk = |ci: usize| {
        if !occupied[ci] {
            return Vec::new();
        }
        if let Some(t) = compact[ci] {
            let first = ci * chunk_size - (z0_off + fl.z_segs[t].offset);
            return if first < j_cur[t].len() {
                z_table(t).pairs(first, &j_cur[t], &left, &eq_digits)
            } else {
                Vec::new()
            };
        }
        let start = ci * chunk_size;
        let end = (start + chunk_size).min(fl.w0_total);
        let mut values = vec![[E4::ZERO; 2]; end - start];
        for &(i, term, w) in &sparse_by_chunk[ci] {
            let dst = &mut values[i - start][0];
            *dst = dst.add(w.mul(left[term]));
        }
        mat_by_chunk.scatter(ci, &left, |i, v| values[i][0] = values[i][0].add(v));
        // The J and wire bases all repeat across the digit planes.
        // Use the same combined scalar for both, scaling the high digit
        // once after summing the contributions for a panel.
        for (t, table) in j_cur.iter().enumerate() {
            let seg = z0_off + fl.z_segs[t].offset;
            let stride = table.len();
            let wpr = fl.w_pad_rings[t];
            let mut i = start.max(seg);
            let stop = end.min(seg + z_digits * TAU * stride);
            while i < stop {
                let plane = (i - seg) / stride;
                let p = (i - seg) % stride / wpr;
                let w = (i - seg) % wpr;
                let n = (wpr - w).min(stop - i);
                let col = plane / z_digits;
                let dst = &mut values[i - start..][..n];
                for (pair, &v) in dst.iter_mut().zip(&table[p * wpr + w..]) {
                    pair[0] = pair[0].add(j_weights[col].mul(v));
                }
                for basis in &tensors[t] {
                    if let Some(&panel) = basis.panel.get(p) {
                        let weight = panel.mul(z_columns[t][basis.column][col]);
                        let base = basis.term + (p % basis.pack) * wpr + w;
                        for (pair, &v) in dst.iter_mut().zip(&left[base..]) {
                            pair[0] = pair[0].add(weight.mul(v));
                        }
                    }
                }
                if plane % z_digits == 1 {
                    for pair in dst {
                        pair[0] = pair[0].scale(Z_BASE);
                    }
                }
                i += n;
            }
        }
        for (i, pair) in values.iter_mut().enumerate() {
            let index = start + i;
            if let Some(&value) = projected
                .c
                .get(index.wrapping_sub(c0_off))
                .or_else(|| projected.z.get(index.wrapping_sub(z0_off)))
            {
                pair[1] = value;
                continue;
            }
            let poly = get_w0(index);
            let mut acc = [0; 8];
            for (v, &e) in poly.into_iter().zip(&eq_digits) {
                e.add(&mut acc, v);
            }
            pair[1] = Weight::finish(acc);
        }
        values
    };
    let mut early = Vec::new();
    while active.div_ceil(1 << early.len()) > 1 << 27 {
        let grid = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let mut v = chunk(ci);
                for &x in &early {
                    bind_prefix(&mut v, x);
                }
                prefix_grid(&v)
            })
            .reduce(ProductGrid::default, ProductGrid::add);
        early.push(bind_round(grid, &mut r_0)?);
    }
    let mut chunks: Vec<_> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let mut v = chunk(ci);
            for &x in &early {
                bind_prefix(&mut v, x);
            }
            if !early.is_empty() {
                v.shrink_to_fit();
            }
            v
        })
        .collect();
    drop((sparse_by_chunk, mat_by_chunk, j_cur));
    let local = s_pad.min(chunk_size).ilog2() as usize;
    for _ in early.len()..local {
        let grid = chunks
            .par_iter()
            .map(|v| prefix_grid(v))
            .reduce(ProductGrid::default, ProductGrid::add);
        let x = bind_round(grid, &mut r_0)?;
        chunks.par_iter_mut().for_each(|v| bind_prefix(v, x));
    }
    let mut top: Vec<_> = chunks
        .iter()
        .map(|v| v.first().copied().unwrap_or_default())
        .collect();
    if compact.iter().any(Option::is_some) {
        let eq_ring = eq_e4(&r_0[6..]);
        let eq: Vec<_> = if projected.z.is_empty() {
            eq_ring
                .par_iter()
                .map(|&x| eq0_c.map(|c| Weight::new(x.mul(c))))
                .collect()
        } else {
            Vec::new()
        };
        for (t, &wr) in fl.w_pad_rings.iter().enumerate() {
            let n = wr * fl.p_pad[t] / chunk_size;
            if n == 0 {
                continue;
            }
            let start = (z0_off + fl.z_segs[t].offset) / chunk_size;
            let table = z_table(t);
            let restored: Vec<_> = (0..n)
                .into_par_iter()
                .map(|i| table.restore(i * chunk_size, &chunks[start + i], &eq_ring, &eq))
                .collect();
            for (i, planes) in restored.into_iter().enumerate() {
                for (d, value) in planes.into_iter().enumerate() {
                    top[start + d * n + i] = value;
                }
            }
        }
    }
    drop((chunks, projected));
    for _ in local..s_pad.ilog2() as usize {
        let x = bind_round(prefix_grid(&top), &mut r_0)?;
        bind_prefix(&mut top, x);
    }
    let [l_0, val_0] = top[0];
    if l_0.mul(val_0) != w0_claim {
        return Err(ProveError::Sumcheck);
    }
    sink.push_e4(val_0);
    tr.absorb_e4(&val_0);

    mark("linear_sumcheck");
    // 9. Run recursive PCS layers from `W_0` down to `W_leaf` (`<= PCS_LEAF_MAX` rings)!
    let source: Option<(usize, &crate::pcs::RingReader<'_>)> =
        matches!(w0, layers::Committed::Tree(_)).then_some((fl.w0_total, &get_w0));
    let opening = layers::prove(
        pcs_key,
        &mut tr,
        &mut extra_roots,
        &mut sink,
        w0,
        source,
        fl.fold_extra(),
        r_0,
        val_0,
        privacy,
    )?;
    let (leaf_rings_data, u_leaf_lo) = (opening.x, opening.low);
    let (u_leaf, r_leaf, val_leaf) = (opening.leaf.root, opening.leaf.point, opening.leaf.value);
    let s_leaf = leaf_rings_data.len();
    debug_assert_eq!(s_leaf, leaf_rings);
    debug_assert_eq!(eval_rings_e4(&leaf_rings_data, &r_leaf), val_leaf);

    mark("layers");
    // 10. Bind Stage-1/PCS transcript anchor into the terminal opening and emit 3-tie-ring Whiteout/SHUTTLE/StatLhlZk!
    let folded_anchor = tr.squeeze_digest(b"folded/terminal-bind");
    let mut rng = crate::entropy()?;
    let sumcheck_rounds = sink.finish();

    let mut proof = SpliffProof {
        vk_digest: vk.vk_digest,
        statement_digest,
        columns,
        profile,
        tables,
        root_commitment: Vec::new(),
        sumcheck_rounds,
        cascade_commitments: Vec::new(),
        linear_tie_rings: [[0; PM60_D]; TIES],
        schnorr_digest: [0; 32],
        rice_response: Vec::new(),
    };

    // The leaf and the low root digits form a single contiguous witness.
    let mut x_flat: Vec<i64> = leaf_rings_data
        .iter()
        .chain(&u_leaf_lo)
        .flatten()
        .copied()
        .map(i64::from)
        .collect();
    let cm = terminal::commit(&vk.terminal_key_slots, &mut x_flat, profile, 0, &mut rng)
        .ok_or(ProveError::Response)?;
    proof.root_commitment = cm.root;
    proof.cascade_commitments = extra_roots;
    let mut term_tr = spliff_verify::terminal::begin(&proof);
    term_tr.absorb_bytes(b"folded-anchor", &folded_anchor);
    let (rows, rhs) = build_leaf_terminal_rows(
        pcs_key,
        &proof,
        &mut term_tr,
        s_leaf,
        &u_leaf,
        &r_leaf,
        val_leaf,
    )
    .ok_or(ProveError::Sumcheck)?;
    terminal::open(
        &vk.terminal_key_slots,
        &mut proof,
        term_tr,
        &rows,
        rhs,
        &x_flat,
        cm.exact,
        rng,
    )
    .ok_or(ProveError::Response)?;
    Ok(proof.to_bytes())
}

#[cfg(test)]
mod packed_tests;
#[cfg(test)]
mod privacy_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_round_matches_literal_mixed_degrees() {
        let mut tr = Transcript::new(&[8; 32], &[3; 32]);
        let cols: Vec<_> = (0..17)
            .map(|c| {
                let mut v = Vec::new();
                for h in 0..20 {
                    let a = if h == 19 {
                        E4::ZERO
                    } else {
                        tr.draw_e4(b"a")
                    };
                    v.push(a);
                    v.push(if c < h && h != 19 {
                        tr.draw_e4(b"b")
                    } else {
                        a
                    });
                }
                LinkColumn::Dense(v)
            })
            .collect();
        for count in [2, cols.len()] {
            let term = LinkPoly {
                coeff: tr.draw_e4(b"mix"),
                cols: (0..count).collect(),
            };
            let grid = term.round(19, &cols);
            for (i, &y) in grid.iter().enumerate() {
                let want = (0..20).fold(E4::ZERO, |sum, h| {
                    sum.add(cols[..count].iter().fold(term.coeff, |prod, c| {
                        let a = c.at(2 * h);
                        prod.mul(a.add(c.at(2 * h + 1).sub(a).scale(i as u64)))
                    }))
                });
                assert_eq!(y, want);
            }
        }
    }

    #[test]
    fn gram_u64_roundtrip() {
        for v in [
            0,
            u32::MAX as u64,
            1 << 32,
            5_000_000_000,
            1 << 45,
            P60 / 2 - 1,
        ] {
            let digits = decomp_g_u64(v).unwrap();
            let radix = G_POWERS[1];
            assert_eq!(radix.pow(digits.len() as u32), 1 << 60);
            let half = (radix / 2) as i32;
            let mut sum = i128::from(G_OFFSET);
            for (d, power) in digits.into_iter().zip(G_POWERS) {
                assert!((-half..half).contains(&d));
                sum += i128::from(d) * i128::from(power);
            }
            assert_eq!(sum, i128::from(v));
        }
        assert!(decomp_g_u64(P60 / 2).is_none());
        assert!(decomp_g_u64(u64::MAX).is_none());
    }

    #[test]
    fn projection_matches_scalar_across_32_bit_boundary() {
        let mut tr = Transcript::new(&[7; 32], &[9; 32]);
        for log in [6, 17, 18, 31, 32, 33, 36, crate::stage1::MAX_LOG_J] {
            let j = TensorBin1::new(&mut tr, log).unwrap();
            let eta = core::array::from_fn(|_| tr.draw_e4(b"eta"));
            let projection = Projection::new(&j, &eta);
            for base in [0, ((1u64 << log) / 2) & !63, (1u64 << log) - 64] {
                let ring = projection.ring(base);
                for (c, &actual) in ring.iter().enumerate() {
                    let expected = eta.iter().enumerate().fold(E4::ZERO, |acc, (r, &e)| {
                        acc.add(e.scale(signed60(j_entry(&j, r, base + c as u64).into())))
                    });
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn ragged_gram_preserves_zero_suffix() {
        let mut v: Vec<_> = (1..=5)
            .map(|n| [E4::from_scalar(n), E4::from_scalar(n + 5)])
            .collect();
        let mut padded = v.clone();
        padded.resize(16, [E4::ZERO; 2]);
        for n in 3..7 {
            assert_eq!(prefix_grid(&v), prefix_grid(&padded));
            bind_prefix(&mut v, E4::from_scalar(n));
            bind_prefix(&mut padded, E4::from_scalar(n));
        }
        assert_eq!(v, padded);
    }

    #[test]
    fn m4r_binary_commit_matches_inner60() {
        let key = spliff_verify::pcs::PcsKey::expand(&[77u8; 32]);
        let cols = 19usize;
        let rows = 5usize;
        let mut a_coeff = Vec::with_capacity(cols);
        for c in 0..cols {
            let mut p = key.inner[3 * PCS_BLOCK + c];
            transform_ring60(&mut p, true);
            a_coeff.push(p);
        }
        let words: Vec<u64> = (0..rows * cols)
            .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0x55aa_ff00_1234_5678)
            .collect();
        let got = m4r_commit_tile(&a_coeff, &words, cols, 0, cols, rows);
        for r in 0..rows {
            let slots: Vec<Ring60> = (0..cols)
                .map(|c| {
                    let w = words[r * cols + c];
                    let mut p = core::array::from_fn(|b| (w >> b) & 1);
                    transform_ring60(&mut p, false);
                    p
                })
                .collect();
            let mut exp = inner60(&key.inner[3 * PCS_BLOCK..3 * PCS_BLOCK + cols], &slots);
            transform_ring60(&mut exp, true);
            assert_eq!(got[r], exp, "M4R mismatch on row {r}");
        }
    }

    #[test]
    fn offdiag_gram_chain_algebraic_cheating_prover_discrepancy() {
        use spliff_core::{srel::SparseRow, BitSliceOp::*, TableSpec};
        struct LocalStream(Option<u64>);
        impl TableInputStream for LocalStream {
            fn total_rows(&self) -> u64 {
                16
            }
            fn fill_batch(&self, start: u64, count: usize, pub_out: &mut [u32], h: &mut [u32]) {
                for i in 0..count {
                    let row = start + i as u64;
                    pub_out[i] = 1;
                    let hint = if self.0 == Some(row) { 0u32 } else { 1u32 };
                    h[i / 32] |= hint << (i % 32);
                }
            }
        }
        let s = SrelBundle {
            name: "offdiag_unit".into(),
            tables: vec![TableSpec {
                name: "t".into(),
                num_wires: 5,
                public_ties: 1,
                num_hints: 1,
                onehot_chunks: vec![],
                constraints: vec![SparseRow::product(vec![(4, 1)], 2, 3)],
                forward_schedule: vec![
                    Hint {
                        dst: 3,
                        hint_idx: 0,
                    },
                    And { dst: 4, a: 2, b: 3 },
                ],
            }],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        }
        .with_uniform_columns();
        let stmt = vec![0xffu8; 2];
        let l = Layout::new(&s, vec![16], &stmt).unwrap();
        let fl = FoldedLayout::new(&s, &l).unwrap();
        assert_eq!(fl.uniform_chain, 16);

        let eval_chain_on_packed_g = |g_vals: &[u64]| -> E4 {
            let mut x_g = vec![[0i32; PM60_D]; G_DIGITS * fl.g_stride_rings];
            for (idx, &gv) in g_vals.iter().enumerate() {
                let ds = decomp_g_u64(gv).unwrap();
                for d in 0..G_DIGITS {
                    x_g[d * fl.g_stride_rings + idx / PM60_D][idx % PM60_D] = ds[d];
                }
            }
            let two = E4::from_scalar(2);
            let neg_two = E4::from_scalar(P60 - 2);
            let mut acc = E4::ZERO;
            let mut add_term = |idx: usize, w: E4| {
                let mut val = E4::ZERO;
                for d in 0..G_DIGITS {
                    let digit = x_g[d * fl.g_stride_rings + idx / PM60_D][idx % PM60_D];
                    val = val.add(
                        E4::from_scalar(signed60(i128::from(digit))).scale(G_POWERS[d]),
                    );
                }
                acc = acc.add(w.mul(val));
            };
            for a in 0..fl.uniform_chain {
                let diag = a * (a + 1) / 2 + a;
                let w = if a == 0 || a + 1 == fl.uniform_chain {
                    E4::ONE
                } else {
                    two
                };
                add_term(diag, w);
                if a + 1 < fl.uniform_chain {
                    let off = (a + 1) * (a + 2) / 2 + a;
                    add_term(off, neg_two);
                }
            }
            acc
        };

        // 1. Honest identical columns -> energy == 0 and L_0 Eq 2b evaluates to exact 0 (G_OFFSET cancels!).
        let pw_ok = PackedWitness::build(&s, &l, &fl, &[&LocalStream(None)], &stmt).unwrap();
        let g_ok = pw_ok.compute_gram().unwrap();
        assert_eq!(offdiag_chain_energy(&g_ok, fl.uniform_chain), 0);
        assert_eq!(eval_chain_on_packed_g(&g_ok), E4::ZERO);

        // 2. Tampered column 7 (locally valid under TableSpec!) -> strictly positive integer energy
        // and non-zero L_0 discrepancy in F_{P60} matching exact integer energy!
        let pw_bad = PackedWitness::build(&s, &l, &fl, &[&LocalStream(Some(7))], &stmt).unwrap();
        let g_bad = pw_bad.compute_gram().unwrap();
        let energy = offdiag_chain_energy(&g_bad, fl.uniform_chain);
        assert!(energy > 0, "1-bit column-7 tamper must have positive Gram chain energy");
        assert_eq!(
            eval_chain_on_packed_g(&g_bad),
            E4::from_scalar(energy as u64),
            "Eq 2b on packed G digits must equal exact integer chain energy (zero G_OFFSET drift)"
        );
    }
}
