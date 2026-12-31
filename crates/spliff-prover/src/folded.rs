//! Standalone folded `SPLF60` prover for PM60 and B4 columns.
//!
//! Folded tree roots are blinded before their challenges. Gram and link
//! sessions commit their pads in the stage vectors opened by the digit PCS.
//!
//! The verifier's layout determines the supported table sizes and link
//! schedules. Host PM60 commitments use dense blocks in constant-time
//! mode and witness-indexed byte tables in structural zero-skip mode.
//!
//! Set `SPLIFF_FOLDED_ROUTES=1` for a separate stderr line per route
//! decision. `requested` names the configured engine (possibly composite).
//! A resident trace does not imply resident openings. `rings` is the
//! logical data length before linear pads, with W0 at `layer=0`.

pub(crate) mod routes;

use crate::{
    b4_folded,
    links::twist::{Sparse as SparseTwist, Twist},
    pcs::{decomp_u60, layers, E4Sink, PcsTree, ProductGrid},
    terminal, FusedTableEngine, ProveError, TableInputStream,
};
use rayon::prelude::*;
use spliff_core::{
    field::*, wire::TIES, OneHotChunkSpec as Chunk, PrivacyMode, Ring60, SpliffProof,
    SrelBundle, TableFoldSummary, TerminalProfile, Transcript, E4,
};
use spliff_verify::{
    folded::{
        build_leaf_terminal_rows, draw_link_weights, gram_begin, gram_finish, gram_terms,
        linear_port_table, link_target, link_terms, transpose_v_spec, FoldedLayout, G_DIGITS,
        G_OFFSET, G_POWERS, S1_BLOCK, S1_GAMMA, S1_RANK, Y_BASE, Y_COLUMN_RINGS, Y_HALF, Z_BASE,
        Z_HALF,
    },
    hiding::{masks::PadCodec, Ledger},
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
use zeroize::{Zeroize, Zeroizing};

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

/// Fill the nonzero entries of the tile's 128 KiB byte table. Entry
/// zero stays zero and each step reads only the prefix it has built.
#[inline(always)]
fn build_m4r_byte_table(a: &Ring60, tab: &mut [Ring60]) {
    for bit in 0..8usize {
        let shifted = mul_x_pow(a, bit);
        let step = 1usize << bit;
        let (lo, hi) = tab.split_at_mut(step);
        for (src, dst) in lo.iter().zip(hi) {
            for i in 0..PM60_D {
                dst[i] = add60(src[i], shifted[i]);
            }
        }
    }
}

/// Accumulate binary rows into a coefficient-order output tile.
/// Only for `ZkStructuralZeroSkip`: zero columns, words and bytes of the
/// witness are skipped and the table is indexed by witness bytes.
fn m4r_commit_tile(
    a_coeff: &[Ring60],
    row_words: &[u64],
    row_stride: usize,
    start_col: usize,
    out: &mut [Ring60],
) {
    let tile = M4rTile {
        a_coeff,
        row_words,
        row_stride,
        start_col,
        out,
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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    tile.neon();
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    tile.commit(
        |dst, src| {
            for (x, &y) in dst.iter_mut().zip(src) {
                *x += y;
            }
        },
        |dst, sum| {
            for i in 0..PM60_D {
                let x = dst[i] + 7 * P60 + sum[i] - sum[i + PM60_D];
                dst[i] = canon60((x & ((1 << 60) - 1)) + (x >> 60) * 399);
            }
        },
    );
}

struct M4rTile<'a> {
    a_coeff: &'a [Ring60],
    row_words: &'a [u64],
    row_stride: usize,
    start_col: usize,
    out: &'a mut [Ring60],
}

impl M4rTile<'_> {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn avx512(self) {
        use std::arch::x86_64::*;
        self.commit(
            |dst, src| {
                for (x, y) in dst
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<8>().0)
                {
                    // SAFETY: each chunk has eight initialized u64 lanes.
                    unsafe {
                        let a = _mm512_loadu_si512(x.as_ptr().cast());
                        let b = _mm512_loadu_si512(y.as_ptr().cast());
                        _mm512_storeu_si512(x.as_mut_ptr().cast(), _mm512_add_epi64(a, b));
                    }
                }
            },
            |dst, sum| {
                let p = _mm512_set1_epi64(P60 as i64);
                let bias = _mm512_set1_epi64((7 * P60) as i64);
                let mask = _mm512_set1_epi64((1 << 60) - 1);
                for i in (0..PM60_D).step_by(8) {
                    // SAFETY: i+8 <= PM60_D in both halves of sum and dst.
                    unsafe {
                        let ptr = dst.as_mut_ptr().add(i).cast();
                        let a = _mm512_add_epi64(_mm512_loadu_si512(ptr), bias);
                        let lo = _mm512_loadu_si512(sum.as_ptr().add(i).cast());
                        let hi = _mm512_loadu_si512(sum.as_ptr().add(i + PM60_D).cast());
                        let x = _mm512_sub_epi64(_mm512_add_epi64(a, lo), hi);
                        let carry =
                            _mm512_mul_epu32(_mm512_srli_epi64::<60>(x), _mm512_set1_epi64(399));
                        let y = _mm512_add_epi64(_mm512_and_si512(x, mask), carry);
                        let ge = _mm512_cmpge_epu64_mask(y, p);
                        _mm512_storeu_si512(ptr, _mm512_mask_sub_epi64(y, ge, y, p));
                    }
                }
            },
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(self) {
        use std::arch::x86_64::*;
        self.commit(
            |dst, src| {
                for (x, y) in dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<4>().0)
                {
                    // SAFETY: each chunk has four initialized u64 lanes.
                    unsafe {
                        let a = _mm256_loadu_si256(x.as_ptr().cast());
                        let b = _mm256_loadu_si256(y.as_ptr().cast());
                        _mm256_storeu_si256(x.as_mut_ptr().cast(), _mm256_add_epi64(a, b));
                    }
                }
            },
            |dst, sum| {
                let p = _mm256_set1_epi64x(P60 as i64);
                let bias = _mm256_set1_epi64x((7 * P60) as i64);
                let mask = _mm256_set1_epi64x((1 << 60) - 1);
                for i in (0..PM60_D).step_by(4) {
                    // SAFETY: i+4 <= PM60_D in both halves of sum and dst.
                    unsafe {
                        let ptr = dst.as_mut_ptr().add(i).cast();
                        let a = _mm256_add_epi64(_mm256_loadu_si256(ptr), bias);
                        let lo = _mm256_loadu_si256(sum.as_ptr().add(i).cast());
                        let hi = _mm256_loadu_si256(sum.as_ptr().add(i + PM60_D).cast());
                        let x = _mm256_sub_epi64(_mm256_add_epi64(a, lo), hi);
                        let carry =
                            _mm256_mul_epu32(_mm256_srli_epi64::<60>(x), _mm256_set1_epi64x(399));
                        let y = _mm256_add_epi64(_mm256_and_si256(x, mask), carry);
                        // y < 2P, so a signed comparison is exact here.
                        let ge = _mm256_cmpgt_epi64(y, _mm256_set1_epi64x(P60 as i64 - 1));
                        _mm256_storeu_si256(ptr, _mm256_sub_epi64(y, _mm256_and_si256(ge, p)));
                    }
                }
            },
        );
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn neon(self) {
        use std::arch::aarch64::*;
        self.commit(
            |dst, src| {
                for (x, y) in dst
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<2>().0)
                {
                    // SAFETY: NEON is enabled and the slices hold full pairs.
                    unsafe {
                        let sum = vaddq_u64(vld1q_u64(x.as_ptr()), vld1q_u64(y.as_ptr()));
                        vst1q_u64(x.as_mut_ptr(), sum);
                    }
                }
            },
            |dst, sum| {
                // SAFETY: each even i reads and writes a complete pair.
                unsafe {
                    let p = vdupq_n_u64(P60);
                    let bias = vdupq_n_u64(7 * P60);
                    let mask = vdupq_n_u64((1 << 60) - 1);
                    for i in (0..PM60_D).step_by(2) {
                        let ptr = dst.as_mut_ptr().add(i);
                        let a = vaddq_u64(vld1q_u64(ptr), bias);
                        let lo = vld1q_u64(sum.as_ptr().add(i));
                        let hi = vld1q_u64(sum.as_ptr().add(i + PM60_D));
                        let x = vsubq_u64(vaddq_u64(a, lo), hi);
                        let carry = vmovn_u64(vshrq_n_u64::<60>(x));
                        let y = vmlal_n_u32(vandq_u64(x, mask), carry, 399);
                        vst1q_u64(ptr, vsubq_u64(y, vandq_u64(vcgeq_u64(y, p), p)));
                    }
                }
            },
        );
    }

    #[inline(always)]
    fn commit(
        self,
        add: impl Fn(&mut [u64], &Ring60),
        finish: impl Fn(&mut Ring60, &[u64; 2 * PM60_D]),
    ) {
        let mut table = Vec::new();
        for (c, a) in self.a_coeff.iter().enumerate() {
            let column = |r: usize| self.row_words[r * self.row_stride + self.start_col + c];
            let mut built = false;
            for (r, dst) in self.out.iter_mut().enumerate() {
                let word = column(r);
                if word == 0 {
                    continue;
                }
                #[cfg(test)]
                crate::pcs::ops::add(&crate::pcs::ops::IMAGE_WORDS, 1);
                if !built {
                    // One-hot columns need only a signed rotation of the key.
                    if word.is_power_of_two() {
                        for (x, y) in dst
                            .iter_mut()
                            .zip(mul_x_pow(a, word.trailing_zeros() as usize))
                        {
                            *x = add60(*x, y);
                        }
                        continue;
                    }
                    table.resize(256, [0; PM60_D]);
                    build_m4r_byte_table(a, &mut table);
                    built = true;
                }
                // Accumulate X^(8g) times a byte product in one contiguous
                // 64-lane range. Defer X^64 = -1 until all eight additions.
                let mut sum = [0u64; 2 * PM60_D];
                for (g, byte) in word.to_le_bytes().into_iter().enumerate() {
                    if byte != 0 {
                        add(&mut sum[8 * g..][..PM60_D], &table[byte as usize]);
                    }
                }
                // At most seven bytes wrap, so the bias covers every
                // negative coefficient. The positive part including dst
                // and bias is strictly below (8 + 1 + 7)P < 2^64.
                finish(dst, &sum);
            }
        }
    }
}

/// The stage-1 key is the first `S1_BLOCK` columns of the PCS key. The
/// byte tables need it in coefficient order.
fn stage1_key(key: &spliff_verify::pcs::PcsKey) -> Vec<Ring60> {
    (0..S1_RANK * S1_BLOCK)
        .into_par_iter()
        .map(|i| {
            let mut a = key.inner[i / S1_BLOCK * PCS_BLOCK + i % S1_BLOCK];
            transform_ring60(&mut a, true);
            a
        })
        .collect()
}

/// Each packed word is transformed once and shared across every rank.
/// Public block dimensions alone determine the work and memory addresses.
fn dense_images(
    key: &spliff_verify::pcs::PcsKey,
    src: &[u64],
    stride: usize,
    rows: usize,
    images: &mut [Ring60],
) {
    // Allocate one spectrum buffer per row chunk and reuse it across
    // bands and blocks. Bound the rank-major scatter scratch to 24 MiB.
    const BAND: usize = 4096;
    #[cfg(not(target_family = "wasm"))]
    let freqs = key.prepared_freqs();
    let jobs = rayon::current_num_threads().min(rows).min(BAND);
    let width = stride.min(S1_BLOCK);
    #[cfg(not(target_family = "wasm"))]
    let mut scratch = Zeroizing::new(vec![[0; 2 * PM60_D]; jobs * width]);
    #[cfg(target_family = "wasm")]
    let mut scratch = Zeroizing::new(vec![[0; PM60_D]; jobs * width]);
    let mut band = Zeroizing::new(vec![[[0u64; PM60_D]; S1_RANK]; BAND.min(rows)]);
    for (sb, planes) in images.chunks_exact_mut(S1_RANK * rows).enumerate() {
        let start = sb * S1_BLOCK;
        let cols = S1_BLOCK.min(stride - start);
        for first in (0..rows).step_by(BAND) {
            let n = BAND.min(rows - first);
            let batch = n.div_ceil(jobs);
            band[..n]
                .par_chunks_mut(batch)
                .zip(scratch.par_chunks_exact_mut(width))
                .enumerate()
                .for_each(|(chunk, (dst, buf))| {
                    let block = &mut buf[..cols];
                    for (i, out) in dst.iter_mut().enumerate() {
                        let r = first + chunk * batch + i;
                        let words = &src[r * stride + start..][..cols];
                        #[cfg(test)]
                        crate::pcs::ops::add(&crate::pcs::ops::IMAGE_WORDS, cols as u64);
                        #[cfg(not(target_family = "wasm"))]
                        {
                            for (s, &word) in block.iter_mut().zip(words) {
                                *s = ntt16::forward_binary(word);
                            }
                            for (rank, image) in out.iter_mut().enumerate() {
                                let row = &freqs[rank * PCS_BLOCK..][..cols];
                                *image = ntt16::dot(core::iter::once((row, &*block)));
                                transform_ring60(image, true);
                            }
                        }
                        #[cfg(target_family = "wasm")]
                        {
                            // Wasm keys expose the slot-domain interface only.
                            for (slot, &word) in block.iter_mut().zip(words) {
                                *slot = core::array::from_fn(|bit| (word >> bit) & 1);
                                transform_ring60(slot, false);
                            }
                            *out = key.commit_block_coeff_dense(block);
                        }
                    }
                });
            planes
                .par_chunks_mut(rows)
                .enumerate()
                .for_each(|(k, plane)| {
                    for (dst, row) in plane[first..first + n].iter_mut().zip(band.iter()) {
                        *dst = row[k];
                    }
                });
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

/// How the stage-1 images are computed, with the key in the basis it needs.
#[derive(Clone, Copy)]
enum Stage1Key<'a> {
    /// Slot order, for `dense_images`.
    Dense(&'a spliff_verify::pcs::PcsKey),
    /// Coefficient order `[rank * S1_BLOCK + column]`, for `m4r_commit_tile`.
    Tables(&'a [Ring60]),
}

/// Compact bit-packed witness with 64 wires per word.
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

impl Drop for PackedWitness<'_> {
    fn drop(&mut self) {
        self.tables.zeroize();
    }
}

impl<'a> PackedWitness<'a> {
    fn table_words(fl: &FoldedLayout, t: usize, width: usize) -> Result<usize, ProveError> {
        fl.p_cnt[t]
            .checked_mul(fl.k)
            .and_then(|n| n.checked_mul(width))
            .filter(|&n| n <= isize::MAX as usize / core::mem::size_of::<u64>())
            .ok_or(ProveError::Layout)
    }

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
        let mut tables = Zeroizing::new(Vec::with_capacity(s.tables.len()));
        let mut pub_bit_off = 0usize;
        for (t, (spec, &stream)) in s.tables.iter().zip(streams).enumerate() {
            if !spec.check_schedule() {
                return Err(ProveError::InvalidRow);
            }
            let nw = spec.num_wires as usize;
            let pt = spec.public_ties as usize;
            let nt = fl.n[t];
            let wr = fl.w_rings[t];
            let mut packed = Zeroizing::new(vec![0u64; Self::table_words(fl, t, wr)?]);
            // Identity hints are already evaluated. When a resident engine
            // declined them, avoid expanding them into a second device trace.
            let trace = crate::stage1::Trace {
                spec,
                layout: l,
                table: t,
                statement,
                public: pub_bit_off,
            };
            if trace.try_packed(stream, 0, &mut packed[..nt * wr])? {
                debug_assert_eq!(pt, 0);
                tables.push(std::mem::take(&mut *packed));
                continue;
            }
            let mut next = 0usize;
            engine
                .trace_table(spec, stream, privacy, &mut |rows, pack, words| {
                    if rows > nt - next {
                        return Err(ProveError::Layout);
                    }
                    let stride = crate::stage1::trace_stride(nw, rows, pack, words)?;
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
                            if dst[0] & 3 != 2 {
                                return Err(ProveError::InvalidRow);
                            }
                            for i in (0..pt).step_by(64) {
                                let len = (pt - i).min(64);
                                let bits = crate::links::word_slice(dst, 2 + i, len);
                                let start = pub_bit_off + u * pt + i;
                                if bits != crate::stage1::statement_word(statement, start, len) {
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
                })
                .map_err(|err| match err {
                    ProveError::Unsupported if next != 0 => ProveError::Layout,
                    other => other,
                })?;
            if next != nt {
                return Err(ProveError::Layout);
            }
            pub_bit_off += nt * pt;
            tables.push(std::mem::take(&mut *packed));
        }
        Self {
            s,
            l,
            fl,
            tables: std::mem::take(&mut *tables),
            link_map: None,
        }
        .check_hotwire()
    }

    /// Evaluate and check 64 logical rows per wire plane.
    fn build(
        s: &'a SrelBundle,
        l: &'a Layout,
        fl: &'a FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
    ) -> Result<Self, ProveError> {
        let mut tables = Zeroizing::new(Vec::with_capacity(s.tables.len()));
        let mut pub_bit_off = 0usize;

        for (t, (spec, &stream)) in s.tables.iter().zip(streams).enumerate() {
            if !spec.check_schedule() {
                return Err(ProveError::InvalidRow);
            }
            let pt = spec.public_ties as usize;
            let nt = fl.n[t];
            let wr = fl.w_rings[t];
            let mut packed = Zeroizing::new(vec![0u64; Self::table_words(fl, t, wr)?]);
            crate::stage1::Trace {
                spec,
                layout: l,
                table: t,
                statement,
                public: pub_bit_off,
            }
            .evaluate(stream, 0, &mut packed[..nt * wr])?;
            pub_bit_off += nt * pt;
            tables.push(std::mem::take(&mut *packed));
        }

        Self {
            s,
            l,
            fl,
            tables: std::mem::take(&mut *tables),
            link_map: None,
        }
        .check_hotwire()
    }

    fn check_hotwire(self) -> Result<Self, ProveError> {
        crate::links::check_hotwire(
            self.s,
            self.l,
            |t, u, ptr| self.address(t, u, ptr),
            |t, u, w, bits| link_slice(&self.link_row(t, u), w, bits),
        )
        .ok_or(ProveError::InvalidRow)?;
        Ok(self)
    }

    /// Stage-1 images of every table. The values do not depend on
    /// `privacy`. `ZkConstantTime` contracts every binary spectrum
    /// against the prepared key. `ZkStructuralZeroSkip` uses the
    /// byte tables, which skip zero witness words and are indexed by
    /// witness bytes.
    fn compute_images(
        &self,
        key: &spliff_verify::pcs::PcsKey,
        privacy: PrivacyMode,
    ) -> Vec<Vec<Ring60>> {
        match privacy {
            PrivacyMode::ZkConstantTime => self.images_with(Stage1Key::Dense(key)),
            PrivacyMode::ZkStructuralZeroSkip => {
                self.images_with(Stage1Key::Tables(&stage1_key(key)))
            }
        }
    }

    fn images_with(&self, key: Stage1Key<'_>) -> Vec<Vec<Ring60>> {
        let fl = self.fl;
        (0..self.tables.len())
            .map(|t| {
                let pack = fl.c_pack[t];
                let wr = fl.w_rings[t];
                let stride = wr * pack;
                let rows = fl.c_panels(t) * fl.k;
                let packed;
                let src: &[u64] = if pack == 1 {
                    &self.tables[t]
                } else {
                    packed = {
                        let mut v = Zeroizing::new(vec![0; rows * stride]);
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
                let key = match key {
                    Stage1Key::Dense(key) => {
                        dense_images(key, src, stride, rows, &mut images);
                        return images;
                    }
                    Stage1Key::Tables(key) => key,
                };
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
                                m4r_commit_tile(a, words, stride, start, dst);
                            });
                    });
                images
            })
            .collect()
    }

    /// Global positive-cone `u64`-popcount Gram `G = V^T V` (lower triangle `K*(K+1)/2` `u64`s).
    fn compute_gram(&self) -> Option<Vec<u64>> {
        // Bound total concurrent packed-cone scratch across worker threads while
        // creating enough bands to saturate all cores even when `K / 64 <= 2`.
        let per_panel = self
            .fl
            .v_cnt
            .iter()
            .try_fold(0usize, |n, v| n.checked_add(*v))?;
        let panels = *self.fl.p_cnt.iter().max()?;
        let threads = rayon::current_num_threads().max(1);
        let mem_band = (64 * 1024 * 1024 * 8 / self.fl.k / per_panel / threads).max(1);
        let target_bands = (threads * 4).min(panels.max(1));
        let par_band = panels.div_ceil(target_bands).max(1);
        let band = mem_band.min(par_band).max(1);
        self.gram_bands(band)
    }

    fn gram_bands(&self, band: usize) -> Option<Vec<u64>> {
        let panels = *self.fl.p_cnt.iter().max()?;
        if panels <= band {
            return self.gram_range(0, band);
        }
        (0..panels.div_ceil(band))
            .into_par_iter()
            .map(|i| self.gram_range(i * band, (i + 1) * band))
            .try_reduce_with(|mut acc, values| {
                for (sum, v) in acc.iter_mut().zip(values) {
                    *sum += v;
                }
                Some(acc)
            })?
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

    fn compute_z_dense(&self, alpha: &[Row]) -> Result<Vec<Vec<Row>>, ProveError> {
        let k = self.fl.k;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let integer = if k == 1024 {
            crate::accelerate::IntegerFold::new(alpha)
        } else {
            None
        };
        let mut result = Vec::with_capacity(self.s.tables.len());
        for (t, spec) in self.s.tables.iter().enumerate() {
            let width = spec.num_wires as usize;
            let stride = self.fl.w_rings[t];
            let mut z = vec![[0; TAU]; self.fl.p_cnt[t] * width];
            z.par_chunks_mut(width)
                .enumerate()
                .try_for_each(|(p, panel)| {
                    let live = (self.fl.n[t] - p * k).min(k);
                    let data = &self.tables[t][p * k * stride..];
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    if let Some(fold) = &integer {
                        return fold
                            .packed(&data[..live * stride], stride, panel)
                            .ok_or(ProveError::InvalidRow);
                    }
                    panel
                        .par_chunks_mut(64)
                        .enumerate()
                        .try_for_each(|(word, dst)| {
                            crate::binary::fold_word(dst, &alpha[..live], |a| {
                                data[a * stride + word]
                            })
                            .ok_or(ProveError::InvalidRow)
                        })
                })?;
            result.push(z);
        }
        Ok(result)
    }

    // A 256-column partial fits i16 even for all +127. Accumulate
    // the four partials in i32 and check the narrowing conversion.
    fn compute_z_wide(&self, alpha: &[Row]) -> Result<Vec<Vec<Row>>, ProveError> {
        use crate::binary::FoldTable;
        let k = self.fl.k;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if k == 1024 && crate::accelerate::native_m2_max() {
            return self.compute_z_dense(alpha);
        }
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
use crate::stage1::{
    W0Gram, W0GramTable, W0Linear, W0Matrix, W0Projection, W0Source, W0TableTensor, W0Z,
};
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

type Pairs = Vec<[E4; 2]>;

// Extremely large witnesses replay panels until the folded table fits
// in memory. Keep the panel and wire buffers across all replay rounds.
#[derive(Default)]
struct ReplayScratch {
    rows: Pairs,
    wires: Pairs,
}

fn replay_grid(
    workers: &mut Vec<ReplayScratch>,
    count: usize,
    point: &[E4],
    fill: impl Fn(usize, &mut Pairs, &mut Pairs) + Sync,
) -> ProductGrid {
    let n = count.min(rayon::current_num_threads());
    workers.resize_with(n, ReplayScratch::default);
    workers
        .par_iter_mut()
        .enumerate()
        .map(|(id, scratch)| {
            let mut total = ProductGrid::default();
            for i in (id..count).step_by(n) {
                fill(i, &mut scratch.rows, &mut scratch.wires);
                for &x in point {
                    bind_prefix(&mut scratch.rows, x);
                }
                total = total.add(prefix_grid(&scratch.rows));
            }
            total
        })
        .reduce(ProductGrid::default, ProductGrid::add)
}

mod link_batches;

struct LinkProver<'a> {
    batches: Option<link_batches::Batches>,
    pw: &'a PackedWitness<'a>,
    sparse: Option<SparseTwist>,
    polys: Vec<LinkPoly>,
    rounds: crate::links::grid::Rounds,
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
    fn twist_word(&self, t: usize, u: usize, w: usize, bits: usize) -> u64 {
        link_slice(&self.pw.link_row(t, u), w, bits)
    }
}

/// A pointer chunk initially has only a handful of possible values.
/// Keep one byte per row until the first challenge halves its length.
/// This matters for the many independent 32-bit stack read points.
enum LinkColumn {
    Dense(Vec<E4>),
    Scalar(Vec<u64>),
    Projected(std::sync::Arc<Vec<E4>>, usize),
    Indexed(Vec<u8>, Vec<E4>),
}

impl LinkColumn {
    fn len(&self) -> usize {
        match self {
            Self::Dense(v) => v.len(),
            Self::Scalar(v) => v.len(),
            Self::Projected(_, n) => *n,
            Self::Indexed(v, _) => v.len(),
        }
    }

    #[inline]
    fn at(&self, index: usize) -> E4 {
        match self {
            Self::Dense(v) => v[index],
            Self::Scalar(v) => E4::from_scalar(v[index]),
            Self::Projected(v, _) => v.get(index).copied().unwrap_or(E4::ZERO),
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
            Self::Scalar(v) => {
                let mut dense = vec![E4::ZERO; half];
                fill_link_rows(&mut dense, |(i, dst)| {
                    let (lo, hi) = (v[2 * i], v[2 * i + 1]);
                    *dst = E4::from_scalar(lo);
                    if lo != hi {
                        *dst = dst.add(x.scale(sub60(hi, lo)));
                    }
                });
                *self = Self::Dense(dense);
            }
            Self::Projected(v, _) => {
                let mut dense = Vec::with_capacity(half);
                for pair in v.chunks(2) {
                    dense.push(fold(pair[0], pair.get(1).copied().unwrap_or(E4::ZERO)));
                }
                dense.resize(half, E4::ZERO);
                *self = Self::Dense(dense);
            }
            Self::Indexed(v, lookup) => {
                let width = lookup.len();
                // Each code has at most four bits. Reuse the lookup
                // allocation for the first dense column.
                let mut pairs = [E4::ZERO; 256];
                for (row, &hi) in pairs.chunks_exact_mut(width).zip(lookup.iter()) {
                    for (dst, &lo) in row.iter_mut().zip(lookup.iter()) {
                        *dst = fold(lo, hi);
                    }
                }
                lookup.clear();
                lookup.extend(
                    v.chunks_exact(2)
                        .map(|p| pairs[usize::from(p[0]) + width * usize::from(p[1])]),
                );
                *self = Self::Dense(std::mem::take(lookup));
            }
        }
    }
}

struct LinkPoly {
    coeff: E4,
    cols: Vec<usize>,
}
impl crate::links::grid::Factors<[LinkColumn]> for LinkPoly {
    fn rows(&self, columns: &[LinkColumn]) -> usize {
        columns[self.cols[0]].len()
    }
    fn coeff(&self) -> E4 {
        self.coeff
    }
    fn degree(&self) -> usize {
        self.cols.len()
    }
    fn scalars<'a>(&self, columns: &'a [LinkColumn]) -> Option<&'a [u64]> {
        match &columns[self.cols[1]] {
            LinkColumn::Scalar(v) => Some(v),
            _ => None,
        }
    }
    fn at(&self, columns: &[LinkColumn], factor: usize, row: usize) -> E4 {
        columns[self.cols[factor]].at(row)
    }
}

use crate::links::{eq_dot, fill_link_rows, paired_eq, partials};

#[inline]
fn link_slice(word: &impl Fn(usize) -> u64, w: usize, bits: usize) -> u64 {
    let shift = w % 64;
    let mut x = word(w / 64) >> shift;
    if shift + bits > 64 {
        x |= word(w / 64 + 1) << (64 - shift);
    }
    x & (u64::MAX >> (64 - bits))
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
            Factor::Projected(weights) => {
                let mut v = weights.to_vec();
                v.resize(n, E4::ZERO);
                v
            }
            Factor::Select(weights) => {
                let mut v = vec![E4::ZERO; n];
                for &(i, k) in weights {
                    v[i] = v[i].add(k);
                }
                v
            }
            Factor::Pair(x, y) => paired_eq(x, y),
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
                    *dst = partials::limb_dot(limbs, |w, bits| link_slice(&word, w, bits));
                });
                v
            }
            Factor::W(weights) => {
                let mut v = partials::contract_rows(
                    self.pw.l.n[t],
                    weights,
                    |u, i| self.pw.wire_bit(t, u, i),
                    |u, i, bits| link_slice(&self.pw.link_row(t, u), i, bits),
                );
                v.resize(n, E4::ZERO);
                v
            }
        }
    }

    fn add_histogram(&self, term: &Index<'_>, coeff: E4, hist: &mut [E4]) -> Option<()> {
        let mut weights = self.factor(term.t, &term.weight);
        let rows = weights.get_mut(..self.pw.l.n[term.t])?;
        let index = |u| usize::try_from(self.pw.address(term.t, u, term.addr)?).ok();
        let scale = |v| {
            if coeff == E4::ONE {
                v
            } else {
                coeff.mul(v)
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

    fn histograms(&self, terms: &[Index<'_>], zeta: &[E4]) -> Option<Vec<(E4, [Vec<E4>; 2])>> {
        let cycle = eq_e4(zeta);
        let n = cycle.len();
        // A masked virtual read queries the unscaled histogram by its
        // original term index after the reduction. Keep term order and
        // coefficients separate for that schedule. For public targets
        // alone, combine equal targets by summing c_i H_i before binding.
        let separate = terms.iter().any(|t| matches!(t.target, Target::Memory(..)));
        let mut products: Vec<(E4, [Vec<E4>; 2])> = Vec::new();
        let mut targets = Vec::new();
        for term in terms {
            let same = |target: &&Target| match (*target, &term.target) {
                (Target::Coverage, Target::Coverage)
                | (Target::Start, Target::Start)
                | (Target::End, Target::End) => true,
                _ => false,
            };
            if !separate {
                if let Some(i) = targets.iter().position(same) {
                    self.add_histogram(term, term.coeff, &mut products[i].1[0])?;
                    continue;
                }
                targets.push(&term.target);
            }
            let mut hist = vec![E4::ZERO; n];
            let (coeff, scale) = if separate {
                (term.coeff, E4::ONE)
            } else {
                (E4::ONE, term.coeff)
            };
            self.add_histogram(term, scale, &mut hist)?;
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
            products.push((coeff, [hist, target]));
        }
        Some(products)
    }

    /// Numerous virtual reads use identical pointer polynomials. Store
    /// and bind each distinct column once, retaining term order for At.
    fn products(&mut self, terms: &[Term]) -> Vec<LinkPoly> {
        let mut factors: Vec<(usize, &Factor)> = Vec::new();
        let mut ports = std::collections::HashMap::new();
        let mut selectors = std::collections::HashMap::new();
        let mut polys = Vec::new();
        for term in terms {
            let mut cols = Vec::new();
            let mut coeff = term.coeff;
            // Projected terms are already grouped by signed port. Scanning
            // all previous ports here is quadratic in the graph width.
            let projected = matches!(term.factors.first(), Some(Factor::Projected(_)));
            for factor in &term.factors {
                if let Factor::Limbs(limbs) = factor {
                    if let &[(w, bits, E4::ONE)] = limbs.as_slice() {
                        let index = ports.entry((term.t, w, bits)).or_insert_with(|| {
                            factors.push((term.t, factor));
                            factors.len() - 1
                        });
                        cols.push(*index);
                        continue;
                    }
                }
                if let Factor::Stride(rows) = factor {
                    if let Some((start, step, weights, coin)) = rows.single_run() {
                        // Each repetition count has one shared grid in this
                        // session. The backing slice lives through this pass.
                        let key = (term.t, start, step, weights.as_ptr(), weights.len());
                        let index = selectors.entry(key).or_insert_with(|| {
                            factors.push((term.t, factor));
                            factors.len() - 1
                        });
                        cols.push(*index);
                        coeff = coeff.mul(coin);
                        continue;
                    }
                }
                if projected || matches!(factor, Factor::Select(_) | Factor::Stride(_)) {
                    cols.push(factors.len());
                    factors.push((term.t, factor));
                    continue;
                }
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
            polys.push(LinkPoly { coeff, cols });
        }
        self.columns = factors
            .into_par_iter()
            .map(|(t, f)| {
                let n = 1 << protocol::row_log(self.pw.l, t);
                if let Factor::Stride(rows) = f {
                    if let Some((start, step, weights, _)) = rows.single_run() {
                        let mut v = vec![E4::ZERO; n];
                        if step == 1 {
                            v[start..][..weights.len()].copy_from_slice(weights);
                        } else {
                            for (i, &x) in weights.iter().enumerate() {
                                let slot = &mut v[start + i * step];
                                *slot = slot.add(x);
                            }
                        }
                        return LinkColumn::Dense(v);
                    }
                }
                if let Factor::Projected(weights) = f {
                    return LinkColumn::Projected(weights.clone(), n);
                }
                if let Factor::Limbs(limbs) = f {
                    // Product operands and individual Copy/Pin limbs are
                    // unsigned. A signed projection adds -2^bits at the MSB.
                    let port = match limbs.as_slice() {
                        &[(w, bits, E4::ONE)] => Some((w, bits, false)),
                        &[(w, bits, E4::ONE), (sign, 1, c)]
                            if sign + 1 == w + bits && c == E4::from_scalar(P60 - (1 << bits)) =>
                        {
                            Some((w, bits, true))
                        }
                        _ => None,
                    };
                    if let Some((w, bits, signed)) = port {
                        let mut scalars = vec![0; n];
                        fill_link_rows(&mut scalars[..self.pw.l.n[t]], |(u, dst)| {
                            let x = link_slice(&self.pw.link_row(t, u), w, bits);
                            *dst = if signed && x >> (bits - 1) != 0 {
                                x + (P60 - (1 << bits))
                            } else {
                                x
                            };
                        });
                        return LinkColumn::Scalar(scalars);
                    }
                }
                if let Factor::W(weights) = f {
                    if n >= 4096 && weights.len() <= 4 {
                        let mut lookup = Vec::with_capacity(n / 2);
                        lookup.resize(1 << weights.len(), E4::ZERO);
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
                eq_dot(pt, self.pw.l.n[t], |u| {
                    let addr = self.pw.address(t, u, &rom.addr_chunks)? as usize;
                    Some(signed60(rom.value_cols[j][addr].into()))
                })?
            }
            Query::Memory(id, offset, pt) => {
                let values = self.values(id, offset)?;
                eq_dot(pt, values.len(), |u| Some(values[u]))?
            }
            Query::Virtual(i, pt) => {
                let hw = self.pw.s.hotwire.as_ref()?;
                let vr = &hw.virtual_reads[i];
                let t = vr.source_table as usize;
                let ptr = &hw.regions.iter().find(|r| r.0 == vr.source_table)?.1;
                let values = self.values(vr.target_space as usize, self.pw.l.shifts[i])?;
                eq_dot(pt, self.pw.l.n[t], |u| {
                    values.get(self.pw.address(t, u, ptr)? as usize).copied()
                })?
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
        Some(v)
    }
    fn start(&mut self, work: Work<'_>) -> Option<()> {
        self.batches = None;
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
                .map(|(coeff, pair)| {
                    let i = self.columns.len();
                    self.columns.extend(pair.map(LinkColumn::Dense));
                    LinkPoly {
                        coeff,
                        cols: vec![i, i + 1],
                    }
                })
                .collect(),
            Work::Address(i, reads) => {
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
            Work::Rows(rows) => {
                // Budget 512 MiB of replay scratch in addition to the signed projections.
                self.batches = link_batches::Batches::new(self.pw.l, rows, 1 << 24);
                if self.batches.is_some() {
                    Vec::new()
                } else {
                    self.products(rows)
                }
            }
            Work::Projection(..) => return None,
        };
        Some(())
    }
    fn round(&mut self, d: usize) -> Option<Vec<E4>> {
        self.round_with_claim(d, Vec::new(), None)
    }
    fn round_with_claim(
        &mut self,
        d: usize,
        mut grid: Vec<E4>,
        claim: Option<E4>,
    ) -> Option<Vec<E4>> {
        if let Some(batches) = self.batches.take() {
            let result = batches.round(self, d, claim);
            self.batches = Some(batches);
            return result;
        }
        let y = if let Some(st) = &mut self.sparse {
            grid.clear();
            grid.extend(st.round());
            grid
        } else {
            self.rounds
                .evaluate(&mut grid, d, claim, &self.polys, self.columns.as_slice())?;
            grid
        };
        Some(y)
    }
    fn bind(&mut self, x: E4) {
        if let Some(st) = &mut self.sparse {
            st.bind(x);
        } else {
            if let Some(batches) = self.batches.take() {
                self.batches = batches.bind(self, x);
            } else {
                self.bind_columns(x);
            }
        }
    }
}

impl LinkProver<'_> {
    fn bind_columns(&mut self, x: E4) {
        for term in &mut self.polys {
            if self.columns[term.cols[0]].len() == 1 {
                term.coeff = term.coeff.mul(E4::ONE.sub(x));
            }
        }
        let entries: usize = self.columns.iter().map(LinkColumn::len).sum();
        if entries < 2048 || self.columns.len() == 1 {
            for col in &mut self.columns {
                col.bind(x);
            }
        } else {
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
/// signed 15-bit digits.
#[derive(Clone, Copy)]
pub(crate) struct Weight([i32; 8]);

impl Weight {
    pub(crate) fn new(e: E4) -> Self {
        Self(core::array::from_fn(|i| {
            ((e.0[i % 4] >> (30 * (i / 4))) & ((1 << 30) - 1)) as i32
        }))
    }

    #[inline(always)]
    pub(crate) fn add(self, acc: &mut [i64; 8], digit: i32) {
        // B4 key limbs also use this MAC with at most 96 terms.
        debug_assert!(digit.unsigned_abs() <= u16::MAX as u32);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: four disjoint pairs span both eight-element arrays.
        unsafe {
            use std::arch::aarch64::*;
            let d = vdup_n_s32(digit);
            for k in [0, 2, 4, 6] {
                let a = acc.as_mut_ptr().add(k);
                let w = vld1_s32(self.0.as_ptr().add(k));
                vst1q_s64(a, vmlal_s32(vld1q_s64(a), w, d));
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        // SAFETY: two unaligned four-lane groups cover the input and output.
        unsafe {
            use std::arch::x86_64::*;
            let d = _mm256_set1_epi32(digit);
            for i in [0, 4] {
                let p = acc.as_mut_ptr().add(i).cast();
                let w = _mm_loadu_si128(self.0.as_ptr().add(i).cast());
                let v = _mm256_mul_epi32(_mm256_cvtepi32_epi64(w), d);
                _mm256_storeu_si256(p, _mm256_add_epi64(_mm256_loadu_si256(p), v));
            }
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        for (a, w) in acc.iter_mut().zip(self.0) {
            *a += i64::from(w) * i64::from(digit);
        }
    }

    pub(crate) fn finish(acc: [i64; 8]) -> E4 {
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
    privacy: PrivacyMode,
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
        if weight == E4::ZERO {
            continue;
        }
        let ring = read(i);
        if privacy == PrivacyMode::ZkStructuralZeroSkip && ring == [0; PM60_D] {
            continue;
        }
        let w = Weight::new(weight);
        for (acc, v) in sums.iter_mut().zip(ring) {
            w.add(acc, v);
        }
    }
    core::array::from_fn(|i| out[i].add(Weight::finish(sums[i])))
}

/// Each worker owns a tile of columns. Stream consecutive rings of each
/// block into the same 32 KiB of accumulators, splitting its weight once.
fn weighted_matrix(
    terms: &mut Vec<CoeffRow>,
    base: &[[E4; PM60_D]],
    start: usize,
    blocks: &[(usize, E4)],
    read: &crate::pcs::RingReader<'_>,
    privacy: PrivacyMode,
) {
    const TILE: usize = 8;
    let weights: Vec<_> = blocks
        .iter()
        .filter(|(_, w)| *w != E4::ZERO)
        .map(|&(i, w)| (start + i, Weight::new(w)))
        .collect();
    let offset = terms.len();
    terms.resize(offset + base.len(), [[E4::ZERO; 2]; PM60_D]);
    terms[offset..]
        .par_chunks_mut(TILE)
        .enumerate()
        .for_each_init(
            || vec![[[0i64; 8]; PM60_D]; TILE],
            |sums, (tile, dst)| {
                let first = tile * TILE;
                for batch in weights.chunks(1 << 16) {
                    sums[..dst.len()].fill([[0; 8]; PM60_D]);
                    for &(i, weight) in batch {
                        for (r, row) in sums[..dst.len()].iter_mut().enumerate() {
                            let ring = read(i + first + r);
                            if privacy == PrivacyMode::ZkStructuralZeroSkip && ring == [0; PM60_D] {
                                continue;
                            }
                            for (a, d) in row.iter_mut().zip(ring) {
                                weight.add(a, d);
                            }
                        }
                    }
                    for (out, row) in dst.iter_mut().zip(sums.iter()) {
                        for (pair, &sum) in out.iter_mut().zip(row) {
                            pair[1] = pair[1].add(Weight::finish(sum));
                        }
                    }
                }
                for (out, b) in dst.iter_mut().zip(&base[first..]) {
                    for (pair, &x) in out.iter_mut().zip(b) {
                        pair[0] = x;
                    }
                }
            },
        );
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
    /// `A_inner` matrix LHS: `base[rho][c] = sum_k eta[k] * (M(A_{k,rho})^T u)[c]`, repeated over blocks.
    MatrixBlocks {
        seg_off: usize,
        cols: usize,
        /// `(block_ring_offset_relative_to_seg_off, block_weight)`
        blocks: Vec<(usize, E4)>,
        base: Vec<[E4; PM60_D]>,
    },
}

/// Prove a standalone folded PM60 receipt (`columns = 3`) on the host.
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
        PrivacyMode::default(),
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
    prove_with_width(
        engine, vk, statement, streams, privacy, profile, false, false, None,
    )
}

/// CPU-only K=1024 experiment. Keep the same opening digit limits and
/// reject an out-of-range sum before constructing the Z commitment.
pub fn prove_folded_1024(
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    prove_folded_1024_with_privacy(vk, statement, streams, PrivacyMode::default(), profile)
}

/// CPU-only K=1024 fold with the caller's local execution policy.
pub fn prove_folded_1024_with_privacy(
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    prove_with_width(
        None, vk, statement, streams, privacy, profile, true, false, None,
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
    prove_with_ports(
        engine, vk, statement, streams, privacy, profile, wide, use_b4, claimed, None,
    )
}

/// Masked PM60 proof with additional public linear claims on the linked rows.
pub fn prove_projected(
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    profile: TerminalProfile,
    projection: &dyn protocol::Projection,
) -> Result<Vec<u8>, ProveError> {
    prove_projected_with_engine(None, vk, statement, streams, profile, projection)
}

/// Use the same masked projected transcript with resident device products.
pub fn prove_projected_with_engine(
    engine: Option<&dyn FusedTableEngine>,
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    profile: TerminalProfile,
    projection: &dyn protocol::Projection,
) -> Result<Vec<u8>, ProveError> {
    if projection.columns() == 0 {
        return Err(ProveError::Layout);
    }
    prove_with_ports(
        engine,
        vk,
        statement,
        streams,
        PrivacyMode::default(),
        profile,
        projection.wide_panels(),
        false,
        None,
        Some(projection),
    )
}

// C and Z are each one global tree, including inter-table gaps, link
// pads and B4 auxiliary digits. Only their full-width bottom stripes
// pass through tree_batch. Y/G can still come from the host independently.
fn retainable_b4_trees(fl: &FoldedLayout, privacy: PrivacyMode) -> bool {
    privacy == PrivacyMode::ZkStructuralZeroSkip
        && [(&fl.w0_c_levels, fl.c_total), (&fl.w0_z_levels, fl.z_total)]
            .into_iter()
            .all(|(levels, len)| {
                levels.first().is_some_and(|&(seg, count, width, _)| {
                    count == len && seg.len == len && width == PCS_BLOCK
                })
            })
}

fn prove_with_ports(
    engine: Option<&dyn FusedTableEngine>,
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
    wide: bool,
    use_b4: bool,
    claimed: Option<[u8; 32]>,
    projection: Option<&dyn protocol::Projection>,
) -> Result<Vec<u8>, ProveError> {
    let s = &vk.srel;
    if streams.len() != s.tables.len() || streams.is_empty() || streams.len() > u16::MAX as usize {
        return Err(ProveError::Layout);
    }
    let active_rows: Vec<usize> = streams
        .iter()
        .map(|st| usize::try_from(st.total_rows()).map_err(|_| ProveError::Layout))
        .collect::<Result<_, _>>()?;
    let (l, b4) = if use_b4 {
        let (l, shape) =
            spliff_verify::b4_folded::bundle_layout(s, active_rows.clone(), statement, wide)
                .ok_or(ProveError::Layout)?;
        (l, Some(shape))
    } else {
        (
            Layout::for_folded(s, active_rows.clone(), statement, wide)
                .ok_or(ProveError::Layout)?,
            None,
        )
    };
    let fl = FoldedLayout::with_shapes(s, &l, b4.as_deref(), projection.map_or(0, |p| p.columns()))
        .ok_or(ProveError::Layout)?;
    let leaf_rings = fl.terminal_rings();
    if leaf_rings == 0 {
        return Err(ProveError::Size);
    }
    let z_digits = fl.z_digits;

    let routes = routes::Routes::new(engine, fl.w0_total);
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
    // Projection uses every word of the physical trace. Pin each immutable
    // identity hint matrix once and supply that exact view to both the
    // resident engine and the host, even if the original stream is stateful.
    let pinned;
    let views;
    let streams = if projection.is_some() && engine.is_some() {
        pinned = s
            .tables
            .iter()
            .zip(streams)
            .zip(&fl.n)
            .map(|((spec, &stream), &n)| crate::stage1::PackedHints::capture(spec, stream, n))
            .collect::<Vec<_>>();
        views = pinned
            .iter()
            .zip(streams)
            .map(|(view, &stream)| view.as_ref().map_or(stream, |v| v as &dyn TableInputStream))
            .collect::<Vec<_>>();
        &views[..]
    } else {
        pinned = Vec::new();
        streams
    };
    let mut resident = match engine {
        Some(eng) => match if use_b4 {
            eng.resident_b4_fold(s, &fl, streams, statement, privacy)
        } else {
            eng.resident_fold(s, &fl, streams, statement, privacy)
        } {
            Ok(state) => {
                routes.event("trace", "resident", "accepted");
                Some(state)
            }
            Err(ProveError::Unsupported) => None,
            Err(err) => return Err(err),
        },
        None => None,
    };
    let pw = if let Some(state) = &mut resident {
        let mut tables = Zeroizing::new(Vec::with_capacity(s.tables.len()));
        let mut maps = Vec::new();
        for t in 0..s.tables.len() {
            if let Some(Some(input)) = pinned.get(t) {
                let wr = fl.w_rings[t];
                let mut words = vec![0; PackedWitness::table_words(&fl, t, wr)?];
                input.link_rows(&mut words[..fl.n[t] * wr]);
                tables.push(words);
                continue;
            }
            // Projected columns are drawn after C, and can reference
            // words absent from the public Hotwire descriptors. Gather
            // the full physical row before that challenge in this case.
            let indices = if projection.is_some() {
                (0..u32::try_from(fl.w_rings[t]).map_err(|_| ProveError::Size)?).collect()
            } else {
                link_indices(s, t)
            };
            if projection.is_none() {
                let mut map = vec![usize::MAX; fl.w_rings[t]];
                for (slot, &i) in indices.iter().enumerate() {
                    map[i as usize] = slot;
                }
                maps.push(map);
            }
            let words = if indices.is_empty() {
                Vec::new()
            } else {
                state.link_words(t, &indices)?
            };
            tables.push(words);
            if tables[t].len() != PackedWitness::table_words(&fl, t, indices.len())? {
                return Err(ProveError::Layout);
            }
        }
        PackedWitness {
            s,
            l: &l,
            fl: &fl,
            tables: std::mem::take(&mut *tables),
            link_map: projection.is_none().then_some(maps),
        }
        .check_hotwire()?
    } else if let Some(eng) = engine.filter(|e| {
        // Native CPU engines use names such as spliff-cpu-avx2. Keep
        // their trace in 64-row planes through the matrix checks.
        let name = e.name();
        !name
            .strip_prefix("spliff-")
            .unwrap_or(name)
            .starts_with("cpu")
    }) {
        match PackedWitness::build_with_engine(eng, s, &l, &fl, streams, statement, privacy) {
            Ok(pw) => {
                routes.event("trace", "nonresident", "resident_declined");
                pw
            }
            Err(ProveError::Unsupported) => {
                routes.event("trace", "host", "unsupported");
                PackedWitness::build(s, &l, &fl, streams, statement)?
            }
            Err(err) => return Err(err),
        }
    } else {
        let reason = if engine.is_some() { "cpu" } else { "no_engine" };
        routes.event("trace", "host", reason);
        PackedWitness::build(s, &l, &fl, streams, statement)?
    };
    if timing {
        let host_words = pw.tables.iter().map(Vec::len).sum::<usize>();
        eprintln!(
            "folded resident={} k={} log_j={} host_w_bytes={} c_rings={} z_rings={} w0_rings={}",
            resident.is_some(),
            fl.k,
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

    let columns = if use_b4 { 5 } else { 3 };

    let mut tr = Transcript::new(&spliff_core::transcript::BEGIN_DOMAIN, &vk.vk_digest);
    let domain = if use_b4 && fl.k == 1024 && s.has_link_protocol() {
        spliff_verify::b4_folded::WIDE_DOMAIN
    } else if use_b4 {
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

    // Commit X_C before drawing J.
    let pcs_key = vk.pcs_key();
    let shape_w0 =
        spliff_verify::pcs::layers::Shape::new(fl.w0_total, true).ok_or(ProveError::Layout)?;
    // The public wide key is independent of the witness and transcript.
    // Grow its immutable spectrum cache concurrently with the B4 images.
    #[cfg(not(target_family = "wasm"))]
    if use_b4 && resident.is_some() {
        if let Some(layer) = spliff_verify::pcs::layers::Layer::new(shape_w0) {
            rayon::spawn(move || {
                spliff_verify::pcs::PcsKey::universal().freqs_for_width(layer.r_blk);
            });
        }
    }
    let (images, columns_b4) = if let Some(shapes) = &b4 {
        let mut columns = Vec::with_capacity(shapes.len());
        for shape in shapes {
            columns.push(match &mut resident {
                Some(state) => b4_folded::Columns::from_images(
                    state.b4_table_images(shape.table)?,
                    shape,
                    &fl,
                )?,
                None => b4_folded::Columns::compute(
                    engine.ok_or(ProveError::Unsupported)?,
                    privacy,
                    &fl,
                    shape,
                    &pw.tables[shape.table],
                )?,
            });
        }
        (Vec::new(), Some(columns))
    } else {
        let images = match &mut resident {
            Some(state) => {
                let images = state.images(&stage1_key(pcs_key))?;
                if images
                    .iter()
                    .any(|table| table.par_iter().any(|r| r.iter().any(|&v| v >= P60)))
                {
                    return Err(ProveError::Layout);
                }
                images
            }
            None => pw.compute_images(pcs_key, privacy),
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
    let images = Zeroizing::new(digits::split_images(images));
    let (link_bank, link_values) = layers::pads(fl.link_pads)?;
    let get_c = |i: usize| {
        if i >= fl.link_base {
            link_bank[i - fl.link_base]
        } else {
            match &columns_b4 {
                Some(columns) => fl
                    .c_segs
                    .iter()
                    .zip(columns)
                    .find_map(|(seg, cm)| {
                        let j = i.wrapping_sub(seg.offset);
                        (j < seg.len).then(|| cm.ring(j))
                    })
                    .unwrap_or([0; PM60_D]),
                None => c_ring(&fl, &images, i),
            }
        }
    };
    // Only full-width trees use device stripes.
    let full_width = |len| spliff_verify::pcs::block_width_for_tree(len) == PCS_BLOCK;
    let cache_b4 = use_b4
        && retainable_b4_trees(&fl, privacy)
        && resident.as_ref().is_some_and(|gpu| gpu.supports_b4_w0());
    let retain = |len| (!use_b4 || cache_b4) && full_width(len);
    if let Some(gpu) = resident.as_mut().filter(|_| retain(fl.c_total)) {
        gpu.retain_w0(W0Source::C);
    }
    let levels = PcsTree::source_levels(
        pcs_key,
        fl.c_total,
        &get_c,
        resident.as_deref_mut(),
        privacy,
        &[],
    )?;
    let tree_c = layers::hide_tree(levels, pcs_key, &[], privacy)?;
    extra_roots.extend_from_slice(&tree_c.root);
    tr.absorb_rings(b"folded/u-c", &tree_c.root);
    let stage1 = tr.squeeze_digest(b"folded/stage1");
    for table in &mut tables {
        table.stage1_digest = stage1;
    }

    mark("commit_c");
    // Draw the three-factor Bin1 projection and run the nonlinear links.
    let j_mat = TensorBin1::new(&mut tr, fl.log_j).ok_or(ProveError::Layout)?;
    let mut link_ledger = Ledger::default();
    let link_op = if fl.non_linear {
        let mut lp = LinkProver {
            batches: None,
            pw: &pw,
            sparse: None,
            polys: Vec::new(),
            rounds: Default::default(),
            columns: Vec::new(),
            registers: Vec::new(),
            partials: Vec::new(),
        };
        lp.registers = s
            .twist_memories
            .iter()
            .enumerate()
            .map(|(i, mem)| {
                if mem.addr_chunks.is_empty() {
                    lp.memory(i, 0)
                } else {
                    None
                }
            })
            .collect();
        let mut session = protocol::Session::prove(&mut lp, &link_values);
        let op = protocol::projected_links(s, &l, &mut tr, &mut session, projection)
            .ok_or(ProveError::Sumcheck)?;
        if session.pads() != fl.link_pads {
            return Err(ProveError::Layout);
        }
        sink.extend(session.wire);
        link_ledger = session.ledger;
        Some(op)
    } else {
        None
    };

    mark("links");
    // Commit the projection, global Gram matrix and Gram pads before alpha.
    let rounds = engine.and_then(|e| e.column_rounds());
    let mut prepared_key = None;
    let (y_vals, g_vals) = match (&mut resident, rounds) {
        (Some(state), _) if cache_b4 => {
            // The public key expansion is independent of the projection.
            // Run it while the device computes Y and G, before the CPU
            // workers are needed for packing tree levels.
            let shapes = b4.as_deref().ok_or(ProveError::Layout)?;
            let slot = &mut prepared_key;
            rayon::in_place_scope(|scope| {
                scope.spawn(move |_| *slot = Some(b4_folded::linear_key(shapes)));
                state.project(&j_mat)
            })?
        }
        (Some(state), _) => state.project(&j_mat)?,
        (None, Some(device)) => device.project(&j_mat)?,
        (None, None) => {
            let (y, g) = rayon::join(
                || {
                    let _y = spliff_verify::profile::Span::new("y");
                    // Amortize unpacking and SGEMM over a wide panel. The
                    // resident and device-owned paths above keep priority.
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    if fl.k >= 64 && j_mat.l3 >= 8 {
                        return crate::accelerate::tensor(&fl, &pw.tables, &j_mat);
                    }
                    if use_b4 && s.tables.len() == 1 && j_mat.l3 >= 6 {
                        b4_folded::project(&fl, &pw.tables[0], &j_mat)
                    } else {
                        pw.compute_y(&j_mat)
                    }
                },
                || {
                    let _g = spliff_verify::profile::Span::new("g");
                    pw.compute_gram()
                },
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
    // Each column has 12 live rings followed by four zero rings.
    // Each worker writes both planes of a whole column in order.
    let (lo, hi) =
        x_ygz[fl.y_seg.offset..][..2 * fl.y_stride_rings].split_at_mut(fl.y_stride_rings);
    lo.par_chunks_exact_mut(Y_COLUMN_RINGS)
        .zip(hi.par_chunks_exact_mut(Y_COLUMN_RINGS))
        .zip(y_vals.par_chunks_exact(BIN1_R))
        .try_for_each(|((lo, hi), values)| {
            for ((a, b), &v) in lo
                .as_flattened_mut()
                .iter_mut()
                .zip(hi.as_flattened_mut())
                .zip(values)
            {
                [*a, *b] = decomp_y_1024(v).ok_or(ProveError::InvalidRow)?;
            }
            Ok::<_, ProveError>(())
        })?;
    // Each G digit plane has the same packed lower triangle.
    let planes = &mut x_ygz[fl.g_seg.offset..][..G_DIGITS * fl.g_stride_rings];
    let (d0, rest) = planes.split_at_mut(fl.g_stride_rings);
    let (d1, rest) = rest.split_at_mut(fl.g_stride_rings);
    let (d2, d3) = rest.split_at_mut(fl.g_stride_rings);
    (
        d0.as_flattened_mut().par_iter_mut(),
        d1.as_flattened_mut().par_iter_mut(),
        d2.as_flattened_mut().par_iter_mut(),
        d3.as_flattened_mut().par_iter_mut(),
        g_vals.par_iter(),
    )
        .into_par_iter()
        .try_for_each(|(a, b, c, d, &gv)| {
            [*a, *b, *c, *d] = decomp_g_u64(gv).ok_or(ProveError::InvalidRow)?;
            Ok::<_, ProveError>(())
        })?;
    let (gram_bank, gram_values) = layers::pads(7 + 2 * fl.gram_vars())?;
    x_ygz[fl.mask_seg.offset..][..fl.mask_seg.len].copy_from_slice(&gram_bank);
    let levels = if use_b4 && resident.is_some() {
        if let Some(gpu) = resident.as_mut().filter(|_| cache_b4 && full_width(fl.ygz_total)) {
            gpu.retain_b4_yg();
        }
        let mut levels = PcsTree::source_levels(
            pcs_key,
            x_ygz.len(),
            &|i| x_ygz[i],
            resident.as_deref_mut(),
            privacy,
            &[],
        )?;
        levels[0] = x_ygz;
        levels
    } else {
        PcsTree::build_levels(pcs_key, x_ygz, privacy)
    };
    let tree_ygz = layers::hide_tree(levels, pcs_key, &[], privacy)?;
    extra_roots.extend_from_slice(&tree_ygz.root);
    tr.absorb_rings(b"folded/u-ygz", &tree_ygz.root);

    // Fold at alpha. Only B4 commits Z under a separate root.
    mark("commit_yg");
    let alpha = draw_alpha(&mut tr, fl.k);
    let z_tables = Zeroizing::new(match (&mut resident, rounds) {
        (Some(state), _) => state.fold(&alpha)?,
        (None, Some(device)) => device.fold(&alpha)?,
        (None, None) if privacy == PrivacyMode::ZkConstantTime => pw.compute_z_dense(&alpha)?,
        (None, None) if wide || use_b4 => pw.compute_z_wide(&alpha)?,
        (None, None) => pw.compute_z(&alpha),
    });
    mark("fold");
    drop(pw);
    if z_tables.len() != s.tables.len()
        || z_tables
            .iter()
            .enumerate()
            .any(|(t, v)| v.len() != fl.p_cnt[t] * s.tables[t].num_wires as usize)
    {
        return Err(ProveError::InvalidRow);
    }
    let responses = match (&b4, &columns_b4) {
        (Some(shapes), Some(columns)) => {
            let mut values = Vec::with_capacity(shapes.len());
            for (shape, cm) in shapes.iter().zip(columns) {
                let z = &z_tables[shape.table];
                values.push(b4_folded::Responses::new(
                    shape,
                    cm,
                    z,
                    &alpha,
                    privacy,
                    || {
                        let gpu = resident.as_deref_mut().ok_or(ProveError::Unsupported)?;
                        if shapes.len() == 1 {
                            gpu.b4_contractions(z)
                        } else {
                            gpu.b4_table_contractions(shape.table, z)
                        }
                    },
                )?);
            }
            mark("b4_quotients");
            Some((shapes, values))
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
            .map(|(z, spec)| ZDigits::new(z, spec.num_wires as usize, z_digits))
            .collect::<Option<Vec<_>>>()
            .ok_or(ProveError::InvalidRow)?
    };
    // Only the B4 reader needs raw Z for later PCS layers. Keep its
    // ownership separate so PM60 can release the unfolded rows early.
    let (b4_rows, pm_rows) = if use_b4 {
        (z_tables, Zeroizing::new(Vec::new()))
    } else {
        (Zeroizing::new(Vec::new()), z_tables)
    };
    let z_tables = if use_b4 { &*b4_rows } else { &*pm_rows };
    let get_z = |i: usize| match &responses {
        Some((shapes, values)) => shapes
            .iter()
            .zip(values)
            .find_map(|(shape, v)| {
                (i.wrapping_sub(shape.z.offset) < shape.z.len
                    || i.wrapping_sub(shape.aux.offset) < shape.aux.len)
                    .then(|| v.ring(shape, &fl, &b4_rows[shape.table], i))
            })
            .unwrap_or([0; PM60_D]),
        None => z_ring(&fl, &z_planes, i),
    };
    let tree_z = if use_b4 {
        if let Some(gpu) = resident.as_mut().filter(|_| retain(fl.z_total)) {
            gpu.retain_w0(W0Source::Z);
        }
        let levels = PcsTree::source_levels(
            pcs_key,
            fl.z_total,
            &get_z,
            resident.as_deref_mut(),
            privacy,
            &[],
        )?;
        let tree = layers::hide_tree(levels, pcs_key, &[], privacy)?;
        extra_roots.extend_from_slice(&tree.root);
        tr.absorb_rings(b"folded/u-z", &tree.root);
        Some(tree)
    } else {
        // PM60 binds Z directly in W0. A device may retain the bottom
        // stripes for projection. There is no Z tree to finish on the host.
        #[cfg(not(target_family = "wasm"))]
        if let Some(gpu) = resident.as_deref_mut().filter(|_| retain(fl.z_total)) {
            gpu.retain_w0(W0Source::Z);
            PcsTree::device_level(pcs_key, fl.z_total, &get_z, gpu, None)?;
        }
        None
    };
    let mut pending_w0 = resident.and_then(|gpu| gpu.finish_w0());
    let cached = if use_b4 {
        pending_w0.take().map(|cache| (&fl, cache))
    } else {
        None
    };
    mark("commit_z");
    // W0 binds the two earlier trees and the Z input before the Gram challenges.
    let get_w0 = |i: usize| {
        let off = i.wrapping_sub(fl.w0_z_levels[0].0.offset);
        if off < fl.z_total {
            return get_z(off);
        }
        for (levels, tree, ulo) in [
            (&fl.w0_c_levels, &tree_c, fl.w0_c_ulo),
            (&fl.w0_ygz_levels, &tree_ygz, fl.w0_ygz_ulo),
        ]
        .into_iter()
        .chain(
            tree_z
                .as_ref()
                .map(|tree| (&fl.w0_z_levels, tree, fl.w0_z_ulo)),
        ) {
            let off = i.wrapping_sub(ulo.offset);
            if off < ulo.len {
                return tree.root_lo[off];
            }
            for (d, &(seg, len, _, _)) in levels.iter().enumerate() {
                let off = i.wrapping_sub(seg.offset);
                if off < len {
                    if d == 0 && off < fl.c_total && seg.offset == fl.w0_c_levels[0].0.offset {
                        return get_c(off);
                    }
                    return tree.levels[d][off];
                }
            }
        }
        [0; PM60_D]
    };
    let w0 = layers::Committed::new(
        pcs_key, shape_w0, &get_w0, profile, privacy, engine, cached, routes,
    )?;
    let host_reason = routes::w0_host_reason(
        use_b4,
        s.tables.len(),
        privacy,
        fl.w0_total,
        w0.resident.is_some(),
    );
    let device = w0.resident.as_deref().filter(|_| host_reason.is_none());
    let planes: Vec<_> = (0..s.tables.len()).map(|t| W0Z::table(&fl, t)).collect();
    extra_roots.extend_from_slice(&w0.roots);
    tr.absorb_rings(b"folded/u-0", &w0.roots);
    mark("commit_w0");

    // Gram sumcheck for (V6) and (V7) over E4.
    let lambda: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/gram-lam"));
    let mu: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/gram-mu"));
    let gamma_diag = tr.draw_e4(b"folded/gram-diag");

    // Compute `alpha_lam`, `alpha_mu`, and `v_gram_start` from `G`.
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
    // Partition by contiguous intervals in the packed lower triangle.
    let mut g_weights = vec![[E4::ZERO; PM60_D]; fl.g_stride_rings];
    let (g_w_sum, v_gram_start) = g_weights.as_flattened_mut()[..g_vals.len()]
        .par_chunks_mut(4096)
        .enumerate()
        .map(|(i, chunk)| {
            let first = i * 4096;
            let mut a = ((8 * first + 1).isqrt() - 1) / 2;
            let mut b = first - a * (a + 1) / 2;
            let mut sum = E4::ZERO;
            let mut value = E4::ZERO;
            for (w, &g) in chunk.iter_mut().zip(&g_vals[first..]) {
                *w = if a == b {
                    alpha_lam[a].mul(alpha_mu[a].sub(gamma_diag))
                } else {
                    alpha_lam[a]
                        .mul(alpha_mu[b])
                        .add(alpha_lam[b].mul(alpha_mu[a]))
                };
                sum = sum.add(*w);
                value = value.add(w.scale(g));
                if b == a {
                    a += 1;
                    b = 0;
                } else {
                    b += 1;
                }
            }
            (sum, value)
        })
        .reduce(
            || (E4::ZERO, E4::ZERO),
            |(a, b), (c, d)| (a.add(c), b.add(d)),
        );
    let mut claim = v_gram_start;
    let v_gram_start = v_gram_start.add(gram_values[0]);
    sink.push_e4(v_gram_start);
    tr.absorb_e4(&v_gram_start);

    // Bind the low V bits within each panel, then panels within each
    // table, then tables. Each segment has an implicit all-zero suffix.
    let mut empty = spliff_verify::pcs::E4Cursor::new(&[]);
    let mut gram = protocol::Session::prove(&mut empty, &gram_values);
    let mut state = gram_begin(&mut gram, &mut tr, v_gram_start, fl.gram_vars());
    let mut step = |[zero, two]: [E4; 2], claim: &mut E4| {
        let x = gram.prove_step(&mut tr, &mut state, &mut [zero, claim.sub(zero), two])?;
        *claim = e4_sc_next(*claim, zero, two, x);
        Some(x)
    };
    let mut begun = false;
    let accelerated = device.map(|gpu| {
        let tables: Vec<_> = s
            .tables
            .iter()
            .enumerate()
            .map(|(t, spec)| W0GramTable {
                z: planes[t],
                panels: fl.p_cnt[t],
                rows: fl.v_cnt[t],
                spec,
                partial: fl.has_partial[t],
            })
            .collect();
        let input = W0Gram {
            z: planes[0],
            panels: fl.p_cnt[0],
            rows: fl.v_cnt[0],
            spec: &tables,
            lambda: &lambda,
            mu: &mu,
            diag: gamma_diag,
        };
        gpu.gram(&input, &mut |msg| {
            begun = true;
            step(msg, &mut claim)
        })
    });
    let [val_f, val_g_raw] = match accelerated {
        None | Some(Err(ProveError::Unsupported)) if !begun => {
            let reason = host_reason.unwrap_or("unsupported");
            routes.event("gram_sumcheck", "host", reason);
            host_gram(&fl, s, z_tables, lambda, mu, gamma_diag, privacy, |grid| {
                let msg = grid.message(claim).ok_or(ProveError::Sumcheck)?;
                step(msg, &mut claim).ok_or(ProveError::Sumcheck)
            })?
        }
        Some(result) => {
            let values = result?;
            routes.event("gram_sumcheck", "resident", "accepted");
            values
        }
        None => return Err(ProveError::Sumcheck),
    };
    if state.r.len() != fl.gram_vars() || val_f.mul(val_g_raw) != claim {
        return Err(ProveError::Sumcheck);
    }
    let r_gram = state.r.clone();
    let (val_f, val_g) =
        gram_finish(&mut gram, &mut tr, state, val_f, val_g_raw).ok_or(ProveError::Sumcheck)?;
    sink.extend(gram.wire);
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
    let val_g = val_g.add_public(gamma_diag.mul(ind_valid));

    mark("gram_sumcheck");
    // Draw the linear-check challenges in verifier order.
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
        .map(|shapes| shapes.iter().map(|shape|
            spliff_verify::b4_folded::Weights::draw(&mut tr, shape.rings())).collect::<Vec<_>>());
    let gamma_0 = tr.draw_e4(b"folded/w0-batch");
    let gram_coin = tr.draw_e4(b"folded/gram-ledger");
    let link_coin = tr.draw_e4(b"folded/link-ledger");
    let gram_pads = gram_terms(&gram.ledger, &val_f, &val_g, gamma_0, gram_coin);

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

    // Build the target and ring operators for the six coefficient rounds.
    let mut target_0 = gram.ledger.rhs.mul(gram_coin);
    let mut g_pow = E4::ONE;
    let mut ops: Vec<RingOp> = Vec::new();
    let c0_off = fl.w0_c_levels[0].0.offset;
    let y0_off = fl.w0_ygz_levels[0].0.offset;
    ops.push(RingOp::MatrixBlocks {
        seg_off: y0_off + fl.mask_seg.offset,
        cols: fl.mask_seg.len,
        blocks: vec![(0, E4::ONE)],
        base: PadCodec::WIDE.weight_rings(&gram_pads, fl.mask_seg.len),
    });

    let eq_gv = eq_e4(r_gv);
    let eq_gp = eq_e4(r_gp);

    // Eq 0 & Eq 1: Gram `val_f` (`lambda`) and `val_g` (`mu`) on `X_Z`:
    {
        let g_f = g_pow;
        target_0 = target_0.add(g_f.mul(val_f.c));
        g_pow = g_pow.mul(gamma_0);
        let g_g = g_pow;
        target_0 = target_0.add(g_g.mul(val_g.c));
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
        let mut g_base = g_weights;
        g_base.as_flattened_mut()[..g_vals.len()]
            .par_iter_mut()
            .for_each(|dst| *dst = g_pow.mul(*dst));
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
    for (t, wire_w) in lin_wire_w.into_iter().enumerate() {
        target_0 = target_0.add(g_pow.mul(lin_rhs[t]));
        let eq_lp = eq_e4(&r_lin_p[t]);
        ops.push(RingOp::TensorZ {
            t,
            pack: 1,
            panel_w: eq_lp[..fl.p_cnt[t]].to_vec(),
            wire_w,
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
    if let (Some(shapes), Some(weights)) = (&b4, &weights) {
        let key = prepared_key.unwrap_or_else(|| b4_folded::linear_key(shapes));
        for (shape, weights) in shapes.iter().zip(weights) {
            b4_folded::linear_ops(
                &mut ops,
                shape,
                &fl,
                weights,
                &eq_e4(&r_c_p[shape.table]),
                &alpha_bc,
                &beta_c,
                &u_c_vec,
                g_pow,
                &key,
                w0.resident.as_deref(),
            )?;
            g_pow = g_pow.mul(gamma_0);
        }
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

            // Subtract the X_C contribution.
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
        // Subtract the Y contribution in X_YGZ.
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
                y_blocks.push((d * fl.y_stride_rings + a * Y_COLUMN_RINGS, sd.mul(ab)));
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

    // Equation (V8-pad) enforces zero wires and panels in the padding of X_Z.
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
        let rhs_link = link_target(&alpha, &beta_link, &op.z).add(link_coin.mul(link_ledger.rhs));
        let terms = link_terms(&link_ledger, &op, &alpha, &beta_link, link_coin);
        let cols = link_bank.len();
        ops.push(RingOp::MatrixBlocks {
            seg_off: c0_off + fl.link_base,
            cols,
            blocks: vec![(0, g_pow)],
            base: PadCodec::WIDE.weight_rings(&terms, cols),
        });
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
    ]
    .into_iter()
    .chain(
        tree_z
            .as_ref()
            .map(|tree| (&fl.w0_z_levels, &z_tparams, &tree.root, fl.w0_z_ulo)),
    ) {
        for (d, tp) in params.iter().enumerate() {
            let (seg_cur, len, rb, mp) = lvls[d];
            let seg_next = lvls.get(d + 1).map(|x| x.0);
            let cols = if seg_next.is_none() { len } else { rb };
            let eq_rb = eq_e4(&tp.r_b);
            let base = adj.key_columns(pcs_key, cols, &tp.eta);
            let stride = cols.next_power_of_two();
            let tail_cols = if seg_next.is_some() {
                len - (tp.m_cur - 1) * rb
            } else {
                cols
            };
            if tail_cols < cols {
                let full_blocks: Vec<(usize, E4)> = (0..tp.m_cur - 1)
                    .map(|j| (j * stride, g_pow.mul(eq_rb[j])))
                    .collect();
                let tail = base[..tail_cols].to_vec();
                if !full_blocks.is_empty() {
                    ops.push(RingOp::MatrixBlocks {
                        seg_off: seg_cur.offset,
                        cols,
                        blocks: full_blocks,
                        base,
                    });
                }
                let last = tp.m_cur - 1;
                ops.push(RingOp::MatrixBlocks {
                    seg_off: seg_cur.offset,
                    cols: tail_cols,
                    blocks: vec![(last * stride, g_pow.mul(eq_rb[last]))],
                    base: tail,
                });
            } else {
                let blocks: Vec<(usize, E4)> = (0..tp.m_cur)
                    .map(|j| (j * stride, g_pow.mul(eq_rb[j])))
                    .collect();
                ops.push(RingOp::MatrixBlocks {
                    seg_off: seg_cur.offset,
                    cols,
                    blocks,
                    base,
                });
            }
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
    let mut w0_claim = target_0;
    let mut public_claim = target_0;
    let mut mask = layers::LinearMask::new(&w0.linear, &mut public_claim);
    let w0_rounds = 6 + s_pad.ilog2() as usize;
    sink.reserve(2 * w0_rounds);
    let mut r_0 = Vec::with_capacity(w0_rounds);
    let mut step = |[zero, two]: [E4; 2], claim: &mut E4, point: &mut Vec<E4>| {
        let x = mask.round(&mut tr, &mut sink, b"folded/w0-sc", claim, zero, two)?;
        point.push(x);
        Some(x)
    };
    let accelerated = device.and_then(|gpu| {
        let tensor = W0TableTensor {
            j: &j_mat,
            planes: &planes,
        };
        let input = W0Linear {
            rings: fl.w0_total,
            matrices: w0_matrices(&mut ops, &planes)?,
            z: planes[0],
            j: &tensor,
            eta: &eta_j,
            beta: &j_weights,
        };
        Some(gpu.linear(&input, &mut |msg| step(msg, &mut w0_claim, &mut r_0)))
    });
    let [l_0, val_0] = match accelerated {
        None | Some(Err(ProveError::Unsupported)) if r_0.is_empty() => {
            let reason = host_reason.unwrap_or(if accelerated.is_none() {
                "matrix_layout"
            } else {
                "unsupported"
            });
            routes.event("linear_sumcheck", "host", reason);
            host_linear(
                &fl,
                s,
                ops,
                &get_w0,
                privacy,
                &b4_rows,
                pm_rows,
                &z_planes,
                pending_w0,
                Projection::new(&j_mat, &eta_j),
                j_weights,
                &mut r_0,
                |grid, point| {
                    let msg = grid.message(w0_claim).ok_or(ProveError::Sumcheck)?;
                    step(msg, &mut w0_claim, point).ok_or(ProveError::Sumcheck)
                },
            )?
        }
        Some(result) => {
            let values = result?;
            routes.event("linear_sumcheck", "resident", "accepted");
            values
        }
        None => return Err(ProveError::Sumcheck),
    };
    if r_0.len() != w0_rounds || l_0.mul(val_0) != w0_claim {
        return Err(ProveError::Sumcheck);
    }
    mark("linear_sumcheck");
    let replay = w0.replay_bank.is_some();
    let on_device = w0.resident.is_some();
    let open = |reader: Option<&crate::pcs::RingReader<'_>>| {
        layers::prove(
            engine,
            pcs_key,
            &mut tr,
            &mut extra_roots,
            &mut sink,
            w0,
            reader,
            r_0,
            l_0,
            public_claim,
            profile,
            privacy,
        )
    };
    let opening = if replay {
        open(Some(&get_w0))?
    } else {
        let inputs = (
            responses, columns_b4, images, b4_rows, z_planes, tree_z, tree_ygz, tree_c,
        );
        if on_device {
            // No replay can read these buffers. Overlap their zeroization
            // with the first device opening and join before returning.
            rayon::in_place_scope(|scope| {
                scope.spawn(move |_| drop(inputs));
                open(None)
            })?
        } else {
            drop(inputs);
            open(None)?
        }
    };
    debug_assert_eq!(opening.leaf.weights.len(), leaf_rings);
    mark("layers");
    // Bind the folded transcript to the three-tie terminal opening.
    let folded_anchor = tr.squeeze_digest(b"folded/terminal-bind");
    let mut rng = crate::entropy()?;
    let sumcheck_rounds = sink.finish();
    if u16::try_from(sumcheck_rounds.len()).is_err() || u16::try_from(extra_roots.len()).is_err() {
        return Err(ProveError::Layout);
    }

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
    let data_rings = opening.data.len();
    let mut x_flat = crate::terminal_buffer(profile, data_rings, 0);
    x_flat.extend(opening.data.iter().flatten().copied().map(i64::from));
    let term_width = data_rings + spliff_verify::sumcheck::bank_width(profile, 0, false);
    let term_key = vk.terminal_key_for_width(term_width);
    let cm = terminal::commit(term_key, &mut x_flat, profile, 0, &mut rng)?;
    proof.root_commitment = cm.root;
    proof.cascade_commitments = extra_roots;
    let mut term_tr = spliff_verify::terminal::begin(&proof);
    term_tr.absorb_bytes(b"folded-anchor", &folded_anchor);
    let (rows, rhs) = build_leaf_terminal_rows(pcs_key, &proof, &mut term_tr, &opening.leaf)
        .ok_or(ProveError::Sumcheck)?;
    terminal::open(
        term_key, &mut proof, term_tr, &rows, rhs, &x_flat, cm.exact, rng,
    )
    .ok_or(ProveError::Response)?;
    let bytes = proof.to_bytes();
    mark("terminal");
    Ok(bytes)
}

// C, auxiliary, Y/G, link pads and tree blocks already have absolute
// offsets. Resolve each remaining tensor against its own physical Z plane.
// Keep table ids intact in case the device declines before the first bind.
fn w0_matrices<'a>(ops: &'a mut [RingOp], planes: &[W0Z]) -> Option<Vec<W0Matrix<'a>>> {
    if planes.len() == 1 {
        return b4_folded::matrices(ops, planes[0]);
    }
    let mut matrices = Vec::with_capacity(ops.len());
    for op in ops {
        if let RingOp::TensorZ {
            t,
            pack: 1,
            panel_w,
            wire_w,
            tau_w,
            scale,
        } = op
        {
            let z = planes.get(*t)?;
            wire_w.resize(z.panel * PM60_D, E4::ZERO);
            let mut blocks = Vec::with_capacity(TAU * panel_w.len());
            for (j, &tau) in tau_w.iter().enumerate() {
                let weight = tau.mul(*scale);
                for (p, &panel) in panel_w.iter().enumerate() {
                    if panel != E4::ZERO {
                        blocks.push((z.start + j * z.plane + p * z.panel, weight.mul(panel)));
                    }
                }
            }
            matrices.push(W0Matrix {
                base: wire_w.as_chunks::<PM60_D>().0,
                blocks,
            });
        } else {
            matrices.extend(b4_folded::matrices(core::slice::from_mut(op), planes[0])?);
        }
    }
    Some(matrices)
}

fn host_gram(
    fl: &FoldedLayout,
    s: &SrelBundle,
    z_tables: &[Vec<Row>],
    lambda: [E4; TAU],
    mu: [E4; TAU],
    gamma_diag: E4,
    privacy: PrivacyMode,
    mut round: impl FnMut(ProductGrid) -> Result<E4, ProveError>,
) -> Result<[E4; 2], ProveError> {
    let panels: Vec<_> = (0..s.tables.len())
        .flat_map(|t| (0..fl.p_cnt[t]).map(move |p| (t, p)))
        .collect();
    let wl = lambda.map(Weight::new);
    let wm = mu.map(Weight::new);
    let panel = |i: usize, v: &mut Pairs, wire_fg: &mut Pairs| {
        let (t, p) = panels[i];
        let spec = &s.tables[t];
        let nw = spec.num_wires as usize;
        let z = &z_tables[t][p * nw..(p + 1) * nw];
        wire_fg.clear();
        wire_fg.reserve(nw);
        for wire in z {
            if privacy == PrivacyMode::ZkStructuralZeroSkip && *wire == [0; TAU] {
                wire_fg.push([E4::ZERO; 2]);
                continue;
            }
            let mut acc_l = [0i64; 8];
            let mut acc_m = [0i64; 8];
            for j in 0..TAU {
                let d = i32::from(wire[j]);
                wl[j].add(&mut acc_l, d);
                wm[j].add(&mut acc_m, d);
            }
            wire_fg.push([Weight::finish(acc_l), Weight::finish(acc_m)]);
        }
        let add_scaled = |acc: &mut [E4; 2], term: [E4; 2], coeff: i64| match coeff {
            0 => {}
            1 => {
                acc[0] = acc[0].add(term[0]);
                acc[1] = acc[1].add(term[1]);
            }
            -1 => {
                acc[0] = acc[0].sub(term[0]);
                acc[1] = acc[1].sub(term[1]);
            }
            2 => {
                acc[0] = acc[0].add(term[0].add(term[0]));
                acc[1] = acc[1].add(term[1].add(term[1]));
            }
            -2 => {
                acc[0] = acc[0].sub(term[0].add(term[0]));
                acc[1] = acc[1].sub(term[1].add(term[1]));
            }
            c if c > 0 => {
                let m = c as u64;
                let s = if m < P60 { m } else { m % P60 };
                acc[0] = acc[0].add(term[0].scale(s));
                acc[1] = acc[1].add(term[1].scale(s));
            }
            c => {
                let m = c.unsigned_abs();
                let s = if m < P60 { m } else { m % P60 };
                acc[0] = acc[0].sub(term[0].scale(s));
                acc[1] = acc[1].sub(term[1].scale(s));
            }
        };
        v.clear();
        v.reserve(fl.v_cnt[t]);
        let [f1, g1] = wire_fg[1];
        for &[f, g] in wire_fg.iter() {
            v.push([f, g.sub(gamma_diag)]);
            if fl.has_partial[t] {
                v.push([f1.sub(f), g1.sub(g).sub(gamma_diag)]);
            }
        }
        for g in spec.constraints.iter().filter(|g| !g.is_linear()) {
            if let Some(product) = g.bilinear() {
                for form in product.cone_forms() {
                    let mut fg = [E4::ZERO; 2];
                    for (ix, coeff) in form {
                        add_scaled(&mut fg, wire_fg[ix as usize], coeff);
                    }
                    v.push([fg[0], fg[1].sub(gamma_diag)]);
                }
                continue;
            }
            let mut fg = [E4::ZERO; 2];
            for (ix, coeff) in g.coefficients() {
                add_scaled(&mut fg, wire_fg[ix as usize], coeff);
            }
            v.push([fg[0], fg[1].sub(gamma_diag)]);
            if let Some((a, b)) = g.mul_pair {
                let [fa, ga] = wire_fg[a as usize];
                let [fb, gb] = wire_fg[b as usize];
                let f2 = fg[0].add(fg[0]);
                let g2 = fg[1].add(fg[1]);
                v.push([fa.add(fb).sub(f2), ga.add(gb).sub(g2).sub(gamma_diag)]);
            }
        }
    };
    // For large cones stream early rounds, keeping the persistent table
    // below 2^23 pairs (512 MiB). Each worker needs just one panel of scratch.
    let mut early = Vec::with_capacity(fl.v_bits);
    let mut workers = Vec::new();
    while early.len() < fl.v_bits
        && (0..s.tables.len())
            .map(|t| fl.v_cnt[t].div_ceil(1 << early.len()) * fl.p_cnt[t])
            .sum::<usize>()
            > 1 << 23
    {
        let grid = replay_grid(&mut workers, panels.len(), &early, panel);
        early.push(round(grid)?);
    }
    drop(workers);
    let mut groups: Vec<_> = (0..panels.len())
        .into_par_iter()
        .map_init(Vec::new, |wires, i| {
            let mut v = Vec::new();
            panel(i, &mut v, wires);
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
        } else if axis == 1 {
            groups = vec![groups.into_iter().map(|v| v[0]).collect()];
        }
    }
    Ok(groups[0][0])
}

fn host_linear(
    fl: &FoldedLayout,
    s: &SrelBundle,
    ops: Vec<RingOp>,
    get_w0: &crate::pcs::RingReader<'_>,
    privacy: PrivacyMode,
    b4_rows: &[Vec<Row>],
    pm_rows: Zeroizing<Vec<Vec<Row>>>,
    z_planes: &[ZDigits],
    pending_w0: Option<Box<dyn crate::stage1::W0Contraction + '_>>,
    projection: Projection<'_>,
    j_weights: [E4; TAU],
    r_0: &mut Vec<E4>,
    mut bind_round: impl FnMut(ProductGrid, &mut Vec<E4>) -> Result<E4, ProveError>,
) -> Result<[E4; 2], ProveError> {
    let use_b4 = !b4_rows.is_empty();
    let z_tables = if use_b4 { b4_rows } else { pm_rows.as_slice() };
    let z_digits = fl.z_digits;
    let c0_off = fl.w0_c_levels[0].0.offset;
    let z0_off = fl.w0_z_levels[0].0.offset;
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
                let _span = spliff_verify::profile::Span::new("weighted_sparse");
                let sums = entries
                    .par_chunks(chunk_size)
                    .map(|v| weighted_rings(v.iter().copied(), get_w0, privacy))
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
                let _span = spliff_verify::profile::Span::new("weighted_matrix");
                weighted_matrix(&mut terms, &base[..cols], seg_off, &blocks, get_w0, privacy);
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
                let _span = spliff_verify::profile::Span::new("weighted_tensor");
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
                        // Use Z directly before binding the digit axis.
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
                                    if privacy == PrivacyMode::ZkStructuralZeroSkip
                                        && *v == [0; TAU]
                                    {
                                        continue;
                                    }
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
    let mut j_terms = projection.coefficients(fl, z_tables, &j_weights, privacy);
    drop(pm_rows);
    for round in 0..6 {
        let n = PM60_D >> round;
        let grid = terms
            .par_iter()
            .chain(j_terms.par_iter())
            .map(|v| prefix_grid(&v[..n]))
            .reduce(ProductGrid::default, ProductGrid::add);
        let x = bind_round(grid, r_0)?;
        terms
            .par_iter_mut()
            .chain(j_terms.par_iter_mut())
            .for_each(|v| bind_pairs(&mut v[..n], x));
    }
    let left: Vec<_> = terms.into_iter().map(|v| v[0][0]).collect();
    let eq0_c: [E4; PM60_D] = eq_e4(r_0).try_into().unwrap();
    let projected = match pending_w0 {
        Some(gpu) => gpu.contract(&eq0_c)?,
        None => W0Projection::default(),
    };
    if (!projected.c.is_empty() && projected.c.len() != fl.c_total)
        || (!projected.z.is_empty() && projected.z.len() != fl.z_total)
    {
        return Err(ProveError::Layout);
    }
    let j_cur = projection.complete(fl, j_terms);
    let eq_digits = eq0_c.map(Weight::new);
    // A full aligned Z plane can be summed over columns and digits
    // until the low ring bits have been bound. B4 has additional
    // equations on these rings and uses the ordinary scatter.
    let z_table = |t: usize| z_window::ZTable {
        digits: &z_planes[t],
        privacy,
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
                let len = fl.z_segs[t].len / chunk_size;
                compact[first..first + len].fill(Some(t));
                active -= (z_digits * TAU - z_columns[t].len()) * stride;
            }
        }
    }
    let chunk = |ci: usize, values: &mut Pairs| {
        values.clear();
        if !occupied[ci] {
            return;
        }
        if let Some(t) = compact[ci] {
            let first = ci * chunk_size - (z0_off + fl.z_segs[t].offset);
            if first < j_cur[t].len() {
                z_table(t).pairs(first, &j_cur[t], &left, &eq_digits, values);
            }
            return;
        }
        let start = ci * chunk_size;
        let end = (start + chunk_size).min(fl.w0_total);
        values.resize(end - start, [E4::ZERO; 2]);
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
            if privacy == PrivacyMode::ZkStructuralZeroSkip && poly == [0; PM60_D] {
                continue;
            }
            let mut acc = [0; 8];
            for (v, &e) in poly.into_iter().zip(&eq_digits) {
                e.add(&mut acc, v);
            }
            pair[1] = Weight::finish(acc);
        }
    };
    let mut early = Vec::with_capacity(chunk_size.ilog2() as usize);
    let mut workers = Vec::new();
    while active.div_ceil(1 << early.len()) > 1 << 23 {
        let grid = replay_grid(&mut workers, n_chunks, &early, |ci, values, _| {
            chunk(ci, values)
        });
        early.push(bind_round(grid, r_0)?);
    }
    drop(workers);
    let mut chunks: Vec<_> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let mut v = Vec::new();
            chunk(ci, &mut v);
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
        let x = bind_round(grid, r_0)?;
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
            let planes = z_digits * TAU;
            let mut restored = vec![[E4::ZERO; 2]; n * planes];
            restored
                .par_chunks_exact_mut(planes)
                .enumerate()
                .for_each(|(i, out)| {
                    table.restore(i * chunk_size, &chunks[start + i], &eq_ring, &eq, out);
                });
            for (i, row) in restored.chunks_exact(planes).enumerate() {
                for (d, &value) in row.iter().enumerate() {
                    top[start + d * n + i] = value;
                }
            }
        }
    }
    drop((chunks, projected));
    for _ in local..s_pad.ilog2() as usize {
        let x = bind_round(prefix_grid(&top), r_0)?;
        bind_prefix(&mut top, x);
    }
    Ok(top[0])
}

#[cfg(test)]
mod packed_tests;
#[cfg(test)]
mod privacy_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_codec_boundaries() {
        assert_eq!(decomp_y_1024(-524801), None);
        assert_eq!(decomp_y_1024(-524800), Some([-512, -512]));
        assert_eq!(decomp_y_1024(523775), Some([511, 511]));
        assert_eq!(decomp_y_1024(523776), None);
    }

    #[test]
    fn linked_b4_host_rounds_and_receipt() {
        use spliff_core::{
            srel::{HotwireLinkSpec, Port, SparseRow, WireLink},
            BitSliceOp, TableSpec,
        };
        use spliff_verify::{b4_folded::bundle_layout, links::fold::visit_v};

        let s = SrelBundle {
            name: "linked".into(),
            tables: [5, 65]
                .map(|num_wires| TableSpec {
                    name: format!("linked_{num_wires}"),
                    num_wires,
                    public_ties: 0,
                    num_hints: 0,
                    onehot_chunks: vec![],
                    forward_schedule: (2..num_wires)
                        .map(|dst| BitSliceOp::Not { dst, a: 0 })
                        .collect(),
                    constraints: vec![SparseRow::product(vec![(4, 1)], 2, 3)],
                })
                .into(),
            hotwire: Some(HotwireLinkSpec {
                regions: vec![],
                bindings: vec![WireLink::Copy(Port(0, 16, 2), Port(1, 31, 2), 1)],
                virtual_reads: vec![],
            }),
            shout_roms: vec![],
            twist_memories: vec![],
        };
        let mut stmt = b"SPLIFF-APP\x01".to_vec();
        stmt.extend((s.name.len() as u32).to_le_bytes());
        stmt.extend(s.name.as_bytes());
        for n in [0u64, 17, 32] {
            stmt.extend(n.to_le_bytes());
        }
        let (l, shapes) = bundle_layout(&s, vec![17, 32], &stmt, false).unwrap();
        let fl = FoldedLayout::with_shapes(&s, &l, Some(&shapes), 0).unwrap();
        let mode = PrivacyMode::ZkStructuralZeroSkip;
        let mut tr = Transcript::cascade();
        let mut f = || tr.draw_e4(b"test");
        let lambda = core::array::from_fn(|_| f());
        let mu = core::array::from_fn(|_| f());
        let diag = f();
        let eta = core::array::from_fn(|_| f());
        let mut dense = vec![[E4::ZERO; 2]; 1 << fl.gram_vars()];
        let mut wires = Vec::new();
        let mut planes = Vec::new();
        let mut ops = Vec::new();
        for (t, spec) in s.tables.iter().enumerate() {
            let z = W0Z::table(&fl, t);
            planes.push(z);
            let nw = spec.num_wires as usize;
            let values: Vec<Row> = (0..nw * fl.p_cnt[t])
                .map(|i| core::array::from_fn(|a| ((i * 37 + t * 19 + a * 11) % 255) as i16 - 127))
                .collect();
            for p in 0..fl.p_cnt[t] {
                let start = ((t << fl.p_bits) + p) << fl.v_bits;
                let panel = &mut dense[start..start + fl.v_cnt[t]];
                panel.fill([E4::ZERO, E4::ZERO.sub(diag)]);
                for a in 0..TAU {
                    let mut dst = panel.iter_mut();
                    visit_v(
                        spec,
                        fl.has_partial[t],
                        |i| i64::from(values[p * nw + i][a]),
                        |x| {
                            for (v, w) in dst.next().unwrap().iter_mut().zip([lambda[a], mu[a]]) {
                                *v = v.add(w.scale(signed60(x as i128)));
                            }
                        },
                    )
                    .unwrap();
                }
            }
            wires.push(values);
            ops.push(RingOp::TensorZ {
                t,
                pack: 1,
                panel_w: vec![f(); fl.p_cnt[t]],
                wire_w: (0..nw).map(|_| f()).collect(),
                tau_w: mu,
                scale: f(),
            });
        }
        let result = host_gram(&fl, &s, &wires, lambda, mu, diag, mode, |grid| {
            let want = prefix_grid(&dense);
            assert_eq!([grid.zero, grid.two], [want.zero, want.two]);
            let x = f();
            bind_prefix(&mut dense, x);
            Ok(x)
        })
        .unwrap();
        assert_eq!(dense, [result]);

        // Expand the device matrices and J explicitly at the physical ring
        // addresses. Only allocate coefficient arrays for the live rings.
        let j = TensorBin1::new(&mut tr, fl.log_j).unwrap();
        let mut rows = std::collections::BTreeMap::new();
        for m in w0_matrices(&mut ops, &planes).unwrap() {
            for (i, weight) in m.blocks {
                for (r, base) in m.base.iter().enumerate() {
                    let row = rows.entry(i + r).or_insert([[E4::ZERO; 2]; 64]);
                    for (pair, &b) in row.iter_mut().zip(base) {
                        pair[0] = pair[0].add(weight.mul(b));
                    }
                }
            }
        }
        let mut data = std::collections::BTreeMap::new();
        for (t, z) in planes.iter().enumerate() {
            let nw = s.tables[t].num_wires as usize;
            for r in 0..z.plane {
                let p = r / z.panel;
                for c in 0..64 {
                    let w = (r % z.panel) * 64 + c;
                    let x = fl.j_base(t, p) + w as u64;
                    let left = eta.iter().enumerate().fold(E4::ZERO, |sum, (k, &e)| {
                        sum.add(e.scale(signed60(i128::from(j_entry(&j, k, x)))))
                    });
                    for a in 0..TAU {
                        let i = z.start + a * z.plane + r;
                        let v = if w < nw && p < fl.p_cnt[t] {
                            wires[t][p * nw + w][a]
                        } else {
                            0
                        };
                        data.entry(i).or_insert([0; 64])[c] = i32::from(v);
                        let pair = &mut rows.entry(i).or_insert([[E4::ZERO; 2]; 64])[c];
                        pair[0] = pair[0].add(left.mul(lambda[a]));
                        pair[1] = E4::from_scalar(signed60(i128::from(v)));
                    }
                }
            }
        }
        let mut top = vec![[E4::ZERO; 2]; fl.w0_total.next_power_of_two()];
        let mut point = Vec::new();
        let result = host_linear(
            &fl,
            &s,
            ops,
            &|i| data.get(&i).copied().unwrap_or([0; 64]),
            mode,
            &wires,
            Zeroizing::new(Vec::new()),
            &[],
            None,
            Projection::new(&j, &eta),
            lambda,
            &mut point,
            |grid, point| {
                let x = tr.draw_e4(b"bind");
                let want = if point.len() < 6 {
                    let n = 64 >> point.len();
                    let mut sum = ProductGrid::default();
                    for (&i, row) in &mut rows {
                        sum = sum.add(prefix_grid(&row[..n]));
                        bind_pairs(&mut row[..n], x);
                        top[i] = row[0];
                    }
                    sum
                } else {
                    let sum = prefix_grid(&top);
                    bind_prefix(&mut top, x);
                    sum
                };
                assert_eq!([grid.zero, grid.two], [want.zero, want.two]);
                point.push(x);
                Ok(x)
            },
        )
        .unwrap();
        assert_eq!(top, [result]);

        struct Rows(u64);
        impl TableInputStream for Rows {
            fn total_rows(&self) -> u64 {
                self.0
            }
            fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {}
        }
        struct Cpu;
        impl FusedTableEngine for Cpu {
            fn name(&self) -> &'static str {
                "cpu"
            }
            fn commit_binary_packed(
                &self,
                columns: &[Vec<u64>],
                width: usize,
                _: &[Chunk],
                _: PrivacyMode,
            ) -> Result<Vec<u32>, ProveError> {
                let key = spliff_core::b4::key(width.div_ceil(B4_N));
                Ok(columns
                    .iter()
                    .flat_map(|words| {
                        spliff_verify::links::fold::image(
                            &key,
                            (0..width).map(|i| ((words[i / 64] >> (i % 64)) & 1) as i16),
                        )
                    })
                    .collect())
            }
            fn prove_table_fused(
                &self,
                _: u16,
                _: &TableSpec,
                _: &dyn TableInputStream,
                _: &[u8; 32],
                _: PrivacyMode,
            ) -> crate::FoldedTableState {
                unreachable!()
            }
        }
        let vk = VerifierKey::from_srel(s);
        let profile = TerminalProfile::CompactZk;
        let mut receipt = crate::prove_b4_standalone_with_engine(
            &Cpu,
            &vk,
            &stmt,
            &[&Rows(17), &Rows(32)],
            mode,
            profile,
        )
        .unwrap();
        assert!(vk.verify_hiding(&stmt, &receipt, profile));
        let mid = receipt.len() / 2;
        receipt[mid] ^= 1;
        assert!(!vk.verify_hiding(&stmt, &receipt, profile));
    }

    #[test]
    fn tiled_matrix_matches_scalar_products() {
        let mut tr = Transcript::cascade();
        let blocks = [
            (0, tr.draw_e4(b"a")),
            (35, E4::ZERO),
            (58, tr.draw_e4(b"b")),
        ];
        let read = |r: usize| {
            core::array::from_fn(|c| match (r + c) % 5 {
                _ if r % 7 == 0 => 0,
                0 => -16384,
                1 => 16383,
                _ => (r + c) as i32,
            })
        };
        let base = vec![[tr.draw_e4(b"left"); PM60_D]; 19];
        for mode in [
            PrivacyMode::ZkStructuralZeroSkip,
            PrivacyMode::ZkConstantTime,
        ] {
            let mut terms = vec![[[E4::ZERO; 2]; PM60_D]];
            weighted_matrix(&mut terms, &base, 7, &blocks, &read, mode);
            assert_eq!(terms.len(), base.len() + 1);
            for (i, row) in terms[1..].iter().enumerate() {
                for (c, pair) in row.iter().enumerate() {
                    let sum = blocks.iter().fold(E4::ZERO, |v, &(off, w)| {
                        v.add(w.scale(signed60(i128::from(read(7 + off + i)[c]))))
                    });
                    assert_eq!(*pair, [base[i][c], sum]);
                }
            }
        }
    }

    #[test]
    fn projected_column_matches_padded_dense() {
        let mut tr = Transcript::new(&[11; 32], &[12; 32]);
        for n in [1, 3, 32, 127, 4095, 4096] {
            let live = std::sync::Arc::new((0..n).map(|_| tr.draw_e4(b"row")).collect::<Vec<_>>());
            let mut plain = live.to_vec();
            plain.resize(4096, E4::ZERO);
            let mut dense = LinkColumn::Dense(plain);
            let mut projected = LinkColumn::Projected(live.clone(), 4096);
            loop {
                assert_eq!(projected.len(), dense.len());
                for i in 0..dense.len() {
                    assert_eq!(projected.at(i), dense.at(i));
                }
                if dense.len() == 1 {
                    break;
                }
                let x = tr.draw_e4(b"bind");
                dense.bind(x);
                projected.bind(x);
            }
            assert_eq!(std::sync::Arc::strong_count(&live), 1);
        }
    }

    #[test]
    fn link_round_matches_literal_mixed_degrees() {
        let mut tr = Transcript::new(&[8; 32], &[3; 32]);
        let cols: Vec<_> = (0..17)
            .map(|c| {
                let mut v = Vec::new();
                for h in 0..20 {
                    let a = if h == 19 { E4::ZERO } else { tr.draw_e4(b"a") };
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
            let mut grid = Vec::new();
            crate::links::grid::Rounds::default()
                .evaluate(
                    &mut grid,
                    19,
                    None,
                    std::slice::from_ref(&term),
                    cols.as_slice(),
                )
                .unwrap();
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
            .map(|i| match i % cols {
                1 => 0,
                2 => 1 << [0, 1, 31, 32, 63][i / cols],
                3 if i / cols < 3 => 1 << 63,
                _ => (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ 0x55aa_ff00_1234_5678,
            })
            .collect();
        let mut got = vec![[0; PM60_D]; rows];
        m4r_commit_tile(&a_coeff, &words, cols, 0, &mut got);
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
        let l = crate::links::test_layout(&s, &[16], &stmt);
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
                    val = val.add(E4::from_scalar(signed60(i128::from(digit))).scale(G_POWERS[d]));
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

        // Identical columns have zero energy. The Gram offset cancels in Eq. 2b.
        let pw_ok = PackedWitness::build(&s, &l, &fl, &[&LocalStream(None)], &stmt).unwrap();
        let g_ok = pw_ok.compute_gram().unwrap();
        assert_eq!(offdiag_chain_energy(&g_ok, fl.uniform_chain), 0);
        assert_eq!(eval_chain_on_packed_g(&g_ok), E4::ZERO);

        // Changing column 7 preserves local validity. The discrepancy in the field
        // agrees with the positive integer energy.
        let pw_bad = PackedWitness::build(&s, &l, &fl, &[&LocalStream(Some(7))], &stmt).unwrap();
        let g_bad = pw_bad.compute_gram().unwrap();
        let energy = offdiag_chain_energy(&g_bad, fl.uniform_chain);
        assert!(
            energy > 0,
            "1-bit column-7 tamper must have positive Gram chain energy"
        );
        assert_eq!(
            eval_chain_on_packed_g(&g_bad),
            E4::from_scalar(energy as u64),
            "Eq 2b on packed G digits must equal exact integer chain energy (zero G_OFFSET drift)"
        );
    }
}
