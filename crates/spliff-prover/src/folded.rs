//! Universal Standalone Zero-Replay Hiding `SPLF60` Prover (`columns = 3 | 4`).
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
    pcs::{decomp_u60, eval_rings_e4, prove_layers_from, E4Sink, PcsTree},
    terminal, FusedTableEngine, ProveError, TableInputStream,
};
use rayon::prelude::*;
use spliff_core::{
    field::*, wire::TIES, BitSliceOp, OneHotChunkSpec as Chunk, PrivacyMode, Ring60, Slot8,
    SpliffProof, SrelBundle, TableFoldSummary, TerminalProfile, Transcript, E4,
};
use spliff_verify::{
    folded::{
        build_leaf_terminal_rows, linear_port_table, slot8_to_e4_pair, transpose_v_spec,
        FoldedLayout, G_DIGITS, G_OFFSET, G_POWERS, S1_BLOCK, S1_GAMMA, S1_RANK, Y_BASE, Y_HALF,
        Z_BASE, Z_HALF,
    },
    hop,
    links::{
        fold::{alpha as draw_alpha, Layout, Row, TAU},
        protocol::{self, eq_table, Channel, Factor, Index, Query, Target, Term, Work},
    },
    pcs::{
        e4_sc_next, AlignedSeg, TreeCheckParams, DIGIT_OFFSET, DIGIT_POWERS, PCS_BLOCK, PCS_DIGITS,
        PCS_RANK, PCS_ULO_RINGS, W_POWERS,
    },
    sumcheck::bank_width,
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
fn decomp_g_u32(v: u32) -> [i32; G_DIGITS] {
    [
        ((v & 0x7fff) as i32) - 16384,
        (((v >> 15) & 0x7fff) as i32) - 16384,
        (((v >> 30) & 0x7fff) as i32) - 16384,
    ]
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
                                if (dst[ix as usize / 64] >> (ix as usize % 64)) & 1 != 0 {
                                    lhs += coeff;
                                }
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
                                crate::binary::virtual_bits(g, &wp)
                                    .ok_or(ProveError::InvalidRow)?;
                                continue;
                            }
                            for r in 0..len {
                                let mut lhs = 0i64;
                                for (ix, coeff) in g.coefficients() {
                                    if (wp[ix as usize] >> r) & 1 != 0 {
                                        lhs += coeff;
                                    }
                                }
                                if lhs != 0 {
                                    return Err(ProveError::InvalidRow);
                                }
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

    fn compute_images(&self, key: &[Ring60]) -> Vec<Vec<Ring60>> {
        let fl = self.fl;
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
                images
                    .par_chunks_mut(rows)
                    .enumerate()
                    .for_each(|(i, plane)| {
                        let start = (i / S1_RANK) * S1_BLOCK;
                        let cols = S1_BLOCK.min(stride - start);
                        let a = &key[(i % S1_RANK) * S1_BLOCK..][..cols];
                        plane
                            .par_chunks_mut(256)
                            .enumerate()
                            .for_each(|(tile, dst)| {
                                let words = &src[tile * 256 * stride..];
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

    /// Contract only live words. Adjacent panels may share a b3 slice or
    /// span many slices. Their addresses still use the global tensor strides.
    fn compute_y(&self, j: &TensorBin1) -> Option<Vec<i32>> {
        let (n2, n3) = (1usize << j.l2, 1usize << j.l3);
        let masks = bin1_masks(j);
        let mut out = vec![0; self.fl.k * BIN1_R];
        out.par_chunks_mut(BIN1_R)
            .enumerate()
            .try_for_each(|(a, col)| {
                let mut sums = [0i64; BIN1_R];
                for t in 0..self.tables.len() {
                    for p in 0..self.fl.p_cnt[t] {
                        let mut words = self.row_words(t, p, a);
                        let mut base = self.fl.j_base(t, p);
                        while !words.is_empty() {
                            let i3 = (base & (n3 as u64 - 1)) as usize;
                            let span = ((n3 - i3) / 64).max(1).min(words.len());
                            let (part, rest) = words.split_at(span);
                            if n3 < 64 {
                                for b in 0..64 {
                                    if part[0] >> b & 1 != 0 {
                                        for (r, acc) in sums.iter_mut().enumerate() {
                                            *acc += i64::from(j_entry(j, r, base + b));
                                        }
                                    }
                                }
                            } else {
                                let i1 = (base >> (j.l2 + j.l3)) as usize;
                                let i2 = (base >> j.l3) as usize & (n2 - 1);
                                for (r, acc) in sums.iter_mut().enumerate() {
                                    let sign = j.s1[(r << j.l1) + i1] * j.s2[(r << j.l2) + i2];
                                    if sign == 0 {
                                        continue;
                                    }
                                    let start = (r * n3 + i3) / 64;
                                    let mut d = 0i32;
                                    for (&v, &[pos, neg]) in part.iter().zip(&masks[start..]) {
                                        d += (v & pos).count_ones() as i32
                                            - (v & neg).count_ones() as i32;
                                    }
                                    *acc += i64::from(sign) * i64::from(d);
                                }
                            }
                            base += (span * PM60_D) as u64;
                            words = rest;
                        }
                    }
                }
                for (dst, sum) in col.iter_mut().zip(sums) {
                    *dst = i32::try_from(sum).ok()?;
                }
                Some(())
            })?;
        Some(out)
    }

    /// Global positive-cone `u64`-popcount Gram `G = V^T V` (lower triangle `K*(K+1)/2` `u32`s)!
    fn compute_gram(&self) -> Option<Vec<u32>> {
        self.gram_range(0, usize::MAX)
    }

    // Cone rows in disjoint panels have additive Gram matrices. The
    // wide B4 fold only needs one small band resident beside the trace.
    fn gram_bands(&self) -> Option<Vec<u32>> {
        let panels = self.fl.p_cnt[0];
        let band = (32 * 1024 * 1024 * 8 / (self.fl.k * self.fl.v_cnt[0])).max(1);
        let mut sums = self.gram_range(0, band)?;
        for p in (band..panels).step_by(band) {
            let values = self.gram_range(p, p + band)?;
            for (sum, v) in sums.iter_mut().zip(values) {
                *sum += v;
            }
        }
        Some(sums)
    }

    fn gram_range(&self, start: usize, end: usize) -> Option<Vec<u32>> {
        use crate::binary::{gram, transpose, virtual_bits, GramColumn};
        let k = self.fl.k;
        let count = self
            .fl
            .v_cnt
            .iter()
            .zip(&self.fl.p_cnt)
            .map(|(v, &p)| v * (p.min(end) - p.min(start)))
            .sum();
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
                            let (f, d) = virtual_bits(g, &planes)?;
                            forms.push(f);
                            forms.extend(d);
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

/// Read the packed digit planes lazily. Missing *rows* inside a live
/// commitment have the balanced digits of zero. Padding outside the
/// committed rectangle is instead a literal zero polynomial.
fn c_ring(fl: &FoldedLayout, images: &[Vec<Ring60>], i: usize) -> [i32; PM60_D] {
    for (t, seg) in fl.c_segs.iter().enumerate() {
        let rel = i.wrapping_sub(seg.offset);
        if rel >= seg.len {
            continue;
        }
        let stride = fl.c_stride(t);
        let plane = rel / stride;
        let idx = rel % stride;
        let sb = idx / fl.k % fl.sb_pad[t];
        let p = idx / fl.k / fl.sb_pad[t];
        if sb >= fl.sb_cnt[t] || p >= fl.c_panels(t) {
            break;
        }
        let u = ((sb * S1_RANK + plane / PCS_DIGITS) * fl.c_panels(t) + p) * fl.k + idx % fl.k;
        return images[t][u].map(|x| decomp_u60(x)[plane % PCS_DIGITS]);
    }
    [0; PM60_D]
}

fn z_ring(fl: &FoldedLayout, z: &[Vec<Row>], i: usize) -> [i32; PM60_D] {
    let mut out = [0; PM60_D];
    for (t, seg) in fl.z_segs.iter().enumerate() {
        let rel = i.wrapping_sub(seg.offset);
        if rel >= seg.len {
            continue;
        }
        let row = rel / fl.w_pad_rings[t];
        let pl = row / fl.p_pad[t];
        let p = row % fl.p_pad[t];
        let w = rel % fl.w_pad_rings[t] * PM60_D;
        let nw = z[t].len() / fl.p_cnt[t];
        if p < fl.p_cnt[t] && w < nw {
            for (d, v) in out.iter_mut().zip(&z[t][p * nw + w..(p + 1) * nw]) {
                *d = decomp_z_181(v[pl / 2]).expect("checked Z")[pl % 2];
            }
        }
        break;
    }
    out
}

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

fn add_grid(a: [E4; 3], b: [E4; 3]) -> [E4; 3] {
    core::array::from_fn(|i| a[i].add(b[i]))
}

fn prefix_grid(v: &[[E4; 2]]) -> [E4; 3] {
    let mut sums = [E4::ZERO; 3];
    for pair in v.chunks(2) {
        let [f, g] = pair[0];
        let [h, k] = pair.get(1).copied().unwrap_or([E4::ZERO; 2]);
        sums[0] = sums[0].add(f.mul(g));
        sums[1] = sums[1].add(h.mul(k));
        sums[2] = sums[2].add(h.add(h).sub(f).mul(k.add(k).sub(g)));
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
    partials: Vec<Slot8>,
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
    Dense(Vec<Slot8>),
    Indexed(Vec<u8>, Vec<Slot8>),
}

impl LinkColumn {
    fn len(&self) -> usize {
        match self {
            Self::Dense(v) => v.len(),
            Self::Indexed(v, _) => v.len(),
        }
    }

    #[inline]
    fn at(&self, index: usize) -> Slot8 {
        match self {
            Self::Dense(v) => v[index],
            Self::Indexed(v, lookup) => lookup[usize::from(v[index])],
        }
    }

    fn bind(&mut self, x: Slot8) {
        let half = self.len() / 2;
        if half == 0 {
            return;
        }
        let fold = |a: Slot8, b: Slot8| if a == b { a } else { a.add(x.mul(b.sub(a))) };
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
    coeff: Slot8,
    cols: Vec<usize>,
}
impl LinkPoly {
    fn round(&self, degree: usize, columns: &[LinkColumn]) -> Vec<Slot8> {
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
            // Long one-hot pointers often agree on most high chunks in
            // adjacent rows. A constant factor needs one multiplication,
            // and only the varying factors determine the polynomial degree.
            let mut sums: Vec<Vec<_>> = (0..=d).map(|i| vec![Slot8::ZERO; i + 1]).collect();
            let mut varying = Vec::with_capacity(d);
            let mut prod = vec![Slot8::ONE; d + 1];
            'row: for h in range {
                let mut constant = Slot8::ONE;
                varying.clear();
                for &id in &self.cols {
                    let c = &columns[id];
                    let a = c.at(2 * h);
                    let b = c.at(2 * h + 1);
                    if a != b {
                        varying.push((a, b.sub(a)));
                    } else if a == Slot8::ZERO {
                        continue 'row;
                    } else if a != Slot8::ONE {
                        constant = if constant == Slot8::ONE {
                            a
                        } else {
                            constant.mul(a)
                        };
                    }
                }
                let width = varying.len() + 1;
                let mut init = constant != Slot8::ONE || varying.is_empty();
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
            let mut sum = vec![Slot8::ZERO; degree + 1];
            for mut grid in sums {
                if grid.iter().all(|&x| x == Slot8::ZERO) {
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
                    || vec![Slot8::ZERO; degree + 1],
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

    fn factor(&self, t: usize, f: &Factor) -> Vec<Slot8> {
        let n = 1 << protocol::row_log(self.pw.l, t);
        match f {
            Factor::Eq(pt) => eq_table(pt),
            Factor::Select(weights) => {
                let mut v = vec![Slot8::ZERO; n];
                for &(i, k) in weights {
                    v[i] = v[i].add(k);
                }
                v
            }
            Factor::Pair(x, y) => eq_table(x)
                .into_iter()
                .zip(eq_table(y))
                .map(|(a, b)| a.mul(b))
                .collect(),
            Factor::Lt(time) => {
                let mut out = eq_table(time);
                let mut after = Slot8::ZERO;
                for a in out.iter_mut().rev() {
                    let v = *a;
                    *a = after;
                    after = after.add(v);
                }
                out
            }
            Factor::W(weights) => {
                let mut v = vec![Slot8::ZERO; n];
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

    fn add_histogram(&self, term: &Index<'_>, hist: &mut [Slot8]) -> Option<()> {
        let mut weights = self.factor(term.t, &term.weight);
        let rows = weights.get_mut(..self.pw.l.n[term.t])?;
        let index = |u| usize::try_from(self.pw.address(term.t, u, term.addr)?).ok();
        let scale = |v| {
            if term.coeff == Slot8::ONE {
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

    fn histograms(&self, terms: &[Index<'_>], zeta: &[Slot8]) -> Option<Vec<[Vec<Slot8>; 2]>> {
        let cycle = eq_table(zeta);
        let n = cycle.len();
        // Terms with the same public target can share both columns:
        // sum_i c_i H_i(x) T(x) = (sum_i c_i H_i(x)) T(x). In
        // particular all regions reading one operand lane share T.
        let mut products: Vec<[Vec<Slot8>; 2]> = Vec::new();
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
                vec![Slot8::ZERO; n]
            };
            self.add_histogram(term, &mut hist)?;
            if let Some(i) = index {
                products[i][0] = hist;
                continue;
            }
            targets.push(&term.target);
            let mut target = vec![Slot8::ZERO; n];
            match &term.target {
                Target::Coverage => target.copy_from_slice(&cycle),
                Target::Start => target[1..].copy_from_slice(&cycle[1..]),
                Target::End => {
                    for i in 0..n - 1 {
                        if i + 1 != self.pw.l.total {
                            target[i] = Slot8::ZERO.sub(cycle[i + 1]);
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
                        *v = Slot8::from_scalar(x);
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
                        let mut lookup = vec![Slot8::ZERO; 1 << weights.len()];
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
    fn value(&mut self, q: Query<'_>) -> Option<Slot8> {
        let v = match q {
            Query::Rom(id, j, pt) => {
                let rom = &self.pw.s.shout_roms[id];
                let t = rom.reader_table as usize;
                let mut sum = Slot8::ZERO;
                for (u, y) in eq_table(pt).into_iter().take(self.pw.l.n[t]).enumerate() {
                    let addr = self.pw.address(t, u, &rom.addr_chunks)? as usize;
                    sum = sum.add(y.scale(signed60(rom.value_cols[j][addr].into())));
                }
                sum
            }
            Query::Memory(id, offset, pt) => eq_table(pt)
                .iter()
                .zip(self.values(id, offset)?.iter())
                .fold(Slot8::ZERO, |a, (&x, &y)| a.add(x.scale(y))),
            Query::Virtual(i, pt) => {
                let hw = self.pw.s.hotwire.as_ref()?;
                let vr = &hw.virtual_reads[i];
                let t = vr.source_table as usize;
                let ptr = &hw.regions.iter().find(|r| r.0 == vr.source_table)?.1;
                let values = self.values(vr.target_space as usize, self.pw.l.shifts[i])?;
                let mut sum = Slot8::ZERO;
                for (u, y) in eq_table(pt).into_iter().take(self.pw.l.n[t]).enumerate() {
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
                                let mut compact = vec![Slot8::ZERO; wr * PM60_D];
                                for (w, &x) in ws.iter().enumerate() {
                                    if x != Slot8::ZERO {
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
        self.sink.push_slot8(v);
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
                        coeff: Slot8::ONE,
                        cols: vec![i, i + 1],
                    }
                })
                .collect(),
            Work::Address(i, reads) => {
                self.sink.reserve_slot8(
                    3 * spliff_verify::links::fold::width(&self.pw.s.twist_memories[i].addr_chunks),
                );
                self.sparse = Some(self.sparse(i, reads)?);
                Vec::new()
            }
            Work::Time => {
                let (a, v) = self.sparse.take()?.time();
                self.columns = vec![LinkColumn::Dense(a), LinkColumn::Dense(v)];
                vec![LinkPoly {
                    coeff: Slot8::ONE,
                    cols: vec![0, 1],
                }]
            }
            Work::Rows(rows) => self.products(rows),
            Work::Projection(..) => return None,
        };
        Some(())
    }
    fn round(&mut self, d: usize) -> Option<Vec<Slot8>> {
        self.round_reusing(d, Vec::new())
    }
    fn round_reusing(&mut self, d: usize, mut grid: Vec<Slot8>) -> Option<Vec<Slot8>> {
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
            self.sink.push_slot8(v);
        }
        Some(y)
    }
    fn bind(&mut self, x: Slot8) {
        if let Some(st) = &mut self.sparse {
            st.bind(x);
        } else {
            for term in &mut self.polys {
                if self.columns[term.cols[0]].len() == 1 {
                    term.coeff = term.coeff.mul(Slot8::ONE.sub(x));
                }
            }
            self.columns.par_iter_mut().for_each(|col| col.bind(x));
        }
    }
}

/// Subset sums across bytes of the `BIN1_R` all-`Bin1` projection rows.
/// Each factor has `(nz, neg)` bitmasks so `keep = active & !flip` selects
/// `s1 * s2 == +1` and `inv = active & flip` selects `s1 * s2 == -1`.
struct Projection<'a> {
    j: &'a TensorBin1,
    eta: &'a [E4; BIN1_R],
    sums: Vec<[E4; 256]>,
    pos: Vec<[u8; BIN1_R / 8]>,
    neg: Vec<[u8; BIN1_R / 8]>,
    s1_nz: Vec<[u8; BIN1_R / 8]>,
    s1_neg: Vec<[u8; BIN1_R / 8]>,
    s2_nz: Vec<[u8; BIN1_R / 8]>,
    s2_neg: Vec<[u8; BIN1_R / 8]>,
}

impl<'a> Projection<'a> {
    fn new(j: &'a TensorBin1, eta: &'a [E4; BIN1_R]) -> Self {
        let mask_pred = |axis: &[i8], pred: fn(i8) -> bool| {
            let n = axis.len() / BIN1_R;
            let mut out = vec![[0u8; BIN1_R / 8]; n];
            for (r, row) in axis.chunks_exact(n).enumerate() {
                for (dst, &v) in out.iter_mut().zip(row) {
                    dst[r / 8] |= u8::from(pred(v)) << (r % 8);
                }
            }
            out
        };
        let sums = eta
            .chunks_exact(8)
            .map(|chunk| {
                let mut tab = [E4::ZERO; 256];
                for (i, &e) in chunk.iter().enumerate() {
                    for b in 0..1 << i {
                        tab[b + (1 << i)] = tab[b].add(e);
                    }
                }
                tab
            })
            .collect();
        Self {
            j,
            eta,
            sums,
            pos: mask_pred(&j.b3, |v| v == 1),
            neg: mask_pred(&j.b3, |v| v == -1),
            s1_nz: mask_pred(&j.s1, |v| v != 0),
            s1_neg: mask_pred(&j.s1, |v| v == -1),
            s2_nz: mask_pred(&j.s2, |v| v != 0),
            s2_neg: mask_pred(&j.s2, |v| v == -1),
        }
    }

    fn ring(&self, x: u64) -> [E4; PM60_D] {
        let j = self.j;
        let mut out = [E4::ZERO; PM60_D];
        if j.l3 < 6 {
            for (r, &e) in self.eta.iter().enumerate() {
                for (c, dst) in out.iter_mut().enumerate() {
                    match j_entry(j, r, x + c as u64) {
                        1 => *dst = dst.add(e),
                        -1 => *dst = dst.sub(e),
                        _ => {}
                    }
                }
            }
            return out;
        }
        let hi = (x >> (j.l3 + j.l2)) as usize;
        let mid = (x >> j.l3) as usize & ((1 << j.l2) - 1);
        let lo = x as usize & ((1 << j.l3) - 1);
        for (i, tab) in self.sums.iter().enumerate() {
            let active = self.s1_nz[hi][i] & self.s2_nz[mid][i];
            if active == 0 {
                continue;
            }
            let flip = self.s1_neg[hi][i] ^ self.s2_neg[mid][i];
            let keep = active & !flip;
            let inv = active & flip;
            for (c, dst) in out.iter_mut().enumerate() {
                let bp = self.pos[lo + c][i];
                let bn = self.neg[lo + c][i];
                let p = tab[usize::from((bp & keep) | (bn & inv))];
                let n = tab[usize::from((bn & keep) | (bp & inv))];
                *dst = dst.add(p).sub(n);
            }
        }
        out
    }
}

/// Coefficients of padded Z rings multiply zero through the six
/// coefficient rounds. Ring rounds mix them with live neighbors, so
/// restore their exact scalar evaluations at the coefficient challenge.
/// Contract b3 once, then use only the two outer signs at each address.
fn complete_projection(
    fl: &FoldedLayout,
    projection: &Projection<'_>,
    eq: &[E4; PM60_D],
    tables: &mut [Vec<E4>],
) {
    let (j, eta) = (projection.j, projection.eta);
    let mut folded = Vec::new();
    if j.l3 >= 6 {
        folded =
            j.b3.par_chunks_exact(PM60_D)
                .enumerate()
                .map(|(i, bits)| {
                    let mut v = E4::ZERO;
                    for (&b, &w) in bits.iter().zip(eq) {
                        match b {
                            1 => v = v.add(w),
                            -1 => v = v.sub(w),
                            _ => {}
                        }
                    }
                    v.mul(eta[i >> (j.l3 - 6)])
                })
                .collect();
    }
    for (t, tab) in tables.iter_mut().enumerate() {
        let wpr = fl.w_pad_rings[t];
        if fl.w_rings[t] == wpr && fl.p_cnt[t] == fl.p_pad[t] {
            continue;
        }
        *tab = (0..wpr * fl.p_pad[t])
            .into_par_iter()
            .map(|i| {
                let (p, w) = (i / wpr, i % wpr);
                if p < fl.p_cnt[t] && w < fl.w_rings[t] {
                    return tab[p * fl.w_rings[t] + w];
                }
                let x = fl.j_base(t, p) + (w * PM60_D) as u64;
                if j.l3 < 6 {
                    return spliff_verify::pcs::e4_dot(&projection.ring(x), eq);
                }
                let hi = (x >> (j.l3 + j.l2)) as usize;
                let mid = (x >> j.l3) as usize & ((1 << j.l2) - 1);
                let lo = (x as usize & ((1 << j.l3) - 1)) / PM60_D;
                (0..BIN1_R).fold(E4::ZERO, |acc, r| {
                    let sign = j.s1[(r << j.l1) | hi] * j.s2[(r << j.l2) | mid];
                    if sign == 0 {
                        acc
                    } else {
                        let v = folded[(r << (j.l3 - 6)) | lo];
                        if sign > 0 {
                            acc.add(v)
                        } else {
                            acc.sub(v)
                        }
                    }
                })
            })
            .collect();
    }
}

type CoeffRow = [[E4; 2]; PM60_D];

/// For a separable term L(i,c) = a(i)b(c), the first six rounds
/// need only b(c) and sum_i a(i)W(i,c). W contains signed digits.
/// Even 2^32 i32 digits times 60-bit residues fit signed i128.
fn weighted_rings(
    entries: impl Iterator<Item = (usize, E4)>,
    read: &crate::pcs::RingReader<'_>,
) -> [E4; PM60_D] {
    let mut sums = [[0i128; 4]; PM60_D];
    for (i, weight) in entries {
        let poly = read(i);
        for (limbs, v) in sums.iter_mut().zip(poly) {
            for (acc, x) in limbs.iter_mut().zip(weight.0) {
                *acc += i128::from(x) * i128::from(v);
            }
        }
    }
    sums.map(|a| E4(a.map(signed60)))
}

fn z_dot(v: &Row, weights: &[E4; TAU]) -> E4 {
    let mut limbs = [0i128; 4];
    for (&z, e) in v.iter().zip(weights) {
        for (acc, &x) in limbs.iter_mut().zip(&e.0) {
            *acc += i128::from(x) * i128::from(z);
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
    /// Per-wire/per-coeff vector `w[0..len_coords]` scaled by `panel_w[p]` and `plane_w[pl]` on `seg`.
    TensorZ {
        seg_off: usize,
        wpr: usize,
        pp: usize,
        p_cnt: usize,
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
    /// `J Z` (3-way `TensorBin1` on `z_seg[t]`):
    TensorJ {
        seg_off: usize,
        t: usize,
        wpr: usize,
        pp: usize,
        p_cnt: usize,
        tau_w: [E4; TAU],
        scale: E4,
    },
}

/// Prove universal standalone zero-replay `SPLF60` (`columns = 3 | 4`) for ANY `.srel` bundle!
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
    prove_with_width(engine, vk, statement, streams, privacy, profile, false, false)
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
    )
}

pub(crate) fn prove_with_width(
    engine: Option<&dyn FusedTableEngine>,
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
    wide: bool,
    use_b4: bool,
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
    let fl = if use_b4 {
        FoldedLayout::for_schedule(s, &l, true, b4.as_ref())
    } else {
        FoldedLayout::new(s, &l)
    }
    .ok_or(ProveError::Layout)?;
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
    let mut resident = match engine.filter(|_| !use_b4) {
        Some(eng) => match eng.resident_fold(s, &fl, streams, statement, privacy) {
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
    } else if let Some(eng) = engine.filter(|e| !e.name().starts_with("cpu")) {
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
    let statement_digest = *blake3::hash(statement).as_bytes();
    let mut tables: Vec<TableFoldSummary> = (0..s.tables.len())
        .map(|i| TableFoldSummary {
            table_idx: i as u16,
            active_rows: active_rows[i] as u64,
            num_panels: fl.p_cnt[i] as u32,
            pack_rows: 1,
            stage1_digest: [0u8; 32],
        })
        .collect();

    // Determine leaf column count ahead of time (deterministic from `fl.w0_total`!)
    let (short, leaf_rings, two) = fl.terminal_layout();
    let columns = if use_b4 { 5 } else { 3 } + u8::from(two);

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
        let cm = b4_folded::Columns::compute(
            engine.ok_or(ProveError::Unsupported)?,
            privacy,
            &fl,
            shape,
            &pw.tables[0],
        )?;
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
            None => pw.compute_images(&key),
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
    let get_c = |i| match &columns_b4 {
        Some(cm) => cm.ring(i),
        None => c_ring(&fl, &images, i),
    };
    let tree_c = PcsTree::commit_source(pcs_key, fl.c_total, &get_c, resident.as_deref_mut())?;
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
    let (y_vals, g_vals) = match &mut resident {
        Some(state) => state.project(&j_mat)?,
        None => {
            let (y, g) = rayon::join(
                || {
                    if use_b4 && j_mat.l3 >= 6 {
                        b4_folded::project(&fl, &pw.tables[0], &j_mat)
                    } else {
                        pw.compute_y(&j_mat)
                    }
                },
                || {
                    if use_b4 {
                        pw.gram_bands()
                    } else {
                        pw.compute_gram()
                    }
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
        let ds = decomp_g_u32(gv);
        let r_idx = idx / PM60_D;
        let c_idx = idx % PM60_D;
        for d in 0..G_DIGITS {
            x_ygz[fl.g_seg.offset + d * fl.g_stride_rings + r_idx][c_idx] = ds[d];
        }
    }
    let tree_ygz = PcsTree::commit(pcs_key, x_ygz);
    extra_roots.extend_from_slice(&tree_ygz.root);
    tr.absorb_rings(b"folded/u-ygz", &tree_ygz.root);

    // 4. Draw `Alpha` and compute `Z` + `X_Z` -> commit under `U_Z`!
    mark("commit_yg");
    let alpha = draw_alpha(&mut tr, fl.k);
    let z_tables = match &mut resident {
        Some(state) => state.fold(&alpha)?,
        None if wide || use_b4 => pw.compute_z_wide(&alpha)?,
        None => pw.compute_z(&alpha),
    };
    mark("fold");
    drop(pw);
    if z_tables.len() != s.tables.len()
        || z_tables.iter().enumerate().any(|(t, v)| {
            v.len() != fl.p_cnt[t] * s.tables[t].num_wires as usize
                || v.par_iter()
                    .any(|row| row.iter().any(|&x| decomp_z_181(x).is_none()))
        })
    {
        return Err(ProveError::InvalidRow);
    }
    let responses = match (&b4, &columns_b4) {
        (Some(shape), Some(cm)) => {
            let response = b4_folded::Responses::new(shape, cm, &z_tables[0], &alpha)?;
            mark("b4_quotients");
            Some((shape, response))
        }
        _ => None,
    };
    let get_z = |i| match &responses {
        Some((shape, values)) => values.ring(shape, &fl, &z_tables[0], i),
        None => z_ring(&fl, &z_tables, i),
    };
    let tree_z = PcsTree::commit_source(pcs_key, fl.z_total, &get_z, resident.as_deref_mut())?;
    drop(resident);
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
    let tree_0 = PcsTree::commit_reusing(
        pcs_key,
        fl.w0_total,
        &get_w0,
        &[
            (fl.w0_c_levels[0].0, &tree_c),
            (fl.w0_ygz_levels[0].0, &tree_ygz),
            (fl.w0_z_levels[0].0, &tree_z),
        ],
    );
    extra_roots.extend_from_slice(&tree_0.root);
    tr.absorb_rings(b"folded/u-0", &tree_0.root);

    mark("commit_w0");
    let lookup = match &b4 {
        Some(shape) => {
            let check = b4_folded::lookup(shape, &fl, &get_w0, &mut tr, &mut sink)?;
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
            v_gram_start = v_gram_start.add(w_ab.scale(u64::from(g_vals[g_idx])));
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
    let mut round = |grid: [E4; 3]| -> Result<E4, ProveError> {
        let [zero, one, two] = grid;
        if zero.add(one) != claim {
            return Err(ProveError::Sumcheck);
        }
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
            .reduce(|| [E4::ZERO; 3], add_grid);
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
                .reduce(|| [E4::ZERO; 3], add_grid);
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
    let beta_link: [E4; TAU] = core::array::from_fn(|_| tr.draw_e4(b"folded/link-tau"));
    let link_mix: [E4; 2] = core::array::from_fn(|_| tr.draw_e4(b"folded/link-s8"));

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
    let weights = b4.as_ref().map(|_| spliff_verify::b4_folded::Weights::draw(&mut tr));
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
                seg_off: z0_off + fl.z_segs[t].offset,
                wpr: fl.w_pad_rings[t],
                pp: fl.p_pad[t],
                p_cnt: fl.p_cnt[t],
                panel_w,
                wire_w,
                tau_w: tau_comb,
                scale: E4::ONE,
            });
        }
    }

    // Eq 2: Gram start on `G` inside `X_YGZ`
    {
        target_0 = target_0.add(g_pow.mul(v_gram_start.sub(g_w_sum.scale(G_OFFSET))));
        // `G` is tiny (`<= 256` rings × 3 digits); build exact sparse coeff-wise entries?
        // Wait: `G` has varying weights across `c ∈ 0..64` inside each ring!
        // Put `G` as a `TensorZ`-like coeff-indexed op? Even simpler: `G` has `<= 768` rings —
        // handle per-ring-per-coeff ops in a tiny `DenseSeg { off, data: Vec<[E4; 64]> }`?
        // YES! `768 × 64` `E4`s is ONLY `1.5 MB`!
        let mut g_base = vec![[E4::ZERO; PM60_D]; fl.g_stride_rings];
        for (idx, &gw) in g_weights.iter().enumerate() {
            g_base[idx / PM60_D][idx % PM60_D] = g_pow.mul(gw);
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
        g_pow = g_pow.mul(gamma_0);
    }

    // Eq 3..3+T: `(V8)` linear ports on `X_Z`
    for t in 0..s.tables.len() {
        target_0 = target_0.add(g_pow.mul(lin_rhs[t]));
        let eq_lp = eq_e4(&r_lin_p[t]);
        ops.push(RingOp::TensorZ {
            seg_off: z0_off + fl.z_segs[t].offset,
            wpr: fl.w_pad_rings[t],
            pp: fl.p_pad[t],
            p_cnt: fl.p_cnt[t],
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

            // A panel in lane b uses A[:, b*wr..(b+1)*wr]. Wide
            // tables always have a single lane and restart A at each block.
            let plane_stride = fl.p_pad[t] * fl.w_pad_rings[t];
            let pack = fl.c_pack[t];
            for lane in 0..pack {
                let key_off = lane * fl.w_rings[t];
                for sb in 0..fl.sb_cnt[t] {
                    let start = sb * S1_BLOCK;
                    let cols = (fl.w_rings[t] - start).min(S1_BLOCK);
                    let mut blocks = Vec::new();
                    for j in 0..TAU {
                        for d in 0..2 {
                            let sd = g_pow.mul(beta_c[j]).scale(if d == 0 { 1 } else { Z_BASE });
                            let pl_off = (2 * j + d) * plane_stride;
                            for p in (lane..fl.p_cnt[t]).step_by(pack) {
                                blocks.push((
                                    pl_off + p * fl.w_pad_rings[t] + start,
                                    sd.mul(eq_cp[p / pack]).mul(eq_csb[sb]),
                                ));
                            }
                        }
                    }
                    ops.push(RingOp::MatrixBlocks {
                        seg_off: z0_off + fl.z_segs[t].offset,
                        cols,
                        blocks,
                        base: base_s1[key_off..key_off + cols].to_vec(),
                    });
                }
            }

            // RHS on `X_C` (negative sign!):
            let c_plane_stride = fl.c_stride(t);
            let mut c_entries = Vec::with_capacity(S1_GAMMA * fl.c_panels(t) * fl.sb_cnt[t] * fl.k);
            for k in 0..S1_RANK {
                let ek = E4::ZERO.sub(g_pow.mul(eta_c[k]));
                for d in 0..PCS_DIGITS {
                    let sd = ek.scale(DIGIT_POWERS[d]);
                    let pl_off = c0_off + fl.c_segs[t].offset + (4 * k + d) * c_plane_stride;
                    for p in 0..fl.c_panels(t) {
                        let wp = sd.mul(eq_cp[p]);
                        for sb in 0..fl.sb_cnt[t] {
                            let ws = wp.mul(eq_csb[sb]);
                            let base_idx = pl_off + (p * fl.sb_pad[t] + sb) * fl.k;
                            for a in 0..fl.k {
                                c_entries.push((base_idx + a, ws.mul(alpha_bc[a])));
                            }
                        }
                    }
                }
            }
            ops.push(RingOp::Sparse {
                entries: c_entries,
                b: u_c_vec,
            });
            g_pow = g_pow.mul(gamma_0);
        }
    }
    // Eq (V5): `J Z - Y Alpha = 0`
    {
        for t in 0..s.tables.len() {
            ops.push(RingOp::TensorJ {
                seg_off: z0_off + fl.z_segs[t].offset,
                t,
                wpr: fl.w_pad_rings[t],
                pp: fl.p_pad[t],
                p_cnt: fl.p_cnt[t],
                tau_w: beta_j,
                scale: g_pow,
            });
        }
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
                    seg_off: z0_off + fl.z_segs[t].offset,
                    wpr: fl.w_pad_rings[t],
                    pp: fl.p_pad[t],
                    p_cnt: fl.p_cnt[t],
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
                    seg_off: z0_off + fl.z_segs[t].offset,
                    wpr: fl.w_pad_rings[t],
                    pp: fl.p_pad[t],
                    p_cnt: fl.p_pad[t],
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
    if let Some(op) = &link_op {
        let alpha_bl: Vec<E4> = alpha
            .iter()
            .map(|row| {
                let mut acc = E4::ZERO;
                for j in 0..TAU {
                    if row[j] != 0 {
                        acc = acc.add(beta_link[j].scale(signed60(i128::from(row[j]))));
                    }
                }
                acc
            })
            .collect();
        let mut rhs_link = E4::ZERO;
        for (a, &za) in op.z.iter().enumerate() {
            let (lo, hi) = slot8_to_e4_pair(za);
            let ze = link_mix[0].mul(lo).add(link_mix[1].mul(hi));
            rhs_link = rhs_link.add(alpha_bl[a].mul(ze));
        }
        target_0 = target_0.add(g_pow.mul(rhs_link));

        // Note: `prod = high[p] * ws[w]` in `Slot8` -> projected by `link_mix` into `E4`!
        // Since `(high[p] * ws[w])` has even/odd components:
        //   `even(a*b) = even(a)*even(b) + T*odd(a)*odd(b)` (where `T = E4([0,1,0,0])` is `X^2`!)
        //   `odd(a*b)  = even(a)*odd(b)  + odd(a)*even(b)`
        // So `proj(a * b) = (mix[0]*even(a) + mix[1]*odd(a))*even(b) + (mix[0]*T*odd(a) + mix[1]*even(a))*odd(b)`!
        // That's a sum of JUST TWO rank-1 `TensorZ` terms per table!!
        let low = fl.log_k;
        let t_shift = E4([0, 1, 0, 0]);
        for (t, ws) in op.weights.iter().enumerate() {
            let high = eq_table(&op.r[low..protocol::row_log(&l, t)]);
            let mut p_even = Vec::with_capacity(fl.p_cnt[t]);
            let mut p_odd = Vec::with_capacity(fl.p_cnt[t]);
            for p in 0..fl.p_cnt[t] {
                let (he, ho) = slot8_to_e4_pair(high[p]);
                p_even.push(link_mix[0].mul(he).add(link_mix[1].mul(ho)));
                p_odd.push(link_mix[0].mul(t_shift).mul(ho).add(link_mix[1].mul(he)));
            }
            let mut w_even = Vec::with_capacity(ws.len());
            let mut w_odd = Vec::with_capacity(ws.len());
            for &wv in ws {
                let (we, wo) = slot8_to_e4_pair(wv);
                w_even.push(we);
                w_odd.push(wo);
            }
            ops.push(RingOp::TensorZ {
                seg_off: z0_off + fl.z_segs[t].offset,
                wpr: fl.w_pad_rings[t],
                pp: fl.p_pad[t],
                p_cnt: fl.p_cnt[t],
                panel_w: p_even,
                wire_w: w_even,
                tau_w: beta_link,
                scale: g_pow,
            });
            ops.push(RingOp::TensorZ {
                seg_off: z0_off + fl.z_segs[t].offset,
                wpr: fl.w_pad_rings[t],
                pp: fl.p_pad[t],
                p_cnt: fl.p_cnt[t],
                panel_w: p_odd,
                wire_w: w_odd,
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
    let chunk_size = 4096usize;
    let n_chunks = fl.w0_total.div_ceil(chunk_size);
    let mut sparse_by_chunk = vec![Vec::new(); n_chunks];
    let mut mat_by_chunk = vec![Vec::new(); n_chunks];
    let mut tensors = Vec::new();
    let mut projections = Vec::new();
    let mut terms: Vec<CoeffRow> = Vec::new();
    let mut j_terms: Vec<Vec<CoeffRow>> = Vec::new();
    let projection = Projection::new(&j_mat, &eta_j);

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
                    let start = seg_off + rel;
                    let end = (start + cols).min(fl.w0_total);
                    for ci in start / chunk_size..end.div_ceil(chunk_size) {
                        mat_by_chunk[ci].push((start, end, offset, weight));
                    }
                }
            }
            RingOp::TensorZ {
                seg_off,
                wpr,
                pp,
                p_cnt,
                panel_w,
                mut wire_w,
                tau_w,
                scale,
            } => {
                // Summing the two digit planes with weights 1 and Z_BASE
                // recovers the signed Z value before any coefficient bind.
                let t = fl
                    .z_segs
                    .iter()
                    .position(|seg| seg.offset + z0_off == seg_off)
                    .ok_or(ProveError::Layout)?;
                let nw = s.tables[t].num_wires as usize;
                wire_w.resize(wpr * PM60_D, E4::ZERO);
                let panel: Vec<_> = panel_w
                    .iter()
                    .take(p_cnt)
                    .map(|&w| {
                        let factor = scale.mul(w);
                        tau_w.map(|x| x.mul(factor))
                    })
                    .collect();
                terms.par_extend((0..wpr).into_par_iter().map(|i| {
                    let first = i * PM60_D;
                    let mut row: CoeffRow = core::array::from_fn(|c| [wire_w[first + c], E4::ZERO]);
                    if first < nw && row.iter().any(|x| x[0] != E4::ZERO) {
                        for (p, weights) in panel.iter().take(fl.p_cnt[t]).enumerate() {
                            if panel_w[p] == E4::ZERO {
                                continue;
                            }
                            let z = &z_tables[t][p * nw + first..(p + 1) * nw];
                            for (pair, v) in row.iter_mut().zip(z) {
                                pair[1] = pair[1].add(z_dot(v, weights));
                            }
                        }
                    }
                    row
                }));
                tensors.push((seg_off, wpr, pp, panel, offset));
            }
            RingOp::TensorJ {
                seg_off,
                t,
                wpr,
                pp,
                p_cnt,
                tau_w,
                scale,
            } => {
                let nw = s.tables[t].num_wires as usize;
                let wr = fl.w_rings[t];
                let weights = tau_w.map(|x| x.mul(scale));
                let table = (0..p_cnt * wr)
                    .into_par_iter()
                    .map(|i| {
                        let p = i / wr;
                        let first = i % wr * PM60_D;
                        let x = fl.j_base(t, p) + first as u64;
                        let left = projection.ring(x);
                        let mut row = left.map(|l| [l, E4::ZERO]);
                        for (pair, z) in row
                            .iter_mut()
                            .zip(&z_tables[t][p * nw + first..(p + 1) * nw])
                        {
                            pair[1] = z_dot(z, &weights);
                        }
                        row
                    })
                    .collect();
                debug_assert_eq!(t, j_terms.len());
                j_terms.push(table);
                projections.push((seg_off, wpr * pp, weights));
            }
        }
    }
    let mut w0_claim = target_0;
    let mut r_0 = Vec::with_capacity(6 + s_pad.ilog2() as usize);
    let mut bind_round = |[zero, one, two]: [E4; 3], r_0: &mut Vec<E4>| -> Result<E4, ProveError> {
        if zero.add(one) != w0_claim {
            return Err(ProveError::Sumcheck);
        }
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
            .chain(j_terms.par_iter().flatten())
            .map(|v| prefix_grid(&v[..n]))
            .reduce(|| [E4::ZERO; 3], add_grid);
        let x = bind_round(grid, &mut r_0)?;
        terms
            .par_iter_mut()
            .chain(j_terms.par_iter_mut().flatten())
            .for_each(|v| bind_pairs(&mut v[..n], x));
    }
    let left: Vec<_> = terms.into_iter().map(|v| v[0][0]).collect();
    let mut j_cur: Vec<Vec<_>> = j_terms
        .into_iter()
        .map(|v| v.par_iter().map(|row| row[0][0]).collect())
        .collect();
    let eq0_c: [E4; PM60_D] = eq_e4(&r_0).try_into().unwrap();
    complete_projection(&fl, &projection, &eq0_c, &mut j_cur);
    let chunk = |ci: usize| {
        let start = ci * chunk_size;
        let end = (start + chunk_size).min(fl.w0_total);
        let mut values = vec![[E4::ZERO; 2]; end - start];
        for &(i, term, w) in &sparse_by_chunk[ci] {
            let dst = &mut values[i - start][0];
            *dst = dst.add(w.mul(left[term]));
        }
        for &(lo, hi, term, w) in &mat_by_chunk[ci] {
            for i in start.max(lo)..end.min(hi) {
                let dst = &mut values[i - start][0];
                *dst = dst.add(w.mul(left[term + i - lo]));
            }
        }
        for (seg, wpr, pp, panel, term) in &tensors {
            let stride = wpr * pp;
            for i in start.max(*seg)..end.min(seg + z_digits * TAU * stride) {
                let plane = (i - seg) / stride;
                let p = (i - seg) % stride / wpr;
                if let Some(weights) = panel.get(p) {
                    let mut w = weights[plane / z_digits];
                    if plane % z_digits == 1 {
                        w = w.scale(Z_BASE);
                    }
                    let dst = &mut values[i - start][0];
                    *dst = dst.add(w.mul(left[term + (i - seg) % wpr]));
                }
            }
        }
        for (t, &(seg, stride, weights)) in projections.iter().enumerate() {
            for i in start.max(seg)..end.min(seg + z_digits * TAU * stride) {
                let plane = (i - seg) / stride;
                let mut w = weights[plane / z_digits];
                if plane % z_digits == 1 {
                    w = w.scale(Z_BASE);
                }
                let dst = &mut values[i - start][0];
                *dst = dst.add(w.mul(j_cur[t][(i - seg) % stride]));
            }
        }
        for (i, pair) in values.iter_mut().enumerate() {
            let poly = get_w0(start + i);
            let mut limbs = [0i128; 4];
            for (&v, e) in poly.iter().zip(&eq0_c) {
                for (limb, &x) in limbs.iter_mut().zip(&e.0) {
                    *limb += i128::from(v) * i128::from(x);
                }
            }
            pair[1] = E4(limbs.map(signed60));
        }
        values
    };
    let mut early = Vec::new();
    while fl.w0_total.div_ceil(1 << early.len()) > 1 << 27 {
        let grid = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let mut v = chunk(ci);
                for &x in &early {
                    bind_prefix(&mut v, x);
                }
                prefix_grid(&v)
            })
            .reduce(|| [E4::ZERO; 3], add_grid);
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
            .reduce(|| [E4::ZERO; 3], add_grid);
        let x = bind_round(grid, &mut r_0)?;
        chunks.par_iter_mut().for_each(|v| bind_prefix(v, x));
    }
    let mut top: Vec<_> = chunks.into_iter().map(|v| v[0]).collect();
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
    let (leaf_rings_data, u_leaf, u_leaf_lo, r_leaf, val_leaf) = prove_layers_from(
        pcs_key,
        &mut tr,
        &mut extra_roots,
        &mut sink,
        tree_0,
        r_0,
        val_0,
        Some((fl.w0_total, &get_w0)),
        short,
    )
    .ok_or(ProveError::Sumcheck)?;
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
        continuation: None,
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

    let cols = if two { 2 } else { 1 };
    let total_leaf = s_leaf + PCS_ULO_RINGS;
    let col_rings = if two && total_leaf > 256 {
        256.max(total_leaf.div_ceil(2))
    } else {
        total_leaf.div_ceil(cols)
    };
    let mut x_flat = vec![0i64; col_rings * cols * PM60_D];
    for (rho, poly) in leaf_rings_data.iter().chain(&u_leaf_lo).enumerate() {
        for c in 0..PM60_D {
            x_flat[rho * PM60_D + c] = i64::from(poly[c]);
        }
    }

    if two {
        let mut x0 = x_flat;
        let mut x1 = x0.split_off(col_rings * PM60_D);
        let first =
            terminal::commit_column(false, &vk.terminal_key_slots, &mut x0, profile, 0, &mut rng)
                .ok_or(ProveError::Response)?;
        let second =
            terminal::commit_column(true, &vk.terminal_key_slots, &mut x1, profile, 0, &mut rng)
                .ok_or(ProveError::Response)?;
        proof.root_commitment = first.root;
        proof.cascade_commitments = second.root;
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
        let bank = bank_width(profile, 0, true);
        let width = col_rings + bank;
        let end = width * PM60_D;
        let to_slots = |a: &[i64]| {
            a[..end]
                .chunks_exact(PM60_D)
                .map(slots60)
                .collect::<Vec<_>>()
        };
        let (a_s, b_s) = (to_slots(&x0), to_slots(&x1));
        for (tie, r) in proof.linear_tie_rings.iter_mut().zip(&rows) {
            let (l0, l1) = r.split_at(width);
            let d0 = inner60(l0, &a_s);
            let d1 = inner60(l1, &b_s);
            *tie = core::array::from_fn(|i| add60(d0[i], d1[i]));
            proof
                .cascade_commitments
                .extend([inner60(l1, &a_s), inner60(l0, &b_s)]);
        }
        proof.cascade_commitments.extend(extra_roots);
        let f = hop::fold(&proof, &mut term_tr, rows, rhs).ok_or(ProveError::Sumcheck)?;
        let mut folded_x = vec![0i64; x0.len()];
        terminal::shift(&mut folded_x, &x1, &f.challenge);
        for (v, a) in folded_x.iter_mut().zip(x0) {
            *v += a;
        }
        let c = slots60(&f.challenge.map(i64::from));
        let exact = first
            .exact
            .iter()
            .zip(&second.exact)
            .map(|(a, b)| hop::add_product(a, &c, b))
            .collect();
        terminal::respond(
            &vk.terminal_key_slots,
            &mut proof,
            term_tr,
            &f.linear,
            &f.root,
            exact,
            &f.tie,
            &folded_x,
            rng,
        )
        .ok_or(ProveError::Response)?;
    } else {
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
    }
    Ok(proof.to_bytes())
}

#[cfg(test)]
mod packed_tests;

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
                        Slot8::ZERO
                    } else {
                        tr.draw_slot8(b"a")
                    };
                    v.push(a);
                    v.push(if c < h && h != 19 {
                        tr.draw_slot8(b"b")
                    } else {
                        a
                    });
                }
                LinkColumn::Dense(v)
            })
            .collect();
        let term = LinkPoly {
            coeff: tr.draw_slot8(b"mix"),
            cols: (0..cols.len()).collect(),
        };
        let grid = term.round(19, &cols);
        for (i, &y) in grid.iter().enumerate() {
            let want = (0..20).fold(Slot8::ZERO, |sum, h| {
                sum.add(cols.iter().fold(term.coeff, |prod, c| {
                    let a = c.at(2 * h);
                    prod.mul(a.add(c.at(2 * h + 1).sub(a).scale(i as u64)))
                }))
            });
            assert_eq!(y, want);
        }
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
}
