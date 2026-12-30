//! Recursive `PM60` Vector Commitment Scheme (`Kestrel` Protocol 1 + Geometric `A_inner` Tree).
//!
//! Every level uses a prefix of the same 12 × 2048 ring key. The E4
//! sumchecks reduce to at most `PCS_LEAF_MAX` rings before the terminal
//! opens the witness and the low digits of its root.

use crate::tensor_bin1::eq_e4;
use alloc::{vec, vec::Vec};
use spliff_core::{field::*, Ring60, Transcript, E4};

pub mod layers;

/// Number of ring equations in an inner commitment.
pub const PCS_RANK: usize = 12;
/// Balanced base-`2^15` digits per `R_60` coefficient (`4 * 15 = 60` bits).
pub const PCS_DIGITS: usize = 4;
/// Digit rings per inner commitment (`12 * 4 = 48`).
pub const PCS_GAMMA: usize = PCS_RANK * PCS_DIGITS;
/// Maximum block width in rings for `A_inner` (`32x` shrink per layer).
pub const PCS_BLOCK: usize = 2048;
/// Digit rings per per-block `E4[Y]/(Y^64 + 1)` partial (`4` `E4` limbs * `4` digits = `16` rings).
pub const PCS_Z_RINGS: usize = 4 * PCS_DIGITS;
/// Stop before the one-digit fold. The terminal opens the bounded digit
/// vector and the low root digits together, with no extra ring challenge.
pub const PCS_LEAF_MAX: usize = 1024;
/// Low bits dropped by 32-bit `Power2Round` root compression (`u_hi = v >> 28`, `256 B/ring`).
pub const PCS_ULO_BITS: u32 = 28;
/// Two balanced base-`2^15` digit rings per root row (`12 * 2 = 24` rings for `u_lo ∈ [0, 2^28)`).
pub const PCS_ULO_RINGS: usize = PCS_RANK * 2;
pub const PCS_ULO_SHIFT0: i64 = 1 << 14;
pub const PCS_ULO_SHIFT1: i64 = 1 << 12;
pub const PCS_ULO_OFFSET: u64 = 16384u64 + (4096u64 << 15);

pub const DIGIT_SHIFT: i64 = 1 << 14;
pub const DIGIT_POWERS: [u64; PCS_DIGITS] = [1, 1 << 15, 1 << 30, 1 << 45];
pub const DIGIT_OFFSET: u64 =
    ((16384u128 * (1u128 + (1u128 << 15) + (1u128 << 30) + (1u128 << 45))) % (P60 as u128)) as u64;
pub const W_POWERS: [u64; 3] = [1, 1 << 15, 1 << 30];

/// Public seed for the inner matrix of the v3 folded transcript. The
/// relation digest still seeds both transcripts and the terminal key.
pub const PCS_UNIVERSAL_SEED: [u8; 32] = *b"spliff/pm60/universal-pcs/v3....";

/// Single fixed `PCS_RANK × PCS_BLOCK` unstructured `PM60` key in slot order.
pub struct PcsKey {
    /// `[row * PCS_BLOCK + col]` in slot order.
    pub inner: Vec<Ring60>,
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    freq_cell: std::sync::OnceLock<Vec<ntt16::Spectrum>>,
}

impl PcsKey {
    /// Share the immutable slot matrix and its native commitment spectra
    /// across all relations. Initialization never waits on a Rayon worker.
    #[cfg(feature = "std")]
    pub fn universal() -> &'static Self {
        static KEY: std::sync::OnceLock<PcsKey> = std::sync::OnceLock::new();
        KEY.get_or_init(|| {
            let key = Self::expand(&PCS_UNIVERSAL_SEED);
            #[cfg(not(target_family = "wasm"))]
            key.prepared_freqs();
            key
        })
    }

    pub fn expand(seed: &[u8; 32]) -> Self {
        let mut reader = blake3::Hasher::new_keyed(seed)
            .update(b"spliff/pm60/pcs-inner/v2")
            .finalize_xof();
        let mut buf = [0u8; 8192];
        let mut pos = buf.len();
        let mut inner = vec![[0u64; PM60_D]; PCS_RANK * PCS_BLOCK];
        for c in 0..PCS_BLOCK {
            for r in 0..PCS_RANK {
                for x in &mut inner[r * PCS_BLOCK + c] {
                    loop {
                        if pos == buf.len() {
                            reader.fill(&mut buf);
                            pos = 0;
                        }
                        let v = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap())
                            & ((1u64 << 60) - 1);
                        pos += 8;
                        if v < P60 {
                            *x = v;
                            break;
                        }
                    }
                }
            }
        }
        Self {
            inner,
            #[cfg(all(feature = "std", not(target_family = "wasm")))]
            freq_cell: std::sync::OnceLock::new(),
        }
    }

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    /// Native accelerator input in [rank, ring, slot, bit-reversed frequency] order.
    pub fn prepared_freqs(&self) -> &[ntt16::Spectrum] {
        // Must stay sequential inside `OnceLock::get_or_init` because callers invoke
        // `commit_block_coeff` from inside Rayon worker threads (par_iter here would deadlock!).
        self.freq_cell
            .get_or_init(|| self.inner.iter().map(ntt16::forward).collect())
    }

    /// Return a pointwise dot product to the canonical coefficient basis.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    pub fn finish_frequency_dot(f: [u64; 2 * PM60_D]) -> Ring60 {
        let mut y = crate::prepared::inverse(f);
        transform_ring60(&mut y, true);
        y
    }

    /// `A_inner[..cols] * data` in coefficient order (canonical residues in `[0, P60)`).
    /// The 16-point dot already returns slots. Only the outer inverse remains.
    /// Zero rings are trimmed and skipped: the work depends on where `data_slots` is zero.
    pub fn commit_block_coeff(&self, data_slots: &[Ring60]) -> [Ring60; PCS_RANK] {
        self.commit_block(data_slots, true)
    }

    /// The same value as `commit_block_coeff`. No ring is compared with zero:
    /// which rings are transformed and multiplied depends only on `data_slots.len()`.
    pub fn commit_block_coeff_dense(&self, data_slots: &[Ring60]) -> [Ring60; PCS_RANK] {
        self.commit_block(data_slots, false)
    }

    fn commit_block(&self, data_slots: &[Ring60], trim: bool) -> [Ring60; PCS_RANK] {
        #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
        let _ = trim;
        let cols = data_slots.len();
        assert!(cols <= PCS_BLOCK);
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        if cols >= 32 {
            use rayon::prelude::*;
            // The ARM kernel revisits the same columns for each set of
            // eight points. Bound those two streams to 64 KiB. dot carries
            // the unreduced sums across slices up to MAX_COLUMNS.
            const SLAB: usize = if cfg!(target_arch = "aarch64") {
                32
            } else {
                ntt16::MAX_COLUMNS
            };
            // Keep key offsets even when an entire slab is padding. Reuse
            // the same live spectra across all rank rows.
            let mut spectra = Vec::with_capacity(cols);
            let mut blocks = Vec::with_capacity(cols.div_ceil(SLAB));
            for (i, chunk) in data_slots.chunks(SLAB).enumerate() {
                let (first, last) = if trim {
                    let Some(first) = chunk.iter().position(|s| *s != [0; PM60_D]) else {
                        continue;
                    };
                    let last = chunk.iter().rposition(|s| *s != [0; PM60_D]).unwrap();
                    (first, last)
                } else {
                    (0, chunk.len() - 1)
                };
                let offset = i * SLAB + first;
                let start = spectra.len();
                spectra.extend(chunk[first..=last].iter().map(|s| {
                    if trim && *s == [0; PM60_D] {
                        [0; 2 * PM60_D]
                    } else {
                        #[cfg(test)]
                        FORWARDS.with(|n| n.set(n.get() + 1));
                        ntt16::forward(s)
                    }
                }));
                blocks.push((offset, start, spectra.len() - start));
            }
            if blocks.is_empty() {
                return [[0; PM60_D]; PCS_RANK];
            }
            let freqs = self.prepared_freqs();
            let product = |r: usize| {
                let row = &freqs[r * PCS_BLOCK..r * PCS_BLOCK + cols];
                let mut y = ntt16::dot(
                    blocks
                        .iter()
                        .map(|&(col, start, n)| (&row[col..col + n], &spectra[start..start + n])),
                );
                transform_ring60(&mut y, true);
                y
            };
            // Lower levels already parallelize across blocks. At the
            // root or a standalone call, distribute the rank rows.
            if spectra.len() >= 256
                && rayon::current_thread_index().is_none()
                && rayon::current_num_threads() > 1
            {
                let mut out = [[0; PM60_D]; PCS_RANK];
                out.par_iter_mut()
                    .enumerate()
                    .for_each(|(r, dst)| *dst = product(r));
                return out;
            }
            return core::array::from_fn(product);
        }
        core::array::from_fn(|r| {
            let row = &self.inner[r * PCS_BLOCK..r * PCS_BLOCK + cols];
            let mut y = inner60(row, data_slots);
            transform_ring60(&mut y, true);
            y
        })
    }

    /// Batched contraction of `A_inner` across ALL tree checks + `Eq-Commit` sharing one `u`,
    /// given precomputed `w_ker = negacyclic_kernel(eq_coeff, u)`.
    /// Fused 4-component inner loop + native Rayon parallelism across `PCS_RANK` rows (`8x` faster!).
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn eval_batched_with_kernel(
        &self,
        cols: usize,
        weights: &[E4],
        w_ker: &[E4; PM60_D],
    ) -> E4 {
        let eval_row = |k: usize| -> [[u64; PM60_D]; 4] {
            let row = &self.inner[k * PCS_BLOCK..k * PCS_BLOCK + cols];
            let wrow = &weights[k * cols..(k + 1) * cols];
            contract_e4(row, wrow)
        };

        let mut acc_slots = [[0u64; PM60_D]; 4];
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        let par_done = {
            use rayon::prelude::*;
            if cols >= 256 && rayon::current_num_threads() > 1 {
                let partials: Vec<[[u64; PM60_D]; 4]> =
                    (0..PCS_RANK).into_par_iter().map(eval_row).collect();
                for part in partials {
                    for comp in 0..4 {
                        for i in 0..PM60_D {
                            acc_slots[comp][i] = add60(acc_slots[comp][i], part[comp][i]);
                        }
                    }
                }
                true
            } else {
                false
            }
        };
        #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
        let par_done = false;
        if !par_done {
            for k in 0..PCS_RANK {
                let part = eval_row(k);
                for comp in 0..4 {
                    for i in 0..PM60_D {
                        acc_slots[comp][i] = add60(acc_slots[comp][i], part[comp][i]);
                    }
                }
            }
        }
        for comp in 0..4 {
            transform_ring60(&mut acc_slots[comp], true);
        }
        let mut total = E4::ZERO;
        for i in 0..PM60_D {
            let a_i = E4([
                acc_slots[0][i],
                acc_slots[1][i],
                acc_slots[2][i],
                acc_slots[3][i],
            ]);
            total = total.add(a_i.mul(w_ker[i]));
        }
        total
    }

    /// Batched contraction of `A_inner` across ALL tree checks + `Eq-Commit` sharing one `u`:
    /// computes `sum_{k<12, rho<cols} weights[k * cols + rho] * <M(A_{k,rho})^T u, eq_coeff>`
    /// in **ONE single pass** over `A_inner` + **4 `transform_ring60` calls total**!
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn eval_batched(
        &self,
        cols: usize,
        weights: &[E4],
        u: &[E4; PM60_D],
        eq_coeff: &[E4; PM60_D],
    ) -> E4 {
        let w_ker = negacyclic_kernel(eq_coeff, u);
        self.eval_batched_with_kernel(cols, weights, &w_ker)
    }

    /// Evaluate `\sum_{k<12} eta[k] * \sum_{rho<r_blk} eq_rho[rho] * <M(A_{k,rho})^T u, eq_coeff>`
    /// in `O(12 * r_blk)` ops via Kestrel Lemma 4.1 (linearly contract `A` in slot domain first!).
    pub fn eval_contracted(
        &self,
        r_blk: usize,
        eta: &[E4; PCS_RANK],
        eq_rho: &[E4],
        u: &[E4; PM60_D],
        eq_coeff: &[E4; PM60_D],
    ) -> E4 {
        let mut weights = vec![E4::ZERO; PCS_RANK * r_blk];
        for k in 0..PCS_RANK {
            let ek = eta[k];
            for rho in 0..r_blk {
                weights[k * r_blk + rho] = ek.mul(eq_rho[rho]);
            }
        }
        self.eval_batched(r_blk, &weights, u, eq_coeff)
    }
}

/// Rank-1 bucketed accumulator for batched `A_inner` contractions (`eval_prefix_batched`).
/// Replaces dense `12 * 2048` `E4` weight matrices (`768 KiB` + `24,576` `E4::mul`s/term)
/// with `12` `E4::mul`s/term and ONE single parallel scan over `A_inner`!
pub struct PrefixBatch {
    buckets: Vec<(usize, [E4; PCS_RANK])>,
    extras: Vec<(usize, [E4; PCS_RANK], Vec<E4>)>,
}

impl Default for PrefixBatch {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixBatch {
    pub fn new() -> Self {
        Self {
            buckets: Vec::new(),
            extras: Vec::new(),
        }
    }

    pub fn add_prefix(&mut self, cols: usize, scale: E4, eta: &[E4; PCS_RANK]) {
        if cols == 0 || scale == E4::ZERO {
            return;
        }
        if let Some((_, dst)) = self.buckets.iter_mut().find(|(c, _)| *c == cols) {
            for k in 0..PCS_RANK {
                dst[k] = dst[k].add(scale.mul(eta[k]));
            }
        } else {
            self.buckets
                .push((cols, core::array::from_fn(|k| scale.mul(eta[k]))));
        }
    }

    pub fn add_extra(&mut self, cols: usize, eta: [E4; PCS_RANK], weights: Vec<E4>) {
        if cols == 0 {
            return;
        }
        self.extras.push((cols, eta, weights));
    }
}

impl PcsKey {
    /// Rank-1 segmented single-pass contraction over `A_inner`:
    /// exact algebraic match to `eval_batched_with_kernel`, with `0` `a_weights` allocation
    /// and `64` `E4::mul`s per segment instead of `2,048` per term!
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn eval_prefix_batched(
        &self,
        batch: &PrefixBatch,
        r_nr: &[E4],
        w_ker: &[E4; PM60_D],
    ) -> E4 {
        if batch.buckets.is_empty() && batch.extras.is_empty() {
            return E4::ZERO;
        }
        let mut bounds: Vec<usize> = batch.buckets.iter().map(|&(c, _)| c).collect();
        // Tiny insertion sort avoids pulling `core::slice::sort` (~3.7 KiB) into Wasm!
        for i in 1..bounds.len() {
            let key = bounds[i];
            let mut j = i;
            while j > 0 && bounds[j - 1] > key {
                bounds[j] = bounds[j - 1];
                j -= 1;
            }
            bounds[j] = key;
        }
        bounds.dedup();

        let mut eq_cache: Vec<(usize, Vec<E4>)> = Vec::new();
        let mut segments: Vec<(usize, usize, usize, [E4; PCS_RANK])> =
            Vec::with_capacity(bounds.len());
        let mut lo = 0usize;
        for &hi in &bounds {
            let log_seg = hi.next_power_of_two().ilog2() as usize;
            let eq_idx = if let Some(pos) = eq_cache.iter().position(|(l, _)| *l == log_seg) {
                pos
            } else {
                eq_cache.push((log_seg, eq_e4(&r_nr[..log_seg])));
                eq_cache.len() - 1
            };
            let mut seg_eta = [E4::ZERO; PCS_RANK];
            for &(cols_b, ref eta_b) in &batch.buckets {
                if cols_b < hi {
                    continue;
                }
                let log_b = cols_b.next_power_of_two().ilog2() as usize;
                let mut suffix = E4::ONE;
                for &rv in &r_nr[log_seg..log_b] {
                    suffix = suffix.mul(E4::ONE.sub(rv));
                }
                for k in 0..PCS_RANK {
                    seg_eta[k] = seg_eta[k].add(eta_b[k].mul(suffix));
                }
            }
            segments.push((lo, hi, eq_idx, seg_eta));
            lo = hi;
        }

        let add_scaled_slots = |dst: &mut [[u64; PM60_D]; 4], src: &[[u64; PM60_D]; 4], sc: E4| {
            if sc == E4::ZERO {
                return;
            }
            for i in 0..PM60_D {
                let v = E4([src[0][i], src[1][i], src[2][i], src[3][i]]).mul(sc);
                for comp in 0..4 {
                    dst[comp][i] = add60(dst[comp][i], v.0[comp]);
                }
            }
        };

        let eval_row = |k: usize| -> [[u64; PM60_D]; 4] {
            let row = &self.inner[k * PCS_BLOCK..];
            let mut out = [[0u64; PM60_D]; 4];
            for &(lo, hi, eq_idx, ref seg_eta) in &segments {
                let sc = seg_eta[k];
                if sc == E4::ZERO {
                    continue;
                }
                let part = contract_e4(&row[lo..hi], &eq_cache[eq_idx].1[lo..hi]);
                add_scaled_slots(&mut out, &part, sc);
            }
            for (cols, eta, ws) in &batch.extras {
                let sc = eta[k];
                if sc == E4::ZERO {
                    continue;
                }
                let part = contract_e4(&row[..*cols], &ws[..*cols]);
                add_scaled_slots(&mut out, &part, sc);
            }
            out
        };

        let mut acc_slots = [[0u64; PM60_D]; 4];
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        let par_done = {
            use rayon::prelude::*;
            let max_work = bounds
                .last()
                .copied()
                .unwrap_or(0)
                .max(batch.extras.iter().map(|x| x.0).max().unwrap_or(0));
            if max_work >= 64 && rayon::current_num_threads() > 1 {
                let partials: Vec<[[u64; PM60_D]; 4]> =
                    (0..PCS_RANK).into_par_iter().map(eval_row).collect();
                for part in partials {
                    for comp in 0..4 {
                        for i in 0..PM60_D {
                            acc_slots[comp][i] = add60(acc_slots[comp][i], part[comp][i]);
                        }
                    }
                }
                true
            } else {
                false
            }
        };
        #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
        let par_done = false;
        if !par_done {
            for k in 0..PCS_RANK {
                let part = eval_row(k);
                for comp in 0..4 {
                    for i in 0..PM60_D {
                        acc_slots[comp][i] = add60(acc_slots[comp][i], part[comp][i]);
                    }
                }
            }
        }
        for comp in 0..4 {
            transform_ring60(&mut acc_slots[comp], true);
        }
        let mut total = E4::ZERO;
        for i in 0..PM60_D {
            let a_i = E4([
                acc_slots[0][i],
                acc_slots[1][i],
                acc_slots[2][i],
                acc_slots[3][i],
            ]);
            total = total.add(a_i.mul(w_ker[i]));
        }
        total
    }
}

/// Fast negacyclic product `a * b` in `E4[Y]/(Y^64 + 1)` via `transform_ring60` (`11x` faster than `O(64^2)`!).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn negacyclic_mul_e4(a: &[E4; PM60_D], b: &[E4; PM60_D]) -> [E4; PM60_D] {
    let to_slots = |v: &[E4; PM60_D]| -> [Ring60; 4] {
        let mut out = [[0u64; PM60_D]; 4];
        for i in 0..PM60_D {
            let e = v[i].0;
            out[0][i] = e[0];
            out[1][i] = e[1];
            out[2][i] = e[2];
            out[3][i] = e[3];
        }
        for comp in 0..4 {
            transform_ring60(&mut out[comp], false);
        }
        out
    };
    let sa = to_slots(a);
    let sb = to_slots(b);
    let mut sc = [[0u64; PM60_D]; 4];
    for c1 in 0..4 {
        for c2 in 0..4 {
            let prod = inner60(
                core::slice::from_ref(&sa[c1]),
                core::slice::from_ref(&sb[c2]),
            );
            if c1 + c2 < 4 {
                let dst = &mut sc[c1 + c2];
                for i in 0..PM60_D {
                    dst[i] = add60(dst[i], prod[i]);
                }
            } else {
                let dst = &mut sc[c1 + c2 - 4];
                for i in 0..PM60_D {
                    dst[i] = add60(dst[i], mul60(prod[i], ZETA16));
                }
            }
        }
    }
    for comp in 0..4 {
        transform_ring60(&mut sc[comp], true);
    }
    core::array::from_fn(|i| E4([sc[0][i], sc[1][i], sc[2][i], sc[3][i]]))
}

/// Precompute `w[i] = sum_j x[j] * (if i+j<64 { u[i+j] } else { -u[i+j-64] })` via exact identity
/// `negacyclic_kernel(x, u) == negacyclic_mul_e4(u, adj(x))` (`11x` faster than `O(64^2)`!).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn negacyclic_kernel(x: &[E4; PM60_D], u: &[E4; PM60_D]) -> [E4; PM60_D] {
    let mut x_adj = [E4::ZERO; PM60_D];
    x_adj[0] = x[0];
    for j in 1..PM60_D {
        x_adj[PM60_D - j] = E4::ZERO.sub(x[j]);
    }
    negacyclic_mul_e4(u, &x_adj)
}

/// Compute `<M(a) x, u>` in `E4`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn negacyclic_bilinear(a: &[E4; PM60_D], x: &[E4; PM60_D], u: &[E4; PM60_D]) -> E4 {
    let w = negacyclic_kernel(x, u);
    let mut sum = E4::ZERO;
    for i in 0..PM60_D {
        if a[i] != E4::ZERO {
            sum = sum.add(a[i].mul(w[i]));
        }
    }
    sum
}

/// Deterministic geometric-tree block schedule for a vector of `len` rings committed under `A_inner`.
/// Returns `(level_len_rings, r_blk)` for each level `0..=D`; top level `D` has `len <= PCS_BLOCK`.
pub fn tree_levels(mut len: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    loop {
        let r_blk = block_width_for_tree(len);
        out.push((len, r_blk));
        if len <= PCS_LEAF_MAX {
            break;
        }
        let m = len.div_ceil(r_blk);
        len = m * PCS_GAMMA;
    }
    out
}

/// Deterministic block width for `TreeCommit` & `reduce_layer` guaranteeing strict convergence to `<= PCS_LEAF_MAX`.
pub fn block_width_for_tree(s: usize) -> usize {
    if s > 16384 {
        2048
    } else if s > 6144 {
        1024
    } else if s > 2048 {
        512
    } else if s > PCS_LEAF_MAX {
        256
    } else {
        s.max(1)
    }
}

/// Deterministic layout of `W_{i+1}` produced by one folding layer on `W_i` (`s` rings).
#[derive(Clone, Debug)]
pub struct LayerLayout {
    pub s_in: usize,
    pub r_blk: usize,
    pub m: usize,
    pub w_digits: usize,
    pub explicit_z: bool,
    pub w_off: usize,
    pub w_len: usize,
    /// `(offset_in_W_next, len_rings, r_blk_for_level)` for `TreeNodes(T_0)` (`levels[0]` is `T_0`).
    pub t_levels: Vec<(usize, usize, usize)>,
    /// `(offset_in_W_next, len_rings, r_blk_for_level)` for `TreeNodes(Z_0)` (empty if `explicit_z`).
    pub z_levels: Vec<(usize, usize, usize)>,
    pub s_next: usize,
}

impl LayerLayout {
    pub fn new(s_in: usize) -> Self {
        assert!(s_in > PCS_LEAF_MAX);
        let r_blk = block_width_for_tree(s_in);
        let m = s_in.div_ceil(r_blk);
        let explicit_z = s_in <= 1024;
        let w_digits = if explicit_z {
            1
        } else if m > 1024 {
            3
        } else {
            2
        };
        let w_off = 0;
        let w_len = w_digits * r_blk;
        let mut cursor = w_len;

        let t_spec = tree_levels(m * PCS_GAMMA);
        let mut t_levels = Vec::with_capacity(t_spec.len());
        for (len, rb) in t_spec {
            t_levels.push((cursor, len, rb));
            cursor += len;
        }

        let mut z_levels = Vec::new();
        if !explicit_z {
            let z_spec = tree_levels(m * PCS_Z_RINGS);
            z_levels.reserve(z_spec.len());
            for (len, rb) in z_spec {
                z_levels.push((cursor, len, rb));
                cursor += len;
            }
        }
        Self {
            s_in,
            r_blk,
            m,
            w_digits,
            explicit_z,
            w_off,
            w_len,
            t_levels,
            z_levels,
            s_next: cursor,
        }
    }
}

/// Rank-1 tensor fold challenges `c_j = c_hi[j / lo_len] * c_lo[j % lo_len]` in `Z[Y]/(Y^64+1)`.
/// Verifier evaluates `\sum_j eq(r, j) c_j` in `O(sqrt(m))`!
pub struct TensorChallenges {
    pub lo_bits: usize,
    pub hi_len: usize,
    pub lo_len: usize,
    pub c_lo: Vec<[i8; PM60_D]>,
    pub c_hi: Vec<[i8; PM60_D]>,
}

impl TensorChallenges {
    pub fn draw(tr: &mut Transcript, m: usize) -> Self {
        let m_bits = m.next_power_of_two().ilog2() as usize;
        let lo_bits = if m <= 16 { m_bits } else { m_bits / 2 };
        let lo_len = 1usize << lo_bits;
        let hi_len = m.div_ceil(lo_len);
        let mut draw_vec = |n: usize, tag: &[u8]| -> Vec<[i8; PM60_D]> {
            let seed = tr.squeeze_digest(tag);
            let mut xof = blake3::Hasher::new_keyed(&seed).finalize_xof();
            (0..n)
                .map(|_| {
                    let mut s = [0u8; 32];
                    xof.fill(&mut s);
                    Transcript::draw_quinary_unit(&s)
                })
                .collect()
        };
        let c_lo = draw_vec(lo_len.min(m), b"pcs/c-lo");
        let c_hi = if hi_len == 1 {
            let mut one = [0i8; PM60_D];
            one[0] = 1;
            vec![one]
        } else {
            draw_vec(hi_len, b"pcs/c-hi")
        };
        Self {
            lo_bits,
            hi_len,
            lo_len,
            c_lo,
            c_hi,
        }
    }

    /// Evaluate `\sum_{j=0}^{m-1} eq(r, j) * c_j` in `E4[Y]/(Y^64 + 1)` in `O(sqrt(m))`.
    pub fn eval_at(&self, m: usize, r: &[E4]) -> [E4; PM60_D] {
        let eq_lo = eq_e4(&r[..self.lo_bits]);
        let eq_hi = eq_e4(&r[self.lo_bits..]);
        let mut sum_lo = [E4::ZERO; PM60_D];
        for (b, c) in self.c_lo.iter().enumerate() {
            let e = eq_lo[b];
            for k in 0..PM60_D {
                if c[k] != 0 {
                    sum_lo[k] = sum_lo[k].add(e.scale(signed60(i128::from(c[k]))));
                }
            }
        }
        // Handle partial last hi-row accurately if `m` is not a multiple of `lo_len`.
        let full_hi = m / self.lo_len;
        let mut sum_hi = [E4::ZERO; PM60_D];
        for a in 0..full_hi {
            let e = eq_hi[a];
            let c = &self.c_hi[a];
            for k in 0..PM60_D {
                if c[k] != 0 {
                    sum_hi[k] = sum_hi[k].add(e.scale(signed60(i128::from(c[k]))));
                }
            }
        }
        let mut total = negacyclic_mul_e4(&sum_hi, &sum_lo);
        let rem = m % self.lo_len;
        if rem != 0 {
            let mut part_lo = [E4::ZERO; PM60_D];
            for b in 0..rem {
                let e = eq_lo[b];
                let c = &self.c_lo[b];
                for k in 0..PM60_D {
                    if c[k] != 0 {
                        part_lo[k] = part_lo[k].add(e.scale(signed60(i128::from(c[k]))));
                    }
                }
            }
            let e_last = eq_hi[full_hi];
            let c_last = &self.c_hi[full_hi];
            let hi_last: [E4; PM60_D] =
                core::array::from_fn(|k| e_last.scale(signed60(i128::from(c_last[k]))));
            let part = negacyclic_mul_e4(&hi_last, &part_lo);
            for k in 0..PM60_D {
                total[k] = total[k].add(part[k]);
            }
        }
        total
    }
}

/// Evaluate the multilinear extension of the indicator `[off <= x < off + len]` weighted by
/// a function over `0..len` (using `eq(r)` on ring index `r_ring` and coeff index `r_coeff`).
///
/// Specifically, for a ring range `[ring_off, ring_off + ring_len)` inside a padded array of
/// `1 << r_ring.len()` rings, compute `eq_shifted(r_ring, ring_off, ring_len)` — returning a
/// vector of length `ring_len` (ONLY used when `ring_len <= 1024`) OR evaluating at `eq(r_ring)`.
///
/// Wait: for general aligned/unaligned ranges in `W_next` (`S_next <= 2^24`), we align every
/// segment of `W_next`? Even cleaner: compute the `E4` multilinear weight of a segment
/// `[off, off + len)` where `off` is arbitrary!
/// Wait: if a segment `[off, off + len)` is NOT power-of-two aligned, `eq(r_ring, off + i)` is
/// NOT a simple `eq(r_low, i)` — IT WOULD REQUIRE `O(len)` TO EVALUATE!
///
/// **CRITICAL PERFORMANCE INSIGHT (O(log S) VERIFIER!):**
/// Pad EVERY segment's offset in `W_next` to the NEXT POWER OF TWO of its length (or align all
/// segments inside `LayerLayout` to `len.next_power_of_two()`)?
/// Even simpler: put segments in **DESCENDING ORDER OF `len.next_power_of_two()`**!
/// If you sort segments by descending power-of-two size `P_0 >= P_1 >= P_2 >= ...`, then EVERY
/// single segment's start offset `off_k = sum_{j<k} P_j` is **AUTOMATICALLY AN EXACT MULTIPLE
/// OF `P_k`**!!
/// Therefore `off_k + i == off_k | i` (bitwise OR, zero carry!), so:
///   `eq(r_ring, off_k + i) == eq_prefix(r_ring[log P_k..], off_k >> log P_k) * eq(r_ring[..log P_k], i)`!
/// **EXACT `O(log S)` FACTORIZATION WITH ZERO WASTED PADDING!!**
#[inline]
pub fn eq_bits_e4(r: &[E4], idx: usize) -> E4 {
    let mut acc = E4::ONE;
    for (bit, &x) in r.iter().enumerate() {
        acc = acc.mul(if (idx >> bit) & 1 != 0 {
            x
        } else {
            E4::ONE.sub(x)
        });
    }
    acc
}

/// Degree-2 `E4` sumcheck round helper.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn e4_sc_next(claim: E4, zero: E4, two: E4, x: E4) -> E4 {
    let one = claim.sub(zero);
    let second = two.sub(one).sub(one).add(zero).scale(P60.div_ceil(2));
    zero.add(x.mul(one.sub(zero).add(x.sub(E4::ONE).mul(second))))
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn e4_dot(a: &[E4], b: &[E4]) -> E4 {
    let mut acc = E4::ZERO;
    for (&x, &y) in a.iter().zip(b) {
        acc = acc.add(x.mul(y));
    }
    acc
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn e4_sum(a: &[E4]) -> E4 {
    let mut acc = E4::ZERO;
    for &x in a {
        acc = acc.add(x);
    }
    acc
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn draw_e4_vec(tr: &mut Transcript, tag: &[u8], n: usize) -> Vec<E4> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(tr.draw_e4(tag));
    }
    out
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn run_e4_sumcheck(
    tr: &mut Transcript,
    cursor: &mut E4Cursor<'_>,
    tag: &[u8],
    n_vars: usize,
    mut claim: E4,
) -> Option<(Vec<E4>, E4)> {
    let mut r = Vec::with_capacity(n_vars);
    for _ in 0..n_vars {
        let zero = cursor.next_e4()?;
        let two = cursor.next_e4()?;
        tr.absorb_e4(&zero);
        tr.absorb_e4(&two);
        let x = tr.draw_e4(tag);
        claim = e4_sc_next(claim, zero, two, x);
        r.push(x);
    }
    Some((r, claim))
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn digit_plane_dot(eq_plane: &[E4], eta: &[E4]) -> E4 {
    let mut acc = E4::ZERO;
    for (k, &ek) in eta.iter().enumerate() {
        for d in 0..PCS_DIGITS {
            acc = acc.add(eq_plane[4 * k + d].mul(ek).scale(DIGIT_POWERS[d]));
        }
    }
    acc
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn eval_root_dot(root: &[Ring60], eta: &[E4], u: &[E4; PM60_D]) -> E4 {
    let mut acc = E4::ZERO;
    for (ring, &ek) in root.iter().zip(eta) {
        let mut inner = E4::ZERO;
        for (ui, &v) in u.iter().zip(ring) {
            inner = inner.add(ui.scale(v));
        }
        acc = acc.add(ek.mul(inner));
    }
    acc
}

/// Evaluate the high part and offset. Serialized indices are 32 bits.
/// The linear combination in [short_claim] can use the entire field.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn eval_root_hi_dot(root_hi: &[Ring60], eta: &[E4], u: &[E4; PM60_D]) -> E4 {
    let mut acc = E4::ZERO;
    for (ring, &ek) in root_hi.iter().zip(eta) {
        let mut inner = E4::ZERO;
        for (ui, &v) in u.iter().zip(ring) {
            inner = inner.add(ui.scale(mul60(v, 1 << PCS_ULO_BITS)));
        }
        acc = acc.add(ek.mul(inner));
    }
    acc.add(e4_sum(eta).mul(e4_sum(u)).scale(PCS_ULO_OFFSET))
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn ulo_plane_dot(eq_plane: &[E4], eta: &[E4]) -> E4 {
    let mut acc = E4::ZERO;
    for (k, &ek) in eta.iter().enumerate() {
        let dp = eq_plane[2 * k].add(eq_plane[2 * k + 1].scale(W_POWERS[1]));
        acc = acc.add(ek.mul(dp));
    }
    acc
}

/// Streaming reader of `E4` values packed two-per-`Slot8` inside `SpliffProof::sumcheck_rounds`.
pub struct E4Cursor<'a> {
    slots: &'a [(Slot8, Slot8)],
    pos: usize,
}

impl<'a> E4Cursor<'a> {
    pub fn new(slots: &'a [(Slot8, Slot8)]) -> Self {
        Self { slots, pos: 0 }
    }
    pub fn next_e4(&mut self) -> Option<E4> {
        let pair_idx = self.pos / 4;
        let pair = self.slots.get(pair_idx)?;
        let slot = if (self.pos / 2) % 2 == 0 {
            pair.0
        } else {
            pair.1
        };
        let (a, b) = E4::unpack_pair(slot);
        let v = if self.pos % 2 == 0 { a } else { b };
        self.pos += 1;
        Some(v)
    }
    /// Check the padding at the end of an E4 prefix and return the
    /// number of complete wire pairs it occupied.
    pub(crate) fn finish_prefix(&mut self) -> Option<usize> {
        while self.pos % 4 != 0 {
            if self.next_e4()? != E4::ZERO {
                return None;
            }
        }
        Some(self.pos / 4)
    }
    pub fn finish(&mut self) -> Option<()> {
        (self.finish_prefix()? == self.slots.len()).then_some(())
    }
}

/// Power-of-two aligned segment inside a flat `RingVec`, sorted by descending `align` so every
/// `offset` is an exact multiple of `align` (`eq(r, offset + i) = eq_bits(r[log..], offset>>log) * eq(r[..log], i)`).
#[derive(Clone, Copy, Debug)]
pub struct AlignedSeg {
    pub offset: usize,
    pub len: usize,
    pub align: usize,
    pub log_align: usize,
}

impl AlignedSeg {
    pub fn prefix_weight(&self, r_ring: &[E4]) -> E4 {
        eq_bits_e4(&r_ring[self.log_align..], self.offset >> self.log_align)
    }
}

/// Assigns power-of-two aligned offsets to a list of ring segment lengths by sorting descending
/// by `len.next_power_of_two()`. Returns `(segments_in_original_order, total_rings)`.
pub fn pack_aligned(lens: &[usize]) -> (Vec<AlignedSeg>, usize) {
    // Insertion sort avoids pulling `core::slice::sort::quicksort` (~3.7 KiB) into Wasm!
    let mut order: Vec<usize> = (0..lens.len()).collect();
    for i in 1..order.len() {
        let key = order[i];
        let key_a = if lens[key] == 0 {
            0
        } else {
            lens[key].next_power_of_two()
        };
        let mut j = i;
        while j > 0 {
            let prev = order[j - 1];
            let prev_a = if lens[prev] == 0 {
                0
            } else {
                lens[prev].next_power_of_two()
            };
            if prev_a >= key_a {
                break;
            }
            order[j] = prev;
            j -= 1;
        }
        order[j] = key;
    }
    let mut segs = vec![
        AlignedSeg {
            offset: 0,
            len: 0,
            align: 1,
            log_align: 0,
        };
        lens.len()
    ];
    let mut cursor = 0usize;
    for idx in order {
        let len = lens[idx];
        if len == 0 {
            continue;
        }
        let align = len.next_power_of_two();
        cursor = cursor.next_multiple_of(align);
        segs[idx] = AlignedSeg {
            offset: cursor,
            len,
            align,
            log_align: align.ilog2() as usize,
        };
        cursor += len;
    }
    (segs, cursor)
}

/// Evaluate `<eq(r_low), [DIGIT_POWERS[0..4]]>` (4 digits at low 2 bits) or `<eq(r_d), [1, 2^15]>`.
/// Wait: we lay out digit planes as **outer** (`d` in high bits) or **inner** (`d` in low bits):
/// Using **digit in low bits of the ring index**:
/// - `T_0`: block `j ∈ 0..m`, row `k ∈ 0..12`, digit `d ∈ 0..4` -> pad `12` rows to `16` (`2^4`)?
///   Wait: `16 * 4 = 64` rings per block (vs `48`), which is an EXACT POWER OF TWO (`2^6 = 64`)!
///   Let's check! If `T_0` uses `12` rows × `4` digits = `48` rings (packed tightly, NO padding):
///   `k ∈ 0..12` is NOT a power of two, so `eq(r, 48*j + 4*k + d)` doesn't factor into `eq(r_j) * eq(r_k)`!
///   **WHEREAS** if we lay out `T_0` in **plane-major (`[k * 4 + d][j]`)** — i.e., **`48` separate
///   power-of-two aligned planes of length `m_pad` rings (OR `64 * m_pad` with `4` zero rows)**:
///   - **`[k * 4 + d][j]` (plane-major!)**: `j ∈ 0..m_pad` IS THE LOW `log_2(m_pad)` BITS, and
///     `(k, d) ∈ 0..48` IS THE HIGH `6` BITS (`64` padded, ONLY `48 * m_pad` actual rings if `k*4+d` is outer,
///     and `eq(r_ring)` FACTORS **100% EXACTLY** AS `eq(r_high, 4*k + d) * eq(r_low, j)` WITH **ZERO** EXTRA RINGS!!)!
///   **BRILLIANT!!** Check that!!
///   With `T_0[4 * k + d][j]` (so `ring_idx = (4 * k + d) * m_pad + j`, `0 <= 4*k+d < 48`, `0 <= j < m_pad`):
///   - Total rings = `48 * m_pad` (**ZERO** wasted rings for `12 -> 16`!).
///   - `eq(r_ring, (4*k + d) * m_pad + j) == eq(r_high, 4*k + d) * eq(r_low, j)` **EXACTLY**!!
///   - Same for `Z_0[4 * c + d][j]` (`0 <= 4*c+d < 16`, `0 <= j < m_pad`): total rings = `16 * m_pad`,
///     `eq(r_ring, (4*c + d) * m_pad + j) == eq(r_high, 4*c + d) * eq(r_low, j)` **EXACTLY**!!
///   - Same for `w[d][rho]` (`0 <= d < w_digits`, `0 <= rho < r_blk`): total rings = `w_digits * r_blk`,
///     `eq(r_ring, d * r_blk + rho) == eq(r_d, d) * eq(r_rho, rho)` **EXACTLY**!!
pub fn plane_major_index(plane: usize, idx: usize, stride_pow2: usize) -> usize {
    plane * stride_pow2 + idx
}

/// Low digits are either contiguous or occupy a spare block index
/// across 24 consecutive planes of the T image.
#[derive(Clone, Copy, Debug)]
pub struct RootDigits {
    pub offset: usize,
    pub stride: usize,
}

impl RootDigits {
    pub fn index(self, i: usize) -> usize {
        self.offset + i * self.stride
    }

    fn eval(self, point: &[E4], eta: &[E4; PCS_RANK]) -> E4 {
        if self.stride == 1 {
            let bits = PCS_ULO_RINGS.next_power_of_two().ilog2() as usize;
            let prefix = eq_bits_e4(&point[bits..], self.offset >> bits);
            return prefix.mul(ulo_plane_dot(&eq_e4(&point[..bits]), eta));
        }
        let weights: [E4; PCS_ULO_RINGS] =
            core::array::from_fn(|i| eq_bits_e4(point, self.index(i)));
        ulo_plane_dot(&weights, eta)
    }
}

/// Aligned layout of `W_{i+1}` with plane-major `w`, `T_levels`, `Z_levels`, and `u_lo` segments.
#[derive(Clone, Debug)]
pub struct AlignedLayerLayout {
    pub s_in: usize,
    pub r_blk: usize,
    pub m: usize,
    pub m_pad: usize,
    pub w_digits: usize,
    pub explicit_z: bool,
    pub w_seg: AlignedSeg,
    /// `(AlignedSeg, level_in_rings, r_blk_of_level, m_pad_of_level)` for `T_levels`.
    pub t_segs: Vec<(AlignedSeg, usize, usize, usize)>,
    /// Same for `Z_levels` (empty when `explicit_z`).
    pub z_segs: Vec<(AlignedSeg, usize, usize, usize)>,
    /// 24-ring segment holding `u_cur_lo` (2 balanced base-`2^15` digits of the dropped 28 bits of `u_cur`).
    pub t_ulo_seg: RootDigits,
    /// 24-ring segment holding `u_z_lo` when `!explicit_z`.
    pub z_ulo_seg: Option<RootDigits>,
    pub total_rings: usize,
}

/// Deterministic geometric-tree level dimensions with power-of-two `m_pad` plane-major strides.
/// Each entry is `(level_rings, r_blk_used_by_this_level, m_blocks, m_pad)`.
pub fn aligned_tree_levels(mut len: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut out = Vec::new();
    loop {
        if len <= PCS_LEAF_MAX {
            out.push((len, len.max(1), 1, 1));
            break;
        }
        let r_blk = block_width_for_tree(len);
        let m = len.div_ceil(r_blk);
        let m_pad = m.next_power_of_two();
        out.push((len, r_blk, m, m_pad));
        len = PCS_GAMMA * m_pad;
    }
    out
}

impl AlignedLayerLayout {
    /// Project the combined witness back onto the original T image.
    /// The adjoint is the same projection on the linear weights.
    pub fn clear_root_lane<T: Copy>(&self, plane_weights: &mut [T], zero: T) {
        debug_assert!(self.t_ulo_seg.stride > 1);
        debug_assert_eq!(plane_weights.len(), PCS_GAMMA * self.m_pad);
        for plane in plane_weights.chunks_exact_mut(self.m_pad) {
            plane[self.m] = zero;
        }
    }

    pub fn new(s_in: usize) -> Self {
        assert!(s_in > PCS_LEAF_MAX);
        let r_blk = block_width_for_tree(s_in);
        let m = s_in.div_ceil(r_blk);
        let m_pad = m.next_power_of_two();
        // Five to seven blocks leave an unused eighth entry in every
        // T plane. Its 48 positions fit both sets of low digits. Keeping
        // Z committed gives 512 + 384 + 128 = 1024 rings, skipping the
        // old 1080 -> 920 layer and its five explicit Z polynomials.
        let reuse = (1025..=2048).contains(&s_in) && m < m_pad;
        let explicit_z = s_in <= 1536 && !reuse;
        let w_digits = if s_in <= 1024 {
            1
        } else if m > 1024 {
            3
        } else {
            2
        };
        let w_len = w_digits * r_blk;

        let t_spec = aligned_tree_levels(PCS_GAMMA * m_pad);
        let z_spec = if explicit_z {
            Vec::new()
        } else {
            aligned_tree_levels(PCS_Z_RINGS * m_pad)
        };

        let mut lens =
            Vec::with_capacity(2 + t_spec.len() + z_spec.len() + usize::from(!explicit_z));
        lens.push(w_len);
        for &(l, _, _, _) in &t_spec {
            lens.push(l);
        }
        for &(l, _, _, _) in &z_spec {
            lens.push(l);
        }
        if !reuse {
            lens.push(PCS_ULO_RINGS);
            if !explicit_z {
                lens.push(PCS_ULO_RINGS);
            }
        }
        let (segs, total_rings) = pack_aligned(&lens);
        let w_seg = segs[0];
        let mut t_segs = Vec::with_capacity(t_spec.len());
        for (i, &(l, rb, _, mp)) in t_spec.iter().enumerate() {
            t_segs.push((segs[1 + i], l, rb, mp));
        }
        let z_base = 1 + t_spec.len();
        let mut z_segs = Vec::with_capacity(z_spec.len());
        for (i, &(l, rb, _, mp)) in z_spec.iter().enumerate() {
            z_segs.push((segs[z_base + i], l, rb, mp));
        }
        let ulo_base = z_base + z_spec.len();
        let digits = |which: usize| {
            if reuse {
                debug_assert_eq!(t_spec.len(), 1);
                debug_assert_eq!(PCS_GAMMA, 2 * PCS_ULO_RINGS);
                RootDigits {
                    offset: segs[1].offset + m + which * PCS_ULO_RINGS * m_pad,
                    stride: m_pad,
                }
            } else {
                RootDigits {
                    offset: segs[ulo_base + which].offset,
                    stride: 1,
                }
            }
        };
        let t_ulo_seg = digits(0);
        let z_ulo_seg = (!explicit_z).then(|| digits(1));
        assert!(total_rings < s_in, "PCS fold must shrink");
        Self {
            s_in,
            r_blk,
            m,
            m_pad,
            w_digits,
            explicit_z,
            w_seg,
            t_segs,
            z_segs,
            t_ulo_seg,
            z_ulo_seg,
            total_rings,
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn pcs_blocks_include_zero_bit_and_one_bit_points() {
        let mut tr = Transcript::new(&[3; 32], &[7; 32]);
        for m in [1usize, 2] {
            let params = TreeCheckParams::draw(&mut tr, m, m);
            let eq = eq_e4(&params.r_b);
            assert_eq!(eq.len(), m);
            assert_eq!(e4_sum(&eq), E4::ONE);
            let coins = TensorChallenges::draw(&mut tr, m);
            let want = core::array::from_fn(|i| {
                (0..m).fold(E4::ZERO, |a, j| {
                    a.add(eq[j].mul(challenge_at(&coins, j)[i]))
                })
            });
            assert_eq!(coins.eval_at(m, &params.r_b), want);
        }
    }

    #[test]
    fn pcs_schedule_covers_all_sizes_through_100m() {
        // Beyond 16384 the width is fixed. Each block count determines
        // the entire next layout, so check its smallest possible input.
        let mut n = 97usize;
        while n <= 100_000_000 {
            if n <= PCS_LEAF_MAX {
                assert_eq!(aligned_tree_levels(n), [(n, n, 1, 1)]);
                n += 1;
                continue;
            }
            let l = AlignedLayerLayout::new(n);
            assert!(l.total_rings < n);
            assert!(l.r_blk.is_power_of_two() && l.r_blk <= PCS_BLOCK);
            assert_eq!(l.r_blk * l.m_pad, n.next_power_of_two());
            assert_eq!(l.w_seg.len, l.w_digits * l.r_blk);
            for seg in core::iter::once(&l.w_seg)
                .chain(l.t_segs.iter().chain(&l.z_segs).map(|level| &level.0))
            {
                assert_eq!(seg.offset % seg.len.next_power_of_two(), 0);
                assert!(seg.offset + seg.len <= l.total_rings);
            }
            if (1025..=1792).contains(&n) {
                assert_eq!(l.total_rings, 1024);
                let t = l.t_segs[0].0;
                let z_lo = l.z_ulo_seg.unwrap();
                for i in 0..PCS_ULO_RINGS {
                    for (which, lo) in [l.t_ulo_seg, z_lo].into_iter().enumerate() {
                        let pos = lo.index(i) - t.offset;
                        assert!(pos < t.len);
                        assert_eq!(pos % l.m_pad, l.m);
                        assert_eq!(pos / l.m_pad, which * PCS_ULO_RINGS + i);
                    }
                }
            }
            n = if n <= 16384 { n + 1 } else { l.m * l.r_blk + 1 };
        }
        assert_eq!(aligned_tree_levels(1024), [(1024, 1024, 1, 1)]);
    }
}

/// Evaluate the verifier's exact `E4` multilinear weight `L(r_next)` for one tree-consistency
/// equation `A_inner * seg_cur == recompose(seg_next)` (or `== u_root` at the top level)
/// at point `r_next = (r_coeff, r_ring)`!
///
/// Here `seg_cur` has `m_cur = seg_cur.len.div_ceil(r_blk)` blocks of `r_blk` rings, and
/// `seg_next` has `48` plane-major planes of stride `m_pad_cur`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn eval_tree_check(
    key: &PcsKey,
    r_coeff: &[E4; 6],
    r_ring: &[E4],
    seg_cur: AlignedSeg,
    r_blk: usize,
    m_cur: usize,
    m_pad_cur: usize,
    seg_next: Option<AlignedSeg>,
    u_root: Option<&[Ring60; PCS_RANK]>,
    tr: &mut Transcript,
) -> (E4, E4) {
    // Draw random block point `r_b` (`log2(m_pad_cur)` vars), row mixer `eta[12]`, coeff point `r_u[6]`.
    let log_m = m_pad_cur.ilog2() as usize;
    let r_b: Vec<E4> = (0..log_m).map(|_| tr.draw_e4(b"pcs/tree-b")).collect();
    let eta: [E4; PCS_RANK] = core::array::from_fn(|_| tr.draw_e4(b"pcs/tree-eta"));
    let r_u: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"pcs/tree-u"));
    let u_vec = eq_e4(&r_u);
    let u_arr: [E4; PM60_D] = u_vec.try_into().unwrap();
    let eq_coeff_vec = eq_e4(r_coeff);
    let eq_coeff: [E4; PM60_D] = eq_coeff_vec.try_into().unwrap();

    // LHS weight on `seg_cur`: `sum_{j<m_cur} eq(r_b, j) * sum_{k<12} eta[k] * <M(A_{k,rho})^T u, W_cur[j, rho]>`.
    let p_cur = seg_cur.prefix_weight(r_ring);
    let log_r = r_blk.next_power_of_two().ilog2() as usize;
    let lhs = if p_cur == E4::ZERO {
        E4::ZERO
    } else {
        // Inside `seg_cur`: low `log_r` bits select `rho`, next `log_m` bits select block `j`.
        let eq_rho = eq_e4(&r_ring[..log_r]);
        let block_eq = if log_m == 0 {
            E4::ONE
        } else {
            let eq_rb = eq_e4(&r_b);
            let eq_rj = eq_e4(&r_ring[log_r..log_r + log_m]);
            let mut acc = E4::ZERO;
            for j in 0..m_cur {
                acc = acc.add(eq_rb[j].mul(eq_rj[j]));
            }
            acc
        };
        let a_eval = key.eval_contracted(r_blk, &eta, &eq_rho[..r_blk], &u_arr, &eq_coeff);
        p_cur.mul(block_eq).mul(a_eval)
    };

    // RHS: either `-recompose(seg_next)` (on `seg_next`) OR constant `<eta, u_root>`!
    let mut rhs_const = E4::ZERO;
    let mut rhs_weight = E4::ZERO;
    if let Some(sn) = seg_next {
        // `seg_next` is plane-major `[4*k + d][j]` with stride `m_pad_cur`!
        let p_next = sn.prefix_weight(r_ring);
        // Constant shift: for every block `j < m_cur`, row `k < 12`, coeff `c < 64`:
        // `recompose(d) = sum d_p 2^{15p} + DIGIT_OFFSET`.
        let sum_u = u_arr.iter().fold(E4::ZERO, |a, &b| a.add(b));
        let sum_eta = eta.iter().fold(E4::ZERO, |a, &b| a.add(b));
        let eq_rb = eq_e4(&r_b);
        let sum_rb = eq_rb[..m_cur].iter().fold(E4::ZERO, |a, &b| a.add(b));
        rhs_const = sum_rb.mul(sum_eta).mul(sum_u).scale(DIGIT_OFFSET);

        if p_next != E4::ZERO {
            let eq_rj = eq_e4(&r_ring[..log_m]);
            let mut j_dot = E4::ZERO;
            for j in 0..m_cur {
                j_dot = j_dot.add(eq_rb[j].mul(eq_rj[j]));
            }
            // Plane index `4*k + d` occupies bits `log_m .. log_m + 6` of `r_ring`.
            let eq_plane = eq_e4(&r_ring[log_m..log_m + 6]);
            let mut plane_dot = E4::ZERO;
            for k in 0..PCS_RANK {
                for d in 0..PCS_DIGITS {
                    plane_dot =
                        plane_dot.add(eq_plane[4 * k + d].mul(eta[k]).scale(DIGIT_POWERS[d]));
                }
            }
            // Coeff dot `<u_arr, eq_coeff>`:
            let mut c_dot = E4::ZERO;
            for i in 0..PM60_D {
                c_dot = c_dot.add(u_arr[i].mul(eq_coeff[i]));
            }
            rhs_weight = p_next.mul(j_dot).mul(plane_dot).mul(c_dot);
        }
    } else if let Some(root) = u_root {
        // Top level (`m_cur == 1`): RHS is constant `sum_{k<12} eta[k] * <u_arr, root[k]>`.
        let mut acc = E4::ZERO;
        for k in 0..PCS_RANK {
            let mut inner = E4::ZERO;
            for i in 0..PM60_D {
                inner = inner.add(u_arr[i].scale(root[k][i]));
            }
            acc = acc.add(eta[k].mul(inner));
        }
        rhs_const = acc;
    }
    // Linear functional is `lhs - rhs_weight` with target `rhs_const` (since `lhs(W) - rhs_weight(W) = rhs_const`)!
    // Wait: check sign of `DIGIT_OFFSET`:
    //   `A * W_cur = sum d_p * 2^{15p} + DIGIT_OFFSET`
    //   => `A * W_cur - sum d_p * 2^{15p} = DIGIT_OFFSET`!
    //   Matches `lhs - rhs_weight == rhs_const`!
    (lhs.sub(rhs_weight), rhs_const)
}

/// A final multi-column opening commits to each column before the parent
/// sumcheck. At most eight independent quinary polynomials then combine
/// both the data and the low digits into one terminal witness.
pub const SHORT_WIDTH: usize = 128;
pub const SHORT_MAX: usize = 8 * SHORT_WIDTH;

/// Fold the public parts of the column openings after their partial
/// evaluations have been absorbed. The new root is in field units of
/// 2^28, with a single offset, so the terminal can use its usual rows.
/// It is derived locally and is never serialized as a 32-bit root.
pub fn short_claim(
    tr: &mut Transcript,
    roots: &[Ring60],
    partials: &[[E4; PM60_D]],
    point: &[E4],
    value: E4,
) -> Option<(TensorChallenges, [Ring60; PCS_RANK], Vec<E4>, E4)> {
    let m = partials.len();
    let bits = 6 + SHORT_WIDTH.ilog2() as usize;
    if !(1..=SHORT_MAX / SHORT_WIDTH).contains(&m)
        || roots.len() != m * PCS_RANK
        || point.len() != bits + m.next_power_of_two().ilog2() as usize
    {
        return None;
    }
    let coeff = eq_e4(&point[..6]);
    let cols = eq_e4(&point[bits..]);
    let sum = partials
        .iter()
        .zip(cols)
        .fold(E4::ZERO, |sum, (z, w)| sum.add(w.mul(e4_dot(&coeff, z))));
    if sum != value {
        return None;
    }
    let coins = TensorChallenges::draw(tr, m);
    let c: Vec<_> = coins
        .c_lo
        .iter()
        .map(|v| slots60(&v.map(i64::from)))
        .collect();
    let product = |mut f: Vec<Ring60>| {
        for x in &mut f {
            transform_ring60(x, false);
        }
        let mut y = inner60(&c, &f);
        transform_ring60(&mut y, true);
        y
    };
    // A sum c_j x_j - sum_d B^d sum c_j lo_jd
    //     = sum c_j (2^28 hi_j + offset).
    // The offset is a constant vector in coefficient order, not a scalar.
    const INV: u64 = pow60(1 << PCS_ULO_BITS, P60 - 2);
    const BIAS: u64 = mul60(PCS_ULO_OFFSET, INV);
    let root = core::array::from_fn(|k| {
        product(
            roots
                .chunks_exact(PCS_RANK)
                .map(|chunk| chunk[k].map(|v| add60(v, BIAS)))
                .collect(),
        )
        .map(|v| sub60(v, BIAS))
    });
    let mut next = point[..bits].to_vec();
    for x in &mut next[..6] {
        *x = tr.draw_e4(b"pcs/short-coeff");
    }
    let eq = eq_e4(&next[..6]);
    let z: [Ring60; 4] =
        core::array::from_fn(|k| product(partials.iter().map(|z| z.map(|x| x.0[k])).collect()));
    let folded = core::array::from_fn::<_, PM60_D, _>(|i| E4(core::array::from_fn(|k| z[k][i])));
    Some((coins, root, next, e4_dot(&eq, &folded)))
}

/// Bound the recursive witness before rounding up and allocating
/// equality tables, including calls through the standalone PCS API.
pub(crate) const MAX_LAYER_RINGS: usize = 1 << 30;

/// Terminal shapes used by the canonical folded protocol.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LayerSchedule {
    Compact,
    Short,
}

/// Verify all recursive PCS layers starting from `(s_0, u_0, r_0, val_0)` down to the leaf
/// `(s_leaf <= PCS_LEAF_MAX, u_leaf, r_leaf, val_leaf)`!
///
/// Consumes exact `PCS_RANK`-ring roots from `roots` and `E4` sumcheck messages / explicit `Z`
/// from `cursor`.
pub fn verify_layers(
    key: &PcsKey,
    tr: &mut Transcript,
    roots: &mut &[Ring60],
    cursor: &mut E4Cursor<'_>,
    s_cur: usize,
    u_cur: [Ring60; PCS_RANK],
    r_cur: Vec<E4>,
    val_cur: E4,
) -> Option<(usize, [Ring60; PCS_RANK], Vec<E4>, E4)> {
    verify_layers_for_schedule(
        key,
        tr,
        roots,
        cursor,
        s_cur,
        u_cur,
        r_cur,
        val_cur,
        LayerSchedule::Compact,
    )
}

/// Verify the indicated schedule, consuming exactly its PCS prefix. The
/// caller checks cursor exhaustion and opens the returned leaf. Short
/// leaves use field-valued root indices derived by [short_claim].
pub fn verify_layers_for_schedule(
    key: &PcsKey,
    tr: &mut Transcript,
    roots: &mut &[Ring60],
    cursor: &mut E4Cursor<'_>,
    mut s_cur: usize,
    mut u_cur: [Ring60; PCS_RANK],
    mut r_cur: Vec<E4>,
    mut val_cur: E4,
    schedule: LayerSchedule,
) -> Option<(usize, [Ring60; PCS_RANK], Vec<E4>, E4)> {
    if s_cur == 0 || s_cur > MAX_LAYER_RINGS {
        return None;
    }
    let short_leaf = schedule == LayerSchedule::Short && s_cur > SHORT_MAX;
    while s_cur > PCS_LEAF_MAX {
        let lay = AlignedLayerLayout::new(s_cur);
        let log_r = lay.r_blk.ilog2() as usize;
        let log_m = lay.m_pad.ilog2() as usize;
        if r_cur.len() != 6 + log_r + log_m {
            return None;
        }
        let r_coeff: [E4; 6] = r_cur[..6].try_into().ok()?;
        let r_row = &r_cur[6..6 + log_r];
        let r_col = &r_cur[6 + log_r..];

        // 1. Read `u_z` (if committed) or explicit `Z_0..Z_{m-1}` (if `explicit_z`), absorb BEFORE `c`.
        let mut explicit_z_vals: Vec<[E4; PM60_D]> = Vec::new();
        let mut u_z = [[0u64; PM60_D]; PCS_RANK];
        if lay.explicit_z {
            let eq_col = eq_e4(r_col);
            let eq_coeff = eq_e4(&r_coeff);
            let mut check_v = E4::ZERO;
            for j in 0..lay.m {
                let mut zj = [E4::ZERO; PM60_D];
                let mut dot = E4::ZERO;
                for k in 0..PM60_D {
                    let v = cursor.next_e4()?;
                    tr.absorb_e4(&v);
                    zj[k] = v;
                    dot = dot.add(eq_coeff[k].mul(v));
                }
                check_v = check_v.add(eq_col[j].mul(dot));
                explicit_z_vals.push(zj);
            }
            if check_v != val_cur {
                return None;
            }
        } else {
            let (uz_slice, rest) = roots.split_at_checked(PCS_RANK)?;
            *roots = rest;
            u_z.copy_from_slice(uz_slice);
            tr.absorb_rings(b"pcs/u-z", &u_z);
        }

        // 2. Draw rank-1 tensor fold challenges `c` and read next-layer commitment `u_next`.
        let challenges = TensorChallenges::draw(tr, lay.m);
        let short = short_leaf && lay.total_rings <= SHORT_MAX;
        let count = if short {
            lay.total_rings.div_ceil(SHORT_WIDTH)
        } else {
            1
        };
        let (images, rest) = roots.split_at_checked(count * PCS_RANK)?;
        *roots = rest;
        tr.absorb_rings(
            if short {
                b"pcs/short-columns"
            } else {
                b"pcs/u-next"
            },
            images,
        );

        // 3. Draw batching challenges for the linear equations on `W_next`.
        let r_fold_coeff: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"pcs/fold-coeff"));
        let eta_cm: [E4; PCS_RANK] = core::array::from_fn(|_| tr.draw_e4(b"pcs/eta-cm"));
        let gamma = tr.draw_e4(b"pcs/eq-batch");

        // Draw shared `u` and tree-check parameters for ALL `A_inner` checks in this layer so
        // verifier evaluates `A_inner` ONLY ONCE per layer (`6x` faster!).
        let u_fold_vec = eq_e4(&r_fold_coeff);
        let u_fold: [E4; PM60_D] = u_fold_vec.try_into().unwrap();
        let t_params: Vec<TreeCheckParams> = lay
            .t_segs
            .iter()
            .enumerate()
            .map(|(d, &(_, len, rb, mp))| {
                let m_cur = if d + 1 == lay.t_segs.len() {
                    1
                } else {
                    len.div_ceil(rb)
                };
                TreeCheckParams::draw_with_u(
                    tr,
                    if d + 1 == lay.t_segs.len() { 1 } else { mp },
                    m_cur,
                    u_fold,
                )
            })
            .collect();
        let z_params: Vec<TreeCheckParams> = lay
            .z_segs
            .iter()
            .enumerate()
            .map(|(d, &(_, len, rb, mp))| {
                let m_cur = if d + 1 == lay.z_segs.len() {
                    1
                } else {
                    len.div_ceil(rb)
                };
                TreeCheckParams::draw_with_u(
                    tr,
                    if d + 1 == lay.z_segs.len() { 1 } else { mp },
                    m_cur,
                    u_fold,
                )
            })
            .collect();

        // Compute the exact expected sumcheck `target` from public constants & roots!
        let mut target = E4::ZERO;
        let mut g_pow = E4::ONE;

        // Eq 0 (Eq-Commit): `A_inner w - sum c_j T_j = offset_T`
        let sum_eta_cm = e4_sum(&eta_cm);
        let c_sum = sum_challenges(&challenges, lay.m);
        let u_total = e4_sum(&u_fold);
        let mut pref = E4::ZERO;
        let mut c_ones_u = E4::ZERO;
        for i in 0..PM60_D {
            let wi = u_total.sub(pref.add(pref));
            c_ones_u = c_ones_u.add(c_sum[i].mul(wi));
            pref = pref.add(u_fold[i]);
        }
        let off_commit = c_ones_u.mul(sum_eta_cm).scale(DIGIT_OFFSET);
        target = target.add(g_pow.mul(off_commit));
        g_pow = g_pow.mul(gamma);

        // Eq 1 (Eq-Fold): `<eq(r_row) x u_fold, w> - <M(c_j)^T u_fold, Z_j> = rhs_fold`
        if lay.explicit_z {
            let mut acc_slots = [[0u64; PM60_D]; 4];
            for j in 0..lay.m {
                let c_i32 = challenge_i32_at(&challenges, j);
                let c_s = slots60(&c_i32.map(i64::from));
                for comp in 0..4 {
                    let mut zc: Ring60 = core::array::from_fn(|k| explicit_z_vals[j][k].0[comp]);
                    transform_ring60(&mut zc, false);
                    let prod = inner60(core::slice::from_ref(&c_s), core::slice::from_ref(&zc));
                    for k in 0..PM60_D {
                        acc_slots[comp][k] = add60(acc_slots[comp][k], prod[k]);
                    }
                }
            }
            for comp in 0..4 {
                transform_ring60(&mut acc_slots[comp], true);
            }
            let mut rhs_fold = E4::ZERO;
            for k in 0..PM60_D {
                let zk = E4([
                    acc_slots[0][k],
                    acc_slots[1][k],
                    acc_slots[2][k],
                    acc_slots[3][k],
                ]);
                rhs_fold = rhs_fold.add(zk.mul(u_fold[k]));
            }
            target = target.add(g_pow.mul(rhs_fold));
            g_pow = g_pow.mul(gamma);
        } else {
            let off_e4 = E4([DIGIT_OFFSET; 4]);
            let off_fold = c_ones_u.mul(off_e4);
            target = target.add(g_pow.mul(off_fold));
            g_pow = g_pow.mul(gamma);

            // Eq 2 (Eq-Eval): `sum_{j<m} eq(r_col, j) * <eq(r_coeff), Z_j> = val_cur`
            let eq_col = eq_e4(r_col);
            let sum_eq_col = e4_sum(&eq_col[..lay.m]);
            let sum_eq_coeff = e4_sum(&eq_e4(&r_coeff));
            let rhs_eval = val_cur.sub(sum_eq_col.mul(sum_eq_coeff).mul(off_e4));
            target = target.add(g_pow.mul(rhs_eval));
            g_pow = g_pow.mul(gamma);
        }

        // Eq 3..: T-tree internal & root checks.
        for (d, tp) in t_params.iter().enumerate() {
            let root_opt = (d + 1 == lay.t_segs.len()).then_some(&u_cur);
            target = target.add(g_pow.mul(tp.rhs_const(root_opt)));
            g_pow = g_pow.mul(gamma);
        }
        // Z-tree internal & root checks.
        for (d, zp) in z_params.iter().enumerate() {
            let root_opt = (d + 1 == lay.z_segs.len()).then_some(&u_z);
            target = target.add(g_pow.mul(zp.rhs_const(root_opt)));
            g_pow = g_pow.mul(gamma);
        }

        // Now run the degree-2 `E4` sumcheck!
        let n_vars = 6 + lay.total_rings.next_power_of_two().ilog2() as usize;
        let (r_next, claim) = run_e4_sumcheck(tr, cursor, b"pcs/sc", n_vars, target)?;
        let val_next = cursor.next_e4()?;
        tr.absorb_e4(&val_next);

        // Evaluate `L_next(r_next)` in `O(12 * 512 + sqrt(m))`!
        let r_nc: [E4; 6] = r_next[..6].try_into().ok()?;
        let r_nr = &r_next[6..];
        let eq_nc_vec = eq_e4(&r_nc);
        let eq_nc: [E4; PM60_D] = eq_nc_vec.try_into().unwrap();
        let eq_row_in = eq_e4(r_row);

        let mut l_eval = E4::ZERO;
        let mut g_pow = E4::ONE;

        // Helper for `w_seg` weight: `[d * r_blk + rho]` -> low `log_r` bits = `rho`, next 0/1/2 bits = `d`.
        let p_w = lay.w_seg.prefix_weight(r_nr);
        let w_digit_weight = match lay.w_digits {
            1 => E4::ONE,
            2 => {
                let xd = r_nr[log_r];
                E4::ONE.sub(xd).add(xd.scale(W_POWERS[1]))
            }
            _ => {
                let eq_d = eq_e4(&r_nr[log_r..log_r + 2]);
                eq_d[0]
                    .add(eq_d[1].scale(W_POWERS[1]))
                    .add(eq_d[2].scale(W_POWERS[2]))
            }
        };
        let eq_w_rho = if p_w != E4::ZERO {
            eq_e4(&r_nr[..log_r])
        } else {
            Vec::new()
        };

        // Accumulate ALL `A_inner` LHS terms (Eq-Commit + T-tree + Z-tree) into ONE rank-1 `PrefixBatch`!
        let mut batch = PrefixBatch::new();

        // Precompute `w_ker_eq_u = negacyclic_kernel(&eq_nc, &u_fold)` and `c_ev` ONCE per layer!
        let w_ker_eq_u = negacyclic_kernel(&eq_nc, &u_fold);
        let t0_seg = lay.t_segs[0].0;
        let p_t0 = t0_seg.prefix_weight(r_nr);
        let p_z0 = if lay.explicit_z {
            E4::ZERO
        } else {
            lay.z_segs[0].0.prefix_weight(r_nr)
        };
        let coeff_ev_shared = if p_t0 != E4::ZERO || p_z0 != E4::ZERO {
            let c_ev = challenges.eval_at(lay.m, &r_nr[..log_m]);
            e4_dot(&c_ev, &w_ker_eq_u)
        } else {
            E4::ZERO
        };

        const E4_BASIS: [E4; 4] = [
            E4([1, 0, 0, 0]),
            E4([0, 1, 0, 0]),
            E4([0, 0, 1, 0]),
            E4([0, 0, 0, 1]),
        ];

        // Eq 0 (Eq-Commit):
        {
            if p_w != E4::ZERO {
                batch.add_prefix(lay.r_blk, g_pow.mul(p_w).mul(w_digit_weight), &eta_cm);
            }
            if p_t0 != E4::ZERO {
                let plane_dot = digit_plane_dot(&eq_e4(&r_nr[log_m..log_m + 6]), &eta_cm);
                l_eval = l_eval.sub(g_pow.mul(p_t0).mul(plane_dot).mul(coeff_ev_shared));
            }
            g_pow = g_pow.mul(gamma);
        }

        // Eq 1 (Eq-Fold):
        {
            if p_w != E4::ZERO {
                let rho_dot = e4_dot(&eq_row_in[..lay.r_blk], &eq_w_rho[..lay.r_blk]);
                let c_dot = e4_dot(&u_fold, &eq_nc);
                l_eval = l_eval.add(g_pow.mul(p_w).mul(w_digit_weight).mul(rho_dot).mul(c_dot));
            }
            if !lay.explicit_z && p_z0 != E4::ZERO {
                let plane_dot = digit_plane_dot(&eq_e4(&r_nr[log_m..log_m + 4]), &E4_BASIS);
                l_eval = l_eval.sub(g_pow.mul(p_z0).mul(plane_dot).mul(coeff_ev_shared));
            }
            g_pow = g_pow.mul(gamma);
        }

        // Eq 2 (Eq-Eval, only when `!explicit_z`):
        if !lay.explicit_z {
            if p_z0 != E4::ZERO {
                let eq_col = eq_e4(r_col);
                let eq_rj = eq_e4(&r_nr[..log_m]);
                let j_dot = e4_dot(&eq_col[..lay.m], &eq_rj[..lay.m]);
                let plane_dot = digit_plane_dot(&eq_e4(&r_nr[log_m..log_m + 4]), &E4_BASIS);
                let c_dot = e4_dot(&eq_e4(&r_coeff), &eq_nc);
                l_eval = l_eval.add(g_pow.mul(p_z0).mul(j_dot).mul(plane_dot).mul(c_dot));
            }
            g_pow = g_pow.mul(gamma);
        }

        // T and Z use the original tree images. The combined witness
        // may store low digits where the T commitment had zeros.
        for (params, levels, digits, mask_t) in [
            (
                &t_params,
                &lay.t_segs,
                Some(lay.t_ulo_seg),
                lay.t_ulo_seg.stride > 1,
            ),
            (&z_params, &lay.z_segs, lay.z_ulo_seg, false),
        ] {
            for (d, tp) in params.iter().enumerate() {
                let (seg, len, rb, mp) = levels[d];
                let next = levels.get(d + 1).map(|x| x.0);
                let mut rhs_ev = if mask_t {
                    debug_assert!(next.is_none());
                    let mut weights = eq_e4(&r_nr[..seg.log_align]);
                    weights.truncate(len);
                    lay.clear_root_lane(&mut weights, E4::ZERO);
                    let scale = g_pow.mul(seg.prefix_weight(r_nr));
                    batch.add_extra(len, tp.eta.map(|e| scale.mul(e)), weights);
                    E4::ZERO
                } else {
                    tp.accumulate_prefix(
                        &mut batch, g_pow, &eq_nc, r_nr, seg, len, rb, mp, next, None,
                    )
                };
                if next.is_none() {
                    rhs_ev = digits?.eval(r_nr, &tp.eta).mul(e4_dot(&tp.u, &eq_nc));
                }
                l_eval = l_eval.sub(g_pow.mul(rhs_ev));
                g_pow = g_pow.mul(gamma);
            }
        }
        l_eval = l_eval.add(key.eval_prefix_batched(&batch, r_nr, &w_ker_eq_u));

        if l_eval.mul(val_next) != claim {
            return None;
        }
        if short {
            let mut z = vec![[E4::ZERO; PM60_D]; count];
            for v in z.iter_mut().flatten() {
                *v = cursor.next_e4()?;
                tr.absorb_e4(v);
            }
            let (_, root, point, value) = short_claim(tr, images, &z, &r_next, val_next)?;
            return Some((SHORT_WIDTH, root, point, value));
        }
        s_cur = lay.total_rings;
        u_cur = images.try_into().ok()?;
        r_cur = r_next;
        val_cur = val_next;
    }
    Some((s_cur, u_cur, r_cur, val_cur))
}

/// Drawn randomness for one tree-consistency check (`A_inner * cur == recompose(next)` or `== u_root`).
pub struct TreeCheckParams {
    pub r_b: Vec<E4>,
    pub m_cur: usize,
    pub m_pad_cur: usize,
    pub eta: [E4; PCS_RANK],
    pub u: [E4; PM60_D],
}

impl TreeCheckParams {
    pub fn draw(tr: &mut Transcript, m_pad_cur: usize, m_cur: usize) -> Self {
        let r_u: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"pcs/tree-u"));
        let u: [E4; PM60_D] = eq_e4(&r_u).try_into().unwrap();
        Self::draw_with_u(tr, m_pad_cur, m_cur, u)
    }

    pub fn draw_with_u(
        tr: &mut Transcript,
        m_pad_cur: usize,
        m_cur: usize,
        u: [E4; PM60_D],
    ) -> Self {
        let log_m = m_pad_cur.ilog2() as usize;
        let r_b: Vec<E4> = (0..log_m).map(|_| tr.draw_e4(b"pcs/tree-b")).collect();
        let eta: [E4; PCS_RANK] = core::array::from_fn(|_| tr.draw_e4(b"pcs/tree-eta"));
        Self {
            r_b,
            m_cur,
            m_pad_cur,
            eta,
            u,
        }
    }

    /// Rank-1 bucketed version of `accumulate_batched`: records only `12` `E4::mul`s per tree check!
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn accumulate_prefix(
        &self,
        batch: &mut PrefixBatch,
        g_pow: E4,
        eq_nc: &[E4; PM60_D],
        r_nr: &[E4],
        seg_cur: AlignedSeg,
        len_cur: usize,
        r_blk: usize,
        _m_pad_cur: usize,
        seg_next: Option<AlignedSeg>,
        ulo_seg: Option<AlignedSeg>,
    ) -> E4 {
        let log_m = self.r_b.len();
        let eq_rb = eq_e4(&self.r_b);

        let p_cur = seg_cur.prefix_weight(r_nr);
        if p_cur != E4::ZERO {
            let cols = if seg_next.is_none() { len_cur } else { r_blk };
            let log_r = cols.next_power_of_two().ilog2() as usize;
            let cols_tail = if seg_next.is_some() {
                len_cur - (self.m_cur - 1) * r_blk
            } else {
                cols
            };
            if cols_tail < cols {
                let eq_rj = if log_m == 0 {
                    alloc::vec![E4::ONE]
                } else {
                    eq_e4(&r_nr[log_r..log_r + log_m])
                };
                if self.m_cur > 1 {
                    let full_eq = e4_dot(&eq_rb[..self.m_cur - 1], &eq_rj[..self.m_cur - 1]);
                    batch.add_prefix(cols, g_pow.mul(p_cur).mul(full_eq), &self.eta);
                }
                let last = self.m_cur - 1;
                let log_tail = cols_tail.next_power_of_two().ilog2() as usize;
                let mut suffix = E4::ONE;
                for &rv in &r_nr[log_tail..log_r] {
                    suffix = suffix.mul(E4::ONE.sub(rv));
                }
                let tail_eq = eq_rb[last].mul(eq_rj[last]).mul(suffix);
                batch.add_prefix(cols_tail, g_pow.mul(p_cur).mul(tail_eq), &self.eta);
            } else {
                let block_eq = if log_m == 0 {
                    E4::ONE
                } else {
                    let eq_rj = eq_e4(&r_nr[log_r..log_r + log_m]);
                    e4_dot(&eq_rb[..self.m_cur], &eq_rj[..self.m_cur])
                };
                batch.add_prefix(cols, g_pow.mul(p_cur).mul(block_eq), &self.eta);
            }
        }

        if let Some(sn) = seg_next {
            let p_next = sn.prefix_weight(r_nr);
            if p_next != E4::ZERO {
                let eq_rj = eq_e4(&r_nr[..log_m]);
                let j_dot = e4_dot(&eq_rb[..self.m_cur], &eq_rj[..self.m_cur]);
                let plane_dot = digit_plane_dot(&eq_e4(&r_nr[log_m..log_m + 6]), &self.eta);
                let c_dot = e4_dot(&self.u, eq_nc);
                return p_next.mul(j_dot).mul(plane_dot).mul(c_dot);
            }
        } else if let Some(us) = ulo_seg {
            let p_ulo = us.prefix_weight(r_nr);
            if p_ulo != E4::ZERO {
                let plane_dot = ulo_plane_dot(&eq_e4(&r_nr[..us.log_align]), &self.eta);
                let c_dot = e4_dot(&self.u, eq_nc);
                return p_ulo.mul(plane_dot).mul(c_dot);
            }
        }
        E4::ZERO
    }

    /// Accumulate this tree check's `A_inner` LHS into `a_weights[k * max_cols + rho]` (scaled by `g_pow`)
    /// and return the RHS evaluation (either `seg_next` digits or top-level `ulo_seg` digits to subtract from `l_eval`).
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn accumulate_batched(
        &self,
        a_weights: &mut [E4],
        max_cols: usize,
        g_pow: E4,
        eq_nc: &[E4; PM60_D],
        r_nr: &[E4],
        seg_cur: AlignedSeg,
        len_cur: usize,
        r_blk: usize,
        _m_pad_cur: usize,
        seg_next: Option<AlignedSeg>,
        ulo_seg: Option<AlignedSeg>,
    ) -> E4 {
        let log_m = self.r_b.len();
        let eq_rb = eq_e4(&self.r_b);

        let p_cur = seg_cur.prefix_weight(r_nr);
        if p_cur != E4::ZERO {
            let cols = if seg_next.is_none() { len_cur } else { r_blk };
            let log_r = cols.next_power_of_two().ilog2() as usize;
            let eq_rho = eq_e4(&r_nr[..log_r]);
            let cols_tail = if seg_next.is_some() {
                len_cur - (self.m_cur - 1) * r_blk
            } else {
                cols
            };
            let eq_rj = if log_m == 0 {
                alloc::vec![E4::ONE]
            } else {
                eq_e4(&r_nr[log_r..log_r + log_m])
            };
            let full_count = if cols_tail < cols {
                self.m_cur - 1
            } else {
                self.m_cur
            };
            let full_eq = e4_dot(&eq_rb[..full_count], &eq_rj[..full_count]);
            let sc_full = g_pow.mul(p_cur).mul(full_eq);
            let sc_tail = if cols_tail < cols {
                let last = self.m_cur - 1;
                g_pow.mul(p_cur).mul(eq_rb[last].mul(eq_rj[last]))
            } else {
                E4::ZERO
            };
            for k in 0..PCS_RANK {
                let sek_full = sc_full.mul(self.eta[k]);
                let sek_both = sek_full.add(sc_tail.mul(self.eta[k]));
                for rho in 0..cols_tail {
                    a_weights[k * max_cols + rho] =
                        a_weights[k * max_cols + rho].add(sek_both.mul(eq_rho[rho]));
                }
                for rho in cols_tail..cols {
                    a_weights[k * max_cols + rho] =
                        a_weights[k * max_cols + rho].add(sek_full.mul(eq_rho[rho]));
                }
            }
        }

        if let Some(sn) = seg_next {
            let p_next = sn.prefix_weight(r_nr);
            if p_next != E4::ZERO {
                let eq_rj = eq_e4(&r_nr[..log_m]);
                let j_dot = e4_dot(&eq_rb[..self.m_cur], &eq_rj[..self.m_cur]);
                let plane_dot = digit_plane_dot(&eq_e4(&r_nr[log_m..log_m + 6]), &self.eta);
                let c_dot = e4_dot(&self.u, eq_nc);
                return p_next.mul(j_dot).mul(plane_dot).mul(c_dot);
            }
        } else if let Some(us) = ulo_seg {
            let p_ulo = us.prefix_weight(r_nr);
            if p_ulo != E4::ZERO {
                let plane_dot = ulo_plane_dot(&eq_e4(&r_nr[..us.log_align]), &self.eta);
                let c_dot = e4_dot(&self.u, eq_nc);
                return p_ulo.mul(plane_dot).mul(c_dot);
            }
        }
        E4::ZERO
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn rhs_const(&self, u_root_hi: Option<&[Ring60; PCS_RANK]>) -> E4 {
        if let Some(root_hi) = u_root_hi {
            eval_root_hi_dot(root_hi, &self.eta, &self.u)
        } else {
            let sum_u = e4_sum(&self.u);
            let sum_eta = e4_sum(&self.eta);
            let eq_rb = eq_e4(&self.r_b);
            let sum_rb = e4_sum(&eq_rb[..self.m_cur]);
            sum_rb.mul(sum_eta).mul(sum_u).scale(DIGIT_OFFSET)
        }
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn eval_at(
        &self,
        key: &PcsKey,
        eq_nc: &[E4; PM60_D],
        r_nr: &[E4],
        seg_cur: AlignedSeg,
        len_cur: usize,
        r_blk: usize,
        _m_pad_cur: usize,
        seg_next: Option<AlignedSeg>,
    ) -> E4 {
        let log_m = self.r_b.len();
        let eq_rb = eq_e4(&self.r_b);
        let mut out = E4::ZERO;

        let p_cur = seg_cur.prefix_weight(r_nr);
        if p_cur != E4::ZERO {
            let cols = if seg_next.is_none() { len_cur } else { r_blk };
            let log_r = cols.next_power_of_two().ilog2() as usize;
            let eq_rho = eq_e4(&r_nr[..log_r]);
            let block_eq = if log_m == 0 {
                E4::ONE
            } else {
                let eq_rj = eq_e4(&r_nr[log_r..log_r + log_m]);
                let mut acc = E4::ZERO;
                for j in 0..self.m_cur {
                    acc = acc.add(eq_rb[j].mul(eq_rj[j]));
                }
                acc
            };
            let a_ev = key.eval_contracted(cols, &self.eta, &eq_rho[..cols], &self.u, eq_nc);
            out = out.add(p_cur.mul(block_eq).mul(a_ev));
        }

        if let Some(sn) = seg_next {
            let p_next = sn.prefix_weight(r_nr);
            if p_next != E4::ZERO {
                let eq_rj = eq_e4(&r_nr[..log_m]);
                let mut j_dot = E4::ZERO;
                for j in 0..self.m_cur {
                    j_dot = j_dot.add(eq_rb[j].mul(eq_rj[j]));
                }
                let eq_plane = eq_e4(&r_nr[log_m..log_m + 6]);
                let mut plane_dot = E4::ZERO;
                for k in 0..PCS_RANK {
                    for d in 0..PCS_DIGITS {
                        plane_dot = plane_dot
                            .add(eq_plane[4 * k + d].mul(self.eta[k]).scale(DIGIT_POWERS[d]));
                    }
                }
                let mut c_dot = E4::ZERO;
                for i in 0..PM60_D {
                    c_dot = c_dot.add(self.u[i].mul(eq_nc[i]));
                }
                out = out.sub(p_next.mul(j_dot).mul(plane_dot).mul(c_dot));
            }
        }
        out
    }
}

/// Fast integer negacyclic convolution of two `[i64; 64]` polynomials.
fn negacyclic_mul_i64(a: &[i64; PM60_D], b: &[i64; PM60_D]) -> [i64; PM60_D] {
    let mut out = [0i64; PM60_D];
    for i in 0..PM60_D {
        let ai = a[i];
        if ai == 0 {
            continue;
        }
        for j in 0..PM60_D - i {
            out[i + j] += ai * b[j];
        }
        for j in PM60_D - i..PM60_D {
            out[i + j - PM60_D] -= ai * b[j];
        }
    }
    out
}

/// Evaluate `sum_{j=0}^{m-1} c_j` in `E4[Y]/(Y^64+1)` in `O(sqrt(m))` using integer convolution (`500x` faster!).
pub fn sum_challenges(ch: &TensorChallenges, m: usize) -> [E4; PM60_D] {
    let mut sum_lo = [0i64; PM60_D];
    for c in &ch.c_lo {
        for k in 0..PM60_D {
            sum_lo[k] += i64::from(c[k]);
        }
    }
    let full_hi = m / ch.lo_len;
    let mut sum_hi = [0i64; PM60_D];
    for a in 0..full_hi {
        for k in 0..PM60_D {
            sum_hi[k] += i64::from(ch.c_hi[a][k]);
        }
    }
    let mut total = negacyclic_mul_i64(&sum_hi, &sum_lo);
    let rem = m % ch.lo_len;
    if rem != 0 {
        let mut part_lo = [0i64; PM60_D];
        for b in 0..rem {
            for k in 0..PM60_D {
                part_lo[k] += i64::from(ch.c_lo[b][k]);
            }
        }
        let hi_last = ch.c_hi[full_hi].map(i64::from);
        let part = negacyclic_mul_i64(&hi_last, &part_lo);
        for k in 0..PM60_D {
            total[k] += part[k];
        }
    }
    core::array::from_fn(|k| E4::from_scalar(signed60(i128::from(total[k]))))
}

/// Evaluate single `c_j = c_hi[j / lo_len] * c_lo[j % lo_len]` in integer `i32[Y]/(Y^64+1)`.
pub fn challenge_i32_at(ch: &TensorChallenges, j: usize) -> [i32; PM60_D] {
    if ch.hi_len == 1 {
        return ch.c_lo[j].map(i32::from);
    }
    let a = &ch.c_hi[j / ch.lo_len];
    let b = &ch.c_lo[j % ch.lo_len];
    let mut out = [0i32; PM60_D];
    for i in 0..PM60_D {
        let ai = i32::from(a[i]);
        if ai == 0 {
            continue;
        }
        for k in 0..PM60_D - i {
            out[i + k] += ai * i32::from(b[k]);
        }
        for k in PM60_D - i..PM60_D {
            out[i + k - PM60_D] -= ai * i32::from(b[k]);
        }
    }
    out
}

/// Evaluate single `c_j = c_hi[j / lo_len] * c_lo[j % lo_len]` in `E4[Y]/(Y^64+1)`.
pub fn challenge_at(ch: &TensorChallenges, j: usize) -> [E4; PM60_D] {
    let c = challenge_i32_at(ch, j);
    core::array::from_fn(|k| E4::from_scalar(signed60(i128::from(c[k]))))
}

#[cfg(all(test, feature = "std", not(target_family = "wasm")))]
#[test]
fn pcs_spectra_match_device_order_and_slot_products() {
    let key = PcsKey::expand(&[17; 32]);
    let mut data = vec![[0; PM60_D]; PCS_BLOCK];
    assert_eq!(key.commit_block_coeff(&data), [[0; PM60_D]; PCS_RANK]);
    assert!(key.freq_cell.get().is_none());
    for i in [
        0,
        1,
        255,
        256,
        PCS_BLOCK - 1,
        PCS_BLOCK,
        key.inner.len() - 1,
    ] {
        assert_eq!(
            key.prepared_freqs()[i],
            crate::prepared::forward(&key.inner[i])
        );
    }
    for (i, slot) in data.iter_mut().enumerate() {
        if i % 7 != 0 && !(256..512).contains(&i) {
            *slot = key.inner[PCS_BLOCK + i];
        }
    }
    for n in [1, 31, 32, 255, 256, 257, 513, 514, PCS_BLOCK] {
        let actual = key.commit_block_coeff(&data[..n]);
        for (dst, row) in actual.iter().zip(key.inner.chunks_exact(PCS_BLOCK)) {
            let mut expected = inner60(&row[..n], &data[..n]);
            transform_ring60(&mut expected, true);
            assert_eq!(*dst, expected, "columns {n}");
        }
    }
}

#[cfg(all(test, feature = "std", not(target_family = "wasm")))]
std::thread_local! {
    /// Rings transformed by `commit_block` on this thread.
    static FORWARDS: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "std", not(target_family = "wasm")))]
#[test]
fn dense_block_commit_never_skips_a_zero_ring() {
    let key = PcsKey::expand(&[17; 32]);
    let mut sparse = vec![[0; PM60_D]; PCS_BLOCK];
    for (i, slot) in sparse.iter_mut().enumerate() {
        if i % 7 != 0 && !(256..1100).contains(&i) && i < 1900 {
            *slot = key.inner[PCS_BLOCK + i];
        }
    }
    let forwards = |f: &dyn Fn() -> [Ring60; PCS_RANK]| {
        FORWARDS.with(|n| n.set(0));
        (f(), FORWARDS.with(|n| n.get()))
    };
    for n in [32, 255, 256, 257, 513, 514, 1100, PCS_BLOCK] {
        let (want, trimmed) = forwards(&|| key.commit_block_coeff(&sparse[..n]));
        let (got, dense) = forwards(&|| key.commit_block_coeff_dense(&sparse[..n]));
        assert_eq!(got, want, "columns {n}");
        assert_eq!(dense, n as u64);
        assert!(trimmed < dense);
        let zero = vec![[0; PM60_D]; n];
        let (image, all) = forwards(&|| key.commit_block_coeff_dense(&zero));
        assert_eq!(image, [[0; PM60_D]; PCS_RANK]);
        assert_eq!(all, n as u64);
    }
    // Below 32 columns both variants use the same branch-free inner product.
    assert_eq!(
        key.commit_block_coeff_dense(&sparse[..31]),
        key.commit_block_coeff(&sparse[..31])
    );
}
