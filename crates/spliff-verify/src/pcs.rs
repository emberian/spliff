//! PM60 commitments over a shared 12 × 8192 ring matrix. Standalone
//! receipts use the hiding radix-four reduction in [layers]. The separate
//! compact and short schedules use 15-bit digits and 28-bit root drops.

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
/// Tree and accelerator stripe width. Hiding digit folds use up to four stripes.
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

/// Public matrix seed shared by both folded transcript families. The
/// relation digest still seeds both transcripts and the terminal key.
pub const PCS_UNIVERSAL_SEED: [u8; 32] = *b"spliff/pm60/universal-pcs/v3....";

/// Row-major slot storage. Mutable access through a key invalidates its spectra.
pub struct PcsMatrix {
    pub inner: Vec<Ring60>,
}

/// Tree operations use the leading 2048 columns. Only a wide digit
/// layer needs the complete row-major matrix or its native spectra.
pub struct PcsKey {
    matrix: PcsMatrix,
    prefix_bytes: u64,
    projections: crate::ProjectionCache<alloc::collections::VecDeque<Projection>>,
    seed: [u8; 32],
    wide: crate::LazyKey<Vec<Ring60>>,
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    wide_freqs: crate::LazyKey<Vec<ntt16::Spectrum>>,
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    freq_cell: std::sync::OnceLock<Vec<ntt16::Spectrum>>,
}

impl core::ops::Deref for PcsKey {
    type Target = PcsMatrix;

    fn deref(&self) -> &PcsMatrix {
        &self.matrix
    }
}

impl core::ops::DerefMut for PcsKey {
    fn deref_mut(&mut self) -> &mut PcsMatrix {
        self.wide.take();
        self.clear_projections();
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        {
            self.wide_freqs.take();
            self.freq_cell.take();
        }
        &mut self.matrix
    }
}

// Keep SIMD selection independent of the number of Rayon workers.
// Both dense and prefix rows use contract_e4's lazy reduction blocks.
// Combine row contractions before the four inverse transforms. Keeping
// partial sums on workers avoids a heap buffer of twelve full rows.
fn contract_rows(
    work: usize,
    threshold: usize,
    eval_row: impl Fn(usize) -> [Ring60; 4] + Sync + Send,
) -> [Ring60; 4] {
    let merge = |mut a: [Ring60; 4], b: [Ring60; 4]| {
        for (x, y) in a.as_flattened_mut().iter_mut().zip(b.as_flattened()) {
            *x = add60(*x, *y);
        }
        a
    };
    let serial = || (0..PCS_RANK).map(&eval_row).reduce(merge).unwrap();
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    let mut slots = if work >= threshold && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        (0..PCS_RANK)
            .into_par_iter()
            .map(&eval_row)
            .reduce_with(merge)
            .unwrap()
    } else {
        serial()
    };
    #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
    let mut slots = {
        let _ = (work, threshold);
        serial()
    };
    for ring in &mut slots {
        transform_ring60(ring, true);
    }
    slots
}

fn apply_kernel(slots: &[Ring60; 4], kernel: &[E4; PM60_D]) -> E4 {
    E4::sum_products(
        kernel
            .iter()
            .enumerate()
            .map(|(i, &w)| (E4(core::array::from_fn(|k| slots[k][i])), w)),
    )
}

impl crate::VerifierKey {
    /// Only the immutable universal matrix is cached. Reuse full commitment
    /// spectra when available, otherwise prepare just the leaf prefix.
    pub(crate) fn leaf_spectra(&self) -> (&[ntt16::Spectrum], usize) {
        let key = self.pcs_key();
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        if let Some(full) = key.freq_cell.get() {
            return (full, PCS_BLOCK);
        }
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        if let Some(full) = key.wide_freqs.get() {
            return (full, layers::MAX_WIDTH);
        }
        #[cfg(feature = "std")]
        let cell = {
            static PREFIX: crate::LazyKey<Vec<ntt16::Spectrum>> = crate::LazyKey::new();
            &PREFIX
        };
        #[cfg(not(feature = "std"))]
        let cell = &self.leaf_freqs;
        (cell.get_or_init(|| key.leaf_prefix()), layers::LEAF_WIDTH)
    }
}

impl PcsKey {
    /// Share the immutable slot matrix and its native commitment spectra
    /// across all relations. Initialization never waits on a Rayon worker.
    #[cfg(feature = "std")]
    pub fn universal() -> &'static Self {
        static KEY: std::sync::OnceLock<PcsKey> = std::sync::OnceLock::new();
        KEY.get_or_init(|| Self::expand(&PCS_UNIVERSAL_SEED))
    }

    pub fn expand(seed: &[u8; 32]) -> Self {
        let (inner, prefix_bytes) = crate::terminal::expand_matrix(
            seed,
            b"spliff/pm60/pcs-inner/v2",
            PCS_RANK,
            PCS_BLOCK,
            &[],
            0,
        );
        Self {
            matrix: PcsMatrix { inner },
            prefix_bytes,
            projections: Default::default(),
            seed: *seed,
            wide: crate::LazyKey::new(),
            #[cfg(all(feature = "std", not(target_family = "wasm")))]
            wide_freqs: crate::LazyKey::new(),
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

    /// Return slots and their physical stride. Expansion runs in column
    /// order, so all smaller keys are exact row prefixes. Copy the prefix
    /// back to respect any explicit edits to the public test matrix.
    pub fn slots_for_width(&self, cols: usize) -> (&[Ring60], usize) {
        if cols <= PCS_BLOCK {
            return (&self.inner, PCS_BLOCK);
        }
        assert!(cols <= layers::MAX_WIDTH);
        let wide = self.wide.get_or_init(|| {
            crate::terminal::expand_matrix(
                &self.seed,
                b"spliff/pm60/pcs-inner/v2",
                PCS_RANK,
                layers::MAX_WIDTH,
                &self.inner,
                self.prefix_bytes,
            )
            .0
        });
        (wide, layers::MAX_WIDTH)
    }

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    pub fn freqs_for_width(&self, cols: usize) -> (&[ntt16::Spectrum], usize) {
        if cols <= PCS_BLOCK {
            return (self.prepared_freqs(), PCS_BLOCK);
        }
        let (slots, stride) = self.slots_for_width(cols);
        let freqs = self
            .wide_freqs
            .get_or_init(|| slots.iter().map(ntt16::forward).collect());
        (freqs, stride)
    }

    fn leaf_prefix(&self) -> Vec<ntt16::Spectrum> {
        let mut out = Vec::with_capacity(PCS_RANK * layers::LEAF_WIDTH);
        for row in self.inner.chunks_exact(PCS_BLOCK) {
            out.extend(row[..layers::LEAF_WIDTH].iter().map(ntt16::forward));
        }
        out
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
        assert!(cols <= layers::MAX_WIDTH);
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        if cols >= 32 {
            return self.commit_spectra(data_slots, [0; PM60_D], trim, ntt16::forward);
        }
        let (slots, stride) = self.slots_for_width(cols);
        core::array::from_fn(|r| {
            let row = &slots[r * stride..][..cols];
            let mut y = inner60(row, data_slots);
            transform_ring60(&mut y, true);
            y
        })
    }

    /// Commit coefficient-order signed radix-four digits without forming
    /// a second, slot-order copy of the entire block.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    pub fn commit_block_radix4(&self, digits: &[[i8; PM60_D]], trim: bool) -> [Ring60; PCS_RANK] {
        assert!(digits.len() <= layers::MAX_WIDTH);
        self.commit_spectra(digits, [0; PM60_D], trim, ntt16::forward_radix4)
    }

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    fn commit_spectra<T: PartialEq>(
        &self,
        data: &[T],
        zero: T,
        trim: bool,
        forward: impl Fn(&T) -> ntt16::Spectrum,
    ) -> [Ring60; PCS_RANK] {
        let cols = data.len();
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
        let mut spectra = zeroize::Zeroizing::new(Vec::<ntt16::Spectrum>::with_capacity(cols));
        let mut blocks = Vec::with_capacity(cols.div_ceil(SLAB));
        for (i, chunk) in data.chunks(SLAB).enumerate() {
            let (first, last) = if trim {
                let Some(first) = chunk.iter().position(|s| *s != zero) else {
                    continue;
                };
                let last = chunk.iter().rposition(|s| *s != zero).unwrap();
                (first, last)
            } else {
                (0, chunk.len() - 1)
            };
            let offset = i * SLAB + first;
            let start = spectra.len();
            spectra.extend(chunk[first..=last].iter().map(|s| {
                if trim && *s == zero {
                    [0; 2 * PM60_D]
                } else {
                    #[cfg(test)]
                    FORWARDS.with(|n| n.set(n.get() + 1));
                    forward(s)
                }
            }));
            blocks.push((offset, start, spectra.len() - start));
        }
        if blocks.is_empty() {
            return [[0; PM60_D]; PCS_RANK];
        }
        // The accelerator API promises a particular stride. Here dot
        // accepts either stride, so an existing wide cache suffices.
        let (freqs, stride) = match self.wide_freqs.get() {
            Some(full) => (full.as_slice(), layers::MAX_WIDTH),
            None => self.freqs_for_width(cols),
        };
        let product = |r: usize| {
            let row = &freqs[r * stride..][..cols];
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
        core::array::from_fn(product)
    }

    /// Contract all rows against the same precomputed negacyclic kernel.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn eval_batched_with_kernel(
        &self,
        cols: usize,
        weights: &[E4],
        w_ker: &[E4; PM60_D],
    ) -> E4 {
        let (slots, stride) = self.slots_for_width(cols);
        let eval_row = |k: usize| -> [[u64; PM60_D]; 4] {
            let row = &slots[k * stride..][..cols];
            let wrow = &weights[k * cols..(k + 1) * cols];
            contract_e4(row, wrow)
        };

        apply_kernel(&contract_rows(cols, 256, eval_row), w_ker)
    }

    /// Contract row-major extension weights with the inner matrix.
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

/// Group contractions with the same column count before reading the key.
#[derive(Clone, PartialEq, Eq)]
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

    // Full blocks and the final short block have different key prefixes.
    // Missing high column bits on the latter must all be zero.
    fn add_tree(
        &mut self,
        scale: E4,
        eta: &[E4; PCS_RANK],
        point: &[E4],
        r_b: &[E4],
        blocks: usize,
        columns: usize,
        len: usize,
    ) {
        if scale == E4::ZERO {
            return;
        }
        let log = columns.next_power_of_two().ilog2() as usize;
        let r_j = &point[log..log + r_b.len()];
        let tail = len - (blocks - 1) * columns;
        let full = blocks - usize::from(tail < columns);
        if full > 0 {
            let weight = crate::range::eq_prefix(r_b, r_j, full);
            self.add_prefix(columns, scale.mul(weight), eta);
        }
        if tail < columns {
            let log_tail = tail.next_power_of_two().ilog2() as usize;
            let weight = eq_bits_e4(r_b, full)
                .mul(eq_bits_e4(r_j, full))
                .mul(eq_bits_e4(&point[log_tail..log], 0));
            self.add_prefix(tail, scale.mul(weight), eta);
        }
    }

    pub fn add_extra(&mut self, cols: usize, eta: [E4; PCS_RANK], weights: Vec<E4>) {
        if cols == 0 {
            return;
        }
        self.extras.push((cols, eta, weights));
    }
}

// A projection is the four coefficient planes of A contracted against
// public row/column weights. No kernel, response, or acceptance decision
// is stored. Compare the complete query (including ragged extras) on reuse.
struct Projection {
    point: Vec<E4>,
    batch: PrefixBatch,
    planes: [Ring60; 4],
}

impl PcsKey {
    pub(crate) fn clear_projections(&self) {
        self.projections.with(|recent| recent.clear());
    }

    /// Contract disjoint prefix segments and any separately weighted rows.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn eval_prefix_batched(
        &self,
        batch: &PrefixBatch,
        r_nr: &[E4],
        w_ker: &[E4; PM60_D],
    ) -> E4 {
        let _span = crate::profile::Span::new("prefix_key");
        if batch.buckets.is_empty() && batch.extras.is_empty() {
            return E4::ZERO;
        }
        // Bound both the number of entries and the storage per query.
        // A large custom batch can still use the uncached contraction.
        const KEEP: usize = 12;
        let cacheable = r_nr.len() <= usize::BITS as usize
            && batch.buckets.len() <= 32
            && batch.extras.len() <= 4
            && batch
                .extras
                .iter()
                .all(|(_, _, w)| w.len() <= layers::MAX_WIDTH);
        if cacheable {
            let hit = self.projections.with(|recent| {
                recent
                    .iter()
                    .rev()
                    .find(|p| p.point == r_nr && p.batch == *batch)
                    .map(|p| p.planes)
            });
            if let Some(planes) = hit {
                return apply_kernel(&planes, w_ker);
            }
        }
        let _miss = crate::profile::Span::new("prefix_contract");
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

        // Factor the equality tables at six low bits. Materialize only
        // the disjoint live ranges, including a non-power-of-two tail.
        let cols = bounds.last().copied().unwrap_or(0);
        let low = eq_e4(&r_nr[..r_nr.len().min(6)]);
        let mut weights = Vec::with_capacity(cols);
        let mut segments = Vec::with_capacity(bounds.len());
        let mut lo = 0;
        for &hi in &bounds {
            let log = hi.next_power_of_two().ilog2() as usize;
            if log < 6 {
                weights.extend_from_slice(&eq_e4(&r_nr[..log])[lo..hi]);
            } else {
                let high = eq_e4(&r_nr[6..log]);
                weights.extend((lo..hi).map(|i| low[i & 63].mul(high[i >> 6])));
            }
            segments.push((lo, hi, [E4::ZERO; PCS_RANK]));
            lo = hi;
        }

        // Suffix products can be zero. Propagate them from long to short
        // prefixes without inverting any challenge or rescanning all taps.
        let mut eta = [E4::ZERO; PCS_RANK];
        let mut bits = cols.next_power_of_two().ilog2() as usize;
        for (_, hi, scale) in segments.iter_mut().rev() {
            let log = hi.next_power_of_two().ilog2() as usize;
            if log < bits {
                let suffix = eq_bits_e4(&r_nr[log..bits], 0);
                eta = eta.map(|x| x.mul(suffix));
                bits = log;
            }
            let (_, term) = batch.buckets.iter().find(|(c, _)| c == hi).unwrap();
            for (dst, &x) in eta.iter_mut().zip(term) {
                *dst = dst.add(x);
            }
            *scale = eta;
        }

        let add_scaled_slots = |dst: &mut [[u64; PM60_D]; 4], src: &[[u64; PM60_D]; 4], sc: E4| {
            for i in 0..PM60_D {
                let v = E4([src[0][i], src[1][i], src[2][i], src[3][i]]).mul(sc);
                for comp in 0..4 {
                    dst[comp][i] = add60(dst[comp][i], v.0[comp]);
                }
            }
        };

        // Stage-one weights overlap the tree prefixes. Combine just this
        // span before reading the matrix, then use the shared rank-one
        // factorization for all remaining columns.
        let overlap = batch.extras.iter().map(|x| x.0).max().unwrap_or(0);
        let (slots, stride) = self.slots_for_width(cols.max(overlap));
        let eval_row = |k: usize| -> [Ring60; 4] {
            let row = &slots[k * stride..][..stride];
            let mut out = if overlap != 0 {
                let mut mixed = vec![E4::ZERO; overlap];
                for &(start, end, ref eta) in &segments {
                    if start >= overlap {
                        break;
                    }
                    for i in start..end.min(overlap) {
                        mixed[i] = eta[k].mul(weights[i]);
                    }
                }
                for (n, eta, ws) in &batch.extras {
                    for (dst, &w) in mixed.iter_mut().zip(&ws[..*n]) {
                        *dst = dst.add(eta[k].mul(w));
                    }
                }
                contract_e4(&row[..overlap], &mixed)
            } else {
                [[0; PM60_D]; 4]
            };
            for &(start, end, ref eta) in &segments {
                let start = start.max(overlap);
                if start < end && eta[k] != E4::ZERO {
                    let part = contract_e4(&row[start..end], &weights[start..end]);
                    add_scaled_slots(&mut out, &part, eta[k]);
                }
            }
            out
        };
        let max_work = cols.max(overlap);
        let planes = contract_rows(max_work, 64, eval_row);
        if cacheable {
            let projection = Projection {
                point: r_nr.to_vec(),
                batch: batch.clone(),
                planes,
            };
            self.projections.with(|recent| {
                if recent.len() == KEEP {
                    recent.pop_front();
                }
                recent.push_back(projection);
            });
        }
        apply_kernel(&planes, w_ker)
    }
}

/// Negacyclic product in `E4[Y]/(Y^64 + 1)` using slot transforms.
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

/// Compute the negacyclic product of `u` and the adjoint of `x`.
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

/// Evaluate the equality polynomial at the low bits of `idx`, least significant first.
#[inline]
pub fn eq_bits_e4(r: &[E4], idx: usize) -> E4 {
    let mut acc = E4::ONE;
    for (bit, &x) in r.iter().enumerate() {
        acc = acc.mul(if bit < usize::BITS as usize && (idx >> bit) & 1 != 0 {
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
    E4::sum_products(a.iter().copied().zip(b.iter().copied()))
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
    /// Each pair of slots holds four extension elements, including final padding.
    pub(crate) fn fits_tail(&self, words: usize) -> bool {
        self.pos
            .checked_add(words)
            .is_some_and(|end| end.div_ceil(4) == self.slots.len())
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

/// The low bits select the block within a plane of power-of-two stride.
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
    fn prefix_projections_bind_all_weights_and_follow_matrix_edits() {
        let mut tr = Transcript::cascade();
        let mut key = PcsKey::expand(&[33; 32]);
        let mut batch = PrefixBatch::new();
        let mut r = draw_e4_vec(&mut tr, b"point", 6);
        let eta = core::array::from_fn(|_| tr.draw_e4(b"eta"));
        batch.add_prefix(64, E4::ONE, &eta);
        batch.add_extra(17, eta, draw_e4_vec(&mut tr, b"extras", 17));
        for i in 0..7 {
            match i {
                2 => batch.extras[0].2[16] = E4::ONE,
                3 => batch.extras[0].1[0] = E4::ZERO,
                4 => batch.buckets[0].1[1] = E4::ZERO,
                5 => r[5] = E4::ZERO,
                6 => key.inner[0][0] = 0,
                _ => (),
            }
            let kernel = core::array::from_fn(|_| tr.draw_e4(b"kernel"));
            let mut dense = vec![E4::ZERO; PCS_RANK * 64];
            let eq = eq_e4(&r);
            for (k, row) in dense.chunks_exact_mut(64).enumerate() {
                for (x, &w) in row.iter_mut().zip(&eq) {
                    *x = batch.buckets[0].1[k].mul(w);
                }
                for (x, &w) in row.iter_mut().zip(&batch.extras[0].2) {
                    *x = x.add(batch.extras[0].1[k].mul(w));
                }
            }
            assert_eq!(
                key.eval_prefix_batched(&batch, &r, &kernel),
                key.eval_batched_with_kernel(64, &dense, &kernel)
            );
            assert_eq!(key.projections.with(|p| p.len()), [1, 1, 2, 3, 4, 5, 1][i]);
        }
    }

    #[test]
    fn prefix_segments_and_overlapping_extras_match_dense_weights() {
        let mut tr = Transcript::cascade();
        let key = PcsKey::expand(&[7; 32]);
        let kernel = core::array::from_fn(|_| tr.draw_e4(b"kernel"));
        let mut r = draw_e4_vec(&mut tr, b"point", 9);
        let cols = 293;
        for extras in [false, true] {
            let mut dense = vec![E4::ZERO; PCS_RANK * cols];
            let mut batch = PrefixBatch::new();
            for n in [33usize, cols, 1, 65, 64, 128, 65, 257] {
                let eta = core::array::from_fn(|_| tr.draw_e4(b"eta"));
                let scale = tr.draw_e4(b"scale");
                let eq = eq_e4(&r[..n.next_power_of_two().ilog2() as usize]);
                batch.add_prefix(n, scale, &eta);
                for (row, e) in dense.chunks_exact_mut(cols).zip(eta) {
                    for (x, &w) in row.iter_mut().zip(&eq[..n]) {
                        *x = x.add(e.mul(scale).mul(w));
                    }
                }
            }
            if extras {
                for n in [7, 127] {
                    let eta = core::array::from_fn(|_| tr.draw_e4(b"extra"));
                    let ws = draw_e4_vec(&mut tr, b"weight", n);
                    for (row, e) in dense.chunks_exact_mut(cols).zip(eta) {
                        for (x, &w) in row.iter_mut().zip(&ws) {
                            *x = x.add(e.mul(w));
                        }
                    }
                    batch.add_extra(n, eta, ws);
                }
            }
            assert_eq!(
                key.eval_prefix_batched(&batch, &r, &kernel),
                key.eval_batched_with_kernel(cols, &dense, &kernel)
            );
            r[6] = E4::ONE;
            r[8] = E4::ZERO;
        }
    }

    #[test]
    fn partial_tree_blocks_match_dense_contraction() {
        let mut tr = Transcript::cascade();
        let key = PcsKey::expand(&[5; 32]);
        let eq: [E4; PM60_D] = core::array::from_fn(|_| tr.draw_e4(b"coeff"));
        let point = draw_e4_vec(&mut tr, b"ring", 12);
        let cols = 256;
        for len in [513usize, 600, 767, 768, 1024] {
            let params = TreeCheckParams::draw(&mut tr, 4, len.div_ceil(cols));
            let (segs, _) = pack_aligned(&[len, 4 * PCS_GAMMA]);
            let mut dense = vec![E4::ZERO; PCS_RANK * cols];
            let rhs = params.accumulate_batched(
                &mut dense,
                cols,
                E4::ONE,
                &eq,
                &point,
                segs[0],
                len,
                cols,
                4,
                Some(segs[1]),
                None,
            );
            let expected = key.eval_batched(cols, &dense, &params.u, &eq).sub(rhs);
            let got = params.eval_at(&key, &eq, &point, segs[0], len, cols, 4, Some(segs[1]));
            assert_eq!(got, expected, "length {len}");
        }
    }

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

    // This entry point draws u after the row mixer. Preserve that order
    // when sharing the evaluation with a pre-drawn tree check.
    let check = TreeCheckParams {
        r_b,
        m_cur,
        m_pad_cur,
        eta,
        u: u_arr,
    };
    let weight = check.eval_at(
        key,
        &eq_coeff,
        r_ring,
        seg_cur,
        seg_cur.len,
        r_blk,
        m_pad_cur,
        seg_next,
    );
    let target = if seg_next.is_some() {
        check.rhs_const(None)
    } else {
        u_root.map_or(E4::ZERO, |root| eval_root_dot(root, &eta, &u_arr))
    };
    (weight, target)
}

/// The leaf reuses quinary coins across rows. Its changing input is
/// consumed once, so keep both sides in degree-seven slots.
struct LeafProduct {
    coins: Vec<Ring60>,
    scratch: Vec<Ring60>,
}

impl LeafProduct {
    fn new(coins: &[[i8; PM60_D]]) -> Self {
        Self {
            coins: coins.iter().map(ntt16::radix4_slots).collect(),
            scratch: Vec::with_capacity(coins.len()),
        }
    }

    fn product(&mut self, input: impl Iterator<Item = Ring60>) -> Ring60 {
        self.scratch.clear();
        self.scratch.extend(input.map(|mut ring| {
            transform_ring60(&mut ring, false);
            ring
        }));
        let mut y = inner60(&self.coins, &self.scratch);
        transform_ring60(&mut y, true);
        y
    }

    fn partials(&mut self, z: &[[E4; PM60_D]]) -> [E4; PM60_D] {
        let limbs: [Ring60; 4] =
            core::array::from_fn(|k| self.product(z.iter().map(|v| v.map(|x| x.0[k]))));
        core::array::from_fn(|i| E4(core::array::from_fn(|k| limbs[k][i])))
    }
}

#[test]
fn quinary_leaf_products_match_slot_products() {
    let mut tr = Transcript::cascade();
    for n in [1, 8, 31, 32, 33, 257] {
        let coins = layers::fold_challenges(&mut tr, b"fold", n);
        let slots: Vec<_> = coins.iter().map(|c| slots60(&c.map(i64::from))).collect();
        let mut fold = LeafProduct::new(&coins);
        for _ in 0..2 {
            let data: Vec<Ring60> = (0..n)
                .map(|_| core::array::from_fn(|_| tr.draw_u64_p60(b"word")))
                .collect();
            let got = fold.product(data.iter().copied());
            let mut inputs = data;
            for x in &mut inputs {
                transform_ring60(x, false);
            }
            let mut want = inner60(&slots, &inputs);
            transform_ring60(&mut want, true);
            assert_eq!(got, want);
        }
    }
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
    let mut fold = LeafProduct::new(&coins.c_lo);
    // A sum c_j x_j - sum_d B^d sum c_j lo_jd
    //     = sum c_j (2^28 hi_j + offset).
    // The offset is a constant vector in coefficient order, not a scalar.
    const INV: u64 = pow60(1 << PCS_ULO_BITS, P60 - 2);
    const BIAS: u64 = mul60(PCS_ULO_OFFSET, INV);
    let root = core::array::from_fn(|k| {
        fold.product(
            roots
                .chunks_exact(PCS_RANK)
                .map(|chunk| chunk[k].map(|v| add60(v, BIAS))),
        )
        .map(|v| sub60(v, BIAS))
    });
    let mut next = point[..bits].to_vec();
    for x in &mut next[..6] {
        *x = tr.draw_e4(b"pcs/short-coeff");
    }
    let eq = eq_e4(&next[..6]);
    let folded = fold.partials(partials);
    Some((coins, root, next, e4_dot(&eq, &folded)))
}

/// Bound the recursive witness before rounding up and allocating
/// equality tables, including calls through the standalone PCS API.
pub(crate) const MAX_LAYER_RINGS: usize = 1 << 30;

/// Terminal shapes for the separate compact and short PCS schedules.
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

        // Share the coefficient point across the layer's inner matrix checks.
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
            let sum_eq_col = crate::folded::lt_prefix_e4(lay.m, r_col);
            let rhs_eval = val_cur.sub(sum_eq_col.mul(off_e4));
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
        // Batch all key prefixes before contracting with the common kernel.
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
                let rho_dot = crate::range::eq_points(r_row, &r_nr[..log_r]);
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
                let j_dot = crate::range::eq_prefix(r_col, &r_nr[..log_m], lay.m);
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

    /// Add the key prefixes and return the weight of the digit side.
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
        batch.add_tree(
            g_pow.mul(seg_cur.prefix_weight(r_nr)),
            &self.eta,
            r_nr,
            &self.r_b,
            self.m_cur,
            if seg_next.is_none() { len_cur } else { r_blk },
            len_cur,
        );

        if let Some(sn) = seg_next {
            let p_next = sn.prefix_weight(r_nr);
            if p_next != E4::ZERO {
                let j_dot = crate::range::eq_prefix(&self.r_b, &r_nr[..log_m], self.m_cur);
                let plane_dot = digit_plane_dot(&eq_e4(&r_nr[log_m..sn.log_align]), &self.eta);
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
                let plane_dot = digit_plane_dot(&eq_e4(&r_nr[log_m..sn.log_align]), &self.eta);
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
            let sum_rb = crate::folded::lt_prefix_e4(self.m_cur, &self.r_b);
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
        let mut batch = PrefixBatch::new();
        let rhs = self.accumulate_prefix(
            &mut batch,
            E4::ONE,
            eq_nc,
            r_nr,
            seg_cur,
            len_cur,
            r_blk,
            _m_pad_cur,
            seg_next,
            None,
        );
        let kernel = negacyclic_kernel(eq_nc, &self.u);
        key.eval_prefix_batched(&batch, r_nr, &kernel).sub(rhs)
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

/// Sum the first `m` challenges by convolving the two factor sums and
/// adding the final partial row, if any.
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
    let mut key = PcsKey::expand(&[17; 32]);
    let mut data = vec![[0; PM60_D]; PCS_BLOCK];
    assert_eq!(key.commit_block_coeff(&data), [[0; PM60_D]; PCS_RANK]);
    assert!(key.freq_cell.get().is_none());
    let prefix = key.leaf_prefix();
    let stride = layers::LEAF_WIDTH;
    assert_eq!(prefix.len(), PCS_RANK * stride);
    let input = &key.inner[..stride];
    let transformed: Vec<_> = input.iter().map(ntt16::forward).collect();
    for (row, slots) in prefix
        .chunks_exact(stride)
        .zip(key.inner.chunks_exact(PCS_BLOCK))
    {
        assert_eq!(
            ntt16::dot(core::iter::once((row, transformed.as_slice()))),
            inner60(&slots[..stride], input)
        );
    }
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
    key.inner[1][0] = add60(key.inner[1][0], 1);
    assert!(key.freq_cell.get().is_none());
    assert_eq!(key.prepared_freqs()[1], ntt16::forward(&key.inner[1]));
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
