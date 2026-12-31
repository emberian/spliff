//! Prover side of the recursive `PM60` Vector Commitment Scheme (`Kestrel` Protocol 1 + Geometric `A_inner` Tree).

use rayon::prelude::*;
use spliff_core::{field::*, PrivacyMode, Ring60, Slot8, Transcript, E4};
#[cfg(any(test, not(target_family = "wasm")))]
use spliff_verify::pcs::PCS_BLOCK;
#[cfg(test)]
use spliff_verify::pcs::{
    negacyclic_bilinear, short_claim, AlignedLayerLayout, TensorChallenges, TreeCheckParams,
    DIGIT_OFFSET, SHORT_MAX, SHORT_WIDTH,
};
use spliff_verify::{
    pcs::{
        block_width_for_tree, e4_sc_next, AlignedSeg, PcsKey, RootDigits, DIGIT_POWERS,
        DIGIT_SHIFT, PCS_DIGITS, PCS_GAMMA, PCS_LEAF_MAX, PCS_RANK, PCS_ULO_BITS,
        PCS_ULO_RINGS, PCS_ULO_SHIFT0, PCS_ULO_SHIFT1, PCS_Z_RINGS, W_POWERS,
    },
    tensor_bin1::eq_e4,
};

pub mod layers;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

/// Committed geometric `A_inner` tree over a short-integer ring vector (`|coord| <= 16384`).
/// Root is compressed via 32-bit `Power2Round` (`root = u_hi`, `root_lo` = 24 balanced digit rings).
pub struct PcsTree {
    pub root: [Ring60; PCS_RANK],
    pub root_lo: Vec<[i32; PM60_D]>,
    /// `levels[0]` is the committed input vector; `levels[d+1]` holds plane-major `48 * m_pad_d`
    /// base-`2^15` digits of `A_inner * levels[d]`.
    pub levels: Vec<Vec<[i32; PM60_D]>>,
}

/// Split canonical `v ∈ [0, P60)` into 32-bit `u_hi = v >> 28` and 2 balanced base-`2^15` digits
/// of `u_lo = v & ((1 << 28) - 1)` (`d0 ∈ [-16384, 16383]`, `d1 ∈ [-4096, 4095]`).
#[inline]
pub fn decomp_ulo(v: u64) -> (u64, [i32; 2]) {
    let u_hi = v >> PCS_ULO_BITS;
    let u_lo = v & ((1u64 << PCS_ULO_BITS) - 1);
    let d0 = ((u_lo & 0x7fff) as i32) - PCS_ULO_SHIFT0 as i32;
    let d1 = ((u_lo >> 15) as i32) - PCS_ULO_SHIFT1 as i32;
    (u_hi, [d0, d1])
}

/// Decompose a canonical `u64` residue `< P60` into 4 balanced base-`2^15` digits `[-16384, 16383]`.
#[inline]
pub fn decomp_u60(v: u64) -> [i32; PCS_DIGITS] {
    [
        ((v & 0x7fff) as i32) - DIGIT_SHIFT as i32,
        (((v >> 15) & 0x7fff) as i32) - DIGIT_SHIFT as i32,
        (((v >> 30) & 0x7fff) as i32) - DIGIT_SHIFT as i32,
        (((v >> 45) & 0x7fff) as i32) - DIGIT_SHIFT as i32,
    ]
}

/// Decompose a signed `i64` in `[-536_887_296, 536_854_527]` into 2 balanced base-`2^15` digits with no residual offset.
#[inline]
pub fn decomp_i64_two(x: i64) -> Option<[i32; 2]> {
    let shifted = x.checked_add((1i64 << 29) + (1i64 << 14))?;
    if shifted < 0 || shifted >= (1i64 << 30) {
        return None;
    }
    Some([
        ((shifted & 0x7fff) as i32) - DIGIT_SHIFT as i32,
        (((shifted >> 15) & 0x7fff) as i32) - DIGIT_SHIFT as i32,
    ])
}

/// Decompose a signed `i64` in `[-B, 2^45 - B)`, where `B = 2^44 + 2^29 + 2^14`, into 3 balanced base-`2^15` digits with no residual offset.
#[inline]
pub fn decomp_i64_three(x: i64) -> Option<[i32; 3]> {
    let shifted = x.checked_add((1i64 << 44) + (1i64 << 29) + (1i64 << 14))?;
    if shifted < 0 || shifted >= (1i64 << 45) {
        return None;
    }
    Some([
        ((shifted & 0x7fff) as i32) - DIGIT_SHIFT as i32,
        (((shifted >> 15) & 0x7fff) as i32) - DIGIT_SHIFT as i32,
        (((shifted >> 30) & 0x7fff) as i32) - DIGIT_SHIFT as i32,
    ])
}

/// Only `ZkStructuralZeroSkip` may compare a witness ring with zero and
/// skip its work. Every such test in this module goes through here.
#[inline(always)]
fn skips_zero_rings(privacy: PrivacyMode) -> bool {
    privacy == PrivacyMode::ZkStructuralZeroSkip
}

/// Always runs the transform. The sign is folded in with a mask.
#[inline]
fn ring_to_slots(r: &[i32; PM60_D]) -> Ring60 {
    let mut s = core::array::from_fn(|i| {
        let v = r[i] as i64;
        (v + ((v >> 63) & P60 as i64)) as u64
    });
    transform_ring60(&mut s, false);
    #[cfg(test)]
    ops::add(&ops::TRANSFORMS, 1);
    s
}

#[inline]
fn witness_slots(r: &[i32; PM60_D], privacy: PrivacyMode) -> Ring60 {
    if skips_zero_rings(privacy) && *r == [0; PM60_D] {
        return [0; PM60_D];
    }
    ring_to_slots(r)
}

#[inline]
fn commit_block(key: &PcsKey, slots: &[Ring60], privacy: PrivacyMode) -> [Ring60; PCS_RANK] {
    if skips_zero_rings(privacy) {
        key.commit_block_coeff(slots)
    } else {
        key.commit_block_coeff_dense(slots)
    }
}

/// Units of witness work done on the calling thread, for tests that
/// compare an all-zero input with a dense one.
#[cfg(test)]
pub(crate) mod ops {
    use std::cell::Cell;
    use std::thread::LocalKey;
    thread_local! {
        pub static TRANSFORMS: Cell<u64> = const { Cell::new(0) };
        pub static PARTIALS: Cell<u64> = const { Cell::new(0) };
        pub static PRODUCTS: Cell<u64> = const { Cell::new(0) };
        pub static IMAGE_WORDS: Cell<u64> = const { Cell::new(0) };
    }
    pub fn add(counter: &'static LocalKey<Cell<u64>>, n: u64) {
        counter.with(|c| c.set(c.get() + n));
    }
    fn take() -> [u64; 4] {
        [&TRANSFORMS, &PARTIALS, &PRODUCTS, &IMAGE_WORDS].map(|c| c.with(|c| c.replace(0)))
    }
    /// Run `f` on a private pool and return the work of all its threads.
    pub fn count<T: Send>(f: impl FnOnce() -> T + Send) -> (T, [u64; 4]) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.broadcast(|_| take());
        let out = pool.install(f);
        let mut sum = [0; 4];
        for part in pool.broadcast(|_| take()) {
            for (s, p) in sum.iter_mut().zip(part) {
                *s += p;
            }
        }
        (out, sum)
    }
}

#[derive(Default)]
struct BlockScratch(zeroize::Zeroizing<Vec<Ring60>>);

impl BlockScratch {
    fn commit(
        &mut self,
        key: &PcsKey,
        rings: impl Iterator<Item = [i32; PM60_D]>,
        privacy: PrivacyMode,
    ) -> [Ring60; PCS_RANK] {
        self.0.clear();
        self.0
            .extend(rings.map(|ring| witness_slots(&ring, privacy)));
        commit_block(key, &self.0, privacy)
    }
}

/// Commit one level of `cur` (`m` blocks of `r_blk` rings) into plane-major `[4*k + d][j]` (`48 * m_pad` rings).
fn commit_level_plane_major(
    key: &PcsKey,
    len: usize,
    get: &RingReader<'_>,
    r_blk: usize,
    privacy: PrivacyMode,
    repeated: &[bool],
) -> Vec<[i32; PM60_D]> {
    let stride = len.div_ceil(r_blk).next_power_of_two();
    commit_level(len, r_blk, stride, repeated, |scratch, range| {
        scratch.commit(key, range.map(get), privacy)
    })
}

fn commit_level(
    len: usize,
    r_blk: usize,
    m_pad: usize,
    repeated: &[bool],
    commit: impl Fn(&mut BlockScratch, std::ops::Range<usize>) -> [Ring60; PCS_RANK] + Sync,
) -> Vec<[i32; PM60_D]> {
    // Full blocks of encoded logical zero have the same nonzero image.
    // The key columns restart at zero in each block.
    let shared = repeated.iter().position(|&same| same).map(|j| {
        let start = j * r_blk;
        commit(&mut BlockScratch::default(), start..start + r_blk)
    });
    let m = len.div_ceil(r_blk);
    debug_assert!(m_pad >= m);
    let block_imgs: Vec<_> = (0..m)
        .into_par_iter()
        .map_init(BlockScratch::default, |scratch, j| {
            if repeated.get(j) == Some(&true) {
                return shared.unwrap();
            }
            let start = j * r_blk;
            let end = (start + r_blk).min(len);
            commit(scratch, start..end)
        })
        .collect();
    let mut out = vec![[0i32; PM60_D]; PCS_GAMMA * m_pad];
    for (j, img) in block_imgs.iter().enumerate() {
        put_image(&mut out, m_pad, j, img);
    }
    out
}

fn put_image(out: &mut [[i32; PM60_D]], stride: usize, j: usize, img: &[Ring60; PCS_RANK]) {
    for k in 0..PCS_RANK {
        for c in 0..PM60_D {
            let ds = decomp_u60(img[k][c]);
            for d in 0..PCS_DIGITS {
                out[(4 * k + d) * stride + j][c] = ds[d];
            }
        }
    }
}

pub(crate) type RingReader<'a> = dyn Fn(usize) -> [i32; PM60_D] + Sync + 'a;

#[cfg(not(target_family = "wasm"))]
pub(crate) fn narrow_ring(
    dst: &mut [i16; PM60_D],
    ring: [i32; PM60_D],
) -> Result<(), crate::ProveError> {
    *dst = checked_ring(ring, 32768).ok_or(crate::ProveError::Layout)?;
    Ok(())
}

/// Bias the whole ring before the range test. An OR reduction exposes
/// independent SIMD lanes and checks every coordinate before narrowing.
#[inline]
pub(crate) fn checked_ring(ring: [i32; PM60_D], bias: i32) -> Option<[i16; PM60_D]> {
    let bits = ring.iter().fold(0, |s, x| s | x.wrapping_add(bias));
    ((bits as u32) < 2 * bias as u32).then(|| ring.map(|v| v as i16))
}

/// Finish independent spectra and write contiguous planes. The zero
/// suffix of each plane represents the absent blocks of a ragged level.
#[cfg(not(target_family = "wasm"))]
fn spectrum_level(
    blocks: Vec<crate::stage1::BlockSpectrum>,
    map: Option<&[usize]>,
    stride: usize,
) -> Vec<[i32; PM60_D]> {
    let images: Vec<_> = blocks
        .into_par_iter()
        .map(|row| row.map(PcsKey::finish_frequency_dot))
        .collect();
    let live = map.map_or(images.len(), |ids| ids.len());
    // Compact trees use the exact (possibly odd) number of blocks.
    (0..PCS_GAMMA * stride)
        .into_par_iter()
        .map(|i| {
            let j = i % stride;
            if j >= live {
                return [0; PM60_D];
            }
            let image = &images[map.map_or(j, |ids| ids[j])];
            let plane = i / stride;
            let shift = 15 * (plane % PCS_DIGITS);
            image[plane / PCS_DIGITS].map(|x| ((x >> shift) & 32767) as i32 - DIGIT_SHIFT as i32)
        })
        .collect()
}

type Levels = Vec<Vec<[i32; PM60_D]>>;

impl PcsTree {
    /// Feed a full-width level to a resident engine. For a retained
    /// projection alone the returned spectra need no host conversion.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn device_level(
        key: &PcsKey,
        len: usize,
        get: &RingReader<'_>,
        device: &mut dyn crate::stage1::ResidentFold,
        mut next: Option<&mut [[i32; PM60_D]]>,
    ) -> Result<bool, crate::ProveError> {
        // Keep one 16 MiB stripe in host memory. The last partial
        // block uses exactly the same zero extension as the CPU.
        const STRIPE: usize = 64;
        let m = len.div_ceil(PCS_BLOCK);
        let stride = m.next_power_of_two();
        let mut digits = zeroize::Zeroizing::new(vec![[0i16; PM60_D]; STRIPE.min(m) * PCS_BLOCK]);
        for first in (0..m).step_by(STRIPE) {
            let blocks = STRIPE.min(m - first);
            let batch = &mut digits[..blocks * PCS_BLOCK];
            batch.par_iter_mut().enumerate().try_for_each(|(j, dst)| {
                let i = first * PCS_BLOCK + j;
                if i < len {
                    narrow_ring(dst, get(i))
                } else {
                    dst.fill(0);
                    Ok(())
                }
            })?;
            let key_data = (first == 0).then(|| key.prepared_freqs());
            let spectra = match device.tree_batch(key_data, batch) {
                Err(crate::ProveError::Unsupported) if first == 0 => return Ok(false),
                result => result?,
            };
            if spectra.len() != blocks {
                return Err(crate::ProveError::Layout);
            }
            if let Some(out) = next.as_deref_mut() {
                let images: Vec<_> = spectra
                    .into_par_iter()
                    .map(|row| row.map(PcsKey::finish_frequency_dot))
                    .collect();
                for (j, image) in images.iter().enumerate() {
                    put_image(out, stride, first + j, image);
                }
            }
        }
        Ok(true)
    }

    /// Leave the externally supplied bottom level implicit. All higher
    /// levels have the same indices and contents as in a materialized tree.
    pub(crate) fn source_levels(
        key: &PcsKey,
        len: usize,
        get: &RingReader<'_>,
        engine: Option<&mut (dyn crate::stage1::ResidentFold + '_)>,
        privacy: PrivacyMode,
        repeated: &[bool],
    ) -> Result<Levels, crate::ProveError> {
        if len <= PCS_LEAF_MAX {
            return Ok(vec![(0..len).map(get).collect()]);
        }
        let width = block_width_for_tree(len);
        let higher = |next| {
            let mut levels = Self::build_levels(key, next, privacy);
            levels.insert(0, Vec::new());
            levels
        };
        #[cfg(not(target_family = "wasm"))]
        if let Some(device) = engine.filter(|_| width == PCS_BLOCK) {
            let stride = len.div_ceil(PCS_BLOCK).next_power_of_two();
            let mut next = vec![[0; PM60_D]; PCS_GAMMA * stride];
            if Self::device_level(key, len, get, device, Some(&mut next))? {
                return Ok(higher(next));
            }
        }
        #[cfg(target_family = "wasm")]
        let _ = engine;
        Ok(higher(commit_level_plane_major(
            key, len, get, width, privacy, repeated,
        )))
    }

    /// `commit_with` using the default zero-skipping policy.
    pub fn commit(key: &PcsKey, data: Vec<[i32; PM60_D]>) -> Self {
        Self::commit_with(key, data, PrivacyMode::default())
    }

    /// Root and levels are the same in both modes. Under `ZkConstantTime`
    /// no ring of `data` or of a level is compared with zero.
    pub fn commit_with(key: &PcsKey, data: Vec<[i32; PM60_D]>, privacy: PrivacyMode) -> Self {
        Self::finish(key, Self::build_levels(key, data, privacy), privacy)
    }

    // Hidden commitments append the bank and blind before evaluating the root.
    pub(crate) fn build_levels(
        key: &PcsKey,
        data: Vec<[i32; PM60_D]>,
        privacy: PrivacyMode,
    ) -> Levels {
        let mut levels = vec![data];
        loop {
            let len = levels.last().unwrap().len();
            if len <= PCS_LEAF_MAX {
                break;
            }
            let r_blk = block_width_for_tree(len);
            let cur = levels.last().unwrap();
            let next = commit_level_plane_major(key, len, &|i| cur[i], r_blk, privacy, &[]);
            levels.push(next);
        }
        levels
    }

    fn finish(key: &PcsKey, levels: Levels, privacy: PrivacyMode) -> Self {
        let top = levels.last().unwrap();
        let root_full = BlockScratch::default().commit(key, top.iter().copied(), privacy);
        let mut root = [[0u64; PM60_D]; PCS_RANK];
        let mut root_lo = vec![[0i32; PM60_D]; PCS_ULO_RINGS];
        for k in 0..PCS_RANK {
            for c in 0..PM60_D {
                let (hi, [d0, d1]) = decomp_ulo(root_full[k][c]);
                root[k][c] = hi;
                root_lo[2 * k][c] = d0;
                root_lo[2 * k + 1][c] = d1;
            }
        }
        Self {
            root,
            root_lo,
            levels,
        }
    }
}

/// Packing buffer for `E4` values into `SpliffProof::sumcheck_rounds` (`4` `E4`s per `(Slot8, Slot8)`).
#[derive(Default)]
pub struct E4Sink {
    buf: Vec<E4>,
}

impl From<Vec<E4>> for E4Sink {
    fn from(buf: Vec<E4>) -> Self {
        Self { buf }
    }
}

impl E4Sink {
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.buf.reserve(additional);
    }

    pub(crate) fn extend(&mut self, wire: Vec<E4>) {
        self.buf.extend(wire);
    }
    pub fn push_e4(&mut self, v: E4) {
        self.buf.push(v);
    }
    pub fn finish(mut self) -> Vec<(Slot8, Slot8)> {
        while self.buf.len() % 4 != 0 {
            self.buf.push(E4::ZERO);
        }
        self.buf
            .chunks_exact(4)
            .map(|c| (E4::pack_pair(c[0], c[1]), E4::pack_pair(c[2], c[3])))
            .collect()
    }
}

/// For `a*(Y) = a(Y^-1)`, `M(a)^T u = a* u = (a u*)*`. The key is
/// already in slots, so transform `u*` once and apply the last involution
/// in coefficient order after the products.
pub(crate) struct LayerAdjoint {
    rows: [[Ring60; 4]; 4],
}

impl LayerAdjoint {
    fn involute(v: &mut Ring60) {
        v[1..].reverse();
        for x in &mut v[1..] {
            *x = sub60(0, *x);
        }
    }

    pub(crate) fn new(u: &[E4; PM60_D]) -> Self {
        let slots: [Ring60; 4] = core::array::from_fn(|i| {
            let mut s = core::array::from_fn(|j| u[j].0[i]);
            Self::involute(&mut s);
            transform_ring60(&mut s, false);
            s
        });
        // Row i gives limb i of the E4 product. T^4 = ZETA16.
        let rows = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                if j <= i {
                    slots[i - j]
                } else {
                    slots[i + 4 - j].map(|x| mul60(x, ZETA16))
                }
            })
        });
        Self { rows }
    }

    fn apply(&self, a: &[Ring60]) -> [E4; PM60_D] {
        let limbs = self.rows.each_ref().map(|row| {
            let mut v = inner60(a, &row[..a.len()]);
            transform_ring60(&mut v, true);
            Self::involute(&mut v);
            v
        });
        core::array::from_fn(|j| E4(core::array::from_fn(|i| limbs[i][j])))
    }

    /// Contract the rank in slots before taking one adjoint per column.
    pub(crate) fn key_columns(
        &self,
        key: &PcsKey,
        cols: usize,
        eta: &[E4; PCS_RANK],
    ) -> Vec<[E4; PM60_D]> {
        let (slots, stride) = key.slots_for_width(cols);
        (0..cols)
            .into_par_iter()
            .map(|rho| {
                // All 12 products are below 2^120. Reduce once per limb.
                let mut acc = [[0u128; PM60_D]; 4];
                for (k, e) in eta.iter().enumerate() {
                    let a = &slots[k * stride + rho];
                    for (dst, &w) in acc.iter_mut().zip(&e.0) {
                        for (z, &v) in dst.iter_mut().zip(a) {
                            *z += v as u128 * w as u128;
                        }
                    }
                }
                self.apply(&acc.map(|limb| limb.map(red128_p60)))
            })
            .collect()
    }
}

/// A block `(start, weight)` contributes `weight * base[rho]` to ring
/// `start + rho`. A sparse operator is just a list of width-one blocks.
pub(crate) struct LayerOp {
    blocks: Vec<(usize, E4)>,
    base: Vec<[E4; PM60_D]>,
}

impl LayerOp {
    fn sparse(blocks: Vec<(usize, E4)>, b: [E4; PM60_D]) -> Self {
        Self {
            blocks,
            base: vec![b],
        }
    }

    // Coefficient folds commute with summing the rings that share a
    // basis. Contract these witnesses once, before the first challenge.
    fn witnesses(&self, w: &[[i32; PM60_D]], privacy: PrivacyMode) -> Vec<[E4; PM60_D]> {
        (0..self.base.len())
            .into_par_iter()
            .map(|rho| {
                let sum = |blocks: &[(usize, E4)]| {
                    // Each block contributes at most 256 products of an
                    // i32 and a 60-bit limb. Reduce only after summing.
                    let mut out = [[0i128; 4]; PM60_D];
                    for &(start, weight) in blocks {
                        let Some(poly) = w.get(start + rho) else {
                            continue;
                        };
                        if skips_zero_rings(privacy) && *poly == [0; PM60_D] {
                            continue;
                        }
                        for (dst, &v) in out.iter_mut().zip(poly) {
                            for (a, b) in dst.iter_mut().zip(weight.0) {
                                *a += i128::from(v) * i128::from(b);
                            }
                        }
                    }
                    out.map(|s| E4(s.map(signed60)))
                };
                if self.blocks.len() <= 256 {
                    sum(&self.blocks)
                } else {
                    self.blocks.par_chunks(256).map(sum).reduce(
                        || [E4::ZERO; PM60_D],
                        |mut a, b| {
                            for (x, y) in a.iter_mut().zip(b) {
                                *x = x.add(y);
                            }
                            a
                        },
                    )
                }
            })
            .collect()
    }
}

/// Append the inner-key linear operators for one tree level, bounding the
/// final block of a non-top level to the rings that actually exist in `seg_cur`.
pub(crate) fn push_tree_lhs(
    ops: &mut Vec<LayerOp>,
    key: &PcsKey,
    seg_cur: AlignedSeg,
    len_cur: usize,
    r_blk: usize,
    has_next: bool,
    m_cur: usize,
    eq_rb: &[E4],
    eta: &[E4; PCS_RANK],
    adj: &LayerAdjoint,
    g_pow: E4,
) {
    let cols = if has_next { r_blk } else { len_cur };
    let base = adj.key_columns(key, cols, eta);
    let stride = cols.next_power_of_two();
    let tail_cols = if has_next {
        len_cur - (m_cur - 1) * r_blk
    } else {
        cols
    };
    if tail_cols < cols {
        let full: Vec<(usize, E4)> = (0..m_cur - 1)
            .filter_map(|j| {
                let wj = g_pow.mul(eq_rb[j]);
                (wj != E4::ZERO).then_some((seg_cur.offset + j * stride, wj))
            })
            .collect();
        let last = m_cur - 1;
        let w_last = g_pow.mul(eq_rb[last]);
        let tail = (w_last != E4::ZERO).then(|| base[..tail_cols].to_vec());
        if !full.is_empty() {
            ops.push(LayerOp { blocks: full, base });
        }
        if let Some(base) = tail {
            ops.push(LayerOp {
                blocks: vec![(seg_cur.offset + last * stride, w_last)],
                base,
            });
        }
    } else {
        let blocks: Vec<(usize, E4)> = (0..m_cur)
            .filter_map(|j| {
                let wj = g_pow.mul(eq_rb[j]);
                (wj != E4::ZERO).then_some((seg_cur.offset + j * stride, wj))
            })
            .collect();
        ops.push(LayerOp { blocks, base });
    }
}

/// Add `-g_pow * recompose_weights` for a tree check's RHS into `ops` (plane-major `[4*k+d][j]`).
fn push_tree_rhs(
    ops: &mut Vec<LayerOp>,
    seg_next: AlignedSeg,
    m_cur: usize,
    m_pad_cur: usize,
    eq_rb: &[E4],
    eta: &[E4; PCS_RANK],
    u: &[E4; PM60_D],
    g_pow: E4,
) {
    let mut entries = Vec::with_capacity(PCS_RANK * PCS_DIGITS * m_cur);
    for k in 0..PCS_RANK {
        let ek = E4::ZERO.sub(g_pow.mul(eta[k]));
        for d in 0..PCS_DIGITS {
            let scale_d = ek.scale(DIGIT_POWERS[d]);
            let plane_off = seg_next.offset + (4 * k + d) * m_pad_cur;
            for j in 0..m_cur {
                let w = scale_d.mul(eq_rb[j]);
                if w != E4::ZERO {
                    entries.push((plane_off + j, w));
                }
            }
        }
    }
    ops.push(LayerOp::sparse(entries, *u));
}

/// Add `-g_pow * recompose_ulo` for a top-level 32-bit `Power2Round` root's `u_lo` segment (`24` rings).
fn push_tree_ulo(
    ops: &mut Vec<LayerOp>,
    ulo_seg: RootDigits,
    eta: &[E4; PCS_RANK],
    u: &[E4; PM60_D],
    g_pow: E4,
) {
    let mut entries = Vec::with_capacity(PCS_ULO_RINGS);
    for k in 0..PCS_RANK {
        let ek = E4::ZERO.sub(g_pow.mul(eta[k]));
        entries.push((ulo_seg.index(2 * k), ek));
        entries.push((ulo_seg.index(2 * k + 1), ek.scale(W_POWERS[1])));
    }
    ops.push(LayerOp::sparse(entries, *u));
}

/// Only the endpoints at 0 and 2 are transmitted. The verifier recovers
/// the value at 1 from the claim. Check it independently in debug builds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProductGrid {
    pub zero: E4,
    #[cfg(debug_assertions)]
    one: E4,
    pub two: E4,
}

impl ProductGrid {
    pub fn add(self, other: Self) -> Self {
        Self {
            zero: self.zero.add(other.zero),
            #[cfg(debug_assertions)]
            one: self.one.add(other.one),
            two: self.two.add(other.two),
        }
    }

    pub fn message(self, _claim: E4) -> Option<[E4; 2]> {
        #[cfg(debug_assertions)]
        if self.zero.add(self.one) != _claim {
            return None;
        }
        Some([self.zero, self.two])
    }
}

pub(crate) fn sumcheck_grid(pairs: impl Iterator<Item = [[E4; 2]; 2]> + Clone) -> ProductGrid {
    ProductGrid {
        zero: E4::sum_products(pairs.clone().map(|[[a, b], _]| (a, b))),
        #[cfg(debug_assertions)]
        one: E4::sum_products(pairs.clone().map(|[_, [c, d]]| (c, d))),
        two: E4::sum_products(pairs.map(|[[a, b], [c, d]]| (c.add(c).sub(a), d.add(d).sub(b)))),
    }
}

fn product_grid(l: &[E4], w: &[E4]) -> ProductGrid {
    debug_assert_eq!(l.len(), w.len());
    sumcheck_grid(
        l.as_chunks::<2>()
            .0
            .iter()
            .zip(w.as_chunks::<2>().0)
            .map(|(&[a, c], &[b, d])| [[a, b], [c, d]]),
    )
}

fn sumcheck_challenge(
    mask: &mut Option<layers::LinearMask<'_>>,
    tr: &mut Transcript,
    sink: &mut E4Sink,
    claim: &mut E4,
    grid: ProductGrid,
) -> Option<E4> {
    let [zero, two] = grid.message(*claim)?;
    if let Some(mask) = mask {
        return mask.round(tr, sink, b"pcs/sc", claim, zero, two);
    }
    sink.push_e4(zero);
    sink.push_e4(two);
    tr.absorb_e4(&zero);
    tr.absorb_e4(&two);
    let x = tr.draw_e4(b"pcs/sc");
    *claim = e4_sc_next(*claim, zero, two, x);
    Some(x)
}

fn bind_pairs(v: &mut [E4], x: E4) {
    for i in 0..v.len() / 2 {
        let a = v[2 * i];
        v[i] = a.add(x.mul(v[2 * i + 1].sub(a)));
    }
}

pub(crate) const RING_CHUNK: usize = 4096;

/// Split blocks at chunk boundaries in insertion order. Each worker owns
/// its output slice, including all contributions to overlapping rings.
pub(crate) struct RingBlocks {
    len: usize,
    chunks: Vec<Vec<(usize, usize, usize, E4)>>,
}

impl RingBlocks {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            len,
            chunks: vec![Vec::new(); len.div_ceil(RING_CHUNK)],
        }
    }

    pub(crate) fn push(&mut self, start: usize, width: usize, base: usize, weight: E4) {
        if weight == E4::ZERO {
            return;
        }
        let end = start.saturating_add(width).min(self.len);
        let mut i = start;
        while i < end {
            let offset = i % RING_CHUNK;
            let n = (RING_CHUNK - offset).min(end - i);
            self.chunks[i / RING_CHUNK].push((offset, n, base + (i - start), weight));
            i += n;
        }
    }

    pub(crate) fn is_empty(&self, chunk: usize) -> bool {
        self.chunks[chunk].is_empty()
    }

    pub(crate) fn scatter(&self, chunk: usize, base: &[E4], mut add: impl FnMut(usize, E4)) {
        for &(offset, n, first, weight) in &self.chunks[chunk] {
            for (i, &v) in base[first..first + n].iter().enumerate() {
                add(offset + i, weight.mul(v));
            }
        }
    }
}

/// Bind the six coefficient variables, then run the ordinary ring sumcheck.
fn layer_sumcheck(
    mut ops: Vec<LayerOp>,
    w_rings: &[[i32; PM60_D]],
    tr: &mut Transcript,
    sink: &mut E4Sink,
    expected: E4,
    mut mask: Option<layers::LinearMask<'_>>,
    privacy: PrivacyMode,
) -> Option<(Vec<E4>, E4)> {
    let s_pad = w_rings.len().next_power_of_two();
    let mut witnesses: Vec<_> = ops
        .par_iter()
        .map(|op| op.witnesses(w_rings, privacy))
        .collect();
    let mut claim = expected;
    let rounds = 6 + s_pad.ilog2() as usize;
    sink.reserve(2 * rounds + 1);
    let mut r = Vec::with_capacity(rounds);
    for round in 0..6 {
        // Bind the previous challenge and evaluate the next pairs in
        // one pass over each basis and its contracted witness.
        let width = PM60_D >> round;
        let grid = ops
            .par_iter_mut()
            .zip(&mut witnesses)
            .flat_map(|(op, ws)| op.base.par_iter_mut().zip(ws))
            .map(|(l, w)| {
                if let Some(&x) = r.last() {
                    bind_pairs(&mut l[..2 * width], x);
                    bind_pairs(&mut w[..2 * width], x);
                }
                product_grid(&l[..width], &w[..width])
            })
            .reduce(ProductGrid::default, ProductGrid::add);
        r.push(sumcheck_challenge(&mut mask, tr, sink, &mut claim, grid)?);
    }
    drop(witnesses);

    // Only the bases need the last fold. Ring rounds use the original
    // witness evaluated at r, since they mix different bases.
    let mut l_ring = vec![E4::ZERO; s_pad];
    let mut blocks = RingBlocks::new(w_rings.len());
    let mut base = Vec::new();
    for op in ops {
        let first = base.len();
        base.extend(op.base.iter().map(|b| b[0].add(r[5].mul(b[1].sub(b[0])))));
        for (start, weight) in op.blocks {
            blocks.push(start, op.base.len(), first, weight);
        }
    }
    l_ring[..w_rings.len()]
        .par_chunks_mut(RING_CHUNK)
        .enumerate()
        .for_each(|(ci, chunk)| {
            blocks.scatter(ci, &base, |i, v| chunk[i] = chunk[i].add(v));
        });
    drop((blocks, base));
    let eq = eq_e4(&r);
    let mut w_ring = vec![E4::ZERO; s_pad];
    w_ring.par_iter_mut().zip(w_rings).for_each(|(dst, poly)| {
        if skips_zero_rings(privacy) && *poly == [0; PM60_D] {
            return;
        }
        // 64 products of a signed i32 and a 60-bit limb fit in i128.
        let mut acc = [0i128; 4];
        for (&v, e) in poly.iter().zip(&eq) {
            for (a, &b) in acc.iter_mut().zip(&e.0) {
                *a += i128::from(v) * i128::from(b);
            }
        }
        *dst = E4(acc.map(signed60));
    });

    let (r_tail, w_end) = inner_sumcheck(l_ring, w_ring, tr, sink, claim, mask)?;
    r.extend(r_tail);
    Some((r, w_end))
}

/// `c` must be public: its zero coefficients are skipped.
#[inline]
fn negacyclic_mul_i32_i32(c: &[i32; PM60_D], x: &[i32; PM60_D]) -> [i64; PM60_D] {
    let mut out = [0i64; PM60_D];
    for i in 0..PM60_D {
        let ci = i64::from(c[i]);
        if ci == 0 {
            continue;
        }
        for j in 0..PM60_D - i {
            out[i + j] += ci * i64::from(x[j]);
        }
        for j in PM60_D - i..PM60_D {
            out[i + j - PM60_D] -= ci * i64::from(x[j]);
        }
    }
    out
}

// For a pair x[i], x[i+1], output t needs the signed coefficients
// c[t-i], c[t-i-1]. Store both in a single word for each rotation.
#[cfg(target_arch = "x86_64")]
fn fold_pairs(c: &[i32; PM60_D]) -> [i32; 2 * PM60_D] {
    let at = |n: usize| {
        if n & PM60_D == 0 {
            -c[n % PM60_D]
        } else {
            c[n % PM60_D]
        }
    };
    core::array::from_fn(|n| (at(n) & 0xffff) | (at(n.wrapping_sub(1)) << 16))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fold_product(pairs: &[i32; 2 * PM60_D], x: &[i32; PM60_D]) -> [i64; PM60_D] {
    use std::arch::x86_64::*;
    // Each tensor coefficient has magnitude <= 64 * 2 * 2. With
    // signed 16-bit inputs all 64 terms together are bounded by 2^29.
    let mut sums = [_mm256_setzero_si256(); PM60_D / 8];
    for (i, &[a, b]) in x.as_chunks::<2>().0.iter().enumerate() {
        let pair = _mm256_set1_epi32((a & 0xffff) | (b << 16));
        let start = PM60_D - 2 * i;
        for (sum, block) in sums.iter_mut().zip(pairs[start..].chunks_exact(8)) {
            // SAFETY: each complete block contains eight i32 values.
            let c = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(c, pair));
        }
    }
    let mut out = [0i64; PM60_D];
    for (dst, sum) in out.chunks_exact_mut(8).zip(sums) {
        // SAFETY: the vector contains eight signed 32-bit lanes.
        let lanes: [i32; 8] = unsafe { core::mem::transmute(sum) };
        dst.copy_from_slice(&lanes.map(i64::from));
    }
    out
}

// Center the low limb so both halves fit the signed AVX2 multiply.
// The public correction restores the same 2^15 in every input slot.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn full_fold_product(
    pairs: &[i32; 2 * PM60_D],
    correction: &[i64; PM60_D],
    x: &[i32; PM60_D],
) -> [i64; PM60_D] {
    let lo = fold_product(pairs, &x.map(|v| (v & 0xffff) - 32768));
    let hi = fold_product(pairs, &x.map(|v| v >> 16));
    core::array::from_fn(|i| lo[i] + (hi[i] << 16) + correction[i])
}

/// Fold adjacent rings in tiles so each public challenge stays hot.
/// Both layer schedules have challenge coefficients of magnitude at most 256.
fn fold_blocks(
    coins: &[[i32; PM60_D]],
    width: usize,
    len: usize,
    read: &RingReader<'_>,
    privacy: PrivacyMode,
) -> zeroize::Zeroizing<Vec<[i64; PM60_D]>> {
    let sparse = skips_zero_rings(privacy);
    #[cfg(target_arch = "x86_64")]
    let packed = std::is_x86_feature_detected!("avx2").then(|| {
        coins
            .iter()
            .map(|c| {
                let pairs = fold_pairs(c);
                // SAFETY: AVX2 was detected. Negating the product of -32768
                // keeps the input within the signed 16-bit domain.
                let correction = unsafe { fold_product(&pairs, &[-32768; PM60_D]) }.map(|v| -v);
                (pairs, correction)
            })
            .collect::<Vec<_>>()
    });
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let packed: Vec<_> = coins.iter().map(neon::Coin::new).collect();
    let product = |j: usize, x: &[i32; PM60_D]| {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        return packed[j].product(x, sparse);
        #[cfg(target_arch = "x86_64")]
        if let Some(packed) = &packed {
            let (pairs, correction) = &packed[j];
            // SAFETY: packed exists only on AVX2 hosts. Dense mode
            // evaluates both halves for every input, including zero.
            unsafe {
                if sparse && x.iter().all(|&v| i16::try_from(v).is_ok()) {
                    return fold_product(pairs, x);
                }
                return full_fold_product(pairs, correction, x);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        negacyclic_mul_i32_i32(&coins[j], x)
    };
    let mut folded = zeroize::Zeroizing::new(vec![[0i64; PM60_D]; width]);
    folded
        .par_chunks_mut(16)
        .enumerate()
        .for_each(|(tile, out)| {
            for j in 0..coins.len() {
                let start = j * width + tile * 16;
                if start >= len {
                    break;
                }
                for (rho, acc) in out.iter_mut().take(len - start).enumerate() {
                    let x = read(start + rho);
                    if sparse && x == [0; PM60_D] {
                        continue;
                    }
                    #[cfg(test)]
                    ops::add(&ops::PRODUCTS, 1);
                    for (a, v) in acc.iter_mut().zip(product(j, &x)) {
                        *a += v;
                    }
                }
            }
        });
    folded
}

/// Run a degree-2 `E4` inner-product sumcheck for `\sum_{i=0}^{N-1} l[i] * w[i] == target`,
/// pushing `(zero, two)` per round and final `w_end` into `sink`.
/// Returns `(r_point, w_end)`.
#[cfg(test)]
pub fn prove_e4_inner_sumcheck(
    l: Vec<E4>,
    w: Vec<E4>,
    tr: &mut Transcript,
    sink: &mut E4Sink,
    expected: E4,
) -> Option<(Vec<E4>, E4)> {
    inner_sumcheck(l, w, tr, sink, expected, None)
}

fn inner_sumcheck(
    mut l: Vec<E4>,
    mut w: Vec<E4>,
    tr: &mut Transcript,
    sink: &mut E4Sink,
    expected: E4,
    mut mask: Option<layers::LinearMask<'_>>,
) -> Option<(Vec<E4>, E4)> {
    if l.len() != w.len() || !l.len().is_power_of_two() {
        return None;
    }
    let n_vars = l.len().ilog2() as usize;
    let mut claim = expected;
    sink.reserve(2 * n_vars + 1);
    let mut r = Vec::with_capacity(n_vars);
    for _ in 0..n_vars {
        let half = l.len() / 2;
        let grid = if half >= 2048 {
            l.par_chunks(2048)
                .zip(w.par_chunks(2048))
                .map(|(a, b)| product_grid(a, b))
                .reduce(ProductGrid::default, ProductGrid::add)
        } else {
            product_grid(&l, &w)
        };
        let x = sumcheck_challenge(&mut mask, tr, sink, &mut claim, grid)?;
        r.push(x);

        if half >= 4096 {
            // Each worker reads and writes only its own chunk. Once all
            // reads finish, compact the live halves in increasing order.
            const CHUNK: usize = 2048;
            l.par_chunks_mut(CHUNK)
                .chain(w.par_chunks_mut(CHUNK))
                .for_each(|v| bind_pairs(v, x));
            for v in [&mut l, &mut w] {
                for start in (CHUNK..v.len()).step_by(CHUNK) {
                    v.copy_within(start..start + CHUNK / 2, start / 2);
                }
            }
        } else {
            bind_pairs(&mut l, x);
            bind_pairs(&mut w, x);
        }
        l.truncate(half);
        w.truncate(half);
    }
    if l[0].mul(w[0]) != claim {
        return None;
    }
    if mask.is_some() {
        return Some((r, l[0]));
    }
    sink.push_e4(w[0]);
    tr.absorb_e4(&w[0]);
    Some((r, w[0]))
}

// At most 2048 products of a signed i32 and a 60-bit limb fit
// in i128. Reduce once per output limb, including for ragged blocks.
#[cfg(test)]
fn block_partial(
    weights: &[E4],
    rings: impl Iterator<Item = [i32; PM60_D]>,
    privacy: PrivacyMode,
) -> [E4; PM60_D] {
    let mut sums = [[0i128; 4]; PM60_D];
    for (e, poly) in weights.iter().zip(rings) {
        if skips_zero_rings(privacy) && poly == [0; PM60_D] {
            continue;
        }
        #[cfg(test)]
        ops::add(&ops::PARTIALS, 1);
        for (acc, v) in sums.iter_mut().zip(poly) {
            for i in 0..4 {
                acc[i] += i128::from(v) * i128::from(e.0[i]);
            }
        }
    }
    sums.map(|acc| E4(acc.map(signed60)))
}

#[cfg(test)]
enum NextLayer {
    Tree(PcsTree),
    Columns {
        data: Vec<[i32; PM60_D]>,
        low: Vec<Vec<[i32; PM60_D]>>,
    },
}

/// Bind the column images before the sumcheck fixes the query. The low
/// digits remain private and will be folded with the same coins as W.
#[cfg(test)]
fn short_columns(
    key: &PcsKey,
    data: &[[i32; PM60_D]],
    tr: &mut Transcript,
    roots: &mut Vec<Ring60>,
    privacy: PrivacyMode,
) -> Vec<Vec<[i32; PM60_D]>> {
    let start = roots.len();
    let mut low = Vec::new();
    for chunk in data.chunks(SHORT_WIDTH) {
        let column = PcsTree::commit_with(key, chunk.to_vec(), privacy);
        roots.extend_from_slice(&column.root);
        low.push(column.root_lo);
    }
    tr.absorb_rings(b"pcs/short-columns", &roots[start..]);
    low
}

#[cfg(test)]
fn open_short_columns(
    tr: &mut Transcript,
    roots: &[Ring60],
    sink: &mut E4Sink,
    data: &[[i32; PM60_D]],
    low: &[Vec<[i32; PM60_D]>],
    point: &[E4],
    value: E4,
    privacy: PrivacyMode,
) -> Option<LayerOpening> {
    let eq = eq_e4(&point[6..6 + SHORT_WIDTH.ilog2() as usize]);
    let partials: Vec<_> = data
        .chunks(SHORT_WIDTH)
        .map(|chunk| block_partial(&eq, chunk.iter().copied(), privacy))
        .collect();
    for v in partials.iter().flatten() {
        sink.push_e4(*v);
        tr.absorb_e4(v);
    }
    let (coins, root, next, val) = short_claim(tr, roots, &partials, point, value)?;
    // At most 8 * 64 * 2 * 16384 = 2^24 per coefficient. The terminal
    // sampler separately checks the exact norm including salt and errors.
    let mut fold = vec![[0i32; PM60_D]; SHORT_WIDTH + PCS_ULO_RINGS];
    for ((chunk, lo), c) in data.chunks(SHORT_WIDTH).zip(low).zip(coins.c_lo) {
        let c = c.map(i32::from);
        let (w, digits) = fold.split_at_mut(SHORT_WIDTH);
        for (dst, x) in w.iter_mut().zip(chunk).chain(digits.iter_mut().zip(lo)) {
            if x.iter().any(|v| v.unsigned_abs() > 1 << 14) {
                return None;
            }
            if skips_zero_rings(privacy) && *x == [0; PM60_D] {
                continue;
            }
            let term = negacyclic_mul_i32_i32(&c, x);
            for (d, t) in dst.iter_mut().zip(term) {
                *d += t as i32;
            }
        }
    }
    let digits = fold.split_off(SHORT_WIDTH);
    Some((fold, root, digits, next, val))
}

/// Witness, high root indices, low root digits, point and evaluation.
pub type LayerOpening = (
    Vec<[i32; PM60_D]>,
    [Ring60; PCS_RANK],
    Vec<[i32; PM60_D]>,
    Vec<E4>,
    E4,
);

/// Fold a committed `PcsTree` from `s_0` rings down to a leaf `W_leaf` (`<= PCS_LEAF_MAX` rings),
/// emitting intermediate 32-bit `Power2Round` roots into `roots_out` and `E4` messages into `sink`.
/// Returns `(W_leaf_rings, u_leaf_hi, u_leaf_lo, r_leaf, val_leaf)`.
/// Uses the default zero-skipping policy.
#[cfg(test)]
pub fn prove_layers(
    key: &PcsKey,
    tr: &mut Transcript,
    roots_out: &mut Vec<Ring60>,
    sink: &mut E4Sink,
    tree: PcsTree,
    r_cur: Vec<E4>,
    val_cur: E4,
) -> Option<LayerOpening> {
    prove_layers_with_privacy(
        key,
        tr,
        roots_out,
        sink,
        tree,
        r_cur,
        val_cur,
        PrivacyMode::default(),
    )
}

/// Open a tree with the same local privacy policy used to commit it.
#[cfg(test)]
pub fn prove_layers_with_privacy(
    key: &PcsKey,
    tr: &mut Transcript,
    roots_out: &mut Vec<Ring60>,
    sink: &mut E4Sink,
    tree: PcsTree,
    r_cur: Vec<E4>,
    val_cur: E4,
    privacy: PrivacyMode,
) -> Option<LayerOpening> {
    prove_layers_from(
        key, tr, roots_out, sink, tree, r_cur, val_cur, None, false, privacy,
    )
}

/// The transcript and the opening are the same in both modes. Under
/// `ZkConstantTime` no committed ring is compared with zero, so every
/// partial evaluation, fold product and level commitment is computed.
#[cfg(test)]
pub(crate) fn prove_layers_from(
    key: &PcsKey,
    tr: &mut Transcript,
    roots_out: &mut Vec<Ring60>,
    sink: &mut E4Sink,
    mut tree: PcsTree,
    mut r_cur: Vec<E4>,
    mut val_cur: E4,
    mut bottom: Option<(usize, &RingReader<'_>)>,
    short: bool,
    privacy: PrivacyMode,
) -> Option<LayerOpening> {
    loop {
        let source = bottom.take();
        let s_cur = source.map_or(tree.levels.first()?.len(), |(len, _)| len);
        if s_cur == 0
            || tree.root_lo.len() != PCS_ULO_RINGS
            || r_cur.len() != 6 + s_cur.checked_next_power_of_two()?.ilog2() as usize
        {
            return None;
        }
        let read = |idx: usize| match source {
            Some((_, get)) => get(idx),
            None => tree.levels[0][idx],
        };
        if s_cur <= PCS_LEAF_MAX {
            if tree.levels.len() != 1 {
                return None;
            }
            let leaf = match source {
                Some((_, get)) => (0..s_cur).map(get).collect(),
                None => tree.levels.swap_remove(0),
            };
            return Some((leaf, tree.root, tree.root_lo, r_cur, val_cur));
        }
        let lay = AlignedLayerLayout::new(s_cur);
        let log_r = lay.r_blk.ilog2() as usize;
        let log_m = lay.m_pad.ilog2() as usize;
        if r_cur.len() != 6 + log_r + log_m || tree.levels.len() != lay.t_segs.len() + 1 {
            return None;
        }
        let r_coeff: [E4; 6] = r_cur[..6].try_into().ok()?;
        let r_row = &r_cur[6..6 + log_r];
        let r_col = &r_cur[6 + log_r..];
        let eq_row = eq_e4(r_row);

        // 1. Compute per-block partial evals `Z_j[k] = sum_rho eq(r_row, rho) * W[j, rho][k]` in `E4`.
        let z_vals: Vec<[E4; PM60_D]> = (0..lay.m)
            .into_par_iter()
            .map(|j| {
                let start = j * lay.r_blk;
                let end = (start + lay.r_blk).min(s_cur);
                block_partial(&eq_row, (start..end).map(read), privacy)
            })
            .collect();

        // Commit or emit `Z`.
        let z_tree = if lay.explicit_z {
            for zj in &z_vals {
                for &v in zj {
                    sink.push_e4(v);
                    tr.absorb_e4(&v);
                }
            }
            None
        } else {
            let mut z_rings = vec![[0i32; PM60_D]; PCS_Z_RINGS * lay.m_pad];
            for (j, zj) in z_vals.iter().enumerate() {
                for k in 0..PM60_D {
                    for comp in 0..4 {
                        let ds = decomp_u60(zj[k].0[comp]);
                        for d in 0..PCS_DIGITS {
                            z_rings[(4 * comp + d) * lay.m_pad + j][k] = ds[d];
                        }
                    }
                }
            }
            let zt = PcsTree::commit_with(key, z_rings, privacy);
            roots_out.extend_from_slice(&zt.root);
            tr.absorb_rings(b"pcs/u-z", &zt.root);
            Some(zt)
        };

        // 2. Draw rank-1 tensor fold challenges `c` and fold `w_folded[rho] = sum_j c_j * W[j, rho]`.
        let challenges = TensorChallenges::draw(tr, lay.m);
        let c_polys: Vec<_> = (0..lay.m)
            .map(|j| spliff_verify::pcs::challenge_i32_at(&challenges, j))
            .collect();
        let w_folded = fold_blocks(&c_polys, lay.r_blk, s_cur, &read, privacy);

        // Build `W_next` (aligned segments: `w`, `T_levels = tree.levels[1..]`, `Z_levels`).
        let mut w_next = vec![[0i32; PM60_D]; lay.total_rings];
        match lay.w_digits {
            1 => {
                for (rho, poly) in w_folded.iter().enumerate() {
                    for k in 0..PM60_D {
                        w_next[lay.w_seg.offset + rho][k] = i32::try_from(poly[k]).ok()?;
                    }
                }
            }
            2 => {
                for (rho, poly) in w_folded.iter().enumerate() {
                    for k in 0..PM60_D {
                        let [d0, d1] = decomp_i64_two(poly[k])?;
                        w_next[lay.w_seg.offset + rho][k] = d0;
                        w_next[lay.w_seg.offset + lay.r_blk + rho][k] = d1;
                    }
                }
            }
            _ => {
                for (rho, poly) in w_folded.iter().enumerate() {
                    for k in 0..PM60_D {
                        let [d0, d1, d2] = decomp_i64_three(poly[k])?;
                        w_next[lay.w_seg.offset + rho][k] = d0;
                        w_next[lay.w_seg.offset + lay.r_blk + rho][k] = d1;
                        w_next[lay.w_seg.offset + 2 * lay.r_blk + rho][k] = d2;
                    }
                }
            }
        }
        for (d, &(seg, len, _, _)) in lay.t_segs.iter().enumerate() {
            if tree.levels[1 + d].len() != len {
                return None;
            }
            w_next[seg.offset..seg.offset + len].copy_from_slice(&tree.levels[1 + d]);
        }
        if let Some(zt) = &z_tree {
            if zt.levels.len() != lay.z_segs.len() {
                return None;
            }
            for (d, &(seg, len, _, _)) in lay.z_segs.iter().enumerate() {
                if zt.levels[d].len() != len {
                    return None;
                }
                w_next[seg.offset..seg.offset + len].copy_from_slice(&zt.levels[d]);
            }
            for (i, &ring) in zt.root_lo.iter().enumerate() {
                w_next[lay.z_ulo_seg?.index(i)] = ring;
            }
        }
        for (i, &ring) in tree.root_lo.iter().enumerate() {
            w_next[lay.t_ulo_seg.index(i)] = ring;
        }

        // In the last round the column commitments replace the tree.
        // Bind all of them before any sumcheck challenge.
        let start = roots_out.len();
        let next = if short && lay.total_rings <= SHORT_MAX {
            let low = short_columns(key, &w_next, tr, roots_out, privacy);
            NextLayer::Columns { data: w_next, low }
        } else {
            let next = PcsTree::commit_with(key, w_next, privacy);
            roots_out.extend_from_slice(&next.root);
            tr.absorb_rings(b"pcs/u-next", &next.root);
            NextLayer::Tree(next)
        };

        // 3. Draw batching challenges and tree-check parameters (exact same order as verifier!).
        let r_fold_coeff: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"pcs/fold-coeff"));
        let eta_cm: [E4; PCS_RANK] = core::array::from_fn(|_| tr.draw_e4(b"pcs/eta-cm"));
        let gamma = tr.draw_e4(b"pcs/eq-batch");
        let u_fold: [E4; PM60_D] = eq_e4(&r_fold_coeff).try_into().unwrap();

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

        let adj = LayerAdjoint::new(&u_fold);
        let mut ops: Vec<LayerOp> = Vec::new();
        let mut target = E4::ZERO;
        let mut g_pow = E4::ONE;

        // Eq 0 (Eq-Commit):
        {
            let w_blocks = (0..lay.w_digits)
                .map(|d| (lay.w_seg.offset + d * lay.r_blk, g_pow.scale(W_POWERS[d])))
                .collect();
            ops.push(LayerOp {
                blocks: w_blocks,
                base: adj.key_columns(key, lay.r_blk, &eta_cm),
            });
            let t0_seg = lay.t_segs[0].0;
            let c_adj_u: Vec<_> = c_polys
                .par_iter()
                .map(|cp| adj.apply(&[ring_to_slots(cp)]))
                .collect();
            // Both T and Z use the same challenge adjoints.
            let mut challenge_blocks = Vec::with_capacity(PCS_GAMMA + PCS_Z_RINGS);
            for k in 0..PCS_RANK {
                let ek = E4::ZERO.sub(g_pow.mul(eta_cm[k]));
                for d in 0..PCS_DIGITS {
                    challenge_blocks.push((
                        t0_seg.offset + (4 * k + d) * lay.m_pad,
                        ek.scale(DIGIT_POWERS[d]),
                    ));
                }
            }
            let sum_eta_cm = eta_cm.iter().fold(E4::ZERO, |a, &b| a.add(b));
            let c_sum = spliff_verify::pcs::sum_challenges(&challenges, lay.m);
            let off_commit = negacyclic_bilinear(&c_sum, &[E4::ONE; PM60_D], &u_fold)
                .mul(sum_eta_cm)
                .scale(DIGIT_OFFSET);
            target = target.add(g_pow.mul(off_commit));
            g_pow = g_pow.mul(gamma);

            // Eq 1 (Eq-Fold):
            let mut eq1_w = Vec::with_capacity(lay.w_digits * lay.r_blk);
            for d in 0..lay.w_digits {
                let sd = g_pow.scale(W_POWERS[d]);
                for rho in 0..lay.r_blk {
                    eq1_w.push((lay.w_seg.offset + d * lay.r_blk + rho, sd.mul(eq_row[rho])));
                }
            }
            ops.push(LayerOp::sparse(eq1_w, u_fold));
            if lay.explicit_z {
                let mut rhs_fold = E4::ZERO;
                for j in 0..lay.m {
                    rhs_fold = rhs_fold.add(spliff_verify::pcs::e4_dot(&c_adj_u[j], &z_vals[j]));
                }
                target = target.add(g_pow.mul(rhs_fold));
                g_pow = g_pow.mul(gamma);
            } else {
                let z0_seg = lay.z_segs[0].0;
                for comp in 0..4 {
                    let mut basis = [0u64; 4];
                    basis[comp] = 1;
                    let eb = E4::ZERO.sub(g_pow.mul(E4(basis)));
                    for d in 0..PCS_DIGITS {
                        challenge_blocks.push((
                            z0_seg.offset + (4 * comp + d) * lay.m_pad,
                            eb.scale(DIGIT_POWERS[d]),
                        ));
                    }
                }
                let off_e4 = E4([DIGIT_OFFSET; 4]);
                let off_fold = negacyclic_bilinear(&c_sum, &[off_e4; PM60_D], &u_fold);
                target = target.add(g_pow.mul(off_fold));
                g_pow = g_pow.mul(gamma);

                // Eq 2 (Eq-Eval):
                let eq_col = eq_e4(r_col);
                let eq_rc_in: [E4; PM60_D] = eq_e4(&r_coeff).try_into().unwrap();
                let mut z0_eval_entries = Vec::with_capacity(4 * PCS_DIGITS * lay.m);
                for comp in 0..4 {
                    let mut basis = [0u64; 4];
                    basis[comp] = 1;
                    let eb = g_pow.mul(E4(basis));
                    for d in 0..PCS_DIGITS {
                        let sd = eb.scale(DIGIT_POWERS[d]);
                        let plane_off = z0_seg.offset + (4 * comp + d) * lay.m_pad;
                        for j in 0..lay.m {
                            z0_eval_entries.push((plane_off + j, sd.mul(eq_col[j])));
                        }
                    }
                }
                ops.push(LayerOp::sparse(z0_eval_entries, eq_rc_in));
                let sum_eq_col = eq_col[..lay.m].iter().fold(E4::ZERO, |a, &b| a.add(b));
                let sum_eq_coeff = eq_rc_in.iter().fold(E4::ZERO, |a, &b| a.add(b));
                let rhs_eval = val_cur.sub(sum_eq_col.mul(sum_eq_coeff).mul(off_e4));
                target = target.add(g_pow.mul(rhs_eval));
                g_pow = g_pow.mul(gamma);
            }
            ops.push(LayerOp {
                blocks: challenge_blocks,
                base: c_adj_u,
            });
        }

        // Eq 3..: T-tree and Z-tree checks.
        for (d, tp) in t_params.iter().enumerate() {
            let (seg_cur, len, rb, mp) = lay.t_segs[d];
            let seg_next = lay.t_segs.get(d + 1).map(|x| x.0);
            let eq_rb = eq_e4(&tp.r_b);
            let start_op = ops.len();
            push_tree_lhs(
                &mut ops,
                key,
                seg_cur,
                len,
                rb,
                seg_next.is_some(),
                tp.m_cur,
                &eq_rb,
                &tp.eta,
                &adj,
                g_pow,
            );
            if lay.t_ulo_seg.stride > 1 {
                // The tree committed zeros in this lane. Its low digits
                // enter only through the two root equations below.
                debug_assert!(seg_next.is_none());
                lay.clear_root_lane(&mut ops[start_op].base, [E4::ZERO; PM60_D]);
            }
            if let Some(sn) = seg_next {
                push_tree_rhs(&mut ops, sn, tp.m_cur, mp, &eq_rb, &tp.eta, &tp.u, g_pow);
                target = target.add(g_pow.mul(tp.rhs_const(None)));
            } else {
                push_tree_ulo(&mut ops, lay.t_ulo_seg, &tp.eta, &tp.u, g_pow);
                target = target.add(g_pow.mul(tp.rhs_const(Some(&tree.root))));
            }
            g_pow = g_pow.mul(gamma);
        }
        if let Some(zt) = &z_tree {
            let z_ulo = lay.z_ulo_seg.unwrap();
            for (d, zp) in z_params.iter().enumerate() {
                let (seg_cur, len, rb, mp) = lay.z_segs[d];
                let seg_next = lay.z_segs.get(d + 1).map(|x| x.0);
                let eq_rb = eq_e4(&zp.r_b);
                push_tree_lhs(
                    &mut ops,
                    key,
                    seg_cur,
                    len,
                    rb,
                    seg_next.is_some(),
                    zp.m_cur,
                    &eq_rb,
                    &zp.eta,
                    &adj,
                    g_pow,
                );
                if let Some(sn) = seg_next {
                    push_tree_rhs(&mut ops, sn, zp.m_cur, mp, &eq_rb, &zp.eta, &zp.u, g_pow);
                    target = target.add(g_pow.mul(zp.rhs_const(None)));
                } else {
                    push_tree_ulo(&mut ops, z_ulo, &zp.eta, &zp.u, g_pow);
                    target = target.add(g_pow.mul(zp.rhs_const(Some(&zt.root))));
                }
                g_pow = g_pow.mul(gamma);
            }
        }

        tree = match next {
            NextLayer::Tree(next) => next,
            NextLayer::Columns { data, low } => {
                let (point, value) = layer_sumcheck(ops, &data, tr, sink, target, None, privacy)?;
                return open_short_columns(
                    tr,
                    &roots_out[start..],
                    sink,
                    &data,
                    &low,
                    &point,
                    value,
                    privacy,
                );
            }
        };
        let (r_next, val_next) =
            layer_sumcheck(ops, &tree.levels[0], tr, sink, target, None, privacy)?;
        r_cur = r_next;
        val_cur = val_next;
    }
}

/// Evaluate `<eq(r_pt), data>` in `E4` (where `data` has `s` rings, `r_pt` has `6 + log2(s.next_power_of_two())` vars).
pub fn eval_rings_e4(data: &[[i32; PM60_D]], r_pt: &[E4]) -> E4 {
    let eq_c = eq_e4(&r_pt[..6]);
    let eq_r = eq_e4(&r_pt[6..]);
    data.par_iter()
        .enumerate()
        .map(|(i, poly)| {
            let mut inner = E4::ZERO;
            for c in 0..PM60_D {
                inner = inner.add(eq_c[c].scale(signed60(i128::from(poly[c]))));
            }
            eq_r[i].mul(inner)
        })
        .reduce(|| E4::ZERO, E4::add)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_verify::pcs::{verify_layers, E4Cursor};

    fn schoolbook_adjoint(a: &Ring60, u: &[E4; PM60_D]) -> [E4; PM60_D] {
        core::array::from_fn(|j| {
            let mut sum = E4::ZERO;
            for (i, &v) in a.iter().enumerate() {
                if i + j < PM60_D {
                    sum = sum.add(u[i + j].scale(v));
                } else {
                    sum = sum.sub(u[i + j - PM60_D].scale(v));
                }
            }
            sum
        })
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn indexed_spectra_match_dense_levels() {
        let ids = [0usize, 1, 0, 0, 2];
        let rows: Vec<crate::stage1::BlockSpectrum> = (0..3)
            .map(|i| {
                core::array::from_fn(|r| {
                    core::array::from_fn(|c| ((i + 7) * (13 * r + c + 1)) as u64)
                })
            })
            .collect();
        for stride in [5, 8] {
            let mut expected = vec![[0; PM60_D]; PCS_GAMMA * stride];
            for (j, &i) in ids.iter().enumerate() {
                let image = rows[i].map(PcsKey::finish_frequency_dot);
                put_image(&mut expected, stride, j, &image);
            }
            assert_eq!(spectrum_level(rows.clone(), Some(&ids), stride), expected);
            let dense = ids.iter().map(|&i| rows[i]).collect();
            assert_eq!(spectrum_level(dense, None, stride), expected);
        }
    }

    #[test]
    fn tree_lhs_matches_schoolbook_adjoint() {
        let mut tr = Transcript::new(&[3; 32], &[17; 32]);
        let key = PcsKey::expand(&tr.squeeze_digest(b"key"));
        for cols in [13, PCS_BLOCK] {
            let seg = spliff_verify::pcs::pack_aligned(&[cols]).0[0];
            let eta = core::array::from_fn(|_| tr.draw_e4(b"eta"));
            let u = core::array::from_fn(|_| tr.draw_e4(b"u"));
            let adj = LayerAdjoint::new(&u);
            let mut ops = Vec::new();
            push_tree_lhs(
                &mut ops,
                &key,
                seg,
                cols,
                cols,
                false,
                1,
                &[E4::ONE],
                &eta,
                &adj,
                E4::ONE,
            );
            let lhs = ops.pop().unwrap();
            let sample = (0..6).map(|_| tr.draw_u64_p60(b"rho") as usize % cols);
            for rho in [0, cols - 1].into_iter().chain(sample) {
                let mut expected = [E4::ZERO; PM60_D];
                for (k, e) in eta.iter().enumerate() {
                    let slots = key.inner[k * PCS_BLOCK + rho];
                    let mut a = slots;
                    transform_ring60(&mut a, true);
                    let prod = schoolbook_adjoint(&a, &u);
                    if k == 0 {
                        assert_eq!(adj.apply(&[slots]), prod);
                    }
                    for (dst, y) in expected.iter_mut().zip(prod) {
                        *dst = dst.add(e.mul(y));
                    }
                }
                assert_eq!(lhs.base[rho], expected, "column {rho}");
            }
        }
    }

    #[test]
    fn malformed_inner_products_do_not_advance_the_transcript() {
        let mut tr = Transcript::new(&[1; 32], &[2; 32]);
        let mut expected = tr.clone();
        let mut sink = E4Sink::default();
        for (n, m) in [(0, 0), (1, 0), (2, 4), (3, 3)] {
            assert!(prove_e4_inner_sumcheck(
                vec![E4::ZERO; n],
                vec![E4::ZERO; m],
                &mut tr,
                &mut sink,
                E4::ZERO,
            )
            .is_none());
        }
        assert!(sink.finish().is_empty());
        assert_eq!(tr.squeeze_digest(b"end"), expected.squeeze_digest(b"end"));
    }

    #[test]
    fn product_grid_matches_direct_evaluation() {
        let mut tr = Transcript::new(&[29; 32], &[13; 32]);
        let mut values = || (0..258).map(|_| tr.draw_e4(b"pair")).collect::<Vec<_>>();
        let (l, w) = (values(), values());
        let eval = |x: E4| {
            let at = |v: &[E4]| v[0].add(x.mul(v[1].sub(v[0])));
            l.chunks_exact(2)
                .zip(w.chunks_exact(2))
                .fold(E4::ZERO, |sum, (a, b)| sum.add(at(a).mul(at(b))))
        };
        let grid = product_grid(&l, &w);
        let claim = eval(E4::ZERO).add(eval(E4::ONE));
        assert_eq!(
            grid.message(claim),
            Some([eval(E4::ZERO), eval(E4::from_scalar(2))])
        );
        #[cfg(debug_assertions)]
        assert!(grid.message(claim.add(E4::ONE)).is_none());
    }

    #[test]
    fn layer_sumcheck_matches_dense_transcript() {
        let mut tr = Transcript::new(&[7; 32], &[33; 32]);
        let n = RING_CHUNK + 9;
        let data: Vec<_> = (0..n)
            .map(|i| core::array::from_fn(|j| ((37 * i + 11 * j) % 257) as i32 - 128))
            .collect();
        // Overlapping blocks, a short final block, repeated sparse entries and padding.
        let ops = vec![
            LayerOp {
                blocks: [1, 9, RING_CHUNK - 8, RING_CHUNK - 3, n - 1]
                    .map(|i| (i, tr.draw_e4(b"weight")))
                    .to_vec(),
                base: (0..17)
                    .map(|_| core::array::from_fn(|_| tr.draw_e4(b"base")))
                    .collect(),
            },
            LayerOp::sparse(
                (0..n + 5).map(|i| (i % n, tr.draw_e4(b"sparse"))).collect(),
                core::array::from_fn(|_| tr.draw_e4(b"b")),
            ),
        ];
        let mut l = vec![E4::ZERO; n.next_power_of_two() * PM60_D];
        let mut w = vec![E4::ZERO; l.len()];
        for (i, row) in data.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                w[i * PM60_D + j] = E4::from_scalar(signed60(i128::from(v)));
            }
        }
        for op in &ops {
            for &(start, weight) in &op.blocks {
                for (rho, b) in op.base.iter().take(n - start).enumerate() {
                    for (j, &x) in b.iter().enumerate() {
                        let dst = &mut l[(start + rho) * PM60_D + j];
                        *dst = dst.add(weight.mul(x));
                    }
                }
            }
        }
        let claim = spliff_verify::pcs::e4_dot(&l, &w);
        let mut dense_tr = tr.clone();
        let (mut dense_sink, mut sink) = (E4Sink::default(), E4Sink::default());
        let expected =
            prove_e4_inner_sumcheck(l, w, &mut dense_tr, &mut dense_sink, claim).unwrap();
        let got = layer_sumcheck(
            ops,
            &data,
            &mut tr,
            &mut sink,
            claim,
            None,
            PrivacyMode::default(),
        )
        .unwrap();
        assert_eq!(got, expected);
        assert_eq!(sink.finish(), dense_sink.finish());
        assert_eq!(tr.squeeze_digest(b"end"), dense_tr.squeeze_digest(b"end"));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_fold_matches_schoolbook() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut tr = Transcript::new(&[13; 32], &[54; 32]);
        for m in [1, 2, 17, 129] {
            let coins = TensorChallenges::draw(&mut tr, m);
            for j in 0..m {
                let c = spliff_verify::pcs::challenge_i32_at(&coins, j);
                let x = core::array::from_fn(|i| match i {
                    0 => -32768,
                    63 => 32767,
                    _ => i32::from(tr.draw_u64_p60(b"x") as i16),
                });
                // SAFETY: AVX2 checked above.
                let got = unsafe { fold_product(&fold_pairs(&c), &x) };
                assert_eq!(got, negacyclic_mul_i32_i32(&c, &x));
                let wide = core::array::from_fn(|i| match i {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    _ => tr.draw_u64_p60(b"wide") as i32,
                });
                let exact = negacyclic_mul_i32_i32(&c, &wide);
                for mode in [
                    PrivacyMode::ZkConstantTime,
                    PrivacyMode::ZkStructuralZeroSkip,
                ] {
                    let folded = fold_blocks(&[c], 1, 1, &|_| wide, mode);
                    assert_eq!(folded[0], exact);
                }
            }
        }
    }

    #[test]
    fn small_single_column_leaf_opening() {
        use spliff_core::{wire::TableFoldSummary, SpliffProof, TerminalProfile};
        use spliff_verify::{folded::build_leaf_terminal_rows, terminal};
        let digest = [19; 32];
        let pcs = PcsKey::expand(&digest);
        let key = terminal::TerminalKey::from(terminal::expand(&digest, 192));
        for n in [64usize, 96] {
            let data = (0..n)
                .map(|i| core::array::from_fn(|k| (64 * i + k) as i32 - 1000))
                .collect();
            let tree = PcsTree::commit(&pcs, data);
            let full = pcs.commit_block_coeff_dense(
                &tree.levels[0].iter().map(ring_to_slots).collect::<Vec<_>>(),
            );
            let low = full.map(|row| row.map(|v| (v & 255) as i32 - 128));
            let root = full.map(|row| row.map(|v| add60(v & !255, 128)));
            let mut rng = crate::entropy().unwrap();
            let profile = TerminalProfile::ZeroAbortZk;
            let mut x: Vec<_> = tree.levels[0]
                .iter()
                .chain(&low)
                .flatten()
                .copied()
                .map(i64::from)
                .collect();
            let cm = crate::terminal::commit(&key, &mut x, profile, 0, &mut rng).unwrap();
            let mut proof = SpliffProof {
                vk_digest: digest,
                statement_digest: [23; 32],
                columns: 3,
                profile,
                tables: vec![TableFoldSummary {
                    table_idx: 0,
                    active_rows: 1,
                    num_panels: 1,
                    pack_rows: 1,
                    stage1_digest: [0; 32],
                }],
                root_commitment: cm.root,
                sumcheck_rounds: vec![],
                cascade_commitments: [8, 40]
                    .into_iter()
                    .flat_map(|shift| full.map(|row| row.map(|v| (v >> shift) & 0xffff_ffff)))
                    .collect(),
                linear_tie_rings: [[0; PM60_D]; spliff_core::wire::TIES],
                schnorr_digest: [0; 32],
                rice_response: vec![],
            };
            let mut tr = terminal::begin(&proof);
            let r = (0..6 + n.next_power_of_two().ilog2())
                .map(|_| tr.draw_e4(b"point"))
                .collect::<Vec<_>>();
            let value = eval_rings_e4(&tree.levels[0], &r);
            let weights = eq_e4(&r)
                .chunks_exact(PM60_D)
                .take(n)
                .map(|c| c.try_into().unwrap())
                .collect();
            let leaf = spliff_verify::pcs::layers::Leaf {
                weights,
                root,
                value,
            };
            let (rows, rhs) = build_leaf_terminal_rows(&pcs, &proof, &mut tr, &leaf).unwrap();
            assert_eq!(x.len(), (rows[0].len() + profile.rank()) * PM60_D);
            crate::terminal::open(&key, &mut proof, tr.clone(), &rows, rhs, &x, cm.exact, rng)
                .unwrap();
            let mut decoded = SpliffProof::from_bytes(&proof.to_bytes()).unwrap();
            terminal::verify(&key, &decoded, tr.clone(), &rows, rhs).unwrap();
            decoded.rice_response[42] ^= 1;
            assert!(terminal::verify(&key, &decoded, tr, &rows, rhs).is_none());
        }
    }

    #[test]
    fn short_columns_recompose_exactly() {
        use spliff_verify::pcs::PCS_ULO_OFFSET;
        let key = PcsKey::universal();
        let mut rng = blake3::Hasher::new_keyed(&[42; 32]).finalize_xof();
        for n in [129, 384, 472, 504, 920, SHORT_MAX] {
            let mut tr = Transcript::new(&[1; 32], &[2; 32]);
            let mut roots = Vec::new();
            let data: Vec<_> = (0..n)
                .map(|_| {
                    core::array::from_fn(|_| {
                        let mut b = [0; 2];
                        rng.fill(&mut b);
                        i32::from(u16::from_le_bytes(b) >> 1) - 16384
                    })
                })
                .collect();
            let mode = PrivacyMode::ZkConstantTime;
            let low = short_columns(key, &data, &mut tr, &mut roots, mode);
            let point: Vec<_> = (0..6 + n.next_power_of_two().ilog2())
                .map(|_| tr.draw_e4(b"point"))
                .collect();
            let value = eval_rings_e4(&data, &point);
            let mut sink = E4Sink::default();
            let (w, hi, lo, r, v) =
                open_short_columns(&mut tr, &roots, &mut sink, &data, &low, &point, value, mode)
                    .unwrap();
            assert_eq!(eval_rings_e4(&w, &r), v);
            let image = key.commit_block_coeff(&w.iter().map(ring_to_slots).collect::<Vec<_>>());
            for k in 0..PCS_RANK {
                for i in 0..PM60_D {
                    let lower = i128::from(lo[2 * k][i]) + (i128::from(lo[2 * k + 1][i]) << 15);
                    let high = (i128::from(hi[k][i]) << PCS_ULO_BITS) + i128::from(PCS_ULO_OFFSET);
                    assert_eq!(image[k][i], signed60(high + lower));
                }
            }
            let coefficients = w.iter().chain(&lo).flatten();
            let max = coefficients
                .clone()
                .map(|x| x.unsigned_abs())
                .max()
                .unwrap();
            let sq: u128 = coefficients.map(|&x| i128::from(x).pow(2) as u128).sum();
            assert!(max <= (1 << 21) * n.div_ceil(SHORT_WIDTH) as u32);
            // Tightest normalized SHUTTLE profile, before adding the
            // independent bank. respond checks the full secret again.
            assert!(sq * 42 * 42 <= (25u128 << 58));
        }
    }

    #[test]
    fn pcs_recursive_commit_open_verify_roundtrip() {
        let key = PcsKey::expand(&[42u8; 32]);
        for s_rings in [
            64usize, 96, 97, 128, 450, 480, 481, 512, 513, 1024, 1025, 1200, 1281, 1536, 1537,
            1592, 1792, 1793, 2048, 2049, 3500, 34817,
        ] {
            let data: Vec<[i32; PM60_D]> = (0..s_rings)
                .map(|r| core::array::from_fn(|c| (((r * 37 + c * 13) % 32767) as i32) - 16384))
                .collect();
            let tree = PcsTree::commit(&key, data);
            let root = tree.root;
            let n_vars = 6 + s_rings.next_power_of_two().ilog2() as usize;
            let mut tr_p = Transcript::new(&[1u8; 32], &[42u8; 32]);
            tr_p.absorb_rings(b"root0", &root);
            let r0: Vec<E4> = (0..n_vars).map(|_| tr_p.draw_e4(b"q")).collect();
            let v0 = eval_rings_e4(&tree.levels[0], &r0);
            tr_p.absorb_e4(&v0);

            let mut roots_out = Vec::new();
            let mut sink = E4Sink::default();
            let (leaf, u_leaf_hi, u_leaf_lo, r_leaf, v_leaf) = prove_layers(
                &key,
                &mut tr_p,
                &mut roots_out,
                &mut sink,
                tree,
                r0.clone(),
                v0,
            )
            .expect("pcs prove_layers failed");
            assert!(leaf.len() <= PCS_LEAF_MAX);
            assert_eq!(eval_rings_e4(&leaf, &r_leaf), v_leaf);
            let leaf_slots: Vec<Ring60> = leaf.iter().map(ring_to_slots).collect();
            let leaf_full = key.commit_block_coeff(&leaf_slots);
            for k in 0..PCS_RANK {
                for c in 0..PM60_D {
                    let (hi, [d0, d1]) = decomp_ulo(leaf_full[k][c]);
                    assert_eq!(hi, u_leaf_hi[k][c]);
                    assert_eq!(d0, u_leaf_lo[2 * k][c]);
                    assert_eq!(d1, u_leaf_lo[2 * k + 1][c]);
                }
            }

            let packed = sink.finish();
            let mut tr_v = Transcript::new(&[1u8; 32], &[42u8; 32]);
            tr_v.absorb_rings(b"root0", &root);
            let r0_v: Vec<E4> = (0..n_vars).map(|_| tr_v.draw_e4(b"q")).collect();
            assert_eq!(r0, r0_v);
            tr_v.absorb_e4(&v0);
            let mut r_slice = roots_out.as_slice();
            let mut cursor = E4Cursor::new(&packed);
            let (s_l, u_l, r_l, v_l) = verify_layers(
                &key,
                &mut tr_v,
                &mut r_slice,
                &mut cursor,
                s_rings,
                root,
                r0_v,
                v0,
            )
            .expect("pcs verify_layers failed");
            assert!(r_slice.is_empty());
            assert!(cursor.finish().is_some());
            assert_eq!(s_l, leaf.len());
            assert_eq!(u_l, u_leaf_hi);
            assert_eq!(r_l, r_leaf);
            assert_eq!(v_l, v_leaf);
            eprintln!(
                "PCS roundtrip OK: s={} -> leaf={} rings, extra_roots={} ({} B @ 32b), sc_pairs={} ({} B)",
                s_rings,
                s_l,
                roots_out.len(),
                roots_out.len() * 256,
                packed.len(),
                packed.len() * 120
            );
        }
    }

    // Zero runs at the start, inside and at the end of a block, one
    // whole zero block, and a ragged tail.
    fn sparse_rings(n: usize) -> Vec<[i32; PM60_D]> {
        (0..n)
            .map(|r| {
                if r < 40 || (300..700).contains(&r) || (2048..4096).contains(&r) || r + 9 >= n {
                    [0; PM60_D]
                } else {
                    core::array::from_fn(|c| (((r * 37 + c * 13) % 32767) as i32) - 16384)
                }
            })
            .collect()
    }

    fn open(
        key: &PcsKey,
        data: Vec<[i32; PM60_D]>,
        short: bool,
        mode: PrivacyMode,
    ) -> (
        [Ring60; PCS_RANK],
        Vec<Ring60>,
        Vec<(Slot8, Slot8)>,
        LayerOpening,
    ) {
        let n_vars = 6 + data.len().next_power_of_two().ilog2() as usize;
        let tree = PcsTree::commit_with(key, data, mode);
        let root = tree.root;
        let mut tr = Transcript::new(&[1; 32], &[42; 32]);
        tr.absorb_rings(b"root0", &root);
        let r0: Vec<E4> = (0..n_vars).map(|_| tr.draw_e4(b"q")).collect();
        let v0 = eval_rings_e4(&tree.levels[0], &r0);
        let mut roots = Vec::new();
        let mut sink = E4Sink::default();
        let opening = prove_layers_from(
            key, &mut tr, &mut roots, &mut sink, tree, r0, v0, None, short, mode,
        )
        .unwrap();
        (root, roots, sink.finish(), opening)
    }

    #[test]
    fn default_tree_and_layers_skip_zeros_without_changing_the_opening() {
        let key = PcsKey::universal();
        let n = PCS_LEAF_MAX + 1;
        let run = |mode: Option<PrivacyMode>| {
            ops::count(|| {
                let mut data = vec![[0; PM60_D]; n];
                data[0][0] = 1;
                let tree = match mode {
                    Some(m) => PcsTree::commit_with(key, data, m),
                    None => PcsTree::commit(key, data),
                };
                let root = tree.root;
                let mut tr = Transcript::new(&[1; 32], &[42; 32]);
                tr.absorb_rings(b"root0", &root);
                let point: Vec<_> = (0..6 + n.next_power_of_two().ilog2())
                    .map(|_| tr.draw_e4(b"q"))
                    .collect();
                let value = eval_rings_e4(&tree.levels[0], &point);
                let mut roots = Vec::new();
                let mut sink = E4Sink::default();
                let opening = match mode {
                    Some(m) => prove_layers_with_privacy(
                        key, &mut tr, &mut roots, &mut sink, tree, point, value, m,
                    ),
                    None => prove_layers(key, &mut tr, &mut roots, &mut sink, tree, point, value),
                }
                .unwrap();
                (
                    root,
                    roots,
                    sink.finish(),
                    opening,
                    tr.squeeze_digest(b"end"),
                )
            })
        };
        let (default, sparse_work) = run(None);
        let (dense, dense_work) = run(Some(PrivacyMode::ZkConstantTime));
        assert!(default == dense);
        assert!(sparse_work[..3].iter().zip(dense_work).all(|(&a, b)| a < b));
    }

    #[test]
    fn privacy_modes_commit_and_open_identically() {
        let key = PcsKey::expand(&[42; 32]);
        for (n, short) in [(1025, false), (1281, true), (3500, false), (34817, false)] {
            for data in [sparse_rings(n), vec![[0; PM60_D]; n]] {
                let a = open(&key, data.clone(), short, PrivacyMode::ZkConstantTime);
                let b = open(&key, data, short, PrivacyMode::ZkStructuralZeroSkip);
                assert!(a == b, "modes differ at {n} rings");
            }
        }
    }

    #[test]
    fn constant_time_mode_does_the_same_work_on_zero_rings() {
        let key = PcsKey::expand(&[42; 32]);
        for (n, short) in [(1281, true), (34817, false)] {
            let dense: Vec<[i32; PM60_D]> = (0..n)
                .map(|r| core::array::from_fn(|c| (((r * 37 + c * 13) % 32767) as i32) - 16384))
                .collect();
            let work = |data: Vec<[i32; PM60_D]>, mode| {
                ops::count(|| {
                    open(&key, data, short, mode);
                })
                .1
            };
            let ct = PrivacyMode::ZkConstantTime;
            let full = work(dense.clone(), ct);
            assert!(full[..3].iter().all(|&n| n != 0));
            assert_eq!(work(sparse_rings(n), ct), full);
            assert_eq!(work(vec![[0; PM60_D]; n], ct), full);
            // The counters do see a skip: the other mode does less on zeros.
            let sparse = work(sparse_rings(n), PrivacyMode::ZkStructuralZeroSkip);
            assert!(sparse[..3].iter().zip(&full).all(|(a, b)| a < b));
        }
    }
}
