//! Prover for the range-checked recursive opening in
//! `spliff_verify::pcs::layers`.

use super::{
    block_partial, commit_block, negacyclic_mul_i32_i32, prove_layer_ops_sumcheck, push_tree_lhs,
    ring_to_slots, witness_slots, E4Sink, LayerAdjoint, LayerOp, RingReader,
};
use crate::{range, ProveError};
use rayon::prelude::*;
use spliff_core::{field::*, PrivacyMode, Ring60, Transcript, E4};
use spliff_verify::{
    pcs::{
        layers::{
            block_width, column_rings, commitment_rings, fold_challenges, leaf_bits, leaf_claim,
            ones_dot, sum_challenges, Layer, Leaf, TreeCheck, BITS, COLUMN, DIGITS, HALF,
            LEAF_DROP, LEAF_LOW_RINGS, LEAF_MAX, LOW_BITS, LOW_DIGITS, LOW_POWERS, LOW_RINGS,
            LOW_SHIFTS, OFFSET, PLANES, POWERS, TOP_MAX, Z_PLANES,
        },
        AlignedSeg, PcsKey, DIGIT_SHIFT, PCS_DIGITS, PCS_GAMMA, PCS_RANK,
    },
    tensor_bin1::eq_e4,
};

pub(crate) type Ring = [i32; PM60_D];

/// Balanced 12-bit digits of a canonical residue.
#[inline]
pub fn digits(v: u64) -> [i32; DIGITS] {
    core::array::from_fn(|d| ((v >> (BITS * d)) & 4095) as i32 - HALF as i32)
}

/// The rounded index of a tree root coefficient and its three low digits.
#[inline]
pub fn low_digits(v: u64) -> (u64, [i32; LOW_DIGITS]) {
    let low = v & ((1 << LOW_BITS) - 1);
    let parts = [low & 255, (low >> 8) & 255, low >> 16];
    (
        v >> LOW_BITS,
        core::array::from_fn(|d| parts[d] as i32 - LOW_SHIFTS[d] as i32),
    )
}

/// Digit planes of one fold coefficient, or `None` beyond the layer's bound.
#[inline]
pub fn fold_digits(lay: &Layer, x: i64) -> Option<[i32; 3]> {
    let e = lay.fold_exp;
    let top = (x + (1 << (e - 1))) >> e;
    if !(-HALF..HALF).contains(&top) {
        return None;
    }
    let rest = x - (top << e);
    Some(if lay.w_planes == 2 {
        [rest as i32, top as i32, 0]
    } else {
        let mid = rest >> (e - BITS);
        [(rest - (mid << (e - BITS))) as i32, mid as i32, top as i32]
    })
}

/// A tree commitment. `levels[0]` is the committed vector, left empty when
/// the caller reads it from elsewhere. `levels[d + 1]` holds the 60 digit
/// planes of the block images of level `d`, plane `DIGITS * k + d` first.
pub struct Tree {
    pub root: [Ring60; PCS_RANK],
    pub low: Vec<Ring>,
    pub levels: Vec<Vec<Ring>>,
}

fn image_planes(images: &[[Ring60; PCS_RANK]], stride: usize) -> Vec<Ring> {
    let mut out = vec![[0i32; PM60_D]; PLANES * stride];
    for (j, image) in images.iter().enumerate() {
        for (k, ring) in image.iter().enumerate() {
            for (c, &v) in ring.iter().enumerate() {
                for (d, digit) in digits(v).into_iter().enumerate() {
                    out[(DIGITS * k + d) * stride + j][c] = digit;
                }
            }
        }
    }
    out
}

fn block_images(
    key: &PcsKey,
    len: usize,
    get: &RingReader<'_>,
    width: usize,
    privacy: PrivacyMode,
) -> Vec<[Ring60; PCS_RANK]> {
    (0..len.div_ceil(width))
        .into_par_iter()
        .map(|j| {
            let slots: Vec<Ring60> = (j * width..len.min((j + 1) * width))
                .map(|i| witness_slots(&get(i), privacy))
                .collect();
            commit_block(key, &slots, privacy)
        })
        .collect()
}

impl Tree {
    pub fn commit(key: &PcsKey, data: Vec<Ring>, privacy: PrivacyMode) -> Self {
        Self::finish(key, vec![data], privacy)
    }

    /// Commit a vector of `len > TOP_MAX` rings, taking the images of whole
    /// aligned blocks from stage trees already committed under the same key.
    /// Those trees store each image as 15-bit digits, plane `4 k + d` first.
    /// A partial block at a source boundary is never reused: its neighbor
    /// may contribute nonzero rings.
    pub(crate) fn commit_reusing(
        key: &PcsKey,
        len: usize,
        get: &RingReader<'_>,
        segments: &[(AlignedSeg, &super::PcsTree)],
        privacy: PrivacyMode,
    ) -> Self {
        let width = block_width(len);
        let cached = |j: usize| {
            segments.iter().find_map(|&(seg, tree)| {
                let usable = seg.offset % width == 0
                    && seg.len >= width
                    && tree.levels.len() > 1
                    && super::block_width_for_tree(seg.len) == width;
                let first = seg.offset / width;
                (usable && (first..first + seg.len / width).contains(&j))
                    .then(|| (j - first, tree.levels[1].as_slice()))
            })
        };
        let images: Vec<[Ring60; PCS_RANK]> = (0..len.div_ceil(width))
            .into_par_iter()
            .map(|j| match cached(j) {
                Some((at, planes)) => {
                    let stride = planes.len() / PCS_GAMMA;
                    core::array::from_fn(|k| {
                        core::array::from_fn(|c| {
                            (0..PCS_DIGITS).fold(0u64, |v, d| {
                                let digit = planes[(PCS_DIGITS * k + d) * stride + at][c];
                                v | (((i64::from(digit) + DIGIT_SHIFT) as u64) << (15 * d))
                            })
                        })
                    })
                }
                None => {
                    let slots: Vec<Ring60> = (j * width..len.min((j + 1) * width))
                        .map(|i| witness_slots(&get(i), privacy))
                        .collect();
                    commit_block(key, &slots, privacy)
                }
            })
            .collect();
        Self::over_images(key, &images, privacy)
    }

    /// Commit a vector given the images of its blocks of `block_width` rings.
    pub(crate) fn over_images(
        key: &PcsKey,
        images: &[[Ring60; PCS_RANK]],
        privacy: PrivacyMode,
    ) -> Self {
        let first = image_planes(images, images.len().next_power_of_two());
        Self::finish(key, vec![Vec::new(), first], privacy)
    }

    fn finish(key: &PcsKey, mut levels: Vec<Vec<Ring>>, privacy: PrivacyMode) -> Self {
        loop {
            let cur = levels.last().unwrap();
            if cur.len() <= TOP_MAX {
                break;
            }
            let width = block_width(cur.len());
            let images = block_images(key, cur.len(), &|i| cur[i], width, privacy);
            let next = image_planes(&images, images.len().next_power_of_two());
            levels.push(next);
        }
        let top: Vec<Ring60> = levels
            .last()
            .unwrap()
            .iter()
            .map(|r| witness_slots(r, privacy))
            .collect();
        let full = commit_block(key, &top, privacy);
        let mut root = [[0u64; PM60_D]; PCS_RANK];
        let mut low = vec![[0i32; PM60_D]; LOW_RINGS];
        for k in 0..PCS_RANK {
            for c in 0..PM60_D {
                let (hi, parts) = low_digits(full[k][c]);
                root[k][c] = hi;
                for (d, part) in parts.into_iter().enumerate() {
                    low[LOW_DIGITS * k + d][c] = part;
                }
            }
        }
        Self { root, low, levels }
    }
}

/// A leaf commitment: the serialized images of all columns and the centered
/// remainder that each image drops.
pub struct Columns {
    pub data: Vec<Ring>,
    pub images: Vec<Ring60>,
    pub low: Vec<[Ring; LEAF_LOW_RINGS]>,
}

impl Columns {
    pub fn commit(key: &PcsKey, data: Vec<Ring>, privacy: PrivacyMode) -> Self {
        let mut images = Vec::with_capacity(commitment_rings(data.len()));
        let mut low = Vec::with_capacity(data.len().div_ceil(COLUMN));
        for column in data.chunks(COLUMN) {
            let slots: Vec<Ring60> = column.iter().map(|r| witness_slots(r, privacy)).collect();
            let full = commit_block(key, &slots, privacy);
            images.extend(column_rings(&full.map(|ring| ring.map(|v| v >> LEAF_DROP))));
            low.push(full.map(|ring| {
                ring.map(|v| (v & ((1 << LEAF_DROP) - 1)) as i32 - (1 << (LEAF_DROP - 1)))
            }));
        }
        Self { data, images, low }
    }
}

pub enum Committed {
    Tree(Tree),
    Columns(Columns),
}

impl Committed {
    pub fn commit(key: &PcsKey, data: Vec<Ring>, privacy: PrivacyMode) -> Self {
        if data.len() > LEAF_MAX {
            Self::Tree(Tree::commit(key, data, privacy))
        } else {
            Self::Columns(Columns::commit(key, data, privacy))
        }
    }

    /// The rings the verifier binds for this commitment.
    pub fn rings(&self) -> &[Ring60] {
        match self {
            Self::Tree(tree) => &tree.root,
            Self::Columns(columns) => &columns.images,
        }
    }
}

/// The terminal witness and the public claim it must satisfy.
pub struct Opening {
    pub x: Vec<Ring>,
    pub low: Vec<Ring>,
    pub leaf: Leaf,
}

/// A change applied to the next vector of one layer before it is committed,
/// for tests that let a prover continue from a vector the checks must refuse.
pub struct Tamper<'a> {
    pub layer: usize,
    pub edit: &'a (dyn Fn(&Layer, &mut [Ring]) + Sync),
}

fn plane_entries(
    seg: AlignedSeg,
    stride: usize,
    blocks: &[E4],
    rows: &[E4],
    scale: E4,
) -> Vec<(usize, E4)> {
    let mut entries = Vec::with_capacity(rows.len() * DIGITS * blocks.len());
    for (k, &row) in rows.iter().enumerate() {
        for (d, &power) in POWERS.iter().enumerate() {
            let w = scale.mul(row).scale(power);
            let plane = seg.offset + (DIGITS * k + d) * stride;
            entries.extend(blocks.iter().enumerate().map(|(j, &b)| (plane + j, w.mul(b))));
        }
    }
    entries
}

fn fold_columns(
    coins: &[[i8; PM60_D]],
    width: usize,
    rings: impl Fn(usize, usize) -> Option<Ring>,
) -> Option<Vec<Ring>> {
    let mut out = vec![[0i64; PM60_D]; width];
    for (j, c) in coins.iter().enumerate() {
        let c = c.map(i32::from);
        for (rho, acc) in out.iter_mut().enumerate() {
            let Some(x) = rings(j, rho) else { continue };
            for (a, t) in acc.iter_mut().zip(negacyclic_mul_i32_i32(&c, &x)) {
                *a += t;
            }
        }
    }
    out.into_iter()
        .map(|ring| {
            let mut narrow = [0i32; PM60_D];
            for (dst, v) in narrow.iter_mut().zip(ring) {
                *dst = i32::try_from(v).ok()?;
            }
            Some(narrow)
        })
        .collect()
}

fn open_leaf(
    tr: &mut Transcript,
    sink: &mut E4Sink,
    columns: &Columns,
    point: &[E4],
    value: E4,
    privacy: PrivacyMode,
) -> Result<Opening, ProveError> {
    let s = columns.data.len();
    let (ring_bits, _) = leaf_bits(s);
    let eq = eq_e4(&point[6..6 + ring_bits]);
    let partials: Vec<[E4; PM60_D]> = columns
        .data
        .chunks(COLUMN)
        .map(|column| block_partial(&eq, column.iter().copied(), privacy))
        .collect();
    for v in partials.iter().flatten() {
        sink.push_e4(*v);
        tr.absorb_e4(v);
    }
    let leaf = leaf_claim(tr, &columns.images, s, &partials, point, value)
        .ok_or(ProveError::Sumcheck)?;
    // The sampler checks the exact norm of the folded witness again.
    let x = fold_columns(&leaf.coins, leaf.width, |j, rho| {
        columns.data.get(j * COLUMN + rho).copied()
    })
    .ok_or(ProveError::Layout)?;
    let low = fold_columns(&leaf.coins, LEAF_LOW_RINGS, |j, k| Some(columns.low[j][k]))
        .ok_or(ProveError::Layout)?;
    Ok(Opening { x, low, leaf })
}

/// Open a committed vector at `r_cur`. `source` reads the vector when the
/// tree leaves its bottom level empty, and `extra` is as in `Layer::new`.
/// Later commitments go to `roots_out` and messages to `sink`.
pub fn prove(
    key: &PcsKey,
    tr: &mut Transcript,
    roots_out: &mut Vec<Ring60>,
    sink: &mut E4Sink,
    first: Committed,
    source: Option<(usize, &RingReader<'_>)>,
    extra: usize,
    r_cur: Vec<E4>,
    val_cur: E4,
    privacy: PrivacyMode,
) -> Result<Opening, ProveError> {
    prove_with(key, tr, roots_out, sink, first, source, extra, r_cur, val_cur, privacy, None)
}

pub(crate) fn prove_with(
    key: &PcsKey,
    tr: &mut Transcript,
    roots_out: &mut Vec<Ring60>,
    sink: &mut E4Sink,
    mut current: Committed,
    mut source: Option<(usize, &RingReader<'_>)>,
    mut extra: usize,
    mut r_cur: Vec<E4>,
    mut val_cur: E4,
    privacy: PrivacyMode,
    tamper: Option<&Tamper<'_>>,
) -> Result<Opening, ProveError> {
    for index in 0.. {
        let tree = match current {
            Committed::Columns(columns) => {
                return open_leaf(tr, sink, &columns, &r_cur, val_cur, privacy)
            }
            Committed::Tree(tree) => tree,
        };
        let bottom = source.take();
        let s_cur = bottom.map_or(tree.levels[0].len(), |(len, _)| len);
        let read = |i: usize| match bottom {
            Some((_, get)) => get(i),
            None => tree.levels[0][i],
        };
        let lay = Layer::new(s_cur, extra).ok_or(ProveError::Layout)?;
        extra = 0;
        let log_r = lay.r_blk.ilog2() as usize;
        if r_cur.len() != 6 + log_r + lay.m_pad.ilog2() as usize {
            return Err(ProveError::Layout);
        }
        let r_coeff: [E4; 6] = r_cur[..6].try_into().unwrap();
        let eq_row = eq_e4(&r_cur[6..6 + log_r]);
        let eq_col = eq_e4(&r_cur[6 + log_r..]);

        // Partial evaluation of every block over its ring variables.
        let z_vals: Vec<[E4; PM60_D]> = (0..lay.m)
            .into_par_iter()
            .map(|j| {
                let end = s_cur.min((j + 1) * lay.r_blk);
                block_partial(&eq_row, (j * lay.r_blk..end).map(read), privacy)
            })
            .collect();
        let mut z_rings = vec![[0i32; PM60_D]; Z_PLANES * lay.m_pad];
        for (j, zj) in z_vals.iter().enumerate() {
            for (k, value) in zj.iter().enumerate() {
                for (limb, &v) in value.0.iter().enumerate() {
                    for (d, digit) in digits(v).into_iter().enumerate() {
                        z_rings[(DIGITS * limb + d) * lay.m_pad + j][k] = digit;
                    }
                }
            }
        }
        let z_tree = Tree::commit(key, z_rings, privacy);
        roots_out.extend_from_slice(&z_tree.root);
        tr.absorb_rings(b"layer/u-z", &z_tree.root);

        let c = fold_challenges(tr, b"layer/fold", lay.m);
        let c_polys: Vec<Ring> = c.iter().map(|v| v.map(i32::from)).collect();
        // Visit adjacent rings together so each challenge stays hot.
        let mut folded = vec![[0i64; PM60_D]; lay.r_blk];
        folded.par_chunks_mut(16).enumerate().for_each(|(tile, out)| {
            for (j, c) in c_polys.iter().enumerate() {
                let start = j * lay.r_blk + tile * 16;
                if start >= s_cur {
                    break;
                }
                for (rho, acc) in out.iter_mut().take(s_cur - start).enumerate() {
                    let x = read(start + rho);
                    if super::skips_zero_rings(privacy) && x == [0; PM60_D] {
                        continue;
                    }
                    for (a, t) in acc.iter_mut().zip(negacyclic_mul_i32_i32(c, &x)) {
                        *a += t;
                    }
                }
            }
        });

        let mut w_next = vec![[0i32; PM60_D]; lay.total];
        for (rho, ring) in folded.iter().enumerate() {
            for (k, &v) in ring.iter().enumerate() {
                let planes = fold_digits(&lay, v).ok_or(ProveError::Layout)?;
                for p in 0..lay.w_planes {
                    w_next[lay.w.offset + p * lay.r_blk + rho][k] = planes[p];
                }
            }
        }
        if tree.levels.len() != lay.t.len() + 1 || z_tree.levels.len() != lay.z.len() {
            return Err(ProveError::Layout);
        }
        for (level, rings) in lay
            .t
            .iter()
            .zip(&tree.levels[1..])
            .chain(lay.z.iter().zip(&z_tree.levels))
        {
            if rings.len() != level.1 {
                return Err(ProveError::Layout);
            }
            w_next[level.0.offset..][..rings.len()].copy_from_slice(rings);
        }
        w_next[lay.t_low.offset..][..LOW_RINGS].copy_from_slice(&tree.low);
        w_next[lay.z_low.offset..][..LOW_RINGS].copy_from_slice(&z_tree.low);
        let edit = tamper.filter(|t| t.layer == index);
        if let Some(t) = edit {
            (t.edit)(&lay, &mut w_next);
        }
        let counts = range::multiplicities(&lay.range, lay.total, &|i| w_next[i], edit.is_some())?;
        w_next[lay.hist.offset..][..counts.len()].copy_from_slice(&counts);

        // Bind the next vector before every other challenge of the layer.
        let next = Committed::commit(key, w_next, privacy);
        roots_out.extend_from_slice(next.rings());
        tr.absorb_rings(b"layer/next", next.rings());
        let w_next: &[Ring] = match &next {
            Committed::Tree(next) => &next.levels[0],
            Committed::Columns(next) => &next.data,
        };
        let lookup = range::prove(
            None,
            &lay.range,
            lay.total,
            &|i| w_next[i],
            tr,
            sink,
            edit.is_none(),
        )?;

        let r_fold: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"layer/fold-coeff"));
        let eta_cm: [E4; PCS_RANK] = core::array::from_fn(|_| tr.draw_e4(b"layer/eta"));
        let gamma = tr.draw_e4(b"layer/batch");
        let u_fold: [E4; PM60_D] = eq_e4(&r_fold).try_into().unwrap();
        let t_checks = TreeCheck::draw_all(tr, &lay.t);
        let z_checks = TreeCheck::draw_all(tr, &lay.z);

        let adj = LayerAdjoint::new(&u_fold);
        let shift = ones_dot(&sum_challenges(&c), &u_fold);
        let offset = E4([OFFSET; 4]);
        let eq_coeff: [E4; PM60_D] = eq_e4(&r_coeff).try_into().unwrap();
        let limbs = [0, 1, 2, 3].map(|i| E4(core::array::from_fn(|l| u64::from(l == i))));
        let weights = lay.fold_weights();
        let (t0, z0) = (lay.t[0].0, lay.z[0].0);
        let mut ops: Vec<LayerOp> = Vec::new();
        let mut target = E4::ZERO;
        let mut g_pow = E4::ONE;
        #[cfg(test)]
        let mut marks: Vec<(usize, E4)> = vec![(0, E4::ZERO)];

        // Commit: A w - sum_j c_j T_j = 0.
        ops.push(LayerOp {
            blocks: (0..lay.w_planes)
                .map(|p| (lay.w.offset + p * lay.r_blk, g_pow.scale(weights[p])))
                .collect(),
            base: adj.key_columns(key, lay.r_blk, &eta_cm),
        });
        let c_adj: Vec<[E4; PM60_D]> = c_polys
            .par_iter()
            .map(|c| adj.apply(&[ring_to_slots(c)]))
            .collect();
        let mut challenge_blocks = Vec::with_capacity(PLANES + Z_PLANES);
        for (k, &eta) in eta_cm.iter().enumerate() {
            for (d, &power) in POWERS.iter().enumerate() {
                let plane = t0.offset + (DIGITS * k + d) * lay.m_pad;
                challenge_blocks.push((plane, E4::ZERO.sub(g_pow.mul(eta)).scale(power)));
            }
        }
        target = target.add(g_pow.mul(shift.mul(spliff_verify::pcs::e4_sum(&eta_cm)).scale(OFFSET)));
        g_pow = g_pow.mul(gamma);
        #[cfg(test)]
        marks.push((usize::MAX, target));

        // Fold: the partial evaluation of w is sum_j c_j Z_j.
        let mut fold_entries = Vec::with_capacity(lay.w_planes * lay.r_blk);
        for p in 0..lay.w_planes {
            let scale = g_pow.scale(weights[p]);
            let plane = lay.w.offset + p * lay.r_blk;
            fold_entries.extend(eq_row.iter().enumerate().map(|(rho, &e)| (plane + rho, scale.mul(e))));
        }
        ops.push(LayerOp::sparse(fold_entries, u_fold));
        for (limb, &basis) in limbs.iter().enumerate() {
            for (d, &power) in POWERS.iter().enumerate() {
                let plane = z0.offset + (DIGITS * limb + d) * lay.m_pad;
                challenge_blocks.push((plane, E4::ZERO.sub(g_pow.mul(basis)).scale(power)));
            }
        }
        ops.push(LayerOp {
            blocks: challenge_blocks,
            base: c_adj,
        });
        target = target.add(g_pow.mul(shift.mul(offset)));
        g_pow = g_pow.mul(gamma);
        #[cfg(test)]
        marks.push((ops.len(), target));

        // Eval: the Z_j give the claimed value.
        ops.push(LayerOp::sparse(
            plane_entries(z0, lay.m_pad, &eq_col[..lay.m], &limbs, g_pow),
            eq_coeff,
        ));
        let eval_shift = spliff_verify::pcs::e4_sum(&eq_col[..lay.m])
            .mul(spliff_verify::pcs::e4_sum(&eq_coeff))
            .mul(offset);
        target = target.add(g_pow.mul(val_cur.sub(eval_shift)));
        g_pow = g_pow.mul(gamma);
        #[cfg(test)]
        marks.push((ops.len(), target));

        for (checks, levels, low, root) in [
            (&t_checks, &lay.t, lay.t_low, &tree.root),
            (&z_checks, &lay.z, lay.z_low, &z_tree.root),
        ] {
            for (d, check) in checks.iter().enumerate() {
                let (seg, len, r_blk, m_pad) = levels[d];
                let next = levels.get(d + 1).map(|level| level.0);
                let eq_rb = eq_e4(&check.r_b);
                push_tree_lhs(
                    &mut ops,
                    key,
                    seg,
                    len,
                    r_blk,
                    next.is_some(),
                    check.m_cur,
                    &eq_rb,
                    &check.eta,
                    &adj,
                    g_pow,
                );
                let minus = E4::ZERO.sub(g_pow);
                let entries = match next {
                    Some(next) => plane_entries(next, m_pad, &eq_rb[..check.m_cur], &check.eta, minus),
                    None => {
                        let mut entries = Vec::with_capacity(LOW_RINGS);
                        for (k, &eta) in check.eta.iter().enumerate() {
                            for (d, &power) in LOW_POWERS.iter().enumerate() {
                                entries.push((low.offset + LOW_DIGITS * k + d, minus.mul(eta).scale(power)));
                            }
                        }
                        entries
                    }
                };
                ops.push(LayerOp::sparse(entries, u_fold));
                target = target.add(g_pow.mul(check.target(&u_fold, next.is_none().then_some(root))));
                g_pow = g_pow.mul(gamma);
                #[cfg(test)]
                marks.push((ops.len(), target));
            }
        }

        let (ring_weights, basis) = lookup.ring_weights(&lay.range);
        ops.push(LayerOp::sparse(
            ring_weights
                .into_iter()
                .enumerate()
                .map(|(i, w)| (i, g_pow.mul(w)))
                .collect(),
            basis,
        ));
        target = target.add(g_pow.mul(lookup.target));
        #[cfg(test)]
        if edit.is_none() {
            marks.push((ops.len(), target));
            // Commit and Fold share the challenge operator, so they are checked together.
            let values: Vec<E4> = ops.iter().map(|op| tests::op_value(op, w_next)).collect();
            let mut sum = E4::ZERO;
            let mut done = 0;
            for (i, &(end, want)) in marks.iter().enumerate().skip(1) {
                if end == usize::MAX {
                    continue;
                }
                for v in &values[done..end] {
                    sum = sum.add(*v);
                }
                done = end;
                assert!(sum == want, "layer {index}: equation group ending at mark {i} of {}", marks.len());
            }
        }

        let (r_next, val_next) = prove_layer_ops_sumcheck(ops, w_next, tr, sink, target)
            .ok_or(ProveError::Sumcheck)?;
        current = next;
        r_cur = r_next;
        val_cur = val_next;
    }
    unreachable!()
}

/// The multilinear extension of `data` at `point`.
pub fn evaluate(data: &[Ring], point: &[E4]) -> E4 {
    super::eval_rings_e4(data, point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_verify::pcs::{layers, E4Cursor};

    /// The inner product of one operator with the vector.
    pub(super) fn op_value(op: &LayerOp, w: &[Ring]) -> E4 {
        op.witnesses(w)
            .iter()
            .zip(&op.base)
            .fold(E4::ZERO, |sum, (a, b)| sum.add(spliff_verify::pcs::e4_dot(a, b)))
    }

    fn rings(n: usize, seed: u8) -> Vec<Ring> {
        let mut tr = Transcript::new(&[seed; 32], &[1; 32]);
        (0..n)
            .map(|r| {
                core::array::from_fn(|_| {
                    if r % 7 == 3 {
                        0
                    } else {
                        (tr.draw_u64_p60(b"digit") % 4096) as i32 - 2048
                    }
                })
            })
            .collect()
    }

    struct Run {
        s: usize,
        first: Vec<Ring60>,
        roots: Vec<Ring60>,
        messages: Vec<(spliff_core::Slot8, spliff_core::Slot8)>,
        point: Vec<E4>,
        value: E4,
        opening: Result<Opening, ProveError>,
    }

    fn run(key: &PcsKey, data: Vec<Ring>, tamper: Option<&Tamper<'_>>) -> Run {
        let s = data.len();
        let mode = PrivacyMode::ZkConstantTime;
        let mut tr = Transcript::new(&[1; 32], &[42; 32]);
        let committed = Committed::commit(key, data.clone(), mode);
        let first = committed.rings().to_vec();
        tr.absorb_rings(b"first", &first);
        let vars = 6 + s.next_power_of_two().ilog2() as usize;
        let point: Vec<E4> = (0..vars).map(|_| tr.draw_e4(b"q")).collect();
        let value = evaluate(&data, &point);
        let mut roots = Vec::new();
        let mut sink = E4Sink::default();
        let opening = prove_with(
            key, &mut tr, &mut roots, &mut sink, committed, None, 0, point.clone(), value, mode,
            tamper,
        );
        Run {
            s,
            first,
            roots,
            messages: sink.finish(),
            point,
            value,
            opening,
        }
    }

    fn check(key: &PcsKey, run: &Run) -> Option<Leaf> {
        let mut tr = Transcript::new(&[1; 32], &[42; 32]);
        tr.absorb_rings(b"first", &run.first);
        let point: Vec<E4> = (0..run.point.len()).map(|_| tr.draw_e4(b"q")).collect();
        assert_eq!(point, run.point);
        let mut roots = run.roots.as_slice();
        let mut cursor = E4Cursor::new(&run.messages);
        let leaf = layers::verify(
            key, &mut tr, &mut roots, &mut cursor, run.s, 0, &run.first, point, run.value,
        )?;
        (roots.is_empty() && cursor.finish().is_some()).then_some(leaf)
    }

    /// The terminal relation: `A X - L = root` and `X(point) = value`.
    fn leaf_holds(key: &PcsKey, leaf: &Leaf, opening: &Opening) -> bool {
        let slots: Vec<Ring60> = opening.x.iter().map(ring_to_slots).collect();
        let image = key.commit_block_coeff(&slots);
        let image_ok = (0..PCS_RANK).all(|k| {
            (0..PM60_D).all(|i| {
                sub60(image[k][i], signed60(opening.low[k][i].into())) == leaf.root[k][i]
            })
        });
        image_ok && opening.x.len() == leaf.width && evaluate(&opening.x, &leaf.point) == leaf.value
    }

    #[test]
    fn layers_open_and_verify_from_one_column_to_several_layers() {
        let key = PcsKey::expand(&[42; 32]);
        for s in [1usize, 40, 64, 128, 129, 300, 2048, 2049, 2500, 4097, 9000, 40_000] {
            let run = run(&key, rings(s, s as u8), None);
            let opening = run.opening.as_ref().unwrap_or_else(|e| panic!("prove {s}: {e:?}"));
            let leaf = check(&key, &run).unwrap_or_else(|| panic!("verify {s}"));
            assert_eq!(leaf.root, opening.leaf.root);
            assert_eq!(leaf.point, opening.leaf.point);
            assert_eq!(leaf.value, opening.leaf.value);
            assert!(leaf_holds(&key, &leaf, opening), "leaf relation at {s}");
            let norm: f64 = opening.x.iter().chain(&opening.low).flatten().map(|&v| f64::from(v).powi(2)).sum();
            assert!(norm.sqrt() < f64::from(1 << 24), "terminal witness norm at {s}");
        }
    }

    #[test]
    fn every_changed_root_or_message_is_rejected() {
        let key = PcsKey::expand(&[42; 32]);
        let run = run(&key, rings(2500, 9), None);
        assert!(check(&key, &run).is_some());
        for i in (0..run.roots.len()).step_by(5) {
            let mut bad = clone(&run);
            bad.roots[i][7] ^= 1;
            assert!(check(&key, &bad).is_none(), "root {i}");
        }
        for i in (0..run.messages.len()).step_by(11) {
            let mut bad = clone(&run);
            bad.messages[i].0 .0[0] ^= 1;
            assert!(check(&key, &bad).is_none(), "message {i}");
        }
        let mut bad = clone(&run);
        bad.value = bad.value.add(E4::ONE);
        assert!(check(&key, &bad).is_none());
    }

    fn clone(run: &Run) -> Run {
        Run {
            s: run.s,
            first: run.first.clone(),
            roots: run.roots.clone(),
            messages: run.messages.clone(),
            point: run.point.clone(),
            value: run.value,
            opening: Err(ProveError::Layout),
        }
    }

    /// Audit test A: move a multiple of the top weight between two fold
    /// planes. The recomposed fold, and with it every linear check, is
    /// unchanged; one digit leaves the table.
    #[test]
    fn out_of_table_fold_digit_with_the_same_recomposition_is_rejected() {
        let key = PcsKey::expand(&[42; 32]);
        for (s, layer) in [(2500usize, 0usize), (40_000, 0), (40_000, 1)] {
            let honest = run(&key, rings(s, 5), None);
            assert!(check(&key, &honest).is_some());
            let edit = |lay: &Layer, w: &mut [Ring]| {
                assert_eq!(lay.w_planes, 2);
                let weight = lay.fold_weights()[1] as i32;
                let (low, top) = (lay.w.offset + 3, lay.w.offset + lay.r_blk + 3);
                w[top][17] += 8192 / weight;
                w[low][17] -= 8192;
            };
            let tampered = run(&key, rings(s, 5), Some(&Tamper { layer, edit: &edit }));
            assert!(tampered.opening.is_ok(), "the prover finishes from the changed vector");
            assert!(check(&key, &tampered).is_none(), "s = {s}, layer {layer}");
        }
    }

    /// The same change inside the table is a different valid digit pair of
    /// the same fold, so the checks that remain are the linear ones.
    #[test]
    fn in_table_redistribution_of_a_fold_coefficient_still_verifies() {
        let key = PcsKey::expand(&[42; 32]);
        let edit = |lay: &Layer, w: &mut [Ring]| {
            let weight = lay.fold_weights()[1] as i32;
            let (low, top) = (lay.w.offset + 3, lay.w.offset + lay.r_blk + 3);
            let step = if w[top][17] < 0 { 1 } else { -1 };
            if (w[low][17] - step * weight).abs() < 2048 {
                w[top][17] += step;
                w[low][17] -= step * weight;
            }
        };
        let run = run(&key, rings(2500, 5), Some(&Tamper { layer: 0, edit: &edit }));
        assert!(run.opening.is_ok());
        assert!(check(&key, &run).is_some());
    }
}
