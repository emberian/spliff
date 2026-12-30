//! Range-checked recursive opening under the PM60 inner key.
//!
//! A vector of more than [LEAF_MAX] rings is committed by a tree. Its blocks
//! of `r` rings map to 12 image rings each, the 60 balanced 12-bit digit
//! planes of all images form the next level, and the level of at most
//! [TOP_MAX] rings is one block whose image is rounded to 32-bit indices.
//!
//! One layer opens such a vector `W` at a point. The prover commits the
//! partial evaluations `Z_j` of the blocks, receives one independent quinary
//! challenge `c_j` per block and commits the next vector, which holds
//!
//! * the fold `w = sum_j c_j x_j` as two or three digit planes,
//! * every level of the image tree of `W` above the vector itself,
//! * every level of the tree of the digits of `Z`,
//! * the low digits of both rounded roots, and
//! * the multiplicities of its own digits.
//!
//! A lookup proves that every coefficient of the next vector outside the
//! multiplicity planes lies in `[-2048, 2047]`. That bounds the fold by
//! [Layer::fold_bound], bounds every digit of both trees, and makes the next
//! vector a valid input of the next layer. One linear sumcheck then checks
//! the fold against the block images and the partial evaluations, the two
//! trees against their roots, and the reduced lookup claim.
//!
//! The last vector has at most [LEAF_MAX] rings. It is committed as columns
//! of [COLUMN] rings with their images in the clear, and opened by folding
//! the columns with fresh quinary coins into one terminal witness.

use super::{
    e4_dot, e4_sum, eq_bits_e4, negacyclic_kernel, pack_aligned, run_e4_sumcheck,
    AlignedSeg, E4Cursor, PcsKey, PrefixBatch, PCS_BLOCK, PCS_RANK,
};
use crate::{range, tensor_bin1::eq_e4};
use alloc::{vec, vec::Vec};
use spliff_core::{field::*, Ring60, Transcript, E4};

/// Width of every digit of a layer vector.
pub const BITS: usize = 12;
/// Balanced digits per 60-bit coefficient.
pub const DIGITS: usize = 5;
pub const HALF: i64 = 1 << (BITS - 1);
/// Digit planes of one block image.
pub const PLANES: usize = PCS_RANK * DIGITS;
/// Digit planes of one partial evaluation, four limbs per coefficient.
pub const Z_PLANES: usize = 4 * DIGITS;
pub const POWERS: [u64; DIGITS] = [1, 1 << 12, 1 << 24, 1 << 36, 1 << 48];
/// The balancing shifts of one coefficient: `v = sum_d (digit_d + 2048) 2^(12 d)`.
pub const OFFSET: u64 = (1 << 11) + (1 << 23) + (1 << 35) + (1 << 47) + (1 << 59);

/// Bits dropped from a tree root. The low part is `a0 + 2^8 a1 + 2^16 a2`
/// with `a0, a1 < 256` and `a2 < 4096`, stored as three balanced digits, so
/// the table bounds it by `2^11 (1 + 2^8 + 2^16)`.
pub const LOW_BITS: u32 = 28;
pub const LOW_DIGITS: usize = 3;
pub const LOW_RINGS: usize = PCS_RANK * LOW_DIGITS;
pub const LOW_POWERS: [u64; LOW_DIGITS] = [1, 1 << 8, 1 << 16];
pub const LOW_SHIFTS: [i64; LOW_DIGITS] = [128, 128, 2048];
pub const LOW_OFFSET: u64 = 128 + (128 << 8) + (2048 << 16);

/// A tree level of at most this many rings is a single block.
pub const TOP_MAX: usize = PCS_BLOCK;
/// Rings of one leaf column, and of the terminal witness.
pub const COLUMN: usize = 128;
/// A vector of at most this many rings is opened as a leaf.
pub const LEAF_MAX: usize = 16 * COLUMN;
/// Bits dropped from a leaf column image. The centered remainder is part of
/// the terminal witness with weight one.
pub const LEAF_DROP: u32 = 14;
/// Rings of the folded remainder in the terminal witness.
pub const LEAF_LOW_RINGS: usize = PCS_RANK;
/// Serialized 32-bit rings of one column image: the high 32 bits of each
/// 46-bit index, then two 14-bit remainders of the index per coefficient.
pub const IMAGE_RINGS: usize = PCS_RANK + PCS_RANK / 2;
/// The fold of the widest supported vector of 12-bit digits stays below
/// `2^24`. A first vector with wider digits declares them through `extra`.
pub const MAX_FOLD_EXP: usize = 13;
pub const MAX_BLOCKS: usize = 8192;
pub const MAX_RINGS: usize = PCS_BLOCK * MAX_BLOCKS;

/// Block width of a tree level of `s > TOP_MAX` rings.
pub const fn block_width(s: usize) -> usize {
    if s > 32768 {
        2048
    } else if s > 8192 {
        1024
    } else if s > 2048 {
        512
    } else {
        256
    }
}

/// `(rings, block width, blocks, padded blocks)` of every level of the tree
/// over `len` rings. The last level is one block.
pub fn tree_levels(mut len: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut out = Vec::new();
    loop {
        if len <= TOP_MAX {
            out.push((len, len.max(1), 1, 1));
            return out;
        }
        let r_blk = block_width(len);
        let m = len.div_ceil(r_blk);
        let m_pad = m.next_power_of_two();
        out.push((len, r_blk, m, m_pad));
        len = PLANES * m_pad;
    }
}

/// Smallest `e` with `2^(11 + e) >= 8 sqrt(128 blocks) 2^11`. Each fold
/// coefficient is a sum of `64 blocks` products of a quinary coefficient of
/// variance 2 and a digit of magnitude at most `2^11`, so this is eight
/// standard deviations for every committed vector.
pub fn fold_exponent(blocks: usize) -> Option<usize> {
    let need = (blocks as u128).checked_mul(8192)?;
    (0..=2 * BITS - 1).find(|&e| 1u128 << (2 * e) >= need)
}

/// Rings of the commitment to a vector of `s` rings: one rounded tree root,
/// or the images of all leaf columns.
pub const fn commitment_rings(s: usize) -> usize {
    if s > LEAF_MAX {
        PCS_RANK
    } else {
        s.div_ceil(COLUMN) * IMAGE_RINGS
    }
}

/// Variables of the ring index inside one leaf column, and of the column index.
pub fn leaf_bits(s: usize) -> (usize, usize) {
    let ring = (s.next_power_of_two().ilog2() as usize).min(COLUMN.ilog2() as usize);
    (ring, s.div_ceil(COLUMN).next_power_of_two().ilog2() as usize)
}

/// `extra` of [Layer::new] for a vector whose digits are all 15 bits wide.
pub fn wide_extra(s: usize) -> usize {
    if s > LEAF_MAX {
        63 * s.div_ceil(block_width(s))
    } else {
        0
    }
}

/// Rings of the terminal witness that opens a vector of `s` rings.
pub fn leaf_width(mut s: usize, mut extra: usize) -> Option<usize> {
    while s > LEAF_MAX {
        s = Layer::new(s, extra)?.total;
        extra = 0;
    }
    (s > 0).then(|| 1 << leaf_bits(s).0)
}

/// Segment, rings, block width and padded block count of one tree level.
pub type Level = (AlignedSeg, usize, usize, usize);

/// Layout of the vector produced by one layer on `s_in` rings.
#[derive(Clone, Debug)]
pub struct Layer {
    pub s_in: usize,
    pub r_blk: usize,
    pub m: usize,
    pub m_pad: usize,
    /// The top fold plane has weight `2^fold_exp`.
    pub fold_exp: usize,
    pub w_planes: usize,
    pub w: AlignedSeg,
    pub t: Vec<Level>,
    pub z: Vec<Level>,
    pub t_low: AlignedSeg,
    pub z_low: AlignedSeg,
    pub hist: AlignedSeg,
    pub range: range::Shape,
    pub total: usize,
}

impl Layer {
    /// `extra` counts block equivalents of input digits wider than 12 bits:
    /// a block of 15-bit digits weighs 64 blocks.
    pub fn new(s_in: usize, extra: usize) -> Option<Self> {
        if s_in <= LEAF_MAX || s_in > MAX_RINGS {
            return None;
        }
        let r_blk = block_width(s_in);
        let m = s_in.div_ceil(r_blk);
        let m_pad = m.next_power_of_two();
        let fold_exp = fold_exponent(m.checked_add(extra)?)?;
        let w_planes = if fold_exp <= BITS { 2 } else { 3 };
        let t_spec = tree_levels(PLANES * m_pad);
        let z_spec = tree_levels(Z_PLANES * m_pad);
        let mut lens = Vec::with_capacity(t_spec.len() + z_spec.len() + 4);
        lens.push(w_planes * r_blk);
        lens.extend(t_spec.iter().chain(&z_spec).map(|level| level.0));
        lens.extend([LOW_RINGS, LOW_RINGS]);
        let table = range::Shape::table_rings(BITS);
        let (segs, total, shape) = (2..=4).find_map(|planes| {
            lens.push(planes * table);
            let (segs, total) = pack_aligned(&lens);
            lens.pop();
            let hist = segs[lens.len()].offset;
            let shape = range::Shape::new(BITS, planes, hist, total)?;
            Some((segs, total, shape))
        })?;
        if total >= s_in {
            return None;
        }
        let level = |i: usize, &(len, r, _, mp): &(usize, usize, usize, usize)| (segs[i], len, r, mp);
        let t: Vec<Level> = t_spec.iter().enumerate().map(|(i, l)| level(1 + i, l)).collect();
        let z_base = 1 + t.len();
        let z: Vec<Level> = z_spec.iter().enumerate().map(|(i, l)| level(z_base + i, l)).collect();
        let low = z_base + z.len();
        Some(Self {
            s_in,
            r_blk,
            m,
            m_pad,
            fold_exp,
            w_planes,
            w: segs[0],
            t,
            z,
            t_low: segs[low],
            z_low: segs[low + 1],
            hist: segs[low + 2],
            range: shape,
            total,
        })
    }

    /// Weights of the fold planes. With three planes the middle one covers
    /// the residues modulo the top weight in steps of `2^(fold_exp - 12)`.
    pub fn fold_weights(&self) -> [u64; 3] {
        if self.w_planes == 2 {
            [1, 1 << self.fold_exp, 0]
        } else {
            [1, 1 << (self.fold_exp - BITS), 1 << self.fold_exp]
        }
    }

    /// Largest magnitude of a fold coefficient whose planes pass the lookup.
    pub fn fold_bound(&self) -> u64 {
        self.fold_weights().iter().sum::<u64>() << (BITS - 1)
    }

    /// Variables of the next vector, six for the coefficient index.
    pub fn vars(&self) -> usize {
        self.range.log
    }
}

/// Independent nonzero quinary polynomials from one transcript squeeze.
pub fn fold_challenges(tr: &mut Transcript, tag: &[u8], n: usize) -> Vec<[i8; PM60_D]> {
    let seed = tr.squeeze_digest(tag);
    let mut xof = blake3::Hasher::new_keyed(&seed).finalize_xof();
    (0..n)
        .map(|_| {
            let mut s = [0u8; 32];
            xof.fill(&mut s);
            Transcript::draw_quinary_unit(&s)
        })
        .collect()
}

/// `sum_j weight_j c_j` in `E4[Y]/(Y^64 + 1)`.
pub fn mix_challenges(c: &[[i8; PM60_D]], weights: &[E4]) -> [E4; PM60_D] {
    let mut out = [E4::ZERO; PM60_D];
    for (poly, &w) in c.iter().zip(weights) {
        let twice = w.add(w);
        for (dst, &v) in out.iter_mut().zip(poly) {
            *dst = match v {
                1 => dst.add(w),
                -1 => dst.sub(w),
                2 => dst.add(twice),
                -2 => dst.sub(twice),
                _ => *dst,
            };
        }
    }
    out
}

/// `sum_j c_j` as field coefficients.
pub fn sum_challenges(c: &[[i8; PM60_D]]) -> [E4; PM60_D] {
    let mut sum = [0i64; PM60_D];
    for poly in c {
        for (dst, &v) in sum.iter_mut().zip(poly) {
            *dst += i64::from(v);
        }
    }
    sum.map(|v| E4::from_scalar(signed60(v.into())))
}

/// `<u, a * (1 + Y + ... + Y^63)>` for the all-ones shift polynomial.
pub fn ones_dot(a: &[E4; PM60_D], u: &[E4; PM60_D]) -> E4 {
    let total = e4_sum(u);
    let mut prefix = E4::ZERO;
    let mut acc = E4::ZERO;
    for (&ai, &ui) in a.iter().zip(u) {
        acc = acc.add(ai.mul(total.sub(prefix.add(prefix))));
        prefix = prefix.add(ui);
    }
    acc
}

/// Weight of the digit planes `DIGITS * k + d` under row weights `eta`.
pub fn digit_dot(eq_plane: &[E4], eta: &[E4]) -> E4 {
    let mut acc = E4::ZERO;
    for (k, &ek) in eta.iter().enumerate() {
        for (d, &power) in POWERS.iter().enumerate() {
            acc = acc.add(eq_plane[DIGITS * k + d].mul(ek).scale(power));
        }
    }
    acc
}

/// Weight of the low root digits `LOW_DIGITS * k + d`.
pub fn low_dot(eq_plane: &[E4], eta: &[E4; PCS_RANK]) -> E4 {
    let mut acc = E4::ZERO;
    for (k, &ek) in eta.iter().enumerate() {
        for (d, &power) in LOW_POWERS.iter().enumerate() {
            acc = acc.add(eq_plane[LOW_DIGITS * k + d].mul(ek).scale(power));
        }
    }
    acc
}

/// `sum_k eta_k <u, 2^28 root_k + LOW_OFFSET>` for a rounded tree root.
pub fn rounded_root_dot(root: &[Ring60; PCS_RANK], eta: &[E4; PCS_RANK], u: &[E4; PM60_D]) -> E4 {
    let mut acc = E4::ZERO;
    for (ring, &ek) in root.iter().zip(eta) {
        let mut inner = E4::ZERO;
        for (ui, &v) in u.iter().zip(ring) {
            inner = inner.add(ui.scale(mul60(canon60(v), 1 << LOW_BITS)));
        }
        acc = acc.add(ek.mul(inner));
    }
    acc.add(e4_sum(eta).mul(e4_sum(u)).scale(LOW_OFFSET))
}

/// Randomness of one tree consistency check: the image of every block of a
/// level equals the recomposed digits of the next level, and the image of
/// the last level equals the rounded root plus its low digits.
pub struct TreeCheck {
    pub r_b: Vec<E4>,
    pub m_cur: usize,
    pub eta: [E4; PCS_RANK],
}

impl TreeCheck {
    /// Checks for all levels, in level order.
    pub fn draw_all(tr: &mut Transcript, levels: &[Level]) -> Vec<Self> {
        levels
            .iter()
            .enumerate()
            .map(|(d, &(_, len, r_blk, m_pad))| {
                let (m_pad, m_cur) = if d + 1 == levels.len() {
                    (1, 1)
                } else {
                    (m_pad, len.div_ceil(r_blk))
                };
                let r_b = (0..m_pad.ilog2()).map(|_| tr.draw_e4(b"layer/tree-b")).collect();
                let eta = core::array::from_fn(|_| tr.draw_e4(b"layer/tree-eta"));
                Self { r_b, m_cur, eta }
            })
            .collect()
    }

    /// The constant side of the check.
    pub fn target(&self, u: &[E4; PM60_D], root: Option<&[Ring60; PCS_RANK]>) -> E4 {
        match root {
            Some(root) => rounded_root_dot(root, &self.eta, u),
            None => e4_sum(&eq_e4(&self.r_b)[..self.m_cur])
                .mul(e4_sum(&self.eta))
                .mul(e4_sum(u))
                .scale(OFFSET),
        }
    }

    /// Add the key side to `batch` with weight `scale`, and return the
    /// weight of the digit side at the ring point `r_nr`.
    pub fn weights(
        &self,
        batch: &mut PrefixBatch,
        scale: E4,
        u: &[E4; PM60_D],
        eq_nc: &[E4; PM60_D],
        r_nr: &[E4],
        (seg, len, r_blk, _): Level,
        next: Option<AlignedSeg>,
        low: AlignedSeg,
    ) -> E4 {
        let log_m = self.r_b.len();
        let eq_rb = eq_e4(&self.r_b);
        let p_cur = seg.prefix_weight(r_nr);
        if p_cur != E4::ZERO {
            let cols = if next.is_none() { len } else { r_blk };
            let log_r = cols.next_power_of_two().ilog2() as usize;
            let cols_tail = if next.is_some() {
                len - (self.m_cur - 1) * r_blk
            } else {
                cols
            };
            let blocks = eq_e4(&r_nr[log_r..log_r + log_m]);
            if cols_tail < cols {
                if self.m_cur > 1 {
                    let full_eq = e4_dot(&eq_rb[..self.m_cur - 1], &blocks[..self.m_cur - 1]);
                    batch.add_prefix(cols, scale.mul(p_cur).mul(full_eq), &self.eta);
                }
                let last = self.m_cur - 1;
                let log_tail = cols_tail.next_power_of_two().ilog2() as usize;
                let mut suffix = E4::ONE;
                for &rv in &r_nr[log_tail..log_r] {
                    suffix = suffix.mul(E4::ONE.sub(rv));
                }
                let tail_eq = eq_rb[last].mul(blocks[last]).mul(suffix);
                batch.add_prefix(cols_tail, scale.mul(p_cur).mul(tail_eq), &self.eta);
            } else {
                let block_eq = e4_dot(&eq_rb[..self.m_cur], &blocks[..self.m_cur]);
                batch.add_prefix(cols, scale.mul(p_cur).mul(block_eq), &self.eta);
            }
        }
        let c_dot = e4_dot(u, eq_nc);
        match next {
            Some(next) => {
                let p_next = next.prefix_weight(r_nr);
                if p_next == E4::ZERO {
                    return E4::ZERO;
                }
                let blocks = eq_e4(&r_nr[..log_m]);
                let j_dot = e4_dot(&eq_rb[..self.m_cur], &blocks[..self.m_cur]);
                let planes = digit_dot(&eq_e4(&r_nr[log_m..log_m + 6]), &self.eta);
                p_next.mul(j_dot).mul(planes).mul(c_dot)
            }
            None => {
                let p_low = low.prefix_weight(r_nr);
                if p_low == E4::ZERO {
                    return E4::ZERO;
                }
                p_low.mul(low_dot(&eq_e4(&r_nr[..low.log_align]), &self.eta)).mul(c_dot)
            }
        }
    }
}

/// The 46-bit indices of one leaf column image, from its serialized rings.
pub fn column_image(rings: &[Ring60]) -> Option<[Ring60; PCS_RANK]> {
    if rings.len() != IMAGE_RINGS {
        return None;
    }
    let (high, low) = rings.split_at(PCS_RANK);
    if high.iter().flatten().any(|&v| v >> 32 != 0)
        || low.iter().flatten().any(|&v| v >> (2 * LEAF_DROP) != 0)
    {
        return None;
    }
    Some(core::array::from_fn(|k| {
        core::array::from_fn(|i| {
            let pair = low[k / 2][i] >> (LEAF_DROP * (k as u32 % 2));
            (high[k][i] << LEAF_DROP) | (pair & ((1 << LEAF_DROP) - 1))
        })
    }))
}

/// Serialize the 46-bit indices of one column image.
pub fn column_rings(image: &[Ring60; PCS_RANK]) -> [Ring60; IMAGE_RINGS] {
    core::array::from_fn(|r| {
        core::array::from_fn(|i| {
            if r < PCS_RANK {
                image[r][i] >> LEAF_DROP
            } else {
                let k = 2 * (r - PCS_RANK);
                let mask = (1 << LEAF_DROP) - 1;
                (image[k][i] & mask) | ((image[k + 1][i] & mask) << LEAF_DROP)
            }
        })
    })
}

/// The opening left for the terminal: a witness `X` of `width` rings and a
/// remainder `L` of [LEAF_LOW_RINGS] rings with
/// `A[.., ..width] X - L = root` and `X(point) = value`.
pub struct Leaf {
    pub width: usize,
    /// Field coefficients, not rounded indices.
    pub root: [Ring60; PCS_RANK],
    pub point: Vec<E4>,
    pub value: E4,
    pub coins: Vec<[i8; PM60_D]>,
}

/// Fold the public parts of a leaf opening. `images` holds the serialized
/// column images of a vector of `s` rings, already bound by the transcript,
/// and `partials` the evaluation of every column over its ring variables.
pub fn leaf_claim(
    tr: &mut Transcript,
    images: &[Ring60],
    s: usize,
    partials: &[[E4; PM60_D]],
    point: &[E4],
    value: E4,
) -> Option<Leaf> {
    let (ring_bits, col_bits) = leaf_bits(s);
    let columns = s.div_ceil(COLUMN);
    if s == 0
        || s > LEAF_MAX
        || partials.len() != columns
        || images.len() != columns * IMAGE_RINGS
        || point.len() != 6 + ring_bits + col_bits
    {
        return None;
    }
    let coeff = eq_e4(&point[..6]);
    let cols = eq_e4(&point[6 + ring_bits..]);
    let sum = partials
        .iter()
        .zip(cols)
        .fold(E4::ZERO, |sum, (z, w)| sum.add(w.mul(e4_dot(&coeff, z))));
    if sum != value {
        return None;
    }
    let coins = fold_challenges(tr, b"layer/leaf-fold", columns);
    let c: Vec<Ring60> = coins.iter().map(|v| slots60(&v.map(i64::from))).collect();
    let product = |mut f: Vec<Ring60>| {
        for x in &mut f {
            transform_ring60(x, false);
        }
        let mut y = inner60(&c, &f);
        transform_ring60(&mut y, true);
        y
    };
    // A x_j - low_j = 2^14 index_j + 2^13 for a centered remainder low_j.
    let mut fields = Vec::with_capacity(columns);
    for chunk in images.chunks_exact(IMAGE_RINGS) {
        fields.push(column_image(chunk)?.map(|ring| {
            ring.map(|v| add60(mul60(canon60(v), 1 << LEAF_DROP), 1 << (LEAF_DROP - 1)))
        }));
    }
    let root = core::array::from_fn(|k| product(fields.iter().map(|image| image[k]).collect()));
    let mut next = point[..6 + ring_bits].to_vec();
    for x in &mut next[..6] {
        *x = tr.draw_e4(b"layer/leaf-coeff");
    }
    let limbs: [Ring60; 4] =
        core::array::from_fn(|k| product(partials.iter().map(|z| z.map(|x| x.0[k])).collect()));
    let folded: [E4; PM60_D] = core::array::from_fn(|i| E4(core::array::from_fn(|k| limbs[k][i])));
    Some(Leaf {
        width: 1 << ring_bits,
        root,
        value: e4_dot(&eq_e4(&next[..6]), &folded),
        point: next,
        coins,
    })
}

/// Verify the opening of a committed vector of `s_cur` rings at `r_cur`.
/// `commitment` is its tree root or its column images, already bound by the
/// caller's transcript, and `extra` is as in [Layer::new] for this vector.
/// Later commitments are consumed from `roots`, messages from `cursor`.
/// The range of the first vector itself is the caller's to check.
pub fn verify(
    key: &PcsKey,
    tr: &mut Transcript,
    roots: &mut &[Ring60],
    cursor: &mut E4Cursor<'_>,
    mut s_cur: usize,
    mut extra: usize,
    commitment: &[Ring60],
    mut r_cur: Vec<E4>,
    mut val_cur: E4,
) -> Option<Leaf> {
    if s_cur == 0 || s_cur > MAX_RINGS || commitment.len() != commitment_rings(s_cur) {
        return None;
    }
    let mut commitment = commitment.to_vec();
    while s_cur > LEAF_MAX {
        let lay = Layer::new(s_cur, extra)?;
        extra = 0;
        let u_cur: [Ring60; PCS_RANK] = commitment.as_slice().try_into().ok()?;
        let log_r = lay.r_blk.ilog2() as usize;
        let log_m = lay.m_pad.ilog2() as usize;
        if r_cur.len() != 6 + log_r + log_m {
            return None;
        }
        let r_coeff: [E4; 6] = r_cur[..6].try_into().ok()?;
        let r_row = &r_cur[6..6 + log_r];
        let r_col = &r_cur[6 + log_r..];

        // The partial evaluations are bound before the fold challenges,
        // and the next vector before every other challenge of the layer.
        let (uz, rest) = roots.split_at_checked(PCS_RANK)?;
        *roots = rest;
        let u_z: [Ring60; PCS_RANK] = uz.try_into().ok()?;
        tr.absorb_rings(b"layer/u-z", &u_z);
        let c = fold_challenges(tr, b"layer/fold", lay.m);
        let (next, rest) = roots.split_at_checked(commitment_rings(lay.total))?;
        *roots = rest;
        tr.absorb_rings(b"layer/next", next);
        let lookup = lay.range.verify(tr, cursor)?;

        let r_fold: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"layer/fold-coeff"));
        let eta_cm: [E4; PCS_RANK] = core::array::from_fn(|_| tr.draw_e4(b"layer/eta"));
        let gamma = tr.draw_e4(b"layer/batch");
        let u_fold: [E4; PM60_D] = eq_e4(&r_fold).try_into().unwrap();
        let t_checks = TreeCheck::draw_all(tr, &lay.t);
        let z_checks = TreeCheck::draw_all(tr, &lay.z);

        // Targets. Commit: A w - sum_j c_j T_j = 0. Fold: the partial
        // evaluation of w is sum_j c_j Z_j. Eval: the Z_j give the claim.
        let shift = ones_dot(&sum_challenges(&c), &u_fold);
        let offset = E4([OFFSET; 4]);
        let eq_col = eq_e4(r_col);
        let eq_coeff: [E4; PM60_D] = eq_e4(&r_coeff).try_into().unwrap();
        let eval_shift = e4_sum(&eq_col[..lay.m]).mul(e4_sum(&eq_coeff)).mul(offset);
        let mut terms = vec![
            shift.mul(e4_sum(&eta_cm)).scale(OFFSET),
            shift.mul(offset),
            val_cur.sub(eval_shift),
        ];
        for (checks, levels, root) in [(&t_checks, &lay.t, &u_cur), (&z_checks, &lay.z, &u_z)] {
            for (d, check) in checks.iter().enumerate() {
                terms.push(check.target(&u_fold, (d + 1 == levels.len()).then_some(root)));
            }
        }
        terms.push(lookup.target);
        let target = terms.iter().rev().fold(E4::ZERO, |acc, &t| acc.mul(gamma).add(t));

        let (r_next, claim) = run_e4_sumcheck(tr, cursor, b"pcs/sc", lay.vars(), target)?;
        let val_next = cursor.next_e4()?;
        tr.absorb_e4(&val_next);

        // The same linear form at the sumcheck point.
        let eq_nc: [E4; PM60_D] = eq_e4(&r_next[..6]).try_into().unwrap();
        let r_nr = &r_next[6..];
        let kernel = negacyclic_kernel(&eq_nc, &u_fold);
        let mut batch = PrefixBatch::new();
        let mut weights = Vec::with_capacity(terms.len());

        let p_w = lay.w.prefix_weight(r_nr);
        let plane_bits = &r_nr[log_r..lay.w.log_align];
        let fold_weight = lay.fold_weights()[..lay.w_planes]
            .iter()
            .enumerate()
            .fold(E4::ZERO, |acc, (p, &weight)| {
                acc.add(eq_bits_e4(plane_bits, p).scale(weight))
            })
            .mul(p_w);
        let (t0, z0) = (lay.t[0].0, lay.z[0].0);
        let (p_t0, p_z0) = (t0.prefix_weight(r_nr), z0.prefix_weight(r_nr));
        let blocks = eq_e4(&r_nr[..log_m]);
        let challenge_dot = e4_dot(&mix_challenges(&c, &blocks), &kernel);
        let z_planes = digit_dot(
            &eq_e4(&r_nr[log_m..log_m + 5]),
            &[0, 1, 2, 3].map(|i| E4(core::array::from_fn(|l| u64::from(l == i)))),
        );

        batch.add_prefix(lay.r_blk, fold_weight, &eta_cm);
        let t_planes = digit_dot(&eq_e4(&r_nr[log_m..log_m + 6]), &eta_cm);
        weights.push(E4::ZERO.sub(p_t0.mul(t_planes).mul(challenge_dot)));
        let rows = eq_e4(r_row);
        let row_dot = e4_dot(&rows[..lay.r_blk], &eq_e4(&r_nr[..log_r])[..lay.r_blk]);
        weights.push(
            fold_weight
                .mul(row_dot)
                .mul(e4_dot(&u_fold, &eq_nc))
                .sub(p_z0.mul(z_planes).mul(challenge_dot)),
        );
        let col_dot = e4_dot(&eq_col[..lay.m], &blocks[..lay.m]);
        weights.push(p_z0.mul(col_dot).mul(z_planes).mul(e4_dot(&eq_coeff, &eq_nc)));

        let mut g_pow = gamma.mul(gamma).mul(gamma);
        for (checks, levels, low) in [(&t_checks, &lay.t, lay.t_low), (&z_checks, &lay.z, lay.z_low)] {
            for (d, check) in checks.iter().enumerate() {
                let next = levels.get(d + 1).map(|level| level.0);
                let digits =
                    check.weights(&mut batch, g_pow, &u_fold, &eq_nc, r_nr, levels[d], next, low);
                weights.push(E4::ZERO.sub(digits));
                g_pow = g_pow.mul(gamma);
            }
        }
        weights.push(lookup.eval(&lay.range, &r_next));
        let l_eval = weights
            .iter()
            .rev()
            .fold(E4::ZERO, |acc, &w| acc.mul(gamma).add(w))
            .add(key.eval_prefix_batched(&batch, r_nr, &kernel));
        if l_eval.mul(val_next) != claim {
            return None;
        }
        s_cur = lay.total;
        commitment = next.to_vec();
        r_cur = r_next;
        val_cur = val_next;
    }

    let columns = s_cur.div_ceil(COLUMN);
    let mut partials = vec![[E4::ZERO; PM60_D]; columns];
    for v in partials.iter_mut().flatten() {
        *v = cursor.next_e4()?;
        tr.absorb_e4(v);
    }
    leaf_claim(tr, &commitment, s_cur, &partials, &r_cur, val_cur)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_supported_size_shrinks_to_a_leaf() {
        let mut s = LEAF_MAX + 1;
        while s <= MAX_RINGS {
            let lay = Layer::new(s, 0).unwrap_or_else(|| panic!("no layer at {s}"));
            assert!(lay.total < s && lay.fold_exp <= MAX_FOLD_EXP, "{s}");
            assert_eq!(lay.r_blk * lay.m_pad, s.next_power_of_two());
            assert_eq!(lay.vars(), 6 + lay.total.next_power_of_two().ilog2() as usize);
            assert_eq!(lay.range.hist, lay.hist.offset);
            let mut used = vec![(lay.w.offset, lay.w.len), (lay.hist.offset, lay.hist.len)];
            used.extend([lay.t_low, lay.z_low].map(|seg| (seg.offset, seg.len)));
            used.extend(lay.t.iter().chain(&lay.z).map(|level| (level.0.offset, level.0.len)));
            used.sort();
            for pair in used.windows(2) {
                assert!(pair[0].0 + pair[0].1 <= pair[1].0, "{s}");
            }
            assert!(used.last().is_some_and(|x| x.0 + x.1 <= lay.total));
            assert_eq!(lay.hist.len, lay.range.hist_rings());
            s = if s <= 70_000 { s + 1 } else { lay.m * lay.r_blk + 1 };
        }
        assert!(Layer::new(LEAF_MAX, 0).is_none());
        assert!(Layer::new(MAX_RINGS + 1, 0).is_none());
    }

    #[test]
    fn fold_planes_cover_eight_standard_deviations_and_no_more_than_twice() {
        for blocks in [1usize, 2, 8, 9, 500, 2048, 2049, 8192] {
            let e = fold_exponent(blocks).unwrap();
            let bound = 1u128 << (2 * (BITS - 1 + e));
            let need = 64 * 128 * blocks as u128 * (1 << (2 * (BITS - 1)));
            assert!(bound >= need && bound < 4 * need, "{blocks}");
        }
        assert_eq!(fold_exponent(2048), Some(12));
        assert_eq!(fold_exponent(MAX_BLOCKS), Some(MAX_FOLD_EXP));
        let lay = Layer::new(MAX_RINGS, 0).unwrap();
        assert_eq!((lay.w_planes, lay.fold_weights()), (3, [1, 2, 1 << 13]));
        assert!(lay.fold_bound() < (1 << 24) + (1 << 13));
    }

    #[test]
    fn column_images_round_trip_and_reject_wide_words() {
        let image: [Ring60; PCS_RANK] = core::array::from_fn(|k| {
            core::array::from_fn(|i| ((k as u64 * 0x9e37_79b9_7f4a + i as u64 * 77) << 7) & ((1 << 46) - 1))
        });
        let mut rings = column_rings(&image);
        assert_eq!(column_image(&rings), Some(image));
        rings[PCS_RANK][3] |= 1 << 28;
        assert!(column_image(&rings).is_none());
        rings[PCS_RANK][3] = 0;
        rings[0][0] = 1 << 32;
        assert!(column_image(&rings).is_none());
    }
}
