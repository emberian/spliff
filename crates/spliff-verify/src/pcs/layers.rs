//! Hiding small-radix openings. Above the leaf each logical ring has eight digit rings.
//! The first three variables select a digit, the next six a coefficient.
//! A masked linear reduction feeds a fused recomposition and vanishing
//! sumcheck. Internal tree levels are private inputs to the next layer.

pub mod logup;

use super::*;
use crate::{
    hiding::masks::{mask_terms, PadCodec},
    range,
};
use spliff_core::TerminalProfile;

/// Layout capacity. Every folded coefficient still has to fit a signed i16.
pub const MAX_BLOCKS: usize = 65_536;
/// The upper digit layers use four independent stripes of the same XOF matrix.
pub const MAX_WIDTH: usize = 4 * PCS_BLOCK;
pub const MAX_RINGS: usize = MAX_WIDTH * MAX_BLOCKS;
const COMPACT_BLOCKS: usize = 128;
pub const PLANES: usize = 8;
pub const COLUMN: usize = 512;
pub const COLUMN_VARS: usize = 6 + COLUMN.ilog2() as usize;
// Keep the upper radix-four cutoff independent of the final column width.
pub const LEAF_MAX: usize = 24_576;
pub const LEAF_LOW_RINGS: usize = PCS_RANK;
pub const BLIND_CAP: usize = 64;
/// Maximum. A single image uses just its live rings and two banks.
pub const LEAF_WIDTH: usize = BLIND_START + BLIND_CAP + MASK_CAP;
/// Tree tops commit logical rings before radix decomposition. All profiles
/// use the full statistical bank at this width, including on narrow W0.
pub const TREE_BLIND: usize = PadCodec::WIDE.blind_rings(PCS_RANK);
/// The leaf samples in two-bit units and packs them separately.
pub const BLIND: usize = PadCodec::blind_rings_for_bits(PCS_RANK, 2);
pub const PARTIAL_RINGS: usize = PadCodec::PARTIAL.coords();
/// Data and mask images have disjoint functional weights. Fresh blind
/// vectors occupy the same zero-weight key columns and add at the fold.
pub const BLIND_START: usize = COLUMN + PARTIAL_RINGS;
// Up to 13 columns, 19 linear variables and one partial masking round.
pub const MASK_CAP: usize = PadCodec::WIDE.rings(2 * 20);
pub const MASK_START: usize = LEAF_WIDTH - MASK_CAP;
pub const BLIND_PACK: usize = BLIND.div_ceil(MASK_START - BLIND_START);
const _: () = assert!(BLIND_PACK <= 6 && MASK_START - BLIND_START >= 64);
// Each coefficient of a quinary negacyclic product sums PM60_D terms.
// Folded data, partial digits, packed blinds and low digits fit i32,
// including the separate mask column added by the prover.
const _: () = {
    let terms = 13 * PM60_D;
    assert!(terms * 2 * 2048 + 16_384 <= i32::MAX as usize);
};
pub const DROP: u32 = 8;
// A row holds 64 low words followed by 64 packed 20-bit high parts.
// Only the complete batch is padded to a cascade ring boundary.
const HIGH_BITS: usize = 20;
const ROW_WORDS: usize = PM60_D + PM60_D * HIGH_BITS / 32;
pub const IMAGE_WORDS: usize = PCS_RANK * ROW_WORDS;
const _: () = assert!(DROP == 8 && PM60_D * HIGH_BITS % 32 == 0);

pub const fn image_rings(count: usize) -> usize {
    (count * IMAGE_WORDS).div_ceil(PM60_D)
}

pub fn blind_rings(profile: TerminalProfile) -> usize {
    match profile {
        TerminalProfile::StatisticalLhlZk | TerminalProfile::StatisticalLhlZk72 => BLIND,
        _ => 64,
    }
}

pub fn vars(s: usize) -> usize {
    6 + s.next_power_of_two().ilog2() as usize
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub data: usize,
    pub size: usize,
    pub narrow: bool,
}

impl Shape {
    pub fn new(data: usize, narrow: bool) -> Option<Self> {
        if data == 0 || data > MAX_RINGS / PLANES {
            return None;
        }
        let size = (data + PadCodec::WIDE.rings(2 * vars(data))) * PLANES;
        (size <= MAX_RINGS).then_some(Self { data, size, narrow })
    }
    pub fn leaf(self) -> bool {
        self.size <= LEAF_MAX
    }
    pub fn rounds(self) -> usize {
        if self.leaf() {
            logup::Layout::new(self).rounds()
        } else {
            vars(self.size)
        }
    }
    pub fn masks(self) -> usize {
        if self.leaf() {
            return 2 * self.rounds();
        }
        // Internal rounds also send one padded endpoint.
        range::degree(0, false) + (self.rounds() - 1) * range::degree(1, false) + 1
    }

    /// Root rings and E4 words from the first linear sumcheck through the leaf.
    pub(crate) fn opening_counts(mut self) -> Option<(usize, usize)> {
        let (mut roots, mut words) = (0, 0);
        loop {
            roots += self.roots();
            words += 2 * vars(self.data);
            if self.leaf() {
                return Some((roots, words + logup::Layout::new(self).words()));
            }
            words += self.masks();
            roots += PCS_RANK;
            self = Layer::new(self)?.next;
        }
    }
    pub fn roots(self) -> usize {
        if self.leaf() {
            image_rings(1 + logup::Layout::new(self).partials())
        } else {
            PCS_RANK
        }
    }
    pub fn offset(self) -> u64 {
        if self.leaf() {
            return logup::HALF as u64;
        }
        // sum_{d<7} 2*4^d, minus the binary sign offset on W0.
        if self.narrow {
            P60 - 5462
        } else {
            10922
        }
    }
}

/// Coefficients on logical rings. A linear sumcheck sends no clear
/// evaluation. Its end claim includes the value of its committed mask.
pub struct Linear<'a> {
    pub shape: Shape,
    pub point: &'a [E4],
    pub scale: E4,
    pub pads: Vec<[E4; PM60_D]>,
    pub target: E4,
}

impl<'a> Linear<'a> {
    pub fn new(shape: Shape, point: &'a [E4], scale: E4, claim: E4) -> Self {
        let terms = mask_terms(point, E4::ZERO, 0)
            .scale(E4::ZERO.sub(E4::ONE))
            .terms;
        let pads = PadCodec::WIDE.weight_rings(&terms, PadCodec::WIDE.rings(2 * point.len()));
        let sum = pads.iter().fold(
            scale.mul(crate::folded::lt_prefix_e4(shape.data, &point[6..])),
            |s, row| s.add(e4_sum(row)),
        );
        Self {
            shape,
            point,
            scale,
            pads,
            target: claim.sub(sum.scale(shape.offset())),
        }
    }
    pub fn eval(&self, r: &[E4]) -> E4 {
        let high = &r[9..];
        let mut weight = self
            .scale
            .mul(range::eq_points(&self.point[..6], &r[3..9]))
            .mul(range::eq_prefix(
                &self.point[6..],
                &high[..self.point.len() - 6],
                self.shape.data,
            ))
            .mul(eq_bits_e4(&high[self.point.len() - 6..], 0));
        let coeff = eq_e4(&r[3..9]);
        for (i, row) in self.pads.iter().enumerate() {
            weight = weight.add(eq_bits_e4(high, self.shape.data + i).mul(e4_dot(row, &coeff)));
        }
        weight.mul(crate::folded::pow_eq_e4(E4::from_scalar(4), &r[..3]))
    }
}

pub type Level = (AlignedSeg, usize, usize, usize);
pub struct Layer {
    pub r_blk: usize,
    pub m: usize,
    /// Physical plane stride. Small trees omit all dummy block indices.
    pub mp: usize,
    pub w: AlignedSeg,
    pub t: Vec<Level>,
    pub z: Vec<Level>,
    pub low: [AlignedSeg; 2],
    pub pads: usize,
    pub next: Shape,
}

impl Layer {
    /// At most 128 images use the ragged, one-level representation.
    /// The longest top still fits under the wide commitment key.
    pub fn compact(&self) -> bool {
        self.m <= COMPACT_BLOCKS
    }

    pub fn split(&self) -> usize {
        6 + self.r_blk.ilog2() as usize
    }

    pub fn new(shape: Shape) -> Option<Self> {
        if shape.leaf() {
            return None;
        }
        // Minimize r + 64 * size / r over power-of-two prefixes. Both
        // the folded vector and each block's image and partial expand
        // into eight planes. Doubling r wins above size = 2*r*r/64.
        let r_blk = match shape.size {
            ..=32_768 => 1024,
            ..=131_072 => 2048,
            ..=524_288 => 4096,
            _ => MAX_WIDTH,
        };
        let m = shape.size.div_ceil(r_blk);
        let n = PadCodec::WIDE.rings(shape.masks());
        if m <= COMPACT_BLOCKS {
            let (segs, mut total) = pack_aligned(&[r_blk, PCS_ULO_RINGS, PCS_ULO_RINGS]);
            // These two top levels are evaluated at their actual offsets.
            // Neither needs a power-of-two stride or a second tree level.
            let mut top = |len| {
                let seg = AlignedSeg {
                    offset: total,
                    len,
                    align: 1,
                    log_align: 0,
                };
                total += len;
                vec![(seg, len, len, 1)]
            };
            let t = top(PCS_GAMMA * m + n + TREE_BLIND);
            let z = top(PCS_Z_RINGS * m + TREE_BLIND);
            let pads = t[0].0.offset + PCS_GAMMA * m;
            let next = Shape::new(total, false)?;
            return (next.size < shape.size && t[0].1 <= MAX_WIDTH && z[0].1 <= MAX_WIDTH)
                .then_some(Self {
                    r_blk,
                    m,
                    mp: m,
                    w: segs[0],
                    t,
                    z,
                    low: [segs[1], segs[2]],
                    pads,
                    next,
                });
        }
        let mp = m.next_power_of_two();
        let mut t = aligned_tree_levels(PCS_GAMMA * mp);
        let mut z = aligned_tree_levels(PCS_Z_RINGS * mp);
        let start = t.last()?.0;
        t.last_mut()?.0 += n + TREE_BLIND;
        z.last_mut()?.0 += TREE_BLIND;
        let mut lens = vec![r_blk];
        lens.extend(t.iter().chain(&z).map(|x| x.0));
        lens.extend([PCS_ULO_RINGS; 2]);
        let (mut segs, mut total) = pack_aligned(&lens);
        // Reuse an alignment gap for the two low segments. In particular
        // this keeps the 64-block step below the 32-block boundary.
        let k = segs.len() - 2;
        let align = segs[k].align;
        for seg in &segs[..k] {
            let start = (seg.offset + seg.len).next_multiple_of(align);
            if start + 2 * align <= seg.offset + seg.align {
                // A smaller segment may already occupy the alignment gap.
                if segs[..k]
                    .iter()
                    .all(|s| s.offset + s.len <= start || s.offset >= start + 2 * align)
                {
                    segs[k].offset = start;
                    segs[k + 1].offset = start + align;
                    total = segs.iter().map(|s| s.offset + s.len).max()?;
                    break;
                }
            }
        }
        let mut it = segs.iter().copied();
        let w = it.next()?;
        let mut levels = |spec: Vec<(usize, usize, usize, usize)>| {
            spec.into_iter()
                .map(|(len, b, _, mp)| (it.next().unwrap(), len, b, mp))
                .collect::<Vec<_>>()
        };
        let t = levels(t);
        let z = levels(z);
        let pads = t.last()?.0.offset + start;
        let low = [it.next()?, it.next()?];
        let next = Shape::new(total, false)?;
        (next.size < shape.size).then_some(Self {
            r_blk,
            m,
            mp,
            w,
            t,
            z,
            low,
            pads,
            next,
        })
    }
}

pub fn leaf_width(data: usize) -> Option<usize> {
    let mut shape = Shape::new(data, true)?;
    while !shape.leaf() {
        shape = Layer::new(shape)?.next;
    }
    Some(logup::Layout::new(shape).width())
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
    // Each batch accumulates at most 15 canonical residues on top of
    // one reduced value. 16 * P60 fits in u64. The lookup is indexed
    // only by public transcript coins.
    let mut sums = [[0u64; 4]; PM60_D];
    for (polys, ws) in c.chunks(15).zip(weights.chunks(15)) {
        for (poly, &w) in polys.iter().zip(ws) {
            let twice = w.add(w);
            let table = [E4::ZERO.sub(twice), E4::ZERO.sub(w), E4::ZERO, w, twice];
            for (dst, &v) in sums.iter_mut().zip(poly) {
                let i = usize::from(v.wrapping_add(2) as u8);
                let term = table.get(i).unwrap_or(&E4::ZERO);
                for (x, y) in dst.iter_mut().zip(term.0) {
                    *x += y;
                }
            }
        }
        for x in sums.as_flattened_mut() {
            *x = red128_p60(u128::from(*x));
        }
    }
    sums.map(E4)
}

#[test]
fn batched_quinary_mixture_matches_scalar() {
    let mut tr = Transcript::cascade();
    let coins = fold_challenges(&mut tr, b"check", 97);
    let mut weights = draw_e4_vec(&mut tr, b"weights", 97);
    weights[..16].fill(E4([P60 - 1; 4]));
    for n in [0, 1, 14, 15, 16, 30, 97] {
        let mut expected = [E4::ZERO; PM60_D];
        for (poly, &w) in coins[..n].iter().zip(&weights) {
            for (dst, &v) in expected.iter_mut().zip(poly) {
                *dst = dst.add(w.scale(signed60(i128::from(v))));
            }
        }
        assert_eq!(mix_challenges(&coins[..n], &weights), expected);
    }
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

/// A tree layer sends just the single padded endpoint. The next linear
/// batch checks both W(r)+factor*q and the residual on the Libra pads.
pub struct Endpoint {
    pub r: Vec<E4>,
    pub value: E4,
    pub terms: Vec<(u32, E4)>,
}
impl Endpoint {
    pub fn new(tr: &mut Transcript, r: Vec<E4>, claim: E4, w: E4, at: E4) -> Self {
        tr.absorb_e4(&w);
        let mix = tr.draw_e4(b"radix/endpoint");
        let mut terms = range::mask_weights(&r, false);
        for (_, k) in &mut terms {
            *k = k.mul(mix);
        }
        terms.push((terms.len() as u32, range::p2(r[0])));
        Self {
            r,
            value: w.add(mix.mul(claim.sub(at))),
            terms,
        }
    }
}

pub struct Checks {
    pub u: [E4; PM60_D],
    pub eta: [E4; PCS_RANK],
    pub gamma: E4,
    pub trees: [Vec<TreeCheckParams>; 2],
    pub target: E4,
}

impl Checks {
    pub fn new(
        tr: &mut Transcript,
        lay: &Layer,
        c: &[[i8; PM60_D]],
        end: &Endpoint,
        roots: [&[Ring60; PCS_RANK]; 2],
    ) -> Self {
        let u = eq_e4(&draw_e4_vec(tr, b"layer/fold-coeff", 6))
            .try_into()
            .unwrap();
        let eta = core::array::from_fn(|_| tr.draw_e4(b"layer/eta"));
        let gamma = tr.draw_e4(b"layer/batch");
        let shift = ones_dot(&sum_challenges(c), &u);
        let offset = E4([DIGIT_OFFSET; 4]);
        let mut target = shift
            .mul(e4_sum(&eta))
            .scale(DIGIT_OFFSET)
            .add(gamma.mul(shift.mul(offset)));
        let mut g = gamma.mul(gamma);
        let live = crate::folded::lt_prefix_e4(lay.m, &end.r[lay.split()..]);
        target = target.add(g.mul(end.value.sub(live.mul(offset))));
        let trees = core::array::from_fn(|i| {
            let levels = [&lay.t, &lay.z][i];
            levels
                .iter()
                .enumerate()
                .map(|(j, &(_, len, b, mp))| {
                    let top = j + 1 == levels.len();
                    let check = TreeCheckParams::draw_with_u(
                        tr,
                        mp,
                        if top { 1 } else { len.div_ceil(b) },
                        u,
                    );
                    g = g.mul(gamma);
                    target = target.add(g.mul(check.rhs_const(top.then_some(roots[i]))));
                    check
                })
                .collect()
        });
        Self {
            u,
            eta,
            gamma,
            trees,
            target,
        }
    }

    /// Evaluate the batched linear functional on the next layer at r.
    pub fn eval(
        &self,
        key: &PcsKey,
        lay: &Layer,
        c: &[[i8; PM60_D]],
        end: &Endpoint,
        r: &[E4],
    ) -> E4 {
        let coeff = eq_e4(&r[..6]).try_into().unwrap();
        let high = &r[6..];
        let kernel = negacyclic_kernel(&coeff, &self.u);
        let mut batch = PrefixBatch::new();
        let pw = lay.w.prefix_weight(high);
        batch.add_prefix(lay.r_blk, pw, &self.eta);
        let tc = lay.t[0].0;
        let zc = lay.z[0].0;
        let (row, cols) = end.r[6..].split_at(lay.split() - 6);
        let g = self.gamma;
        let dense = lay.compact().then(|| eq_e4(high));
        let (images, partial) = if let Some(eq) = &dense {
            // With a ragged stride, plane and block weights no longer
            // factor. Evaluate only the live positions of each plane.
            let dot = |seg: AlignedSeg, basis: &[E4], j: usize| {
                let mut v = E4::ZERO;
                for (k, &b) in basis.iter().enumerate() {
                    for (d, p) in DIGIT_POWERS.into_iter().enumerate() {
                        let i = seg.offset + (k * PCS_DIGITS + d) * lay.m + j;
                        v = v.add(eq[i].mul(b).scale(p));
                    }
                }
                v
            };
            let col_weights = eq_e4(cols);
            let mut partial = E4::ZERO;
            let weights: Vec<_> = (0..lay.m)
                .map(|j| {
                    let z = dot(zc, &BASIS, j);
                    partial = partial.add(z.mul(col_weights[j]));
                    dot(tc, &self.eta, j).add(g.mul(z))
                })
                .collect();
            (e4_dot(&mix_challenges(c, &weights), &kernel), partial)
        } else {
            let log = lay.mp.ilog2() as usize;
            let blocks = &high[..log];
            let t = tc
                .prefix_weight(high)
                .mul(digit_plane_dot(&eq_e4(&high[log..tc.log_align]), &self.eta));
            let z = zc
                .prefix_weight(high)
                .mul(digit_plane_dot(&eq_e4(&high[log..zc.log_align]), &BASIS));
            let challenges = e4_dot(&mix_challenges(c, &eq_e4(blocks)), &kernel);
            (
                t.add(g.mul(z)).mul(challenges),
                z.mul(range::eq_prefix(cols, blocks, lay.m)),
            )
        };
        let mut sum = g
            .mul(pw)
            .mul(range::eq_points(row, &high[..row.len()]))
            .mul(e4_dot(&self.u, &coeff))
            .sub(images);
        let mut power = g.mul(g);
        let eval = partial.mul(range::eq_points(&end.r[..6], &r[..6]));
        let pads = PadCodec::WIDE.weights_eval(&end.terms, lay.pads, &coeff, high);
        sum = sum.add(power.mul(eval.add(pads)));
        for (i, levels) in [&lay.t, &lay.z].into_iter().enumerate() {
            for (j, p) in self.trees[i].iter().enumerate() {
                power = power.mul(g);
                let (seg, len, b, mp) = levels[j];
                if let Some(eq) = &dense {
                    batch.add_extra(
                        len,
                        p.eta.map(|e| e.mul(power)),
                        eq[seg.offset..][..len].to_vec(),
                    );
                    let lo = lay.low[i];
                    let rhs = ulo_plane_dot(&eq[lo.offset..][..lo.len], &p.eta)
                        .mul(e4_dot(&self.u, &coeff));
                    sum = sum.sub(power.mul(rhs));
                    continue;
                }
                let next = levels.get(j + 1).map(|v| v.0);
                let rhs = p.accumulate_prefix(
                    &mut batch,
                    power,
                    &coeff,
                    high,
                    seg,
                    len,
                    b,
                    mp,
                    next,
                    next.is_none().then_some(lay.low[i]),
                );
                sum = sum.sub(power.mul(rhs));
            }
        }
        sum.add(key.eval_prefix_batched(&batch, high, &kernel))
    }
}

pub const BASIS: [E4; 4] = [
    E4([1, 0, 0, 0]),
    E4([0, 1, 0, 0]),
    E4([0, 0, 1, 0]),
    E4([0, 0, 0, 1]),
];

pub struct Leaf {
    pub root: [Ring60; PCS_RANK],
    pub weights: Vec<[E4; PM60_D]>,
    pub value: E4,
}

/// Encode the 52-bit indices without changing the rounding interval.
pub fn leaf_image(full: &[Ring60; PCS_RANK]) -> [u64; IMAGE_WORDS] {
    let mut words = [0; IMAGE_WORDS];
    for (row, dst) in full.iter().zip(words.chunks_exact_mut(ROW_WORDS)) {
        let (low, high) = dst.split_at_mut(PM60_D);
        for (i, &v) in row.iter().enumerate() {
            let index = v >> DROP;
            low[i] = index & 0xffff_ffff;
            let bit = i * HIGH_BITS;
            let hi = (index >> 32) << (bit % 32);
            high[bit / 32] |= hi & 0xffff_ffff;
            if bit % 32 + HIGH_BITS > 32 {
                high[bit / 32 + 1] |= hi >> 32;
            }
        }
    }
    words
}

fn leaf_index(row: &[u64], i: usize) -> u64 {
    let bit = i * HIGH_BITS;
    let j = PM60_D + bit / 32;
    let mut high = row[j];
    if bit % 32 + HIGH_BITS > 32 {
        high |= row[j + 1] << 32;
    }
    row[i] | (((high >> (bit % 32)) & 0xf_ffff) << 32)
}

fn leaf_words(images: &[Ring60], count: usize) -> Option<&[u64]> {
    if images.len() != image_rings(count) {
        return None;
    }
    let (words, pad) = images.as_flattened().split_at(count * IMAGE_WORDS);
    let last = (P60 - 1) >> DROP;
    (pad.iter().all(|&v| v == 0)
        && words.iter().all(|&v| v <= u32::MAX as u64)
        && words
            .chunks_exact(ROW_WORDS)
            .all(|row| (0..PM60_D).all(|i| leaf_index(row, i) <= last)))
    .then_some(words)
}

fn leaf_row(words: &[u64], k: usize) -> Ring60 {
    let row = &words[k * ROW_WORDS..][..ROW_WORDS];
    core::array::from_fn(|i| canon60((leaf_index(row, i) << DROP) + (1 << (DROP - 1))))
}

#[test]
fn leaf_words_are_canonical_truncations() {
    let mut full = [[0; PM60_D]; PCS_RANK];
    for (k, r) in full.iter_mut().enumerate() {
        for (i, v) in r.iter_mut().enumerate() {
            *v = ((k * PM60_D + i) as u64 * 0x1234_5678_9abcd) % P60;
        }
        r[0] = P60 - 1;
        r[1] = 0;
    }
    let image = leaf_image(&full);
    for (row, src) in image.chunks_exact(ROW_WORDS).zip(full) {
        for (i, v) in src.into_iter().enumerate() {
            assert_eq!(leaf_index(row, i), v >> DROP);
        }
    }
    assert_eq!(leaf_row(&image, 0)[0], 15);
    assert_eq!(leaf_row(&image, 0)[1], 128);
    assert_eq!(image_rings(14) * PM60_D * 4, 69_888);
    for count in [1, 2, 3, 13, 14] {
        let mut batch = vec![[0; PM60_D]; image_rings(count)];
        for dst in batch.as_flattened_mut().chunks_exact_mut(IMAGE_WORDS) {
            dst.copy_from_slice(&image);
        }
        assert_eq!(
            leaf_words(&batch, count).unwrap().len(),
            count * IMAGE_WORDS
        );
        assert!(leaf_words(&batch[1..], count).is_none());
        if count % 2 == 1 {
            batch.as_flattened_mut()[count * IMAGE_WORDS] = 1;
            assert!(leaf_words(&batch, count).is_none());
            batch.as_flattened_mut()[count * IMAGE_WORDS] = 0;
        }
        batch[0][0] += 1;
        assert!(leaf_words(&batch, count).is_none());
        batch[0][0] = 1 << 32;
        assert!(leaf_words(&batch, count).is_none());
    }
}

/// The linear endpoint uses a direct image for a single column. For
/// multiple columns, the last variable x checks (1-x) L(r) (W(r)+xQ).
/// The quinary coins are sampled only after the masked partials are bound.
pub fn finish_leaf(
    tr: &mut Transcript,
    images: &[Ring60],
    point: &[E4],
    claim: E4,
    partials: &[[E4; PM60_D]],
    shape: Shape,
    scale: E4,
) -> Option<(Leaf, Vec<[i8; PM60_D]>)> {
    if !shape.leaf()
        || point.len() != shape.rounds()
        || partials.len() != logup::Layout::new(shape).partials()
    {
        return None;
    }
    let n = partials.len();
    let images = leaf_words(images, n + 1)?;
    let layout = logup::Layout::new(shape);
    let mut weights = vec![[E4::ZERO; PM60_D]; layout.width()];
    let mut terms = mask_terms(point, claim, 0)
        .scale(E4::ZERO.sub(E4::ONE))
        .terms;
    if n == 0 {
        let root = core::array::from_fn(|k| leaf_row(images, k));
        for (dst, w) in weights[..layout.rings()]
            .as_flattened_mut()
            .iter_mut()
            .zip(eq_e4(point))
        {
            *dst = scale.mul(w);
        }
        let bank = &mut weights[layout.rings() + BLIND_CAP..];
        bank.copy_from_slice(&PadCodec::WIDE.weight_rings(&terms, bank.len()));
        return Some((
            Leaf {
                root,
                weights,
                value: claim,
            },
            Vec::new(),
        ));
    }
    let (&x, r) = point.split_last()?;
    if x == E4::ZERO || x == E4::ONE {
        return None;
    }
    let cols = eq_e4(&r[COLUMN_VARS..]);
    let coeff = eq_e4(&r[..6]);
    let w = partials
        .iter()
        .zip(cols)
        .fold(E4::ZERO, |s, (z, a)| s.add(a.mul(e4_dot(&coeff, z))));
    let residual = claim.sub(E4::ONE.sub(x).mul(scale).mul(w));
    for v in partials.iter().flatten() {
        tr.absorb_e4(v);
    }
    let coins = fold_challenges(tr, b"radix/leaf-fold", n);
    let mut fold = LeafProduct::new(&coins);
    // Decode directly into the transform scratch, one key row at a time.
    let (data, mask) = images.split_at(n * IMAGE_WORDS);
    let root = core::array::from_fn(|k| {
        let f = fold.product(
            data.chunks_exact(IMAGE_WORDS)
                .map(|words| leaf_row(words, k)),
        );
        let m = leaf_row(mask, k);
        core::array::from_fn(|i| add60(f[i], m[i]))
    });
    let u = eq_e4(&draw_e4_vec(tr, b"radix/leaf-coeff", 6));
    let mix = tr.draw_e4(b"radix/leaf-batch");
    let value = e4_dot(&u, &fold.partials(partials)).add(mix.mul(residual));
    for (row, e) in weights.iter_mut().zip(eq_e4(&r[6..COLUMN_VARS])) {
        *row = core::array::from_fn(|i| u[i].mul(e));
    }
    for (j, row) in weights[COLUMN..COLUMN + PARTIAL_RINGS]
        .iter_mut()
        .enumerate()
    {
        let codec = PadCodec::PARTIAL;
        let k = x.mul(codec.weight(j / codec.digits, j % codec.digits));
        *row = core::array::from_fn(|i| u[i].mul(k));
    }
    for (_, k) in &mut terms {
        *k = k.mul(mix);
    }
    weights[MASK_START..MASK_START + MASK_CAP]
        .copy_from_slice(&PadCodec::WIDE.weight_rings(&terms, MASK_CAP));
    Some((
        Leaf {
            root,
            weights,
            value,
        },
        coins,
    ))
}

pub fn verify(
    key: &PcsKey,
    tr: &mut Transcript,
    roots: &mut &[Ring60],
    io: &mut E4Cursor<'_>,
    mut shape: Shape,
    first: &[Ring60],
    mut point: Vec<E4>,
    mut scale: E4,
    mut claim: E4,
) -> Option<Leaf> {
    let mut commitment = first;
    loop {
        if point.len() != vars(shape.data) || commitment.len() != shape.roots() {
            return None;
        }
        let mut timer = crate::profile::Span::new("range");
        let linear = Linear::new(shape, &point, scale, claim);
        if shape.leaf() {
            timer.next("leaf");
            let layout = logup::Layout::new(shape);
            let coins = logup::challenges(tr)?;
            let mut session = crate::links::protocol::Session::verify(io);
            let form = logup::reduce(tr, &mut session, None, layout, coins, linear.target)?;
            let (r, end) = run_e4_sumcheck(tr, io, b"pcs/sc", shape.rounds(), form.target)?;
            let scale = form.eval(&linear, &r[..vars(layout.rings())]);
            let mut z = vec![[E4::ZERO; PM60_D]; layout.partials()];
            for v in z.iter_mut().flatten() {
                *v = io.next_e4()?;
            }
            return Some(finish_leaf(tr, commitment, &r, end, &z, shape, scale)?.0);
        }
        let vanish = range::Vanish::draw(tr, vars(shape.size), shape.narrow);
        let (r, end) = range::verify(tr, io, linear.target, shape.rounds(), false)?;
        timer.next("layer_checks");
        let w = io.next_e4()?;
        let at = vanish.at(&r, linear.eval(&r), w);
        let endpoint = Endpoint::new(tr, r, end, w, at);
        let lay = Layer::new(shape)?;
        let (uz, rest) = roots.split_at_checked(PCS_RANK)?;
        tr.absorb_rings(b"layer/u-z", uz);
        let c = fold_challenges(tr, b"layer/fold", lay.m);
        let (next, rest) = rest.split_at_checked(lay.next.roots())?;
        *roots = rest;
        tr.absorb_rings(b"layer/next", next);
        let checks = Checks::new(
            tr,
            &lay,
            &c,
            &endpoint,
            [commitment.try_into().ok()?, uz.try_into().ok()?],
        );
        shape = lay.next;
        (point, claim) = run_e4_sumcheck(tr, io, b"pcs/sc", vars(shape.data), checks.target)?;
        timer.next("eval");
        scale = checks.eval(key, &lay, &c, &endpoint, &point);
        commitment = next;
    }
}
