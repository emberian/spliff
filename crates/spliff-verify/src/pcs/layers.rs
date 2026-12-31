//! Hiding small-radix openings. Each logical ring has eight digit rings.
//! The first three variables select a digit, the next six a coefficient.
//! A masked linear reduction feeds a fused recomposition and vanishing
//! sumcheck. Internal tree levels are private inputs to the next layer.

use super::*;
use crate::{
    hiding::masks::{mask_terms, PadCodec},
    range,
};
use spliff_core::TerminalProfile;

pub const MAX_BLOCKS: usize = 8192;
pub const MAX_RINGS: usize = PCS_BLOCK * MAX_BLOCKS;
pub const PLANES: usize = 8;
pub const COLUMN: usize = 64;
pub const LEAF_MAX: usize = 131072;
pub const LEAF_LOW_RINGS: usize = PCS_RANK;
pub const LEAF_WIDTH: usize = 256 - LEAF_LOW_RINGS;
/// Size the statistical tree bank for the worst nonempty CRT support.
pub const BLIND: usize = PadCodec::blind_rings_for_bits(PCS_RANK, 2);
pub const PARTIAL_RINGS: usize = PadCodec::PARTIAL.coords();
/// Data and mask images have disjoint functional weights. Fresh blind
/// vectors occupy the same zero-weight key columns and add at the fold.
pub const BLIND_START: usize = COLUMN + PARTIAL_RINGS;
pub const MASK_CAP: usize = 30;
pub const MASK_START: usize = LEAF_WIDTH - MASK_CAP;
const _: () = assert!((MASK_START - BLIND_START) * 3 >= BLIND);
pub const DROP: u32 = 8;
pub const IMAGE: usize = 2 * PCS_RANK;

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
        // Reserve one full column even for tiny synthetic openings.
        let size = ((data + PadCodec::WIDE.rings(2 * vars(data))) * PLANES).max(COLUMN);
        (size <= MAX_RINGS).then_some(Self { data, size, narrow })
    }
    pub fn leaf(self) -> bool {
        self.size <= LEAF_MAX
    }
    pub fn rounds(self) -> usize {
        vars(self.size) + usize::from(self.leaf())
    }
    pub fn masks(self) -> usize {
        // Internal rounds also send one padded endpoint.
        let leaf = self.leaf();
        range::degree(0, leaf) + (self.rounds() - 1) * range::degree(1, leaf) + usize::from(!leaf)
    }

    /// Root rings and E4 words from the first linear sumcheck through the leaf.
    pub(crate) fn opening_counts(mut self) -> Option<(usize, usize)> {
        let (mut roots, mut words) = (0, 0);
        loop {
            roots += self.roots();
            words += 2 * vars(self.data) + self.masks();
            if self.leaf() {
                return Some((roots, words + self.size.div_ceil(COLUMN) * PM60_D));
            }
            roots += PCS_RANK;
            self = Layer::new(self)?.next;
        }
    }
    pub fn roots(self) -> usize {
        if self.leaf() {
            (1 + self.size.div_ceil(COLUMN)) * IMAGE
        } else {
            PCS_RANK
        }
    }
    pub fn offset(self) -> u64 {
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
        let pads = PadCodec::WIDE.weight_rings(&terms, shape.size / PLANES - shape.data);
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
    pub m: usize,
    pub mp: usize,
    pub w: AlignedSeg,
    pub t: Vec<Level>,
    pub z: Vec<Level>,
    pub low: [AlignedSeg; 2],
    pub pads: usize,
    pub next: Shape,
}

impl Layer {
    pub fn new(shape: Shape) -> Option<Self> {
        if shape.leaf() {
            return None;
        }
        let m = shape.size.div_ceil(PCS_BLOCK);
        let mp = m.next_power_of_two();
        let mut t = aligned_tree_levels(PCS_GAMMA * mp);
        let mut z = aligned_tree_levels(PCS_Z_RINGS * mp);
        let n = PadCodec::WIDE.rings(shape.masks());
        let start = t.last()?.0;
        t.last_mut()?.0 += n + BLIND;
        z.last_mut()?.0 += BLIND;
        let mut lens = vec![PCS_BLOCK];
        lens.extend(t.iter().chain(&z).map(|x| x.0));
        lens.extend([PCS_ULO_RINGS; 2]);
        let (segs, total) = pack_aligned(&lens);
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
    Some(LEAF_WIDTH)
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
        let live = crate::folded::lt_prefix_e4(lay.m, &end.r[17..]);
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
        let log = lay.mp.ilog2() as usize;
        let blocks = &high[..log];
        let kernel = negacyclic_kernel(&coeff, &self.u);
        let mut batch = PrefixBatch::new();
        let pw = lay.w.prefix_weight(high);
        batch.add_prefix(PCS_BLOCK, pw, &self.eta);
        let tc = lay.t[0].0;
        let zc = lay.z[0].0;
        let t = tc
            .prefix_weight(high)
            .mul(digit_plane_dot(&eq_e4(&high[log..tc.log_align]), &self.eta));
        let z = zc
            .prefix_weight(high)
            .mul(digit_plane_dot(&eq_e4(&high[log..zc.log_align]), &BASIS));
        let g = self.gamma;
        let challenges = e4_dot(&mix_challenges(c, &eq_e4(blocks)), &kernel);
        let mut sum = g
            .mul(pw)
            .mul(range::eq_points(&end.r[6..17], &high[..11]))
            .mul(e4_dot(&self.u, &coeff))
            .sub(t.add(g.mul(z)).mul(challenges));
        let mut power = g.mul(g);
        let eval = z
            .mul(range::eq_prefix(&end.r[17..], blocks, lay.m))
            .mul(range::eq_points(&end.r[..6], &r[..6]));
        let pads = PadCodec::WIDE.weights_eval(&end.terms, lay.pads, &coeff, high);
        sum = sum.add(power.mul(eval.add(pads)));
        for (i, levels) in [&lay.t, &lay.z].into_iter().enumerate() {
            for (j, p) in self.trees[i].iter().enumerate() {
                power = power.mul(g);
                let (seg, len, b, mp) = levels[j];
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

/// The leaf images drop eight bits. Both parts of each 52-bit index
/// travel as canonical words in the existing 32-bit root container.
fn valid_leaf_image(words: &[Ring60]) -> bool {
    let (lo, hi) = words.split_at(PCS_RANK);
    const LAST: u64 = (P60 - 1) >> DROP;
    lo.as_flattened().iter().zip(hi.as_flattened()).all(|(&a, &b)| {
        a <= u32::MAX as u64 && b <= LAST >> 32 && (a | (b << 32)) <= LAST
    })
}

fn leaf_row(words: &[Ring60], k: usize) -> Ring60 {
    core::array::from_fn(|i| {
        let index = words[k][i] | (words[k + PCS_RANK][i] << 32);
        canon60((index << DROP) + (1 << (DROP - 1)))
    })
}

#[test]
fn leaf_words_are_canonical_truncations() {
    let mut image = [[0; PM60_D]; IMAGE];
    let last = (P60 - 1) >> DROP;
    image[0][0] = last & 0xffff_ffff;
    image[PCS_RANK][0] = last >> 32;
    assert!(valid_leaf_image(&image));
    assert_eq!(leaf_row(&image, 0)[0], 15);
    assert_eq!(leaf_row(&image, 0)[1], 128);
    image[0][0] += 1;
    assert!(!valid_leaf_image(&image));
    image[0][0] = 0;
    image[PCS_RANK][0] = 1 << 20;
    assert!(!valid_leaf_image(&image));
    image[PCS_RANK][0] = 0;
    image[0][0] = 1 << 32;
    assert!(!valid_leaf_image(&image));
}

/// Last masking variable x: (1-x) F(W+xQ). Each column has a fresh
/// polynomial Q of 64 independent E4 coefficients. The sent partials
/// determine the masked endpoint, without opening the clear partials.
/// Quinary folding commutes with both the row evaluation and addition
/// of xQ. Its result and the disjoint Libra bank use one terminal key.
pub fn finish_leaf(
    tr: &mut Transcript,
    images: &[Ring60],
    point: &[E4],
    claim: E4,
    partials: &[[E4; PM60_D]],
    linear: &Linear<'_>,
    vanish: &range::Vanish,
) -> Option<(Leaf, Vec<[i8; PM60_D]>)> {
    let (&x, r) = point.split_last()?;
    let n = partials.len();
    if !linear.shape.leaf()
        || point.len() != linear.shape.rounds()
        || n != linear.shape.size.div_ceil(COLUMN)
        || images.len() != (n + 1) * IMAGE
        || !images.chunks_exact(IMAGE).all(valid_leaf_image)
    {
        return None;
    }
    let cols = eq_e4(&r[12..]);
    let coeff = eq_e4(&r[..6]);
    let w = partials
        .iter()
        .zip(cols)
        .fold(E4::ZERO, |s, (z, a)| s.add(a.mul(e4_dot(&coeff, z))));
    let residual = claim.sub(E4::ONE.sub(x).mul(vanish.at(r, linear.eval(r), w)));
    for v in partials.iter().flatten() {
        tr.absorb_e4(v);
    }
    let coins = fold_challenges(tr, b"radix/leaf-fold", n);
    let mut fold = LeafProduct::new(&coins);
    // Decode directly into the transform scratch, one key row at a time.
    let (data, mask) = images.split_at(n * IMAGE);
    let root = core::array::from_fn(|k| {
        let f = fold.product(data.chunks_exact(IMAGE).map(|words| leaf_row(words, k)));
        let m = leaf_row(mask, k);
        core::array::from_fn(|i| add60(f[i], m[i]))
    });
    let u = eq_e4(&draw_e4_vec(tr, b"radix/leaf-coeff", 6));
    let mix = tr.draw_e4(b"radix/leaf-batch");
    let value = e4_dot(&u, &fold.partials(partials)).add(mix.mul(residual));
    let mut weights = vec![[E4::ZERO; PM60_D]; LEAF_WIDTH];
    for (row, e) in weights.iter_mut().zip(eq_e4(&r[6..12])) {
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
    let mut terms = range::mask_weights(point, true);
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
        let vanish = range::Vanish::draw(tr, vars(shape.size), shape.narrow);
        let (r, end) = range::verify(tr, io, linear.target, shape.rounds(), shape.leaf())?;
        if shape.leaf() {
            timer.next("leaf");
            let mut z = vec![[E4::ZERO; PM60_D]; shape.size.div_ceil(COLUMN)];
            for v in z.iter_mut().flatten() {
                *v = io.next_e4()?;
            }
            return Some(finish_leaf(tr, commitment, &r, end, &z, &linear, &vanish)?.0);
        }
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
