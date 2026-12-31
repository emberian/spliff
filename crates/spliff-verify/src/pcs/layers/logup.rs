//! Leaf range proof. Commit the two planes, both histograms and all pads
//! before sampling the pole and the relative weight of the two lookups.
//! For a signed input x the planes satisfy x = lo + 4096 hi + 2048.
//! The second histogram has 8 or 16 entries, so the recomposed interval
//! is exactly the one required by the parent.
//!
//! A node represents n/d. Its children combine without division as
//! (n0 d1 + n1 d0, d0 d1). Only the root numerator must vanish. Padding
//! represents 0/gamma. The pole is outside the base field, so none of
//! the denominators vanish. The table contributes negative counts.
//! Each layer of GKR uses the same masked cubic session as the links.
//! The final input evaluation, the pad ledger and the parent's linear
//! claim are batched *before* the last linear sumcheck.

use super::*;
use crate::{folded::lt_prefix_e4, hiding::Aff, links::protocol::Session};

pub const RADIX: usize = 4096;
pub const HALF: usize = RADIX / 2;
pub const CODEC: PadCodec = PadCodec {
    bits: 12,
    digits: 5,
};

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// Ring counts. The two digits of each coefficient are adjacent.
    pub digits: usize,
    pub counts: usize,
    pub pads: usize,
    /// Number of histogram bins, including the high plane.
    pub bins: usize,
    /// Number of fraction tree levels.
    pub depth: usize,
}

impl Layout {
    pub fn new(shape: Shape) -> Self {
        let digits = 2 * (shape.data + PadCodec::WIDE.rings(2 * vars(shape.data)));
        let bins = RADIX + if shape.narrow { 8 } else { 16 };
        let counts = (2 * bins).div_ceil(PM60_D);
        let depth = (digits * PM60_D + bins).next_power_of_two().ilog2() as usize;
        // Each level consumes c0, three pads per cubic round, three
        // for the extra variable and four for the child evaluations.
        let pads = CODEC.rings(8 * depth + 3 * depth * (depth - 1) / 2);
        Self {
            digits,
            counts,
            pads,
            bins,
            depth,
        }
    }

    pub fn rings(self) -> usize {
        self.digits + self.counts + self.pads
    }

    pub fn columns(self) -> usize {
        self.rings().div_ceil(COLUMN)
    }

    pub fn partials(self) -> usize {
        if self.columns() == 1 {
            0
        } else {
            self.columns()
        }
    }

    pub fn rounds(self) -> usize {
        vars(self.rings()) + usize::from(self.columns() > 1)
    }

    /// In the single-image case there is no quinary fold, partial pad
    /// bank or power-of-two column padding in the Whiteout witness.
    pub fn width(self) -> usize {
        if self.columns() == 1 {
            self.rings() + BLIND_CAP + PadCodec::WIDE.rings(2 * self.rounds())
        } else {
            LEAF_WIDTH
        }
    }

    pub fn words(self) -> usize {
        // Four grid values per cubic, plus four masked children.
        2 * self.depth * (self.depth - 1)
            + 8 * self.depth
            + 2 * self.rounds()
            + PM60_D * self.partials()
    }

    pub fn bin(self, j: usize, high: E4) -> (E4, E4) {
        let (v, a) = if j < RADIX {
            (j as i64 - HALF as i64, E4::ONE)
        } else {
            ((j - RADIX) as i64 - ((self.bins - RADIX) / 2) as i64, high)
        };
        (E4::from_scalar(signed60(v.into())), a)
    }
}

/// The prover supplies one layer of pairs of fractions at a time.
/// The verifier needs only the public linear functional at the bottom.
pub trait Tree {
    fn start(&mut self, point: &[E4], mix: E4) -> Option<()>;
    fn grid(&self) -> [E4; 4];
    fn bind(&mut self, x: E4);
    fn children(&self) -> [E4; 4];
}

pub fn combine([a, b, c, d]: [E4; 4], mix: E4) -> E4 {
    a.add(mix.mul(b)).mul(d).add(c.mul(b))
}

pub fn challenges(tr: &mut Transcript) -> Option<(E4, E4)> {
    let gamma = tr.draw_e4(b"leaf/logup12/gamma");
    let high = tr.draw_e4(b"leaf/logup12/high");
    (gamma.0[1..] != [0; 3] && high != E4::ZERO).then_some((gamma, high))
}

pub struct Form {
    pub target: E4,
    /// The digit weights are a sum of two rank-one tensors.
    pub point: Vec<E4>,
    pub factor: E4,
    /// The remaining weights read the committed counts and masks.
    pub aux: Vec<[E4; PM60_D]>,
}

pub fn reduce(
    tr: &mut Transcript,
    session: &mut Session<'_>,
    mut tree: Option<&mut dyn Tree>,
    layout: Layout,
    (gamma, high): (E4, E4),
    target: E4,
) -> Option<Form> {
    let mut point = Vec::new();
    let mut claim = Aff::default();
    let mut mix = E4::ZERO;
    for depth in 0..layout.depth {
        if let Some(t) = &mut tree {
            t.start(&point, mix)?;
        }
        let mut st = session.begin(tr, b"leaf/fraction", claim, depth, 3, 3);
        for _ in 0..depth {
            let x = session.step(tr, &mut st, 3, |_| Some(tree.as_ref()?.grid().to_vec()))?;
            if let Some(t) = &mut tree {
                t.bind(x);
            }
        }
        let eq = range::eq_points(&point, &st.r);
        let values = tree.as_ref().map_or([E4::ZERO; 4], |t| t.children());
        let ids: [u32; 4] = core::array::from_fn(|_| session.alloc());
        let x = session.extra(tr, &mut st, 3, |pads| {
            let mut grid = Vec::with_capacity(4);
            for i in 0..=3 {
                let t = E4::from_scalar(i);
                let keep = E4::ONE.sub(t);
                let blinded =
                    core::array::from_fn(|j| keep.mul(values[j]).add(t.mul(pads[ids[j] as usize])));
                grid.push(eq.mul(keep).mul(combine(blinded, mix)));
            }
            Some(grid)
        })?;
        let (mut r, end) = session.finish(st)?;
        r.pop()?;
        let mut sent = [E4::ZERO; 4];
        let mut child = core::array::from_fn::<_, 4, _>(|_| Aff::default());
        for i in 0..4 {
            (sent[i], child[i]) = session.blind(tr, x, ids[i], values[i])?;
        }
        let rhs = eq.mul(E4::ONE.sub(x)).mul(combine(sent, mix));
        session.oblige(tr, &end.sub(&Aff::public(rhs)))?;

        let t = tr.draw_e4(b"leaf/side");
        mix = tr.draw_e4(b"leaf/denominator");
        let [a, b, c, d] = child;
        claim = a
            .add(&b.scale(mix))
            .scale(E4::ONE.sub(t))
            .add(&c.add(&d.scale(mix)).scale(t));
        point.clear();
        point.push(t);
        point.extend(r);
    }
    let batch = tr.draw_e4(b"leaf/lookup");
    let ledger = tr.draw_e4(b"leaf/ledger");
    let factor = batch.mul(mix);
    let mut fixed = E4::ONE
        .sub(point[0])
        .add(point[0].mul(high))
        .mul(lt_prefix_e4(layout.digits * PM60_D / 2, &point[1..]))
        .add(mix.mul(gamma));
    let mut aux = vec![[E4::ZERO; PM60_D]; layout.counts];
    let lo = eq_e4(&point[..6]);
    for base in (0..layout.bins).step_by(PM60_D) {
        let hi = eq_bits_e4(&point[6..], layout.digits + base / PM60_D);
        for (i, &l) in lo.iter().take(layout.bins - base).enumerate() {
            let j = base + i;
            let eq = hi.mul(l);
            let (v, a) = layout.bin(j, high);
            fixed = fixed.add(eq.mul(mix).mul(v));
            let w = E4::ZERO.sub(batch.mul(eq).mul(a));
            aux.as_flattened_mut()[2 * j..][..2].copy_from_slice(&[w, w.scale(RADIX as u64)]);
        }
    }
    if CODEC.rings(session.pads()) != layout.pads {
        return None;
    }
    let mut terms = session
        .ledger
        .pads
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v.mul(ledger)))
        .collect::<Vec<_>>();
    for (i, v) in claim.terms {
        let w = &mut terms.get_mut(i as usize)?.1;
        *w = w.sub(batch.mul(v));
    }
    aux.extend(CODEC.weight_rings(&terms, layout.pads));
    let target = target
        .add(batch.mul(claim.c.sub(fixed)))
        .add(ledger.mul(session.ledger.rhs));
    Some(Form {
        target,
        point,
        factor,
        aux,
    })
}

impl Form {
    /// Evaluate without materializing either digit plane in the verifier.
    pub fn eval(&self, linear: &Linear<'_>, r: &[E4]) -> E4 {
        let layout = Layout::new(linear.shape);
        let (plane, logical) = r.split_first().unwrap();
        let mut value = linear
            .scale
            .mul(range::eq_prefix(
                linear.point,
                &logical[..linear.point.len()],
                linear.shape.data * PM60_D,
            ))
            .mul(eq_bits_e4(&logical[linear.point.len()..], 0));
        let coeff = eq_e4(&logical[..6]);
        for (j, row) in linear.pads.iter().enumerate() {
            value = value
                .add(eq_bits_e4(&logical[6..], linear.shape.data + j).mul(e4_dot(&coeff, row)));
        }
        value = value.mul(E4::ONE.add(plane.scale(RADIX as u64 - 1)));
        let (shared, rest) = r.split_at(self.point.len());
        value = value.add(
            self.factor
                .mul(range::eq_prefix(
                    &self.point,
                    shared,
                    layout.digits * PM60_D,
                ))
                .mul(eq_bits_e4(rest, 0)),
        );
        let coeff = eq_e4(&r[..6]);
        for (j, row) in self.aux.iter().enumerate() {
            value = value.add(eq_bits_e4(&r[6..], layout.digits + j).mul(e4_dot(&coeff, row)));
        }
        value
    }
}
