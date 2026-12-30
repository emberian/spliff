//! Digit range check over a whole committed ring vector.
//!
//! Every coefficient outside the multiplicity segment contributes
//! `1 / (pole + digit)` to a sum of fractions. The first multiplicity plane
//! also names the table: its position `t` contributes
//! `-m_t / (pole + t - 2^(bits-1))`, with `m_t` read from all planes at that
//! position. The sum vanishes for a random pole only if every digit is one
//! of the `2^bits` balanced table entries, because the number of terms is
//! smaller than the field characteristic. Multiplicities are used as field
//! elements. Nothing here depends on their size.
//!
//! The fractions are the leaves of a binary tree whose node at `y` joins the
//! children at `2y` and `2y + 1`. One sumcheck per level reduces a claim on
//! a level to a claim on the level below. The equality factor of each round
//! is public, so the prover sends its quadratic cofactor at 0 and 2 and the
//! verifier derives the value at 1 from the running claim.

use crate::pcs::{e4_sc_next, eq_bits_e4, E4Cursor};
use alloc::{vec, vec::Vec};
use spliff_core::{field::PM60_D, Transcript, E4};

pub type Fraction = [E4; 2];

pub fn join(a: Fraction, b: Fraction) -> Fraction {
    [a[0].mul(b[1]).add(a[1].mul(b[0])), a[1].mul(b[1])]
}

pub fn mix(a: Fraction, m: E4) -> E4 {
    a[0].add(m.mul(a[1]))
}

pub fn interpolate(a: Fraction, b: Fraction, x: E4) -> Fraction {
    core::array::from_fn(|i| a[i].add(x.mul(b[i].sub(a[i]))))
}

/// The equality polynomial of two points with the same number of variables.
pub fn eq_points(a: &[E4], b: &[E4]) -> E4 {
    a.iter().zip(b).fold(E4::ONE, |acc, (&u, &v)| {
        let uv = u.mul(v);
        acc.mul(E4::ONE.sub(u).sub(v).add(uv).add(uv))
    })
}

/// `sum_{i < len} eq(a, i) eq(b, i)` for `len <= 2^n`.
pub fn eq_prefix(a: &[E4], b: &[E4], len: usize) -> E4 {
    let mut all = E4::ONE;
    let mut below = E4::ZERO;
    for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
        let zero = E4::ONE.sub(u).mul(E4::ONE.sub(v));
        let one = u.mul(v);
        below = if len >> i & 1 == 0 {
            below.mul(zero)
        } else {
            all.mul(zero).add(below.mul(one))
        };
        all = all.mul(zero.add(one));
    }
    if len >> a.len() != 0 {
        all
    } else {
        below
    }
}

/// Inverses of all entries, or `None` if one of them is zero.
pub fn invert_all(v: &[E4]) -> Option<Vec<E4>> {
    let mut prefix = Vec::with_capacity(v.len());
    let mut acc = E4::ONE;
    for &x in v {
        prefix.push(acc);
        acc = acc.mul(x);
    }
    let mut inv = acc.inv()?;
    let mut out = vec![E4::ZERO; v.len()];
    for i in (0..v.len()).rev() {
        out[i] = inv.mul(prefix[i]);
        inv = inv.mul(v[i]);
    }
    Some(out)
}

/// One range check of a vector of `rings` rings, `2^(log - 6)` after padding
/// with zeros. Multiplicity plane `p` occupies the `2^bits / 64` rings
/// starting at ring `hist + p * 2^bits / 64`, with weight `2^(bits * p)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub bits: usize,
    pub planes: usize,
    pub hist: usize,
    pub rings: usize,
    pub log: usize,
}

/// The reduced claim: `sum_x weight(x) * W(x) = target`, where `weight` is
/// the multilinear function evaluated by [Claim::eval].
#[derive(Clone, Debug)]
pub struct Claim {
    pub point: Vec<E4>,
    pub scale: E4,
    pub target: E4,
}

impl Shape {
    pub const fn table_rings(bits: usize) -> usize {
        (1 << bits) / PM60_D
    }

    /// Planes of balanced digits that represent every multiplicity up to
    /// `2^log`, the number of padded positions.
    pub const fn planes_for(bits: usize, log: usize) -> usize {
        (log + 2).div_ceil(bits)
    }

    pub fn new(bits: usize, planes: usize, hist: usize, rings: usize) -> Option<Self> {
        if !(6..=15).contains(&bits) || rings == 0 {
            return None;
        }
        let table = Self::table_rings(bits);
        let log = 6 + rings.checked_next_power_of_two()?.ilog2() as usize;
        (planes >= Self::planes_for(bits, log)
            && bits * (planes - 1) <= 48
            && hist % table == 0
            && hist.checked_add(planes.checked_mul(table)?)? <= rings)
            .then_some(Self {
                bits,
                planes,
                hist,
                rings,
                log,
            })
    }

    pub const fn hist_rings(&self) -> usize {
        self.planes * Self::table_rings(self.bits)
    }

    /// Index of the aligned block of `2^bits` coefficients holding plane `p`.
    const fn block(&self, plane: usize) -> usize {
        self.hist / Self::table_rings(self.bits) + plane
    }

    pub fn verify(&self, tr: &mut Transcript, cursor: &mut E4Cursor<'_>) -> Option<Claim> {
        let pole = tr.draw_e4(b"range/pole");
        let mut point: Vec<E4> = Vec::new();
        let mut v = [E4::ZERO; 2];
        for depth in 0..self.log {
            // The root claim is a zero numerator. Below it both parts of
            // the fraction are claimed, mixed by a fresh challenge.
            let m = if depth == 0 {
                E4::ZERO
            } else {
                tr.draw_e4(b"range/mix")
            };
            let mut claim = mix(v, m);
            let inverse = invert_all(&point)?;
            let mut next = Vec::with_capacity(depth + 1);
            next.push(E4::ZERO);
            for (&p, &p_inv) in point.iter().zip(&inverse) {
                let zero = cursor.next_e4()?;
                let two = cursor.next_e4()?;
                tr.absorb_e4(&zero);
                tr.absorb_e4(&two);
                let one = claim.sub(E4::ONE.sub(p).mul(zero)).mul(p_inv);
                let x = tr.draw_e4(b"range/sc");
                claim = e4_sc_next(zero.add(one), zero, two, x);
                next.push(x);
            }
            let left = [cursor.next_e4()?, cursor.next_e4()?];
            let right = [cursor.next_e4()?, cursor.next_e4()?];
            if mix(join(left, right), m) != claim {
                return None;
            }
            for y in left.into_iter().chain(right) {
                tr.absorb_e4(&y);
            }
            next[0] = tr.draw_e4(b"range/child");
            v = interpolate(left, right, next[0]);
            point = next;
        }
        Some(self.finish(tr, point, v, pole))
    }

    /// Turn the leaf claim `v = (numerator, denominator)` at `point` into one
    /// linear claim on the committed vector.
    pub fn finish(&self, tr: &mut Transcript, point: Vec<E4>, v: Fraction, pole: E4) -> Claim {
        let scale = tr.draw_e4(b"range/scale");
        let mask = eq_bits_e4(&point[self.bits..], self.block(0));
        let index = point[..self.bits]
            .iter()
            .enumerate()
            .fold(E4::ZERO, |x, (i, &b)| x.add(b.scale(1 << i)));
        let entry = index.sub(E4::from_scalar(1 << (self.bits - 1)));
        // Numerators are one outside the table. Denominators are the pole
        // plus the digit, the table entry, or zero in the higher planes.
        let numerator = v[0].sub(E4::ONE.sub(mask));
        let denominator = v[1].sub(pole).sub(mask.mul(entry));
        Claim {
            target: numerator.add(scale.mul(denominator)),
            point,
            scale,
        }
    }
}

impl Claim {
    /// The weight of the claim at the point `r` of the vector's own
    /// variables: the multilinear extension of weights that vanish on the
    /// padding, as the prover's sumcheck uses them.
    pub fn eval(&self, shape: &Shape, r: &[E4]) -> E4 {
        let (low, high) = self.point.split_at(shape.bits);
        let (r_low, r_high) = r.split_at(shape.bits);
        let low = eq_points(low, r_low);
        let table = eq_bits_e4(high, shape.block(0));
        let mut covered = E4::ZERO;
        let mut weighted = E4::ZERO;
        for p in 0..shape.planes {
            let at = eq_bits_e4(r_high, shape.block(p));
            covered = covered.add(eq_bits_e4(high, shape.block(p)).mul(at));
            weighted = weighted.add(at.scale(1 << (shape.bits * p)));
        }
        let digits = eq_prefix(&self.point, r, shape.rings * PM60_D).sub(low.mul(covered));
        self.scale.mul(digits).sub(low.mul(table).mul(weighted))
    }

    /// The same weight as a ring weight times one coefficient basis, for a
    /// prover that holds the vector by rings.
    #[cfg(feature = "std")]
    pub fn ring_weights(&self, shape: &Shape) -> (Vec<E4>, [E4; PM60_D]) {
        let table = Shape::table_rings(shape.bits);
        let mut weights = crate::tensor_bin1::eq_e4(&self.point[6..]);
        weights.truncate(shape.rings);
        let entries: Vec<E4> = weights[shape.hist..shape.hist + table].to_vec();
        for x in &mut weights {
            *x = x.mul(self.scale);
        }
        for p in 0..shape.planes {
            let plane = &mut weights[shape.hist + p * table..][..table];
            for (dst, &e) in plane.iter_mut().zip(&entries) {
                *dst = E4::ZERO.sub(e.scale(1 << (shape.bits * p)));
            }
        }
        let basis = crate::tensor_bin1::eq_e4(&self.point[..6]).try_into().unwrap();
        (weights, basis)
    }
}
