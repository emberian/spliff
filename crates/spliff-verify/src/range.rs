//! Vanishing polynomials and the shared folded sumcheck codec.
use crate::{links::protocol::interpolate, pcs::E4Cursor};
use alloc::vec::Vec;
use spliff_core::{Transcript, E4};

/// The equality polynomial of two points with the same number of variables.
pub fn eq_points(a: &[E4], b: &[E4]) -> E4 {
    a.iter().zip(b).fold(E4::ONE, |acc, (&u, &v)| {
        let uv = u.mul(v);
        acc.mul(E4::ONE.sub(u).sub(v).add(uv).add(uv))
    })
}

/// `sum_{i < len} eq(a, i) eq(b, i)` for `len <= 2^n`.
pub fn eq_prefix(a: &[E4], b: &[E4], mut len: usize) -> E4 {
    debug_assert_eq!(a.len(), b.len());
    if len == 0 {
        return E4::ZERO;
    }
    if a.len() < usize::BITS as usize && len >= 1 << a.len() {
        return eq_points(a, b);
    }
    let mut all = E4::ONE;
    let mut below = E4::ZERO;
    for (&u, &v) in a.iter().zip(b) {
        // Reuse uv in both branches of the equality polynomial.
        let one = u.mul(v);
        let zero = E4::ONE.sub(u).sub(v).add(one);
        below = if len & 1 == 0 {
            below.mul(zero)
        } else {
            all.mul(zero).add(below.mul(one))
        };
        len >>= 1;
        if len != 0 {
            all = all.mul(zero.add(one));
        }
    }
    below
}

#[test]
fn prefix_matches_dense_equality_weights() {
    let mut tr = Transcript::cascade();
    let a = crate::pcs::draw_e4_vec(&mut tr, b"a", 7);
    let b = crate::pcs::draw_e4_vec(&mut tr, b"b", 7);
    for n in 0..=a.len() {
        let x = crate::tensor_bin1::eq_e4(&a[..n]);
        let y = crate::tensor_bin1::eq_e4(&b[..n]);
        let mut expected = E4::ZERO;
        for len in 0..x.len() {
            assert_eq!(eq_prefix(&a[..n], &b[..n], len), expected);
            expected = expected.add(x[len].mul(y[len]));
        }
        assert_eq!(eq_prefix(&a[..n], &b[..n], x.len()), expected);
    }
}

#[inline]
pub fn p2(x: E4) -> E4 {
    x.mul(x.sub(E4::ONE))
}

#[inline]
pub fn p4(x: E4) -> E4 {
    let y = x.mul(x.add(E4::ONE));
    y.mul(y.sub(E4::from_scalar(2)))
}

/// W0 uses a binary sign plane and seven quaternary planes. Folded
/// coefficients use eight quaternary planes. A second random multiplier
/// tests the sign plane at the same high coordinates.
pub struct Vanish {
    pub tau: Vec<E4>,
    pub beta: E4,
    pub sign: E4,
}

impl Vanish {
    pub fn draw(tr: &mut Transcript, n: usize, narrow: bool) -> Self {
        Self {
            tau: crate::pcs::draw_e4_vec(tr, b"radix/tau", n),
            beta: tr.draw_e4(b"radix/beta"),
            sign: if narrow {
                tr.draw_e4(b"radix/sign")
            } else {
                E4::ZERO
            },
        }
    }
    pub fn at(&self, r: &[E4], l: E4, w: E4) -> E4 {
        let high = eq_points(&self.tau[3..], &r[3..]);
        let mut check = self.beta.mul(eq_points(&self.tau[..3], &r[..3])).mul(p4(w));
        if self.sign != E4::ZERO {
            let sign = r[0].mul(r[1]).mul(r[2]);
            check = check.add(self.sign.mul(sign).mul(p2(w)));
        }
        l.mul(w).add(high.mul(check))
    }
}

/// Coefficients in Lean's separable zero-sum basis. The factor 2^k
/// accounts for the k still unbound Boolean variables.
pub fn basis(x: E4, d: usize, k: usize) -> impl Iterator<Item = E4> {
    let mut power = p2(x).scale(1 << k);
    (0..d).map(move |j| {
        if j == 0 {
            E4::ONE.sub(x.add(x)).scale(1 << k)
        } else {
            let v = power;
            power = power.mul(x);
            v
        }
    })
}

/// The first variable carries the quadratic endpoint pad, so P4 has
/// degree eight there. At a leaf an extra masking variable instead
/// hides an entire vector of block partials.
pub fn degree(i: usize, leaf: bool) -> usize {
    if i == 0 && !leaf {
        9
    } else {
        5
    }
}

pub fn mask_weights(point: &[E4], leaf: bool) -> Vec<(u32, E4)> {
    point
        .iter()
        .enumerate()
        .flat_map(|(i, &x)| basis(x, degree(i, leaf), 0))
        .enumerate()
        .map(|(i, w)| (i as u32, w))
        .collect()
}

/// The wire omits g(1). The verifier recovers it from g(0)+g(1).
pub fn bind(tr: &mut Transcript, claim: E4, grid: &mut [E4]) -> Option<(E4, E4)> {
    grid[1] = claim.sub(grid[0]);
    for (i, y) in grid.iter().enumerate() {
        if i != 1 {
            tr.absorb_e4(y);
        }
    }
    let x = tr.draw_e4(b"radix/sc");
    (x != E4::ZERO && x != E4::ONE).then(|| (x, interpolate(grid, x)))
}

pub fn verify(
    tr: &mut Transcript,
    io: &mut E4Cursor<'_>,
    mut claim: E4,
    n: usize,
    leaf: bool,
) -> Option<(Vec<E4>, E4)> {
    let mut point = Vec::with_capacity(n);
    for i in 0..n {
        let mut grid = [E4::ZERO; 10];
        let y = &mut grid[..=degree(i, leaf)];
        for (j, v) in y.iter_mut().enumerate() {
            if j != 1 {
                *v = io.next_e4()?;
            }
        }
        let (x, c) = bind(tr, claim, y)?;
        point.push(x);
        claim = c;
    }
    Some((point, claim))
}
