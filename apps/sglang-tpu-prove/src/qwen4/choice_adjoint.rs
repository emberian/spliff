//! Transpose of the public choice equations on packed Q4ROWS01 cells.
//! A row of router gates has identical wiring at every layer and token.
//! Greedy comparisons have no products and their strict prefix is public.
//! The order-key conversion assumes finite scores with canonical zero.
//! The upstream arithmetic still has to establish those conditions.
use crate::{
    descriptor::{Geometry, COLUMN_BYTES, GREEDY_BYTES, ROUTER_BYTES},
    field::{eq, F, ONE, ZERO},
    freivalds_zk::Eq,
    positive_cone::Cone,
    q4_adjoint::{at, span, weighted_span},
    q4_choice_template::{EXPERTS, VOCAB},
};

pub struct ChoicePoint {
    pub row: [F; 12],
    pub gate: [F; 10],
    pub product_row: [F; 12],
    pub product: [F; 13],
    pub expert: [F; 8],
    pub rank: [F; 3],
    pub token: [F; 4],
    pub competitor: [F; 18],
    pub score: [F; 18],
    pub score_endpoint: [F; 22],
    // Router linear, left, right, probability tie, ID tie, greedy comparison,
    // order conversion linear, sign and magnitude endpoint coefficients.
    pub mix: [F; 9],
}

#[derive(Debug, Default, PartialEq)]
pub struct Terms {
    pub bits: F,
    pub constant: F,
}

// Convert the linear and two product factors to one coefficient per byte
// per factor. Router records always start on a byte boundary.
fn router_row(c: &Cone, point: &ChoicePoint, p: &[F; 38]) -> (Vec<[F; 3]>, F) {
    let gates = eq(&point.gate);
    let terms = eq(&point.product);
    let mut by_cell = vec![[ZERO; 3]; c.cells.len()];
    let (mut a, mut b) = (0, 0);
    let mut constant = ZERO;
    for (gate, &weight) in c.gates.iter().zip(&gates) {
        constant += weight.times(gate.constant.into());
        for &(x, k) in &c.linear[a..gate.linear as usize] {
            by_cell[x as usize][0] += weight.times(k.into());
        }
        a = gate.linear as usize;
        while b < gate.products as usize {
            let (x, y, k) = c.products[b];
            by_cell[x as usize][1] += (weight * terms[b]).times(k.into());
            by_cell[y as usize][2] += terms[b];
            b += 1;
        }
    }
    // A nonnegative IEEE-754 probability has order key 2^31 + raw.
    // Its high and low halfwords are cells 0 and 2 of each key triple.
    for (i, w) in eq(&point.expert).into_iter().enumerate() {
        by_cell[3 * i][0] += (point.mix[3] * w).scale(1 << 16);
        by_cell[3 * i + 2][0] += point.mix[3] * w;
    }
    constant -= point.mix[3].scale(1 << 31);
    for (j, w) in eq(&point.rank).into_iter().enumerate() {
        let start = 3 * EXPERTS + j * (EXPERTS + 2);
        for i in 0..EXPERTS {
            by_cell[start + i][0] += (w * point.mix[4]).scale(i as u64);
        }
    }
    let low = eq(&p[..3]);
    let mut bytes = vec![[ZERO; 3]; ROUTER_BYTES as usize];
    for (cell, val) in c.cells.iter().zip(by_cell) {
        debug_assert_eq!(cell.bias, 0);
        for j in 0..cell.bits {
            let bit = (cell.start + j) as usize;
            for (dst, v) in bytes[bit / 8].iter_mut().zip(val) {
                *dst += (v * low[bit % 8]).scale(1 << j);
            }
        }
    }
    (bytes, constant)
}

// For a row starting at a given byte residue, first sum the high address
// factors across rows. Each of the 64 alignments then uses one short table.
fn repeat(p: &[F; 38], base: u64, bytes: &[[F; 3]], factors: &[[F; 3]]) -> F {
    const WIDTH: usize = 64;
    let lo = eq(&p[3..9]);
    let hi = Eq::new(&p[9..]);
    let n = bytes.len().div_ceil(WIDTH) + 1;
    let mut tables = vec![[ZERO; 3]; WIDTH * n];
    for (i, row) in factors.iter().enumerate() {
        let start = base + (i * bytes.len()) as u64;
        let shift = start as usize % WIDTH;
        for j in 0..n {
            let h = hi.at((start >> 6) as usize + j);
            for k in 0..3 {
                tables[shift * n + j][k] += h * row[k];
            }
        }
    }
    let mut out = ZERO;
    for (shift, table) in tables.chunks_exact(n).enumerate() {
        for (j, b) in bytes.iter().enumerate() {
            let a = &table[(shift + j) / WIDTH];
            out += lo[(shift + j) % WIDTH] * (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
        }
    }
    out
}

impl ChoicePoint {
    pub fn routers(&self, c: &Cone, g: &Geometry, p: &[F; 38]) -> Terms {
        let (bytes, constant) = router_row(c, self, p);
        let rows = eq(&self.row);
        let products = eq(&self.product_row);
        let online = g.weight_columns() * COLUMN_BYTES;
        let mut factors = Vec::with_capacity(40 * 64);
        let mut out = Terms::default();
        for (i, block) in g.trace.routers.iter().enumerate() {
            let layer = at(&self.row[6..], i as u64) * self.mix[0];
            out.constant += layer * constant;
            out.bits -= layer
                * self.mix[3]
                * span(
                    p,
                    (online + block.probabilities) * 8,
                    32,
                    false,
                    &[&self.expert, &self.row[..6]],
                );
            out.bits -= layer
                * self.mix[4]
                * span(
                    p,
                    (online + block.ranks) * 8,
                    8,
                    false,
                    &[&self.rank, &self.row[..6]],
                );
            for j in 64 * i..64 * (i + 1) {
                factors.push([
                    self.mix[0] * rows[j],
                    self.mix[1] * products[j] * rows[j],
                    self.mix[2] * products[j],
                ]);
            }
        }
        out.bits += repeat(p, online + g.projection_bytes, &bytes, &factors);
        out
    }
}

// Sum over a dyadic decomposition of [0,n). Use a stride of two
// halfwords for a score or four for a score followed by a slack.
fn prefix(x: &[F], n: usize, mut f: impl FnMut(usize, &[F]) -> F) -> F {
    let mut first = 0;
    let mut total = ZERO;
    while first < n {
        let log = (n - first).ilog2() as usize;
        total += at(&x[log..], (first >> log) as u64) * f(first, &x[..log]);
        first += 1 << log;
    }
    total
}

fn key(p: &[F; 38], start: u64, x: &[F], n: usize) -> F {
    prefix(x, n, |i, axis| {
        let a = start + 64 * i as u64;
        let half = |off| span(p, a + off, 16, false, &[&[ZERO, ZERO], axis]);
        half(0).scale(1 << 16) + half(16)
    })
}

fn mass(x: &[F], n: usize) -> F {
    prefix(x, n, |_, _| ONE)
}

// A finite canonical score of sign s and lower 31-bit word m has key
// 2^31 - s + m - 2sm. Sumcheck for the sm term has one endpoint on
// the weighted sign and one on the magnitude of the raw score.
fn raw(p: &[F; 38], start: u64, x: &[F], n: usize) -> (F, F) {
    let full = prefix(x, n, |i, axis| {
        span(p, start + 32 * i as u64, 32, false, &[axis])
    });
    let sign = prefix(x, n, |i, axis| {
        span(p, start + 32 * i as u64 + 31, 1, false, &[&[ZERO; 5], axis])
    });
    (sign, full - sign.scale(1 << 31))
}

// The left multiplicand includes both the row challenge and the
// sumcheck endpoint. Keep the two factors on each score-index bit.
fn weighted_sign(p: &[F; 38], start: u64, x: &[F], y: &[F]) -> F {
    prefix(x, VOCAB, |i, axis| {
        let high = at(&y[axis.len()..], (i >> axis.len()) as u64);
        let low = axis
            .iter()
            .zip(y)
            .map(|(&a, &b)| [(ONE - a) * (ONE - b), a * b]);
        let coords = [[ONE, ZERO]; 5].into_iter().chain(low);
        high * weighted_span(p, start + 32 * i as u64 + 31, 1, false, coords)
    })
}

impl ChoicePoint {
    pub fn greedy(&self, g: &Geometry, winners: &[u32; 16], p: &[F; 38]) -> Terms {
        let online = g.weight_columns() * COLUMN_BYTES;
        let base = online + g.projection_bytes + 40 * 64 * ROUTER_BYTES;
        let t = eq(&self.token);
        let endpoint = eq(&self.score_endpoint[18..]);
        let mut out = Terms::default();
        let all = mass(&self.competitor, VOCAB - 1);
        let scores = mass(&self.score, VOCAB);
        for (i, &winner) in winners.iter().enumerate() {
            let w = winner as usize;
            assert!(w < VOCAB);
            let a = 8 * (base + i as u64 * GREEDY_BYTES);
            let best = key(p, a, &[], 1);
            let other = key(p, a + 32, &self.competitor, VOCAB - 1);
            let slack = key(p, a + 64, &self.competitor, VOCAB - 1);
            out.bits += self.mix[5] * t[i] * (all * best - other - slack);
            out.constant -= self.mix[5] * t[i] * mass(&self.competitor, w);
            // Keys are packed winner first, followed by the other IDs in
            // order. Slots after the winner shift left by one comparison.
            let stored = at(&self.score, w as u64) * best
                + key(p, a + 32, &self.score, w)
                + key(p, a - 32, &self.score, VOCAB)
                - key(p, a - 32, &self.score, w + 1);
            let addr = (online + g.trace.scores + (i * VOCAB * 4) as u64) * 8;
            let (sign, mag) = raw(p, addr, &self.score, VOCAB);
            out.bits += self.mix[6] * t[i] * (stored + sign - mag);
            out.constant -= (self.mix[6] * t[i] * scores).scale(1 << 31);
            let (_, m) = raw(p, addr, &self.score_endpoint[..18], VOCAB);
            let s = t[i] * weighted_sign(p, addr, &self.score, &self.score_endpoint[..18]);
            out.bits += endpoint[i] * (self.mix[7] * s + self.mix[8] * m);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        descriptor::{geometry, layout},
        q4_choice_template::{router, template},
        transcript::Coins,
    };

    fn point<const N: usize>(rng: &mut Coins) -> [F; N] {
        std::array::from_fn(|_| rng.f())
    }
    fn sample() -> ChoicePoint {
        let mut r = Coins::new(&[71; 32]);
        ChoicePoint {
            row: point(&mut r),
            gate: point(&mut r),
            product_row: point(&mut r),
            product: point(&mut r),
            expert: point(&mut r),
            rank: point(&mut r),
            token: point(&mut r),
            competitor: point(&mut r),
            score: point(&mut r),
            score_endpoint: point(&mut r),
            mix: point(&mut r),
        }
    }
    fn coordinate(i: u64) -> [F; 38] {
        std::array::from_fn(|k| if (i >> k) & 1 == 1 { ONE } else { ZERO })
    }

    #[test]
    fn template_and_shifted_rank_coefficients() {
        let c = template();
        assert!(c.values.is_empty());
        assert_eq!(c.bits as u64, ROUTER_BYTES * 8);
        let assigned = router(
            &std::array::from_fn::<_, EXPERTS, _>(|i| i as u32),
            &[255, 254, 253, 252, 251, 250, 249, 248],
        )
        .unwrap();
        assert_eq!(c.linear, assigned.linear);
        assert_eq!(c.products, assigned.products);
        assert_eq!(c.gates.len(), assigned.gates.len());
        for (a, b) in c.gates.iter().zip(assigned.gates) {
            assert_eq!(
                (a.constant, a.linear, a.products),
                (b.constant, b.linear, b.products)
            );
        }
        let g = geometry(&layout());
        let cp = sample();
        let (i, j, e) = (2559u64, 7u64, 253u64);
        let addr = 8 * (g.weight_columns() * COLUMN_BYTES + g.projection_bytes + i * ROUTER_BYTES)
            + 256 * 56
            + j * (256 + 40)
            + e;
        let out = cp.routers(&c, &g, &coordinate(addr));
        let row = at(&cp.row, i);
        let gate = |k| at(&cp.gate, k);
        let w =
            gate(256 + 2 * j) + gate(256 + 16 + 7 + 2 * e) + cp.mix[4] * at(&cp.rank, j).scale(e);
        let term = |k| at(&cp.product, 512 * j + 2 * e + k);
        let left = gate(256 + 2 * j + 1) * (term(0u64).scale(1 << 24) + term(1u64));
        assert_eq!(
            out.bits,
            row * (cp.mix[0] * w + cp.mix[1] * at(&cp.product_row, i) * left)
        );
        let addr = 8
            * (g.weight_columns() * COLUMN_BYTES
                + g.trace.routers[39].probabilities
                + 4 * (63 * 256 + e))
            + 31;
        let out = cp.routers(&c, &g, &coordinate(addr));
        assert_eq!(
            out.bits,
            -(cp.mix[0] * cp.mix[3] * row * at(&cp.expert, e)).scale(1 << 31)
        );
    }

    #[test]
    fn greedy_first_last_and_crossing_winner() {
        let g = geometry(&layout());
        let cp = sample();
        let online = g.weight_columns() * COLUMN_BYTES;
        let start = 8 * (online + g.projection_bytes + 40 * 64 * ROUTER_BYTES);
        let mut winners = [17; 16];
        winners[0] = 0;
        winners[15] = VOCAB as u32 - 1;
        for (t, j) in [(0usize, 0u64), (5, 16), (5, 17), (15, 248318)] {
            let a = start + 8 * GREEDY_BYTES * t as u64 + 32 + 64 * j;
            let v = cp.greedy(&g, &winners, &coordinate(a + 2));
            let row = at(&cp.token, t as u64);
            let id = j + u64::from(j >= winners[t] as u64);
            let term = cp.mix[6] * at(&cp.score, id) - cp.mix[5] * at(&cp.competitor, j);
            assert_eq!(v.bits, (row * term).scale(1 << 18));
            let a = 8 * (online + g.trace.scores + 4 * (t as u64 * VOCAB as u64 + id));
            let v = cp.greedy(&g, &winners, &coordinate(a + 31));
            assert_eq!(
                v.bits,
                cp.mix[6] * row * at(&cp.score, id)
                    + cp.mix[7]
                        * row
                        * at(&cp.score, id)
                        * at(&cp.score_endpoint, ((t as u64) << 18) + id)
            );
        }
    }
}
