//! Public transpose for the normal binary32 language-head circuit.
//! One auxiliary row of 1024 bits per logit, indexed by (step, word).
//! The trace and the auxiliary bits have distinct multilinear points.
//! The private checker currently regenerates the latter without sealing them.
use super::score;
use crate::{
    descriptor::{Geometry, COLUMN_BYTES},
    field::{eq, F, ONE, ZERO},
    q4_adjoint::{at, span},
    q4_choice_template::VOCAB,
    transcript::Coins,
};

pub struct Point {
    // One weight per equation, token and word.
    gate: [F; 6],
    row: [F; 22],
    // Product sumcheck point, followed by the two endpoint mix weights.
    product: [F; 5],
    product_row: [F; 22],
    left: F,
    right: F,
    // Independent equalities for dot, weight scale, input scale, score.
    link: [F; 4],
}

pub struct Terms {
    pub trace: F,
    pub auxiliary: F,
    pub constant: F,
}

// Sum products of equality polynomials over [0, VOCAB) x [0, 16).
// Contract each full cube separately and split the short axis at set bits.
fn mass(axes: &[&[F; 22]]) -> F {
    let mut prefix = ONE;
    let mut sum = ZERO;
    let mut cube = ONE;
    for j in 0..22 {
        let mut lo = ONE;
        let mut hi = ONE;
        for x in axes {
            lo = lo * (ONE - x[j]);
            hi = hi * x[j];
        }
        if j < 18 {
            if VOCAB >> j & 1 != 0 {
                sum = sum * hi + prefix * lo;
            } else {
                sum = sum * lo;
            }
            prefix = prefix * (lo + hi);
        } else {
            cube = cube * (lo + hi);
        }
    }
    sum * cube
}

fn external(g: &Geometry, p: &[F; 38], r: &[F; 22]) -> [F; 4] {
    let head = g.trace.projections.last().unwrap();
    let online = g.weight_columns() * COLUMN_BYTES;
    let first = online + head.products + 47 * VOCAB as u64 * 4;
    let scores = online + g.trace.scores;
    let tokens = eq(&r[18..]);
    let mut out = [ZERO; 4];
    out[2] = mass(&[r])
        * span(
            p,
            8 * (online + head.input_scales + 47 * 4),
            32,
            false,
            &[&r[18..]],
        );
    let mut start = 0;
    while start < VOCAB {
        let log = (VOCAB - start).ilog2() as usize;
        let fixed = at(&r[log..18], (start >> log) as u64);
        let axis = &[&r[..log]];
        out[1] += fixed * span(p, 8 * head.scale + 32 * start as u64, 32, false, axis);
        for (t, &token) in tokens.iter().enumerate() {
            let offset = ((t * VOCAB + start) * 32) as u64;
            let w = fixed * token;
            out[0] += w * span(p, first * 8 + offset, 32, true, axis);
            out[3] += w * span(p, scores * 8 + offset, 32, false, axis);
        }
        start += 1 << log;
    }
    out
}

impl Point {
    pub fn sample(coins: &mut Coins) -> Self {
        Self {
            gate: std::array::from_fn(|_| coins.f()),
            row: std::array::from_fn(|_| coins.f()),
            product: std::array::from_fn(|_| coins.f()),
            product_row: std::array::from_fn(|_| coins.f()),
            left: coins.f(),
            right: coins.f(),
            link: std::array::from_fn(|_| coins.f()),
        }
    }

    pub fn contract(&self, g: &Geometry, p: &[F; 38], aux: &[F; 32]) -> Terms {
        let (c, ports) = score::template();
        let gates = eq(&self.gate);
        let products = eq(&self.product);
        let bit = eq(&aux[..10]);
        let row = aux[10..].try_into().unwrap();
        assert!(
            c.bits <= bit.len()
                && c.gates.len() <= gates.len()
                && c.products.len() <= products.len()
        );
        // Linear coefficients, weighted left operands, right operands.
        let mut coeff = vec![[ZERO; 3]; c.cells.len()];
        let mut constant = ZERO;
        let (mut l, mut k) = (0, 0);
        for (gate, &w) in c.gates.iter().zip(&gates) {
            constant += w.times(i64::from(gate.constant));
            for &(x, a) in &c.linear[l..gate.linear as usize] {
                coeff[x as usize][0] += w.times(i64::from(a));
            }
            l = gate.linear as usize;
            for &(x, y, a) in &c.products[k..gate.products as usize] {
                coeff[x as usize][1] += (w * products[k] * self.left).times(i64::from(a));
                coeff[y as usize][2] += products[k] * self.right;
                k += 1;
            }
        }
        for (port, w) in [ports.dot, ports.weight, ports.input, ports.magnitude]
            .into_iter()
            .zip(self.link)
        {
            coeff[port.i as usize][0] += w;
        }
        coeff[ports.sign.i as usize][0] += self.link[3].scale(1 << 31);
        let mut values = [ZERO; 3];
        let mut offsets = [constant, ZERO, ZERO];
        for (cell, coef) in c.cells.iter().zip(coeff) {
            let mut v = ZERO;
            for j in 0..cell.bits {
                v += bit[(cell.start + j) as usize].scale(1 << j);
            }
            for i in 0..3 {
                values[i] += coef[i] * v;
                offsets[i] -= coef[i].times(i64::from(cell.bias));
            }
        }
        let trace = external(g, p, &self.row)
            .into_iter()
            .zip(self.link)
            .fold(ZERO, |a, (v, w)| a - v * w);
        let (r, t) = (&self.row, &self.product_row);
        Terms {
            trace,
            auxiliary: values[0] * mass(&[r, row])
                + values[1] * mass(&[r, t, row])
                + values[2] * mass(&[t, row]),
            constant: offsets[0] * mass(&[r])
                + offsets[1] * mass(&[r, t])
                + offsets[2] * mass(&[t]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        descriptor::{geometry, layout},
        positive_cone::{Cone, Mode},
    };

    fn bits<const N: usize>(j: u64) -> [F; N] {
        std::array::from_fn(|i| if j >> i & 1 != 0 { ONE } else { ZERO })
    }

    #[test]
    fn first_and_last_score_offsets() {
        let g = geometry(&layout());
        let head = g.trace.projections.last().unwrap();
        let base = g.weight_columns() * COLUMN_BYTES;
        for (i, t) in [(0, 0), (VOCAB - 1, 15), (129, 4)] {
            let word = (t * VOCAB + i) as u64;
            let r = bits(((t << 18) | i) as u64);
            let offsets = [
                base + head.products + 4 * (47 * VOCAB as u64 + word),
                head.scale + 4 * i as u64,
                base + head.input_scales + 4 * (47 + t as u64),
                base + g.trace.scores + 4 * word,
            ];
            for (k, &start) in offsets.iter().enumerate() {
                for j in [0, 31] {
                    let mut expected = [ZERO; 4];
                    let w = ONE.scale(1 << j);
                    expected[k] = if k == 0 && j == 31 { -w } else { w };
                    assert_eq!(external(&g, &bits(8 * start + j), &r), expected);
                }
            }
        }
    }

    #[test]
    fn arbitrary_score_point_matches_gate_walk() {
        let g = geometry(&layout());
        let mut rng = Coins::new(&[111; 32]);
        let mut query = Point::sample(&mut rng);
        let mut c = Cone::new(Mode::Prove);
        let ports = score::build(&mut c, -17, 0x3e75_8234, 0x3b00_0001).unwrap();
        // Evaluate the transpose on a complete row of witness bits. With
        // matching Boolean row coordinates the padded domain has mass one.
        let pos = (15 << 18) | (VOCAB - 1);
        query.row = bits(pos as u64);
        query.product_row = query.row;
        let trace = bits(0);
        let mut actual = ZERO;
        let mut constant = None;
        for (cell, &value) in c.cells.iter().zip(&c.values) {
            let word = value + cell.bias;
            for j in 0..cell.bits {
                if word >> j & 1 == 0 {
                    continue;
                }
                let p = bits(((pos as u64) << 10) + u64::from(cell.start + j));
                let t = query.contract(&g, &trace, &p);
                actual += t.auxiliary;
                constant = Some(t.constant);
            }
        }
        let gates = eq(&query.gate);
        let products = eq(&query.product);
        let (mut l, mut k) = (0, 0);
        let mut expected = ZERO;
        let v = |x: u32| i64::from(c.values[x as usize]);
        for (gate, &w) in c.gates.iter().zip(&gates) {
            expected += w.times(i64::from(gate.constant));
            for &(x, a) in &c.linear[l..gate.linear as usize] {
                expected += w.times(v(x) * i64::from(a));
            }
            l = gate.linear as usize;
            for &(x, y, a) in &c.products[k..gate.products as usize] {
                expected += products[k]
                    * ((w * query.left).times(v(x) * i64::from(a)) + query.right.times(v(y)));
                k += 1;
            }
        }
        for (i, x) in [ports.dot, ports.weight, ports.input, ports.magnitude]
            .iter()
            .enumerate()
        {
            expected += query.link[i].times(v(x.i));
        }
        expected += query.link[3].times(v(ports.sign.i) << 31);
        assert_eq!(actual + constant.unwrap(), expected);
        query.row = bits(VOCAB as u64);
        query.product_row = query.row;
        let t = query.contract(&g, &trace, &bits((VOCAB as u64) << 10));
        assert_eq!((t.trace, t.auxiliary, t.constant), (ZERO, ZERO, ZERO));
    }

    #[test]
    fn truncated_axis_mass() {
        let mut rng = Coins::new(&[62; 32]);
        let a = Point::sample(&mut rng);
        let b = Point::sample(&mut rng);
        let axes = [&a.row, &a.product_row, &b.row];
        let direct = |r: &[F; 22]| (eq(&r[..18]), eq(&r[18..]));
        let [(x, u), (y, v), (z, w)] = axes.map(direct);
        let mut scores = ZERO;
        let mut tokens = ZERO;
        for j in 0..VOCAB {
            scores += x[j] * y[j] * z[j];
        }
        for j in 0..16 {
            tokens += u[j] * v[j] * w[j];
        }
        assert_eq!(mass(&axes), scores * tokens);
    }
}
