use spliff_core::{field::*, Transcript};
use spliff_verify::{
    relation::{Equation, System},
    sumcheck::{basis, challenge, next, DIGITS, PAD_START},
};

#[derive(Clone, Copy, Default)]
struct Triple {
    left: Slot8,
    right: Slot8,
    output: Slot8,
}

impl Triple {
    fn evaluate(self) -> Slot8 {
        self.left.mul(self.right).sub(self.output)
    }
    fn fold(self, y: Self, r: Slot8, scalar_right: bool) -> Self {
        let f = |a: Slot8, b: Slot8| a.add(r.mul(b.sub(a)));
        let right = if scalar_right {
            let mut v = r.scale(sub60(y.right.0[0], self.right.0[0]));
            v.0[0] = add60(v.0[0], self.right.0[0]);
            v
        } else {
            f(self.right, y.right)
        };
        Self {
            left: f(self.left, y.left),
            right,
            output: f(self.output, y.output),
        }
    }
}

pub fn prove(sys: &System, tr: Transcript, x: &[i64]) -> Option<Vec<(Slot8, Slot8)>> {
    let pads = x.get(sys.coords.next_multiple_of(PM60_D) + PAD_START..)?;
    prove_masked(sys, tr, x, pads)
}

fn pad(coins: &[i64], i: usize) -> Option<Slot8> {
    let mut a = Slot8::ZERO;
    for (j, out) in a.0.iter_mut().enumerate() {
        let offset = (8 * i + j) * DIGITS.len();
        for (d, &v) in DIGITS
            .into_iter()
            .zip(coins.get(offset..offset + DIGITS.len())?)
        {
            *out = add60(*out, mul60(d, signed60(i128::from(v))));
        }
    }
    Some(a)
}

pub fn prove_masked(
    sys: &System,
    mut tr: Transcript,
    x: &[i64],
    pads: &[i64],
) -> Option<Vec<(Slot8, Slot8)>> {
    let gamma = tr.draw_slot8(b"rows");
    let mut weight = Slot8::ONE;
    // Independent dummy rows hide both final multiplicands. Each row
    // contributes identically zero on the Boolean cube.
    let n = (sys.equations.len() + 2).next_power_of_two();
    let mut table = vec![Triple::default(); n];
    let start = 2 * n.ilog2() as usize;
    table[n - 2].left = pad(pads, start)?;
    table[n - 1].right = pad(pads, start + 1)?;
    for (dst, Equation(l, r, o)) in table.iter_mut().zip(&sys.equations) {
        // Validate the unweighted base-field equation before reducing.
        // This also checks rows whose weight would vanish for gamma = 0.
        let (a, b, c) = (l.eval(x), r.eval(x), o.eval(x));
        if mul60(a, b) != c {
            return None;
        }
        dst.left = weight.scale(a);
        dst.right = Slot8::from_scalar(b);
        if !o.is_zero() {
            dst.output = weight.scale(c);
        }
        weight = weight.mul(gamma);
    }
    let mut active = sys.equations.len();
    let mut claim = Slot8::ZERO;
    let mut rounds = Vec::with_capacity(n.ilog2() as usize + 1);
    let mut mask = Slot8::ZERO;
    while table.len() > 1 {
        // Only the data prefix and the last pair (containing the two
        // dummy rows or their fold) can be nonzero. Keep both in place.
        let last = table.len() / 2 - 1;
        let prefix = active.div_ceil(2).min(last);
        let first = rounds.is_empty();
        let (mut zero, mut quadratic) = (Slot8::ZERO, Slot8::ZERO);
        for i in (0..prefix).chain([last]) {
            let (a, b) = (table[2 * i], table[2 * i + 1]);
            // Each row vanishes at round zero. Only the last dummy B
            // is an extension element. Later rounds have general B.
            if !first {
                zero = zero.add(a.evaluate());
            }
            let da = b.left.sub(a.left);
            quadratic = quadratic.add(if first && i != last {
                da.scale(sub60(b.right.0[0], a.right.0[0]))
            } else {
                da.mul(b.right.sub(a.right))
            });
        }
        // q(2) - 2 q(1) + q(0) = 2 sum(delta A * delta B).
        let one = claim.sub(zero);
        let sum = one.add(quadratic);
        let two = sum.add(sum).sub(zero);
        // Previous univariates contribute half their prior sum. Future
        // univariates have zero Boolean sum and drop out of this round.
        let u = pad(pads, 2 * rounds.len())?;
        let v = pad(pads, 2 * rounds.len() + 1)?;
        let half = mask.scale(P60.div_ceil(2));
        let eval = |t| {
            let [a, b] = basis(t);
            half.add(u.mul(a)).add(v.mul(b))
        };
        // The two mask bases at 0 and 2 are [1,0] and [-3,2].
        let d = v.sub(u);
        let msg = (zero.add(half).add(u), two.add(half).add(d).add(d).sub(u));
        rounds.push(msg);
        let r = challenge(&mut tr, msg.0, msg.1);
        claim = next(claim, zero, two, r);
        mask = eval(r);
        for i in (0..prefix).chain([last]) {
            let (a, b) = (table[2 * i], table[2 * i + 1]);
            table[i] = a.fold(b, r, first && i != last);
        }
        // Only two locations in the gap can be read next round:
        // the odd prefix's sibling and the final dummy's sibling.
        active = active.div_ceil(2);
        if active < last {
            if active % 2 == 1 {
                table[active] = Triple::default();
            }
            table[last - 1] = Triple::default();
        }
        table.truncate(last + 1);
    }
    if table[0].evaluate() != claim {
        return None;
    }
    rounds.push((table[0].left, table[0].right));
    Some(rounds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_verify::relation::Form;

    #[test]
    fn matches_dense_three_point_sumcheck() {
        let pads: Vec<_> = (0..1024).map(|i| i * 17 - 2025).collect();
        let x = [0, 1, -8, 5, -40];
        for rows in [0, 1, 2, 3, 5, 6, 7, 8, 13, 15, 31, 62, 63, 264] {
            let mut sys = System::default();
            for i in 0..rows {
                if i % 3 == 0 {
                    sys.equations
                        .push(Equation(Form::var(2), Form::var(3), Form::var(4)));
                } else {
                    sys.bit(i % 2);
                }
            }
            let mut tr = Transcript::cascade();
            let fast = prove_masked(&sys, tr.clone(), &x, &pads).unwrap();
            let gamma = tr.draw_slot8(b"rows");
            let n = (rows + 2).next_power_of_two();
            let mut weight = Slot8::ONE;
            let mut table = vec![Triple::default(); n];
            for (t, Equation(a, b, c)) in table.iter_mut().zip(&sys.equations) {
                t.left = weight.scale(a.eval(&x));
                t.right = Slot8::from_scalar(b.eval(&x));
                t.output = weight.scale(c.eval(&x));
                weight = weight.mul(gamma);
            }
            let start = 2 * n.ilog2() as usize;
            table[n - 2].left = pad(&pads, start).unwrap();
            table[n - 1].right = pad(&pads, start + 1).unwrap();
            let mut mask = Slot8::ZERO;
            let mut claim = Slot8::ZERO;
            for (i, &msg) in fast[..fast.len() - 1].iter().enumerate() {
                let sum = |t| {
                    table.chunks_exact(2).fold(Slot8::ZERO, |s, p| {
                        s.add(p[0].fold(p[1], Slot8::from_scalar(t), false).evaluate())
                    })
                };
                let (zero, one, two) = (sum(0), sum(1), sum(2));
                assert_eq!(claim, zero.add(one));
                let masked = |t| {
                    let [a, b] = basis(t);
                    mask.scale(P60.div_ceil(2))
                        .add(pad(&pads, 2 * i).unwrap().mul(a))
                        .add(pad(&pads, 2 * i + 1).unwrap().mul(b))
                };
                assert_eq!(
                    msg,
                    (
                        zero.add(masked(Slot8::ZERO)),
                        two.add(masked(Slot8::from_scalar(2)))
                    )
                );
                let r = challenge(&mut tr, msg.0, msg.1);
                claim = next(claim, zero, two, r);
                mask = masked(r);
                table = table
                    .chunks_exact(2)
                    .map(|p| p[0].fold(p[1], r, false))
                    .collect();
            }
            assert_eq!(table.len(), 1);
            assert_eq!(*fast.last().unwrap(), (table[0].left, table[0].right));
            sys.bit(2);
            assert!(prove_masked(&sys, Transcript::cascade(), &x, &pads).is_none());
        }
    }
}
