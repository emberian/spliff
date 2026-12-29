//! Quadratic sumcheck with an additive zero-sum Libra polynomial. In every
//! variable a(X-1/2)+b X(X-1) sums to zero on {0,1}. The opening must bind
//! a,b before the first message and include their evaluation at the end.
use crate::{field::*, transcript::*};
use rayon::prelude::*;
pub type Pair = [F; 2];
pub struct End {
    pub r: Vec<F>,
    pub value: F,
    pub last: Pair,
}
pub fn basis(r: F) -> Pair {
    [r - F::base(P.div_ceil(2)), r * (r - ONE)]
}
pub fn dot(a: &[F], b: &[F]) -> F {
    assert_eq!(a.len(), b.len());
    let serial = |(a, b): (&[F], &[F])| a.iter().zip(b).fold(ZERO, |s, (&u, &v)| s + u * v);
    if a.len() < 16384 {
        return serial((a, b));
    }
    a.par_chunks(2048)
        .zip(b.par_chunks(2048))
        .map(serial)
        .reduce(|| ZERO, |a, b| a + b)
}
pub fn rand_mask(rng: &mut Coins, n: usize) -> Vec<Pair> {
    (0..n).map(|_| [rng.f(), rng.f()]).collect()
}

use crate::metal::Table;

// All paths use the same Fiat-Shamir order and additive Libra polynomial.
pub struct Rounds<'a> {
    tr: &'a mut Tape,
    mask: &'a [Pair],
    m: usize,
    prev: F,
    end: End,
}
impl<'a> Rounds<'a> {
    pub fn new(tr: &'a mut Tape, claim: F, n: usize, mask: &'a [Pair], prev: F) -> Self {
        if tr.is_proving() {
            assert_eq!(mask.len(), log(n));
        }
        Self {
            tr,
            mask,
            m: log(n),
            prev,
            end: End {
                r: vec![],
                value: claim,
                last: [ZERO; 2],
            },
        }
    }
    fn next(&mut self, [mut a, mut b]: Pair) -> Check<F> {
        let i = self.end.r.len();
        let pair = self.mask.get(i).copied().unwrap_or([ZERO; 2]);
        let copies = 1 << (self.m - i - 1);
        a += (self.prev - pair[0].scale(P.div_ceil(2))).scale(copies);
        b += pair[1].scale(copies);
        let a = self.tr.send(a)?;
        let b = self.tr.send(b)?;
        let x = self.tr.coins("quadratic round").f();
        let j = basis(x);
        self.end.value = a.lerp(self.end.value - a, x) + j[1] * b;
        self.prev += dot(&j, &pair);
        self.end.r.push(x);
        Ok(x)
    }
    // For a packed block, G[i,j] = sum_high L[high,i] R[high,j].
    // Interpolate both indices with the very same round challenge.
    pub fn prefix(&mut self, mut g: Vec<F>, mut d: usize) -> Check<Vec<F>> {
        assert_eq!(g.len(), d * d);
        while d > 1 {
            let mut p = [ZERO; 2];
            for i in (0..d).step_by(2) {
                let k = i * d + i;
                p[0] += g[k];
                p[1] += g[k] + g[k + d + 1] - g[k + 1] - g[k + d];
            }
            let r = self.next(p)?;
            for i in 0..d / 2 {
                for j in 0..d / 2 {
                    let k = 2 * (i * d + j);
                    g[i * d / 2 + j] = g[k]
                        .lerp(g[k + 1], r)
                        .lerp(g[k + d].lerp(g[k + d + 1], r), r);
                }
            }
            d /= 2;
        }
        Ok(eq(&self.end.r))
    }
    pub fn finish(mut self, mut n: usize, table: Option<Table>) -> Check<End> {
        if let Some(mut src) = table {
            assert!(self.tr.is_proving());
            assert_eq!(self.m, self.end.r.len() + log(n));
            // Keep the first two levels in place on large tables.
            // Interpolation also produces the next reduction, so only a
            // single dispatch per subsequent Fiat-Shamir round is needed.
            if n >= 32768 {
                let mut stride = 1;
                let mut stages = (n / 32768).ilog2().min(2);
                let mut dst = Table::new(n.div_ceil(2 << stages));
                let mut sums = Table::new(4096);
                let mut p = src.dispatch(&mut dst, &mut sums, n, None, stride, stages > 0);
                while n >= 32768 {
                    let r = self.next(p)?;
                    let in_place = stages > 0;
                    p = src.dispatch(&mut dst, &mut sums, n, Some(r), stride, in_place);
                    if in_place {
                        stride *= 2;
                        stages -= 1;
                    } else {
                        std::mem::swap(&mut src, &mut dst);
                        stride = 1;
                    }
                    n = n.div_ceil(2);
                }
            }
            let v = src.data();
            while n > 1 {
                let mut p = [ZERO; 2];
                for a in v[..n].chunks(2) {
                    let [x, y] = a[0];
                    let [u, w] = a.get(1).copied().unwrap_or([ZERO; 2]);
                    p[0] += x * y;
                    p[1] += (u - x) * (w - y);
                }
                let r = self.next(p)?;
                for i in 0..n.div_ceil(2) {
                    let [x, y] = v[2 * i];
                    let [u, w] = if 2 * i + 1 < n {
                        v[2 * i + 1]
                    } else {
                        [ZERO; 2]
                    };
                    v[i] = [x.lerp(u, r), y.lerp(w, r)];
                }
                n = n.div_ceil(2);
            }
            self.end.last = v[0];
        } else {
            assert!(!self.tr.is_proving());
            while self.end.r.len() < self.m {
                self.next([ZERO; 2])?;
            }
        }
        Ok(self.end)
    }
}
pub fn read(tr: &mut Tape, claim: F, n: usize) -> Check<End> {
    Rounds::new(tr, claim, n, &[], ZERO).finish(n, None)
}
// A digit column contains short signed integers. Contract two variables in
// this representation before allocating the much larger Metal pair table.
// Across 1024 rows, each signed sum needs at most 16 + 61 + 10 bits.
fn digit_cross(cols: &[Vec<i64>], t: &[F], h: usize, sparse: bool) -> Vec<F> {
    const BLOCK: usize = 4096;
    assert!(h.is_multiple_of(BLOCK));
    assert_eq!(t.len(), h * cols.len());
    t.par_chunks_exact(BLOCK)
        .enumerate()
        .map(|(b, q)| {
            let i = b * BLOCK;
            let x = &cols[i / h][i % h..][..BLOCK];
            let mut tmp = [[0i128; 3]; 16];
            for (a, w) in x.chunks_exact(4).zip(q.chunks_exact(4)) {
                for (&v, row) in a.iter().zip(tmp.chunks_exact_mut(4)) {
                    if sparse && v == 0 {
                        continue;
                    }
                    for (out, &f) in row.iter_mut().zip(w) {
                        for (dst, coefficient) in out.iter_mut().zip(f.0) {
                            *dst += i128::from(v) * i128::from(coefficient);
                        }
                    }
                }
            }
            tmp.map(|v| F(v.map(|x| signed((x % i128::from(P)) as i64))))
        })
        .reduce(|| [ZERO; 16], |a, b| std::array::from_fn(|i| a[i] + b[i]))
        .to_vec()
}
pub fn linear(
    tr: &mut Tape,
    target: F,
    cols: &[Vec<i64>],
    t: Vec<F>,
    h: usize,
    mask: &[Pair],
    constant: F,
) -> Check<(End, F)> {
    let n = t.len();
    if tr.is_proving() {
        let sparse = !tr.options.constant_time_zk;
        let mut rounds = Rounds::new(tr, target, n, mask, constant);
        let r = rounds.prefix(digit_cross(cols, &t, h, sparse), 4)?;
        let mut a = Table::new(n / 4);
        a.data()
            .par_chunks_exact_mut(h / 4)
            .zip(cols)
            .zip(t.par_chunks_exact(h))
            .for_each(|((dst, w), t)| {
                for ((p, x), y) in dst.iter_mut().zip(w.chunks_exact(4)).zip(t.chunks_exact(4)) {
                    let left = (0..4).fold(ZERO, |s, i| {
                        s + if sparse {
                            r[i].times(x[i])
                        } else {
                            r[i].scale(signed(x[i]))
                        }
                    });
                    let right = (0..4).fold(ZERO, |s, i| s + r[i] * y[i]);
                    *p = [left, right];
                }
            });
        drop(t);
        let e = rounds.finish(n / 4, Some(a))?;
        let v = e.last[1];
        Ok((e, v))
    } else {
        let e = read(tr, target, n)?;
        let b = log(h);
        let lo = eq(&e.r[..b]);
        let hi = eq(&e.r[b..]);
        let v = t
            .chunks(h)
            .zip(hi)
            .fold(ZERO, |s, (a, c)| s + c * dot(a, &lo));
        Ok((e, v))
    }
}

#[test]
fn signed_digit_prefix_matches_dense() {
    let h = 8192;
    let mut r = Coins::new(&[33; 32]);
    let cols: Vec<Vec<_>> = (0..3)
        .map(|_| (0..h).map(|_| r.word() as i16 as i64).collect())
        .collect();
    let t: Vec<_> = (0..h * cols.len()).map(|_| r.f()).collect();
    let g = digit_cross(&cols, &t, h, true);
    assert_eq!(g, digit_cross(&cols, &t, h, false));
    let mut dense = [ZERO; 16];
    for (xs, ys) in cols
        .iter()
        .flat_map(|v| v.chunks_exact(4))
        .zip(t.chunks_exact(4))
    {
        for i in 0..4 {
            for j in 0..4 {
                dense[4 * i + j] += ys[j].times(xs[i]);
            }
        }
    }
    assert_eq!(g, dense);
}
