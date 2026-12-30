//! Sumcheck over the actual signed digit planes. A logical coefficient
//! occupies eight consecutive entries, so the first two rounds need only
//! sixteen and 256 pattern buckets. Accumulate public weights by addition
//! before evaluating the polynomial on each distinct pattern.
use crate::pcs::E4Sink;
use rayon::prelude::*;
use spliff_core::{field::signed60, Transcript, E4};
use spliff_verify::{
    pcs::{e4_dot, layers::Linear},
    range::{self, p2, p4, Vanish},
    tensor_bin1::eq_e4,
};

type Grid = [E4; 10];

fn plus(mut a: Grid, b: Grid) -> Grid {
    for (x, y) in a.iter_mut().zip(b) {
        *x = x.add(y);
    }
    a
}

#[inline]
fn lerp(a: E4, b: E4, x: E4) -> E4 {
    a.add(x.mul(b.sub(a)))
}

struct Mask<'a> {
    pads: &'a [E4],
    prefix: E4,
    rounds: usize,
    claim: E4,
    leaf: bool,
    r: Vec<E4>,
}
impl Mask<'_> {
    fn send(&mut self, tr: &mut Transcript, sink: &mut E4Sink, mut grid: Grid) -> Option<E4> {
        let i = self.r.len();
        let d = range::degree(i, self.leaf);
        let remain = self.rounds - i - 1;
        let (pads, tail) = self.pads.split_at_checked(d)?;
        let eval = |x| {
            range::basis(x, d, 0)
                .zip(pads)
                .fold(self.prefix, |s, (b, &p)| s.add(b.mul(p)))
        };
        for (t, y) in grid[..=d].iter_mut().enumerate() {
            *y = y.add(eval(E4::from_scalar(t as u64)).scale(1 << remain));
            if t != 1 {
                sink.push_e4(*y);
            }
        }
        if grid[0].add(grid[1]) != self.claim {
            return None;
        }
        let (x, c) = range::bind(tr, self.claim, &mut grid[..=d])?;
        self.prefix = eval(x);
        self.pads = tail;
        self.claim = c;
        self.r.push(x);
        Some(x)
    }
}

fn table(r: &[E4]) -> Vec<E4> {
    let w = eq_e4(r);
    (0..1usize << (2 * w.len()))
        .map(|code| {
            w.iter().enumerate().fold(E4::ZERO, |s, (i, &v)| {
                s.add(v.scale(signed60(((code >> (2 * i)) & 3) as i128 - 2)))
            })
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
struct Item {
    l: E4,
    w: E4,
    eq: E4,
}
impl Item {
    fn fold(self, b: Self, x: E4) -> Self {
        Self {
            l: lerp(self.l, b.l, x),
            w: lerp(self.w, b.w, x),
            eq: lerp(self.eq, b.eq, x),
        }
    }
}

fn code(v: &[i8]) -> usize {
    v.iter()
        .enumerate()
        .fold(0, |s, (i, &d)| s | (((d + 2) as usize) << (2 * i)))
}

fn factors(v: &Vanish, r: &[E4]) -> (E4, E4, E4) {
    let l = spliff_verify::folded::pow_eq_e4(E4::from_scalar(4), r);
    let eq = v.beta.mul(range::eq_points(&v.tau[..3], r));
    (l, eq, v.sign.mul(r[0]).mul(r[1]).mul(r[2]))
}

/// In round zero, the binary subset of the signed pair table has
/// codes 10, 11, 14, 15. Both off-diagonal pairs contribute t(t-1).
fn binary_xor(group: &[[E4; 2]]) -> E4 {
    group[code(&[0, 1])][1].add(group[code(&[1, 0])][1])
}

fn prefix(
    digits: &[i8],
    items: &[Item],
    v: &Vanish,
    r: &[E4],
    shift: E4,
    q: E4,
    degree: usize,
) -> Grid {
    let n = 2 << r.len();
    let count = 1 << (2 * n);
    let groups = 8 / n;
    let buckets = items
        .par_chunks(8192)
        .enumerate()
        .map(|(block, rows)| {
            let mut sums = vec![[E4::ZERO; 2]; groups * count];
            for (i, row) in rows.iter().enumerate() {
                let off = (block * 8192 + i) * 8;
                let digits = digits.get(off..off + 8).unwrap_or(&[0; 8]);
                for (j, chunk) in digits.chunks_exact(n).enumerate() {
                    let b = &mut sums[j * count + code(chunk)];
                    b[0] = b[0].add(row.l);
                    b[1] = b[1].add(row.eq);
                }
            }
            sums
        })
        .reduce_with(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                x[0] = x[0].add(y[0]);
                x[1] = x[1].add(y[1]);
            }
            a
        })
        .unwrap();
    let values = table(r);
    let mut grid = [E4::ZERO; 10];
    for (t, y) in grid[..=degree].iter_mut().enumerate() {
        let x = E4::from_scalar(t as u64);
        let delta = shift.add(q.mul(p2(x)));
        // The tuple table depends only on the public challenges and
        // the committed shift. Reuse it for all high digit indices.
        let patterns: Vec<_> = (0..count)
            .map(|k| {
                let u = lerp(values[k % values.len()], values[k / values.len()], x);
                let w = u.add(delta);
                let binary = r.is_empty() && (k & 0b1010) == 0b1010;
                // For binary pairs the unshifted term is accounted for
                // once by binary_xor. Keep the correction P2(u+d)-P2(u).
                let sign = if binary {
                    delta.mul(u.add(w).sub(E4::ONE))
                } else {
                    p2(w)
                };
                (w, p4(w), sign)
            })
            .collect();
        for (j, group) in buckets.chunks_exact(count).enumerate() {
            let mut pt = [E4::ZERO; 3];
            pt[..r.len()].copy_from_slice(r);
            pt[r.len()] = x;
            for (k, p) in pt[r.len() + 1..].iter_mut().enumerate() {
                *p = E4::from_scalar((j as u64 >> k) & 1);
            }
            let (l, a, b) = factors(v, &pt);
            let mut lin = E4::ZERO;
            let mut four = E4::ZERO;
            let mut two = if r.is_empty() {
                binary_xor(group).mul(p2(x))
            } else {
                E4::ZERO
            };
            for (&[lw, eq], &(w, vanish, sign)) in group.iter().zip(&patterns) {
                lin = lin.add(lw.mul(w));
                four = four.add(eq.mul(vanish));
                two = two.add(eq.mul(sign));
            }
            *y = y.add(lin.mul(l)).add(four.mul(a)).add(two.mul(b));
        }
    }
    grid
}

/// Round two binds the last digit bit. Remaining variables are all
/// multilinear, including the equality basis on the high coordinates.
fn tail_grid(items: &[Item], a: E4, b: E4) -> Grid {
    items
        .par_chunks(4096)
        .map(|rows| {
            let mut grid = [E4::ZERO; 10];
            for pair in rows.chunks_exact(2) {
                let (mut t, y) = (pair[0], pair[1]);
                let step = Item {
                    l: y.l.sub(t.l),
                    w: y.w.sub(t.w),
                    eq: y.eq.sub(t.eq),
                };
                for z in &mut grid[..=5] {
                    let p = p2(t.w);
                    let poly = p.mul(
                        a.mul(t.w.add(E4::ONE))
                            .mul(t.w.add(E4::from_scalar(2)))
                            .add(b),
                    );
                    *z = z.add(t.eq.mul(poly)).add(t.l.mul(t.w));
                    t = Item {
                        l: t.l.add(step.l),
                        w: t.w.add(step.w),
                        eq: t.eq.add(step.eq),
                    };
                }
            }
            grid
        })
        .reduce(|| [E4::ZERO; 10], plus)
}

pub(crate) fn prove(
    tr: &mut Transcript,
    sink: &mut E4Sink,
    linear: &Linear<'_>,
    v: &Vanish,
    digits: &[i8],
    pads: &[E4],
    partial_pads: &[[E4; 64]],
) -> Option<(Vec<E4>, E4, E4)> {
    let shape = linear.shape;
    let leaf = shape.leaf();
    let mut mask = Mask {
        pads,
        prefix: E4::ZERO,
        rounds: shape.rounds(),
        claim: linear.target,
        leaf,
        r: Vec::new(),
    };
    let q = if leaf {
        E4::ZERO
    } else {
        pads[shape.masks() - 1]
    };
    let high = eq_e4(&linear.point[6..]);
    let low = eq_e4(&linear.point[..6]);
    let tau_lo = eq_e4(&v.tau[3..9]);
    let tau_hi = eq_e4(&v.tau[9..]);
    let mut items = vec![Item::default(); tau_hi.len() * 64];
    items.par_chunks_mut(64).enumerate().for_each(|(i, chunk)| {
        let s = if i < shape.data {
            high[i].mul(linear.scale)
        } else {
            E4::ZERO
        };
        for (k, row) in chunk.iter_mut().enumerate() {
            row.eq = tau_hi[i].mul(tau_lo[k]);
            row.l = if i < shape.data {
                s.mul(low[k])
            } else {
                linear.pads.get(i - shape.data).map_or(E4::ZERO, |a| a[k])
            };
        }
    });
    let grid = prefix(digits, &items, v, &[], E4::ZERO, q, range::degree(0, leaf));
    let first = mask.send(tr, sink, grid)?;
    let shift = q.mul(p2(first));
    let grid = prefix(digits, &items, v, &mask.r, shift, E4::ZERO, 5);
    mask.send(tr, sink, grid)?;
    let halves = table(&mask.r);
    let pairs = |i: usize| {
        let d = digits.get(8 * i..8 * i + 8).unwrap_or(&[0; 8]);
        [
            halves[code(&d[..4])].add(shift),
            halves[code(&d[4..])].add(shift),
        ]
    };
    let factors_at = |x| factors(v, &[first, mask.r[1], x]);
    let fs: [_; 6] = core::array::from_fn(|i| factors_at(E4::from_scalar(i as u64)));
    let grid = items
        .par_chunks(4096)
        .enumerate()
        .map(|(j, rows)| {
            let mut grid = [E4::ZERO; 10];
            for (i, row) in rows.iter().enumerate() {
                let [mut w, y] = pairs(j * 4096 + i);
                let step = y.sub(w);
                for (dst, (l, a, b)) in grid.iter_mut().zip(fs) {
                    *dst = dst
                        .add(row.l.mul(l).mul(w))
                        .add(row.eq.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
                    w = w.add(step);
                }
            }
            grid
        })
        .reduce(|| [E4::ZERO; 10], plus);
    let x = mask.send(tr, sink, grid)?;
    let (l, a, b) = factors(v, &mask.r);
    items.par_iter_mut().enumerate().for_each(|(i, item)| {
        let [u, v] = pairs(i);
        item.w = lerp(u, v, x);
        item.l = item.l.mul(l);
    });
    while items.len() > 1 {
        let grid = tail_grid(&items, a, b);
        let x = mask.send(tr, sink, grid)?;
        let half = items.len() / 2;
        for i in 0..half {
            items[i] = items[2 * i].fold(items[2 * i + 1], x);
        }
        items.truncate(half);
    }
    let Item { w, l, .. } = items[0];
    if leaf {
        let coeff = eq_e4(&mask.r[..6]);
        let cols = eq_e4(&mask.r[12..]);
        let pad = partial_pads
            .iter()
            .zip(cols)
            .fold(E4::ZERO, |s, (z, e)| s.add(e.mul(e4_dot(z, &coeff))));
        let mut grid = [E4::ZERO; 10];
        for (i, dst) in grid[..=5].iter_mut().enumerate() {
            let x = E4::from_scalar(i as u64);
            *dst = E4::ONE.sub(x).mul(v.at(&mask.r, l, w.add(x.mul(pad))));
        }
        mask.send(tr, sink, grid)?;
    } else {
        sink.push_e4(w);
    }
    Some((mask.r, mask.claim, w))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn xor_and_quaternary_buckets_match_dense_with_endpoint_pad() {
        let digits: Vec<i8> = (-2..=1)
            .flat_map(|a| (-2..=1).flat_map(move |b| [a, b, a, b, a, b, a, b]))
            .collect();
        let items: Vec<_> = (0..16)
            .map(|i| Item {
                l: E4([i + 1, 2, 3, 4]),
                eq: E4([7, 1, i, 9]),
                w: E4::ZERO,
            })
            .collect();
        let v = Vanish {
            tau: vec![E4([4, 5, 6, 1]); 3],
            beta: E4([2, 0, 5, 3]),
            sign: E4([3, 7, 13, 17]),
        };
        for q in [E4::ZERO, E4([7, 5, 3, 1])] {
            let grid = prefix(&digits, &items, &v, &[], E4::ZERO, q, 9);
            for (t, &value) in grid.iter().enumerate() {
                let x = E4::from_scalar(t as u64);
                let mut dense = E4::ZERO;
                for (row, d) in items.iter().zip(digits.chunks_exact(8)) {
                    for (j, pair) in d.chunks_exact(2).enumerate() {
                        let (l, a, b) = factors(
                            &v,
                            &[
                                x,
                                E4::from_scalar((j & 1) as u64),
                                E4::from_scalar((j >> 1) as u64),
                            ],
                        );
                        let z = i128::from(pair[0]) + t as i128 * i128::from(pair[1] - pair[0]);
                        let w = E4::from_scalar(signed60(z)).add(q.mul(p2(x)));
                        dense = dense
                            .add(row.l.mul(l).mul(w))
                            .add(row.eq.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
                    }
                }
                assert_eq!(value, dense);
            }
        }
    }
}
