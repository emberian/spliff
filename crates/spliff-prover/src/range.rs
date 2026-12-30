//! Sumcheck over the actual signed digit planes. A logical coefficient
//! occupies eight consecutive entries, so the first two rounds need only
//! sixteen and 256 pattern buckets. Accumulate public weights by addition
//! before evaluating the polynomial on each distinct pattern.
use crate::pcs::E4Sink;
use rayon::prelude::*;
use spliff_core::{Transcript, E4};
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

// The high half of a code selects the odd value. Build each level
// once and reuse the last one for the third grid and its bind.
fn extend_table<const N: usize>(values: &[E4], x: E4) -> [E4; N] {
    debug_assert_eq!(values.len() * values.len(), N);
    core::array::from_fn(|k| lerp(values[k % values.len()], values[k / values.len()], x))
}

fn alphabet() -> [E4; 4] {
    let minus_one = E4::ZERO.sub(E4::ONE);
    [minus_one.add(minus_one), minus_one, E4::ZERO, E4::ONE]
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

type Bucket = [E4; 2];

fn merge(dst: &mut Bucket, [l, eq]: Bucket) {
    dst[0] = dst[0].add(l);
    dst[1] = dst[1].add(eq);
}

// The first two rounds use the same high-coordinate weights. Reduce
// four-digit buckets once, then marginalize the low and high nibbles.
fn buckets(digits: &[i8], items: &[Item]) -> ([Bucket; 64], Vec<Bucket>) {
    const SIZE: usize = 2 * 256;
    let workers = items.len().div_ceil(8192).min(rayon::current_num_threads());
    let block = items.len().div_ceil(workers);
    let mut sums = vec![[E4::ZERO; 2]; SIZE * workers];
    sums.par_chunks_exact_mut(SIZE)
        .zip(items.par_chunks(block))
        .enumerate()
        .for_each(|(j, (dst, rows))| {
            for (i, row) in rows.iter().enumerate() {
                let off = (j * block + i) * 8;
                let d = digits.get(off..off + 8).unwrap_or(&[0; 8]);
                let w = [row.l, row.eq];
                merge(&mut dst[code(&d[..4])], w);
                merge(&mut dst[256 + code(&d[4..])], w);
            }
        });
    let (total, rest) = sums.split_at_mut(SIZE);
    for part in rest.chunks_exact(SIZE) {
        for (dst, &v) in total.iter_mut().zip(part) {
            merge(dst, v);
        }
    }
    let mut pairs = [[E4::ZERO; 2]; 64];
    for (dst, group) in pairs.chunks_exact_mut(32).zip(total.chunks_exact(256)) {
        for (k, &w) in group.iter().enumerate() {
            merge(&mut dst[k & 15], w);
            merge(&mut dst[16 + (k >> 4)], w);
        }
    }
    sums.truncate(SIZE);
    (pairs, sums)
}

// P4(2b-a) in code order (a+2) + 4(b+2). Eight pairs vanish.
// An endpoint shift changes even the diagonal pairs.
fn quartic_at_two(group: &[Bucket]) -> E4 {
    let w = |k: usize| group[k][1];
    w(1).add(w(7))
        .add(w(8))
        .add(w(14))
        .scale(24)
        .add(w(2).add(w(13)).scale(120))
        .add(w(3).add(w(12)).scale(360))
}

fn prefix(
    buckets: &[Bucket],
    values: &[E4],
    v: &Vanish,
    r: &[E4],
    shift: E4,
    q: E4,
    degree: usize,
) -> Grid {
    let count = values.len() * values.len();
    let mut grid = [E4::ZERO; 10];
    let mut patterns = [[E4::ZERO; 3]; 256];
    let patterns = &mut patterns[..count];
    for (t, y) in grid[..=degree].iter_mut().enumerate() {
        let x = E4::from_scalar(t as u64);
        let xt = p2(x);
        let delta = shift.add(q.mul(xt));
        let boolean = r.is_empty() && t <= 1;
        let sparse = r.is_empty() && degree == 5 && t == 2;
        for (k, dst) in patterns.iter_mut().enumerate() {
            let lo = values[k % values.len()];
            let hi = values[k / values.len()];
            let u = lo.add(hi.sub(lo).scale(t as u64));
            let w = u.add(delta);
            // The binary pair's unshifted contribution is in the XOR
            // bucket. The correction is P2(u+d)-P2(u) = d(2u+d-1).
            let sign = if r.is_empty() && (k & 0b1010) == 0b1010 {
                delta.mul(u.add(w).sub(E4::ONE))
            } else {
                p2(w)
            };
            *dst = [w, if boolean || sparse { E4::ZERO } else { p4(w) }, sign];
        }
        for (j, group) in buckets.chunks_exact(count).enumerate() {
            let mut pt = [E4::ZERO; 3];
            pt[..r.len()].copy_from_slice(r);
            pt[r.len()] = x;
            for (k, p) in pt[r.len() + 1..].iter_mut().enumerate() {
                *p = E4::from_scalar((j as u64 >> k) & 1);
            }
            let (l, a, b) = factors(v, &pt);
            let dot = |weight: usize, col: usize| {
                E4::sum_products(
                    group
                        .iter()
                        .zip(patterns.iter())
                        .map(|(w, p)| (w[weight], p[col])),
                )
            };
            *y = y.add(dot(0, 0).mul(l));
            if !boolean {
                let four = if sparse {
                    quartic_at_two(group)
                } else {
                    dot(1, 1)
                };
                *y = y.add(four.mul(a));
            }
            if b != E4::ZERO {
                let mut two = dot(1, 2);
                if r.is_empty() {
                    two = two.add(binary_xor(group).mul(xt));
                }
                *y = y.add(two.mul(b));
            }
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
        r: Vec::with_capacity(shape.rounds()),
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
    sink.reserve(shape.masks());
    let (even_odd, quads) = buckets(digits, &items);
    let digits4 = alphabet();
    let grid = prefix(
        &even_odd,
        &digits4,
        v,
        &[],
        E4::ZERO,
        q,
        range::degree(0, leaf),
    );
    let first = mask.send(tr, sink, grid)?;
    let shift = q.mul(p2(first));
    let pairs = extend_table::<16>(&digits4, first);
    let grid = prefix(&quads, &pairs, v, &mask.r, shift, E4::ZERO, 5);
    drop(quads);
    mask.send(tr, sink, grid)?;
    let halves = extend_table::<256>(&pairs, mask.r[1]);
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
    use spliff_core::field::signed60;
    #[test]
    fn second_prefix_matches_dense_with_zero_padding() {
        let mut tr = Transcript::new(&[1; 32], &[9; 32]);
        let digits: Vec<_> = (0..256)
            .flat_map(|i| (0..8).map(move |k| (((i >> (2 * (k % 4))) + k / 4) % 4) as i8 - 2))
            .collect();
        let items: Vec<_> = (0..257)
            .map(|_| Item {
                l: tr.draw_e4(b"l"),
                eq: tr.draw_e4(b"eq"),
                w: E4::ZERO,
            })
            .collect();
        let (_, quads) = buckets(&digits, &items);
        let r = tr.draw_e4(b"r");
        let values = extend_table::<16>(&alphabet(), r);
        let v = Vanish::draw(&mut tr, 3, true);
        for shift in [E4::ZERO, p2(r).mul(tr.draw_e4(b"q"))] {
            let grid = prefix(&quads, &values, &v, &[r], shift, E4::ZERO, 5);
            for (t, &y) in grid[..=5].iter().enumerate() {
                let x = E4::from_scalar(t as u64);
                let mut dense = E4::ZERO;
                for (i, row) in items.iter().enumerate() {
                    let d = digits.get(8 * i..8 * i + 8).unwrap_or(&[0; 8]);
                    for (j, quad) in d.chunks_exact(4).enumerate() {
                        let at = |i: usize| E4::from_scalar(signed60(quad[i].into()));
                        let w = lerp(lerp(at(0), at(1), r), lerp(at(2), at(3), r), x).add(shift);
                        let (l, a, b) = factors(&v, &[r, x, E4::from_scalar(j as u64)]);
                        dense = dense
                            .add(row.l.mul(l).mul(w))
                            .add(row.eq.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
                    }
                }
                assert_eq!(y, dense);
            }
        }
    }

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
        let (pairs, _) = buckets(&digits, &items);
        for (q, degree) in [(E4::ZERO, 5), (E4([7, 5, 3, 1]), 9)] {
            let grid = prefix(&pairs, &alphabet(), &v, &[], E4::ZERO, q, degree);
            for (t, &value) in grid[..=degree].iter().enumerate() {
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
