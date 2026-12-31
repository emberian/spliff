//! Product grids shared by direct and folded links. A block owns consecutive
//! row pairs of one term. Its scratch depends on degree, independent of height.
use super::*;
use spliff_core::field::{red128_p60, sub60, E4Products};
use std::ops::Range;

pub(crate) trait Factors<C: ?Sized>: Sync {
    fn rows(&self, columns: &C) -> usize;
    fn coeff(&self) -> F;
    fn degree(&self) -> usize;
    fn at(&self, columns: &C, factor: usize, row: usize) -> F;
    fn scalars<'a>(&self, _columns: &'a C) -> Option<&'a [u64]> {
        None
    }
}

#[derive(Default)]
pub(crate) struct Rounds {
    jobs: Vec<(usize, Range<usize>)>,
    workers: Vec<Scratch>,
}

#[derive(Default)]
struct Scratch {
    grid: Vec<F>,
    quadratic: [F; 3],
    sums: Vec<F>,
    product: Vec<F>,
    varying: Vec<(F, F)>,
}

impl Rounds {
    pub(crate) fn evaluate<C: Sync + ?Sized>(
        &mut self,
        grid: &mut Vec<F>,
        degree: usize,
        claim: Option<F>,
        terms: &[impl Factors<C>],
        columns: &C,
    ) -> Option<()> {
        const BLOCK: usize = 1024;
        self.jobs.clear();
        let mut work = 0;
        for (id, term) in terms.iter().enumerate() {
            if term.coeff() == F::ZERO {
                continue;
            }
            let pairs = term.rows(columns).div_ceil(2);
            work += pairs * term.degree();
            for start in (0..pairs).step_by(BLOCK) {
                self.jobs.push((id, start..(start + BLOCK).min(pairs)));
            }
        }
        let jobs = &self.jobs;
        // In the last rounds the cost of dispatching each small term
        // exceeds the remaining arithmetic.
        let count = if work < 1024 {
            jobs.len().min(1)
        } else {
            jobs.len().min(rayon::current_num_threads())
        };
        if count == 0 {
            grid.clear();
            grid.resize(degree + 1, F::ZERO);
            return (!terms.is_empty()).then_some(());
        }
        if self.workers.len() < count {
            self.workers.resize_with(count, Scratch::default);
        }
        let workers = &mut self.workers[..count];
        let run = |(i, scratch): (usize, &mut Scratch)| {
            scratch.reset(degree);
            for (id, pairs) in jobs.iter().skip(i).step_by(count) {
                scratch.add(&terms[*id], columns, pairs.clone(), claim.is_none());
            }
        };
        if count == 1 {
            run((0, &mut workers[0]));
        } else {
            workers.par_iter_mut().enumerate().for_each(run);
        }
        grid.clear();
        grid.extend_from_slice(&workers[0].grid);
        for worker in &workers[1..] {
            for (dst, &v) in grid.iter_mut().zip(&worker.grid) {
                *dst = dst.add(v);
            }
        }
        if degree >= 2 {
            // All quadratics share the same three basis polynomials. Remove
            // the other degrees (including zero-extended short terms) before
            // recovering the missing endpoint. Extend only once per round.
            let mut totals = [F::ZERO; 3];
            for worker in workers {
                for (sum, v) in totals.iter_mut().zip(worker.quadratic) {
                    *sum = sum.add(v);
                }
            }
            let [zero, mut one, delta] = totals;
            if let Some(value) = claim {
                one = value.sub(grid[0]).sub(grid[1]).sub(zero);
            }
            let half = one.add(delta);
            extend(grid, &mut [zero, one, half.add(half).sub(zero)], F::ONE);
        }
        Some(())
    }
}

// Continue a degree-k grid with forward differences. Scale the k+1
// known points before extending them to the common round degree.
fn extend(dst: &mut [F], values: &mut [F], coeff: F) {
    for (sum, v) in dst.iter_mut().zip(&mut *values) {
        if coeff != F::ONE {
            *v = v.mul(coeff);
        }
        *sum = sum.add(*v);
    }
    if dst.len() <= values.len() {
        return;
    }
    for n in (1..values.len()).rev() {
        for i in 0..n {
            values[i] = values[i + 1].sub(values[i]);
        }
    }
    for sum in &mut dst[values.len()..] {
        for i in 1..values.len() {
            values[i] = values[i].add(values[i - 1]);
        }
        *sum = sum.add(values[values.len() - 1]);
    }
}

impl Scratch {
    fn reset(&mut self, degree: usize) {
        let width = degree + 1;
        self.grid.resize(width, F::ZERO);
        self.grid.fill(F::ZERO);
        self.quadratic = [F::ZERO; 3];
        if degree > 2 {
            self.sums.resize(width * (width + 1) / 2, F::ZERO);
            self.product.resize(width, F::ZERO);
            self.varying.clear();
            self.varying.reserve(degree);
        }
    }

    fn add<C: ?Sized>(
        &mut self,
        term: &impl Factors<C>,
        columns: &C,
        pairs: Range<usize>,
        need_one: bool,
    ) {
        let d = term.degree();
        let at = |j, i| term.at(columns, j, i);
        if term.rows(columns) == 1 {
            // Shorter tables have one zero-extension factor per missing bit.
            let z = (0..d).fold(term.coeff(), |v, j| v.mul(at(j, 0)));
            extend(&mut self.grid, &mut [z, F::ZERO], F::ONE);
            return;
        }
        if d == 2 {
            let values = if let Some(scalars) = term.scalars(columns) {
                scalar_grid(pairs, |i| at(0, i), scalars, need_one)
            } else {
                let [mut zero, mut one, mut delta] = [(); 3].map(|_| E4Products::default());
                for h in pairs {
                    let (a, c) = (at(0, 2 * h), at(0, 2 * h + 1));
                    if a == F::ZERO && c == F::ZERO {
                        continue;
                    }
                    let (b, d) = (at(1, 2 * h), at(1, 2 * h + 1));
                    if b == F::ZERO && d == F::ZERO {
                        continue;
                    }
                    zero.push(a, b);
                    if need_one {
                        one.push(c, d);
                    }
                    delta.push(c.sub(a), d.sub(b));
                }
                [zero.finish(), one.finish(), delta.finish()]
            };
            for (dst, v) in self.quadratic.iter_mut().zip(values) {
                *dst = dst.add(if term.coeff() == F::ONE {
                    v
                } else {
                    term.coeff().mul(v)
                });
            }
            return;
        }
        if d == 1 {
            let mut grid = [F::ZERO; 2];
            for h in pairs {
                grid[0] = grid[0].add(at(0, 2 * h));
                grid[1] = grid[1].add(at(0, 2 * h + 1));
            }
            extend(&mut self.grid, &mut grid, term.coeff());
            return;
        }

        // Adjacent pointers often agree on high chunks. Accumulate each
        // actual degree in a separate row of a triangular buffer.
        let sums = &mut self.sums[..(d + 1) * (d + 2) / 2];
        sums.fill(F::ZERO);
        'row: for h in pairs {
            let mut constant = F::ONE;
            self.varying.clear();
            for j in 0..d {
                let (a, b) = (at(j, 2 * h), at(j, 2 * h + 1));
                if a != b {
                    self.varying.push((a, b.sub(a)));
                } else if a == F::ZERO {
                    continue 'row;
                } else if a != F::ONE {
                    constant = if constant == F::ONE {
                        a
                    } else {
                        constant.mul(a)
                    };
                }
            }
            let width = self.varying.len() + 1;
            let prod = &mut self.product[..width];
            let mut init = constant != F::ONE || self.varying.is_empty();
            if init {
                prod.fill(constant);
            }
            for &(mut y, slope) in &self.varying {
                let scalar = y.0[1..] == [0; 3] && slope.0[1..] == [0; 3];
                for v in &mut *prod {
                    *v = if !init {
                        y
                    } else if scalar {
                        v.scale(y.0[0])
                    } else {
                        v.mul(y)
                    };
                    y = y.add(slope);
                }
                init = true;
            }
            let start = width * (width - 1) / 2;
            for (sum, &v) in sums[start..].iter_mut().zip(prod.iter()) {
                *sum = sum.add(v);
            }
        }
        for k in 0..=d {
            let start = k * (k + 1) / 2;
            let row = &mut sums[start..=start + k];
            if row.iter().any(|&v| v != F::ZERO) {
                extend(&mut self.grid, row, term.coeff());
            }
        }
    }
}

// Unsigned limbs and two's-complement ports are base-field scalars before
// the first bind. Each sum contains at most 256 products below 2^120.
fn scalar_grid(
    pairs: Range<usize>,
    at: impl Fn(usize) -> F,
    values: &[u64],
    need_one: bool,
) -> [F; 3] {
    let mut result = [F::ZERO; 3];
    for start in (pairs.start..pairs.end).step_by(256) {
        let mut sums = [[0u128; 4]; 3];
        for h in start..pairs.end.min(start + 256) {
            let (b, d) = (values[2 * h], values[2 * h + 1]);
            if b | d == 0 {
                continue;
            }
            let (a, c) = (at(2 * h), at(2 * h + 1));
            if a == F::ZERO && c == F::ZERO {
                continue;
            }
            let (x, y) = (c.sub(a), sub60(d, b));
            for j in 0..4 {
                sums[0][j] += u128::from(a.0[j]) * u128::from(b);
                if need_one {
                    sums[1][j] += u128::from(c.0[j]) * u128::from(d);
                }
                sums[2][j] += u128::from(x.0[j]) * u128::from(y);
            }
        }
        for (dst, sum) in result.iter_mut().zip(sums) {
            *dst = dst.add(F(sum.map(red128_p60)));
        }
    }
    result
}
