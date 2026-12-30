//! Product grids shared by direct and folded links. A block owns consecutive
//! row pairs of one term. Its scratch depends on degree, independent of height.
use super::*;
use std::ops::Range;

pub(crate) trait Factors<C: ?Sized>: Sync {
    fn rows(&self, columns: &C) -> usize;
    fn coeff(&self) -> F;
    fn degree(&self) -> usize;
    fn at(&self, columns: &C, factor: usize, row: usize) -> F;
}

#[derive(Default)]
pub(crate) struct Rounds {
    jobs: Vec<(usize, Range<usize>)>,
    workers: Vec<Scratch>,
}

#[derive(Default)]
struct Scratch {
    grid: Vec<F>,
    sums: Vec<F>,
    product: Vec<F>,
    varying: Vec<(F, F)>,
}

impl Rounds {
    pub(crate) fn evaluate<C: Sync + ?Sized>(
        &mut self,
        grid: &mut Vec<F>,
        degree: usize,
        terms: &[impl Factors<C>],
        columns: &C,
    ) -> Option<()> {
        const BLOCK: usize = 1024;
        self.jobs.clear();
        for (id, term) in terms.iter().enumerate() {
            let pairs = term.rows(columns).div_ceil(2);
            for start in (0..pairs).step_by(BLOCK) {
                self.jobs.push((id, start..(start + BLOCK).min(pairs)));
            }
        }
        let jobs = &self.jobs;
        let count = jobs.len().min(rayon::current_num_threads());
        if count == 0 {
            return None;
        }
        if self.workers.len() < count {
            self.workers.resize_with(count, Scratch::default);
        }
        let workers = &mut self.workers[..count];
        let run = |(i, scratch): (usize, &mut Scratch)| {
            scratch.reset(degree);
            for (id, pairs) in jobs.iter().skip(i).step_by(count) {
                scratch.add(&terms[*id], columns, pairs.clone());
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
        if degree > 2 {
            self.sums.resize(width * (width + 1) / 2, F::ZERO);
            self.product.resize(width, F::ZERO);
            self.varying.clear();
            self.varying.reserve(degree);
        }
    }

    fn add<C: ?Sized>(&mut self, term: &impl Factors<C>, columns: &C, pairs: Range<usize>) {
        let d = term.degree();
        let at = |j, i| term.at(columns, j, i);
        if term.rows(columns) == 1 {
            // Shorter tables have one zero-extension factor per missing bit.
            let z = (0..d).fold(term.coeff(), |v, j| v.mul(at(j, 0)));
            extend(&mut self.grid, &mut [z, F::ZERO], F::ONE);
            return;
        }
        if d == 2 {
            let mut grid = crate::pcs::pair_grid(pairs.filter_map(|h| {
                let (a, c) = (at(0, 2 * h), at(0, 2 * h + 1));
                if a == F::ZERO && c == F::ZERO {
                    return None;
                }
                let (b, d) = (at(1, 2 * h), at(1, 2 * h + 1));
                (b != F::ZERO || d != F::ZERO).then_some([[a, b], [c, d]])
            }));
            extend(&mut self.grid, &mut grid, term.coeff());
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
