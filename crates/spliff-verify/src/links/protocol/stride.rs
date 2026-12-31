//! A fixed limb gets one independent coin. Its repetitions are the
//! Boolean coefficients of a multilinear polynomial in a fresh point
//! rho. Pad a short last cube with zero coefficients on both sides.
//! All witness commitments and virtual reads precede these challenges.
use super::{at, bits, eq_table, limb, point, Factor, Port, Term, Transcript, WireLink, F};
use alloc::{collections::BTreeMap, sync::Arc, vec, vec::Vec};

struct Grid {
    rho: Vec<F>,
    count: usize,
    eq: crate::LazyKey<Vec<F>>,
    mass: F,
}

impl Grid {
    fn new(rho: Vec<F>, count: usize) -> Self {
        let mass = crate::folded::lt_prefix_e4(count, &rho);
        Self {
            rho,
            count,
            eq: Default::default(),
            mass,
        }
    }

    // Aligned runs need only rho and its prefix mass on the verifier.
    fn weights(&self) -> &[F] {
        &self.eq.get_or_init(|| eq_table(&self.rho))[..self.count]
    }
}

#[derive(Clone)]
struct Run {
    start: usize,
    step: usize,
    grid: Arc<Grid>,
    weight: F,
}

#[derive(Clone, Default)]
pub struct Rows(Vec<Run>);

// The point and its prefixes are shared by every table. A repeated
// source often appears in thousands of limbs, especially for the NTT.
type Cache = BTreeMap<(usize, usize, usize, usize), F>;
impl Rows {
    /// Provers can bind the common selector once for adjacent limbs and
    /// keep the independent limb challenge on each product coefficient.
    pub fn single_run(&self) -> Option<(usize, usize, &[F], F)> {
        let [run] = self.0.as_slice() else {
            return None;
        };
        Some((run.start, run.step, run.grid.weights(), run.weight))
    }

    pub fn dense(&self, n: usize) -> Vec<F> {
        let mut v = vec![F::ZERO; n];
        for run in &self.0 {
            for (i, &x) in run.grid.weights().iter().enumerate() {
                let y = &mut v[run.start + i * run.step];
                *y = y.add(run.weight.mul(x));
            }
        }
        v
    }
    pub(super) fn eval(&self, r: &[F], cache: &mut Cache) -> F {
        F::sum_products(self.0.iter().map(|run| {
            let count = run.grid.count;
            let key = (r.len(), run.start, run.step, count);
            let value = cache.entry(key).or_insert_with(|| {
                // A singleton has no stride bits. Its unused step can
                // exceed the whole table, including a zero-bit table.
                if count == 1 {
                    return at(r, run.start);
                }
                if run.step.is_power_of_two() {
                    let lo = run.step.ilog2() as usize;
                    let hi = lo + run.grid.rho.len();
                    // A fixed high prefix is also possible when the
                    // varying bits of the start address are all zero.
                    if hi <= r.len()
                        && hi < usize::BITS as usize
                        && (run.start >> lo << lo) == (run.start >> hi << hi)
                    {
                        return at(&r[..lo], run.start & (run.step - 1))
                            .mul(crate::range::eq_prefix(&r[lo..hi], &run.grid.rho, count))
                            .mul(at(&r[hi..], run.start >> hi));
                    }
                }
                F::sum_products(
                    run.grid
                        .weights()
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| (x, at(r, run.start + i * run.step))),
                )
            });
            (run.weight, *value)
        }))
    }
}

pub(super) struct Builder {
    rho: Vec<F>,
    grids: BTreeMap<u16, Arc<Grid>>,
    columns: BTreeMap<(usize, u32, u32), Rows>,
}

#[cfg(test)]
#[test]
fn singleton_stride_uses_only_the_start_row() {
    let rows = Rows(vec![Run {
        start: 0,
        step: 1024,
        weight: F::ONE,
        grid: Arc::new(Grid::new(vec![], 1)),
    }]);
    assert_eq!(rows.eval(&[], &mut Cache::new()), F::ONE);
    let r = point(&mut Transcript::cascade(), b"row", 3);
    assert_eq!(rows.eval(&r, &mut Cache::new()), at(&r, 0));
}

#[test]
fn aligned_strides_need_no_dense_grid() {
    let mut tr = Transcript::cascade();
    let r = point(&mut tr, b"row", 8);
    for (start, step, count, aligned) in [(67, 4, 11, true), (7, 4, 11, false), (4, 3, 17, false)] {
        let grid = Arc::new(Grid::new(point(&mut tr, b"grid", bits(count)), count));
        let rows = Rows(vec![Run {
            start,
            step,
            grid: grid.clone(),
            weight: F::ONE,
        }]);
        let got = rows.eval(&r, &mut Cache::new());
        assert_eq!(grid.eq.get().is_none(), aligned);
        let dense = rows.dense(1 << r.len());
        assert_eq!(grid.mass, dense.iter().copied().fold(F::ZERO, F::add));
        assert_eq!(got, F::sum_products(dense.into_iter().zip(eq_table(&r))));
    }
}

impl Builder {
    pub fn new(links: &[WireLink], tr: &mut Transcript) -> Self {
        let max = links.iter().map(|l| l.repetitions()).max().unwrap_or(1);
        Self {
            rho: point(tr, b"fixed-stride/eq/v1", bits(usize::from(max))),
            grids: BTreeMap::new(),
            columns: BTreeMap::new(),
        }
    }

    pub fn push(&mut self, link: WireLink, mut coin: impl FnMut() -> F) -> Option<F> {
        let (a, da, b, n, x, count) = match link {
            WireLink::CopyStride(a, b, n, count, da, db) => {
                (a, da, Some((b, db)), u32::from(n), 0, count)
            }
            WireLink::PinStride(a, n, x, count, da) => (a, da, None, u32::from(n), x, count),
            _ => return None,
        };
        // Layout validation checked both endpoints and the bit bounds.
        link.instance(count.checked_sub(1)?)?;
        let grid = self.grids.entry(count).or_insert_with(|| {
            let rho = self.rho[..bits(count.into())].to_vec();
            Arc::new(Grid::new(rho, count.into()))
        });
        let mut expected = F::ZERO;
        for off in (0..n).step_by(32) {
            let len = (n - off).min(32);
            let c = coin();
            let mut add = |Port(t, r, w): Port, step: u32, weight| {
                self.columns
                    .entry((t as usize, w + off, len))
                    .or_default()
                    .0
                    .push(Run {
                        start: r as usize,
                        step: step as usize,
                        grid: grid.clone(),
                        weight,
                    });
            };
            add(a, da, c);
            if let Some((other, db)) = b {
                add(other, db, F::ZERO.sub(c));
            } else {
                expected = expected.add(c.mul(grid.mass).scale((x >> off) & ((1u64 << len) - 1)));
            }
        }
        Some(expected)
    }
    pub fn append(self, rows: &mut Vec<Term>) {
        for ((t, wire, len), v) in self.columns {
            let mut form = Vec::new();
            limb(&mut form, wire, len, F::ONE);
            rows.push(Term {
                t,
                coeff: F::ONE,
                factors: vec![Factor::Stride(v), Factor::Limbs(form)],
            });
        }
    }
}
