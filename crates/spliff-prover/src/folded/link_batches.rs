//! Bind tall linked tables without expanding every selector at once.
//! Batches keep the original term order for the subsequent openings.
use super::*;

pub(super) struct Batches {
    groups: Vec<Vec<Term>>,
    coins: Vec<E4>,
    budget: usize,
}

impl Batches {
    fn size(l: &Layout, term: &Term, rounds: usize) -> usize {
        let log = protocol::row_log(l, term.t).saturating_sub(rounds);
        term.factors.len().saturating_mul(1 << log)
    }

    pub(super) fn new(l: &Layout, rows: &[Term], budget: usize) -> Option<Self> {
        let total = rows
            .iter()
            .fold(0usize, |n, t| n.saturating_add(Self::size(l, t, 0)));
        // A zero-round session asks for its openings immediately.
        if total <= budget || rows.iter().all(|t| protocol::row_log(l, t.t) == 0) {
            return None;
        }
        let mut groups = Vec::new();
        let mut group = Vec::new();
        let mut entries = 0usize;
        for term in rows {
            let n = Self::size(l, term, 0);
            if !group.is_empty() && entries.saturating_add(n) > budget / 2 {
                groups.push(std::mem::take(&mut group));
                entries = 0;
            }
            group.push(Term {
                t: term.t,
                coeff: term.coeff,
                factors: term.factors.clone(),
            });
            entries = entries.saturating_add(n);
        }
        groups.push(group);
        Some(Self {
            groups,
            coins: vec![],
            budget,
        })
    }

    fn load(&self, lp: &mut LinkProver<'_>, terms: &[Term]) {
        lp.polys = lp.products(terms);
        for &coin in &self.coins {
            lp.bind_columns(coin);
        }
    }

    pub(super) fn round(&self, lp: &mut LinkProver<'_>, degree: usize) -> Option<Vec<E4>> {
        let mut total = vec![E4::ZERO; degree + 1];
        let mut grid = Vec::new();
        for group in &self.groups {
            self.load(lp, group);
            // A global claim cannot recover a per-batch endpoint. Compute
            // both endpoints before summing the grids in the field.
            lp.rounds
                .evaluate(&mut grid, degree, None, &lp.polys, lp.columns.as_slice())?;
            for (sum, &value) in total.iter_mut().zip(&grid) {
                *sum = sum.add(value);
            }
            lp.columns.clear();
            lp.polys.clear();
        }
        Some(total)
    }

    pub(super) fn bind(mut self, lp: &mut LinkProver<'_>, x: E4) -> Option<Self> {
        self.coins.push(x);
        let remaining = self.groups.iter().flatten().fold(0usize, |n, t| {
            n.saturating_add(Self::size(lp.pw.l, t, self.coins.len()))
        });
        if remaining > self.budget
            && self
                .groups
                .iter()
                .flatten()
                .any(|t| protocol::row_log(lp.pw.l, t.t) > self.coins.len())
        {
            return Some(self);
        }
        let mut columns = Vec::new();
        let mut polys = Vec::new();
        for group in &self.groups {
            self.load(lp, group);
            for poly in &mut lp.polys {
                for index in &mut poly.cols {
                    *index += columns.len();
                }
            }
            for col in &mut lp.columns {
                if let LinkColumn::Dense(v) = col {
                    v.shrink_to_fit();
                }
            }
            columns.append(&mut lp.columns);
            polys.append(&mut lp.polys);
        }
        lp.columns = columns;
        lp.polys = polys;
        None
    }
}

#[test]
fn batches_match_mixed_height_grids_and_openings() {
    super::packed_tests::sample(&[64, 128], &[13, 1031], |pw| {
        let mut tr = Transcript::new(&[17; 32], &[42; 32]);
        let rows: Vec<_> = (0..14)
            .map(|i| {
                let t = i % 2;
                let mut factors = vec![
                    Factor::Select(vec![(i / 2, tr.draw_e4(b"selector"))]),
                    Factor::Limbs(vec![(2, 11, E4::ONE)]),
                ];
                if i % 3 == 0 {
                    factors.push(Factor::W(vec![(5, tr.draw_e4(b"weight"))]));
                }
                Term {
                    t,
                    coeff: tr.draw_e4(b"coeff"),
                    factors,
                }
            })
            .collect();
        let make = || LinkProver {
            pw: &*pw,
            sparse: None,
            batches: None,
            polys: vec![],
            rounds: Default::default(),
            columns: vec![],
            registers: vec![],
            partials: vec![],
        };
        let mut dense = make();
        let mut batched = make();
        dense.polys = dense.products(&rows);
        batched.batches = Batches::new(pw.l, &rows, 512);
        assert!(batched.batches.is_some());
        for _ in 0..protocol::row_log(pw.l, 1) {
            let grid = dense.round(3).unwrap();
            let claim = grid[0].add(grid[1]);
            assert_eq!(
                batched.round_with_claim(3, vec![], Some(claim)).unwrap(),
                grid
            );
            let x = tr.draw_e4(b"bind");
            dense.bind(x);
            batched.bind(x);
        }
        assert!(batched.batches.is_none());
        for (i, t) in rows.iter().enumerate() {
            for j in 0..t.factors.len() {
                assert_eq!(
                    dense.value(Query::At(i, j)).unwrap(),
                    batched.value(Query::At(i, j)).unwrap()
                );
            }
        }
    });
}
