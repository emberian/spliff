//! Bind tall linked tables without expanding every selector at once.
//! Batches keep the original term order for the subsequent openings.
use super::*;

pub(super) struct Batches {
    groups: Vec<Vec<Term>>,
    // A full projected selector already occupies one field element per
    // row. Its two half-length factors replace that storage after bind 1.
    projected: Bound,
    coins: Vec<E4>,
    budget: usize,
}

#[derive(Default)]
struct Bound {
    columns: Vec<LinkColumn>,
    polys: Vec<LinkPoly>,
}

impl Bound {
    fn take(&mut self, lp: &mut LinkProver<'_>) {
        for poly in &mut lp.polys {
            for index in &mut poly.cols {
                *index += self.columns.len();
            }
        }
        self.columns.append(&mut lp.columns);
        self.polys.append(&mut lp.polys);
    }

    fn swap(&mut self, lp: &mut LinkProver<'_>) {
        std::mem::swap(&mut self.columns, &mut lp.columns);
        std::mem::swap(&mut self.polys, &mut lp.polys);
    }
}

fn full_projection(l: &Layout, term: &Term) -> bool {
    matches!(term.factors.as_slice(),
        [Factor::Projected(weights), Factor::Limbs(_)]
        if weights.len() > 1 && weights.len() == 1 << protocol::row_log(l, term.t))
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
        // Only the contiguous suffix can retire independently without
        // reordering Query::At. Leave partially filled ports on replay.
        let cut = rows
            .iter()
            .rposition(|t| !full_projection(l, t))
            .map_or(0, |i| i + 1);
        for (i, term) in rows.iter().enumerate() {
            let n = Self::size(l, term, 0);
            if !group.is_empty() && (i == cut || entries.saturating_add(n) > budget / 2) {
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
            projected: Bound::default(),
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

    pub(super) fn round(
        &self,
        lp: &mut LinkProver<'_>,
        degree: usize,
        claim: Option<E4>,
    ) -> Option<Vec<E4>> {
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
        if !self.projected.polys.is_empty() {
            let rest = claim.map(|v| v.sub(total[0]).sub(total[1]));
            lp.rounds.evaluate(
                &mut grid,
                degree,
                rest,
                &self.projected.polys,
                self.projected.columns.as_slice(),
            )?;
            for (sum, value) in total.iter_mut().zip(grid) {
                *sum = sum.add(value);
            }
        }
        Some(total)
    }

    pub(super) fn bind(mut self, lp: &mut LinkProver<'_>, x: E4) -> Option<Self> {
        self.coins.push(x);
        if self.coins.len() == 1 {
            let cut = self
                .groups
                .iter()
                .rposition(|g| !g.iter().all(|t| full_projection(lp.pw.l, t)))
                .map_or(0, |i| i + 1);
            for group in self.groups.split_off(cut) {
                lp.polys = lp.products(&group);
                drop(group);
                lp.bind_columns(x);
                self.projected.take(lp);
            }
        } else if !self.projected.polys.is_empty() {
            self.projected.swap(lp);
            lp.bind_columns(x);
            self.projected.swap(lp);
        }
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
        if self.groups.is_empty() {
            self.projected.swap(lp);
            return None;
        }
        let mut bound = Bound::default();
        for group in &self.groups {
            self.load(lp, group);
            for col in &mut lp.columns {
                if let LinkColumn::Dense(v) = col {
                    v.shrink_to_fit();
                }
            }
            bound.take(lp);
        }
        if !self.projected.polys.is_empty() {
            self.projected.swap(lp);
            bound.take(lp);
        }
        bound.swap(lp);
        None
    }
}

#[test]
fn batches_match_mixed_height_grids_and_openings() {
    for n in [1031, 2048] {
        super::packed_tests::sample(&[64, 128], &[13, n], |pw| {
            let mut tr = Transcript::new(&[17; 32], &[42; 32]);
            let mut rows: Vec<_> = (0..14)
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
            for wire in 2..5 {
                let weights = (0..n).map(|_| tr.draw_e4(b"projected")).collect();
                rows.push(Term {
                    t: 1,
                    coeff: E4::ONE,
                    factors: vec![
                        Factor::Projected(std::sync::Arc::new(weights)),
                        Factor::Limbs(vec![
                            (wire, 11, E4::ONE),
                            (wire + 10, 1, E4::from_scalar(P60 - 2048)),
                        ]),
                    ],
                });
            }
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
            let mut point = Vec::new();
            for round in 0..protocol::row_log(pw.l, 1) {
                let grid = dense.round(3).unwrap();
                let claim = grid[0].add(grid[1]);
                assert_eq!(
                    batched.round_with_claim(3, vec![], Some(claim)).unwrap(),
                    grid
                );
                let x = tr.draw_e4(b"bind");
                point.push(x);
                dense.bind(x);
                batched.bind(x);
                if round == 0 {
                    let cached = batched.batches.as_ref().unwrap().projected.polys.len();
                    assert_eq!(cached, if n.is_power_of_two() { 3 } else { 0 });
                }
            }
            assert!(batched.batches.is_none());
            let eq = eq_e4(&point);
            for (i, t) in rows.iter().enumerate() {
                if let Factor::Projected(w) = &t.factors[0] {
                    assert_eq!(
                        batched.value(Query::At(i, 0)).unwrap(),
                        E4::sum_products(w.iter().copied().zip(eq.iter().copied()))
                    );
                }
                for j in 0..t.factors.len() {
                    assert_eq!(
                        dense.value(Query::At(i, j)).unwrap(),
                        batched.value(Query::At(i, j)).unwrap()
                    );
                }
            }
        });
    }
}
