use super::*;
use spliff_core::field::sub60;
use spliff_verify::links::protocol::{row_log, Factor, Index, Target, Term};

// Delayed binding on the original indicator planes. For the first
// three low coordinates the Dao–Thaler prefix expansion of a linear
// factor has at most eight terms. Group them by the byte of original
// bits. Every subset sum of the tensor of challenge weights is then a
// table lookup. No extension product per wire and row in these binds.
struct Plane {
    weight: F,
    bytes: Vec<u8>,
}

impl Plane {
    fn add_prefix(&self, dst: &mut [F], eq: &[F]) {
        let width = eq.len();
        let mut table = [F::ZERO; 256];
        partials::subset_sums(&mut table, eq.iter().map(|&e| self.weight.mul(e)));
        for (out, &byte) in dst.chunks_exact_mut(8 / width).zip(&self.bytes) {
            for (i, v) in out.iter_mut().enumerate() {
                let idx = (usize::from(byte) >> (i * width)) & ((1 << width) - 1);
                *v = v.add(table[idx]);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Product {
    pub coeff: F,
    pub cols: Vec<Vec<F>>,
    planes: Vec<Vec<Plane>>,
    prefix: Vec<F>,
}
impl Product {
    pub fn pair(x: Vec<F>, y: Vec<F>) -> Self {
        Self {
            coeff: F::ONE,
            cols: vec![x, y],
            ..Self::default()
        }
    }
    pub fn bind(&mut self, x: F) {
        if self.cols[0].len() == 1 {
            self.coeff = self.coeff.mul(F::ONE.sub(x));
        } else {
            let prefix = if self.planes.is_empty() {
                Vec::new()
            } else {
                self.prefix.push(x);
                eq_table(&self.prefix)
            };
            for (j, col) in self.cols.iter_mut().enumerate() {
                if let Some(planes) = self.planes.get(j).filter(|p| !p.is_empty()) {
                    col.truncate(col.len() / 2);
                    col.fill(F::ZERO);
                    for plane in planes {
                        plane.add_prefix(col, &prefix);
                    }
                    continue;
                }
                for i in 0..col.len() / 2 {
                    let a = col[2 * i];
                    let b = col[2 * i + 1];
                    col[i] = if a == b { a } else { a.add(x.mul(b.sub(a))) };
                }
                col.truncate(col.len() / 2);
            }
            if self.prefix.len() == 3 {
                self.planes.clear();
            }
        }
    }
    // Evaluation grid 0,1,..,degree. In the initial rounds keep the
    // small factors in the base field, extrapolate by additions, and
    // defer multiplication by large coefficients until after summing.
    pub fn round(&self, degree: usize) -> Vec<F> {
        let n = self.cols[0].len();
        if n == 1 {
            let z = self.cols.iter().fold(self.coeff, |x, c| x.mul(c[0]));
            return (0..=degree).map(|i| z.scale(sub60(1, i as u64))).collect();
        }
        let d = self.cols.len();
        let eval = |range: core::ops::Range<usize>| {
            if let [a, b] = self.cols.as_slice() {
                let rows = 2 * range.start..2 * range.end;
                return super::quadratic_grid(&a[rows.clone()], &b[rows], 2);
            }
            let mut sum = vec![F::ZERO; d + 1];
            let mut prod = vec![F::ONE; d + 1];
            for h in range {
                let mut used = false;
                for c in &self.cols {
                    let mut y = c[2 * h];
                    let slope = c[2 * h + 1].sub(y);
                    if slope == F::ZERO && y == F::ONE {
                        continue;
                    }
                    let small = y.0[1..] == [0; 3] && slope.0[1..] == [0; 3];
                    for v in &mut prod {
                        *v = if !used {
                            y
                        } else if small {
                            v.scale(y.0[0])
                        } else {
                            v.mul(y)
                        };
                        y = y.add(slope);
                    }
                    used = true;
                }
                for (v, &p) in sum.iter_mut().zip(&prod) {
                    *v = v.add(if used { p } else { F::ONE });
                }
            }
            sum
        };
        let mut y = if n <= 4096 {
            eval(0..n / 2)
        } else {
            (0..(n / 2).div_ceil(1024))
                .into_par_iter()
                .map(|i| eval(i * 1024..((i + 1) * 1024).min(n / 2)))
                .reduce_with(plus)
                .unwrap()
        };
        // Continue the degree-d finite differences when other terms in
        // this round have larger individual degree.
        if d < degree {
            let mut tail = y.clone();
            for i in 1..=d {
                for k in 0..=d - i {
                    tail[k] = tail[k + 1].sub(tail[k]);
                }
            }
            while y.len() <= degree {
                for k in 1..=d {
                    tail[k] = tail[k].add(tail[k - 1]);
                }
                y.push(tail[d]);
            }
        }
        for v in &mut y {
            *v = v.mul(self.coeff);
        }
        y
    }
}
pub fn plus(mut x: Vec<F>, y: Vec<F>) -> Vec<F> {
    for (a, b) in x.iter_mut().zip(y) {
        *a = a.add(b);
    }
    x
}

impl Matrix<'_> {
    fn factor(&self, t: usize, f: &Factor) -> Vec<F> {
        let n = 1 << row_log(self.l, t);
        match f {
            Factor::Eq(pt) => eq_table(pt),
            Factor::Stride(rows) => rows.dense(n),
            Factor::Select(weights) => {
                let mut v = vec![F::ZERO; n];
                for &(i, k) in weights {
                    v[i] = v[i].add(k);
                }
                v
            }
            Factor::Pair(x, y) => eq_table(x)
                .into_iter()
                .zip(eq_table(y))
                .map(|(a, b)| a.mul(b))
                .collect(),
            Factor::Lt(time) => {
                let mut out = eq_table(time);
                let mut after = F::ZERO;
                for a in out.iter_mut().rev() {
                    let v = *a;
                    *a = after;
                    after = after.add(v);
                }
                out
            }
            Factor::Limbs(limbs) => {
                let mut v = vec![F::ZERO; n];
                for (i, dst) in v.iter_mut().take(self.l.n[t]).enumerate() {
                    let base = self.index(t, i);
                    let col = &self.w[i % self.l.k];
                    for &(w, bits, c) in limbs {
                        let x = word_slice(col, base + w, bits);
                        *dst = dst.add(c.scale(x));
                    }
                }
                v
            }
            Factor::W(weights) => {
                let mut v = vec![F::ZERO; n];
                // Transpose the small wire alphabet before extension-field
                // arithmetic. The delta limbs stay scalar on the first grid.
                for (i, dst) in v.iter_mut().take(self.l.n[t]).enumerate() {
                    for &(w, c) in weights {
                        if self.wire_bit(t, i, w) != 0 {
                            *dst = dst.add(c);
                        }
                    }
                }
                v
            }
        }
    }
    // A plane runs across columns at a fixed wire, the transpose of
    // the contiguous bytes used by partials. Share the index calculation
    // across eight rows and use the zero padding in the last panel.
    fn plane(&self, t: usize, wire: usize, n: usize) -> Vec<u8> {
        let mut bytes = vec![0; n / 8];
        for (p, dst) in bytes.chunks_mut(self.l.k / 8).enumerate() {
            let first = p * self.l.k;
            if first >= self.l.n[t] {
                break;
            }
            let index = self.index(t, first) + wire;
            for (byte, cols) in dst.iter_mut().zip(self.w.as_chunks::<8>().0) {
                *byte = partials::pack8(std::array::from_fn(|a| bit(&cols[a], index)));
            }
        }
        bytes
    }

    pub(super) fn products(&self, terms: &[Term]) -> Vec<Product> {
        terms
            .par_iter()
            .map(|term| {
                let n = 1 << row_log(self.l, term.t);
                let mut product = Product {
                    coeff: term.coeff,
                    ..Product::default()
                };
                for f in &term.factors {
                    let mut planes = vec![];
                    if let Factor::W(weights) = f {
                        if self.l.k >= 8 && n >= 4096 && weights.len() <= 8 {
                            for &(w, weight) in weights {
                                let bytes = self.plane(term.t, w, n);
                                planes.push(Plane { weight, bytes });
                            }
                        }
                    }
                    if planes.is_empty() {
                        product.cols.push(self.factor(term.t, f));
                    } else {
                        let mut table = vec![F::ZERO; n];
                        for p in &planes {
                            p.add_prefix(&mut table, &[F::ONE]);
                        }
                        product.cols.push(table);
                    }
                    product.planes.push(planes);
                }
                if product.planes.iter().all(Vec::is_empty) {
                    product.planes.clear();
                }
                product
            })
            .collect()
    }
    pub(super) fn histograms(&self, terms: &[Index<'_>], zeta: &[F]) -> Option<Vec<Product>> {
        let cycle = eq_table(zeta);
        let n = cycle.len();
        let mut products = vec![];
        for term in terms {
            let weight = self.factor(term.t, &term.weight);
            let mut hist = vec![F::ZERO; n];
            for (u, &v) in weight.iter().take(self.l.n[term.t]).enumerate() {
                let i = usize::try_from(self.address(term.t, u, term.addr)?).ok()?;
                let a = hist.get_mut(i)?;
                *a = a.add(v);
            }
            let mut target = vec![F::ZERO; n];
            match &term.target {
                Target::Coverage => target.copy_from_slice(&cycle),
                Target::Start => target[1..].copy_from_slice(&cycle[1..]),
                Target::End => {
                    for i in 0..n - 1 {
                        if i + 1 != self.l.total {
                            target[i] = F::ZERO.sub(cycle[i + 1]);
                        }
                    }
                }
                Target::Rom(id, mix) => {
                    for (col, &a) in self.s.shout_roms[*id].value_cols.iter().zip(mix) {
                        for (v, &w) in target.iter_mut().zip(col) {
                            *v = v.add(a.scale(signed60(w.into())));
                        }
                    }
                }
                Target::Memory(id, offset) => {
                    for (v, x) in target.iter_mut().zip(self.memory(*id, *offset)?) {
                        *v = F::from_scalar(x);
                    }
                }
            }
            products.push(Product {
                coeff: term.coeff,
                cols: vec![hist, target],
                ..Product::default()
            });
        }
        Some(products)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn delayed_bit_planes_match_dense_binds_and_degree_extension() {
        let mut tr = Transcript::new(&[9; 32], &[3; 32]);
        let planes: Vec<_> = (0..4)
            .map(|i| Plane {
                weight: tr.draw_e4(b"plane"),
                bytes: (0..32).map(|b| ((b + 1) * (i + 3) * 119) as u8).collect(),
            })
            .collect();
        let dense: Vec<_> = (0..256)
            .map(|i| {
                planes
                    .iter()
                    .filter(|p| p.bytes[i / 8] >> (i % 8) & 1 != 0)
                    .fold(F::ZERO, |v, p| v.add(p.weight))
            })
            .collect();
        let right: Vec<_> = (0..256).map(|_| tr.draw_e4(b"right")).collect();
        let mut reference = Product::pair(dense.clone(), right.clone());
        let mut packed = Product::pair(dense, right);
        packed.planes = vec![planes, vec![]];
        for _ in 0..8 {
            let grid = packed.round(7);
            for (i, y) in grid.into_iter().enumerate() {
                let at =
                    |c: &[F], h: usize| c[2 * h].add(c[2 * h + 1].sub(c[2 * h]).scale(i as u64));
                let expected = (0..reference.cols[0].len() / 2).fold(F::ZERO, |a, h| {
                    a.add(at(&reference.cols[0], h).mul(at(&reference.cols[1], h)))
                });
                assert_eq!(y, expected);
            }
            let x = tr.draw_e4(b"bind");
            reference.bind(x);
            packed.bind(x);
            assert_eq!(packed.cols, reference.cols);
        }
    }
}
