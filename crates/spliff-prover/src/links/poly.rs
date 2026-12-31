use super::*;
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
            let mut bits = usize::from(byte);
            while bits != 0 {
                let i = bits.trailing_zeros() as usize / width;
                let shift = i * width;
                let idx = (bits >> shift) & ((1 << width) - 1);
                out[i] = out[i].add(table[idx]);
                bits ^= idx << shift;
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Product {
    pub coeff: F,
    pub cols: Vec<Vec<F>>,
    planes: Vec<Vec<Plane>>,
    prefix: [F; 8],
    width: usize,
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
            if !self.planes.is_empty() {
                if self.width == 0 {
                    self.prefix[0] = F::ONE;
                    self.width = 1;
                }
                for i in 0..self.width {
                    let hi = self.prefix[i].mul(x);
                    self.prefix[i + self.width] = hi;
                    self.prefix[i] = self.prefix[i].sub(hi);
                }
                self.width *= 2;
            }
            for (j, col) in self.cols.iter_mut().enumerate() {
                if let Some(planes) = self.planes.get(j).filter(|p| !p.is_empty()) {
                    col.truncate(col.len() / 2);
                    col.fill(F::ZERO);
                    for plane in planes {
                        plane.add_prefix(col, &self.prefix[..self.width]);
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
            if self.width == 8 {
                self.planes.clear();
            }
        }
    }
}

impl grid::Factors<()> for Product {
    fn rows(&self, _: &()) -> usize {
        self.cols[0].len()
    }
    fn coeff(&self) -> F {
        self.coeff
    }
    fn degree(&self) -> usize {
        self.cols.len()
    }
    fn at(&self, _: &(), factor: usize, row: usize) -> F {
        self.cols[factor][row]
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
            Factor::Projected(weights) => {
                let mut v = weights.to_vec();
                v.resize(n, F::ZERO);
                v
            }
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
                                if weight != F::ZERO {
                                    let bytes = self.plane(term.t, w, n);
                                    if bytes.iter().any(|&v| v != 0) {
                                        planes.push(Plane { weight, bytes });
                                    }
                                }
                            }
                            let mut table = vec![F::ZERO; n];
                            for p in &planes {
                                p.add_prefix(&mut table, &[F::ONE]);
                            }
                            product.cols.push(table);
                            product.planes.push(planes);
                            continue;
                        }
                    }
                    product.cols.push(self.factor(term.t, f));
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
        let mut rounds = grid::Rounds::default();
        let mut grid = Vec::new();
        for _ in 0..8 {
            rounds
                .evaluate(&mut grid, 7, std::slice::from_ref(&packed), &())
                .unwrap();
            for (i, &y) in grid.iter().enumerate() {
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
