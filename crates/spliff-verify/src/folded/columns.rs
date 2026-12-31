//! Compile sparse gates and transpose dense weighted gates once per relation. The verifier still
//! evaluates every gate at fresh transcript weights on every opening.
use super::*;

// Common terms use one word (a 24-bit wire and a signed byte). A zero
// coefficient is an escape for a large wire or shifted coefficient.
// Repeated wires, empty rows and the original equation order all matter.
#[derive(Default)]
struct FlatRows {
    ends: Vec<usize>,
    terms: Vec<u32>,
    wide: Vec<(u32, i64)>,
}

impl FlatRows {
    fn push(&mut self, terms: impl Iterator<Item = (u32, i64)>) {
        for (wire, k) in terms {
            if k == 0 {
                continue;
            }
            if wire < (1 << 24) && i8::try_from(k).is_ok() {
                self.terms.push(wire | ((k as u32) << 24));
            } else {
                self.terms.push(0);
                self.wide.push((wire, k));
            }
        }
        self.ends.push(self.terms.len());
    }

    fn add(&self, dst: &mut [E4], weights: impl Iterator<Item = E4>) {
        let mut wide = self.wide.iter();
        let mut start = 0;
        for (&end, weight) in self.ends.iter().zip(weights) {
            let twice = weight.add(weight);
            for &term in &self.terms[start..end] {
                if term == 0 {
                    let &(wire, k) = wide.next().unwrap();
                    add_scaled_i64(&mut dst[wire as usize], weight, k);
                    continue;
                }
                let slot = &mut dst[(term & 0xff_ffff) as usize];
                match (term as i32) >> 24 {
                    1 => *slot = slot.add(weight),
                    -1 => *slot = slot.sub(weight),
                    2 => *slot = slot.add(twice),
                    -2 => *slot = slot.sub(twice),
                    k => add_scaled_i64(slot, weight, i64::from(k)),
                }
            }
            start = end;
        }
    }
}

enum Linear {
    Sparse(FlatRows),
    Dense(Columns),
}

// All tables use the same Gram point. Factor it once so only the
// nonlinear suffix needs a multiplication per virtual row.
pub(super) struct ConePoint<'a> {
    point: &'a [E4],
    low: Vec<E4>,
    high: Vec<E4>,
}

impl<'a> ConePoint<'a> {
    pub(super) fn new(point: &'a [E4]) -> Self {
        let (a, b) = point.split_at(point.len() / 2);
        Self {
            point,
            low: eq_e4(a),
            high: eq_e4(b),
        }
    }
}

/// Compiled once per relation. The physical wire prefix and its optional
/// complements depend on the active rows, so only the cone suffix is stored.
pub(crate) struct FoldedTablePlan {
    linear: Linear,
    cone: FlatRows,
}

impl FoldedTablePlan {
    pub(super) fn prepare(spec: &TableSpec) -> Self {
        let mut linear = Columns::prepare(spec)
            .map(Linear::Dense)
            .unwrap_or_else(|| Linear::Sparse(FlatRows::default()));
        let mut cone = FlatRows::default();
        for g in &spec.constraints {
            if g.is_linear() {
                if let Linear::Sparse(rows) = &mut linear {
                    rows.push(g.coefficients());
                }
            } else if let Some(product) = g.bilinear() {
                for form in product.cone_forms() {
                    cone.push(form);
                }
            } else {
                cone.push(g.coefficients());
                if let Some((a, b)) = g.mul_pair {
                    cone.push(
                        [(a, 1), (b, 1)]
                            .into_iter()
                            .chain(g.coefficients().map(|(w, k)| (w, -2 * k))),
                    );
                }
            }
        }
        Self { linear, cone }
    }

    pub(super) fn add(&self, dst: &mut [E4], power: E4, gamma: E4) {
        match &self.linear {
            Linear::Dense(columns) => columns.add(dst, power, gamma),
            Linear::Sparse(rows) => rows.add(
                dst,
                core::iter::successors(Some(power), |v| Some(v.mul(gamma))),
            ),
        }
    }

    pub(super) fn cone_dot(
        &self,
        width: usize,
        partial: bool,
        gram: &ConePoint<'_>,
        wire: &[E4],
        coeff: &[E4; PM60_D],
    ) -> E4 {
        // Physical rows are the identity. For a partial table the low
        // bit chooses wire i or its complement (active minus wire i).
        let gv = &gram.point[usize::from(partial)..];
        let mut sum = if gv.len() >= wire.len() {
            panel_dot(gv, wire, width)
        } else {
            panel_dot(wire, gv, width)
        };
        if partial {
            let x = gram.point[0];
            let active = lt_prefix_e4(width, gv).mul(crate::pcs::eq_bits_e4(wire, 1));
            sum = sum.add(x.mul(active.sub(sum.add(sum))));
        }
        if self.cone.ends.is_empty() {
            return sum;
        }
        let first = width << usize::from(partial);
        let n = gram.low.len();
        let weights =
            (first..first + self.cone.ends.len()).map(|i| gram.low[i % n].mul(gram.high[i / n]));
        let mut w = vec![E4::ZERO; width];
        self.cone.add(&mut w, weights);
        sum.add(ring_dot(&w, &eq_e4(&wire[6..]), coeff))
    }
}

struct Columns {
    rows: usize,
    ends: Vec<usize>,
    doubled: Vec<bool>,
    entries: Vec<(u32, i32)>,
    wide: Vec<(u32, u32, i64)>,
}

impl Columns {
    fn visit(
        t: &TableSpec,
        mut emit: impl FnMut(usize, u32, i64) -> Option<()>,
    ) -> Option<u32> {
        let mut row = 0u32;
        for g in t.constraints.iter().filter(|g| g.is_linear()) {
            let mut terms = g.coefficients().peekable();
            while let Some((i, mut k)) = terms.next() {
                // Consecutive seven-bit pieces often describe one coefficient.
                while let Some((_, extra)) = terms.next_if(|&(w, _)| w == i) {
                    k = k.checked_add(extra)?;
                }
                if k != 0 {
                    emit(i as usize, row, k)?;
                }
            }
            row = row.checked_add(1)?;
        }
        Some(row)
    }

    pub(super) fn prepare(t: &TableSpec) -> Option<Self> {
        let width = t.num_wires as usize;
        let terms = t
            .constraints
            .iter()
            .filter(|g| g.is_linear())
            .try_fold(0usize, |n, g| n.checked_add(g.coefficients().len()))?;
        if terms < 65_536 || terms / 8 < width {
            return None;
        }
        // Count, then fill one flat allocation. This avoids holding both
        // per-wire vectors and a second copy of all their entries on Wasm.
        let mut ends = vec![0usize; width];
        let mut sums = vec![0u64; width];
        let mut wide = Vec::new();
        let rows = Self::visit(t, |i, row, k| {
            let count = ends.get_mut(i)?;
            if let Ok(small) = i32::try_from(k) {
                sums[i] = sums[i].checked_add(u64::from(small.unsigned_abs()))?;
                *count += 1;
            } else {
                wide.push((i as u32, row, k));
            }
            Some(())
        })?;
        let mut len = 0;
        for end in &mut ends {
            let count = *end;
            *end = len;
            len += count;
        }
        let mut entries = vec![(0, 0); len];
        Self::visit(t, |i, row, k| {
            if let Ok(small) = i32::try_from(k) {
                entries[ends[i]] = (row, small);
                ends[i] += 1;
            }
            Some(())
        })?;
        // Bit decompositions often have several consecutive columns
        // with exactly the same row indices and doubled coefficients.
        // Compare the original columns before compacting them in place.
        // Large exceptional terms are still applied separately below.
        let mut doubled = vec![false; width];
        let (mut prev, mut start) = (0, 0);
        for (i, &end) in ends.iter().enumerate() {
            doubled[i] = end != start
                && end - start == start - prev
                && entries[prev..start]
                    .iter()
                    .zip(&entries[start..end])
                    .all(|(&(a, x), &(b, y))| a == b && x.checked_mul(2) == Some(y));
            // Only columns evaluated directly need the split 30-bit
            // dot bound. Doubling operates on reduced field elements.
            if !doubled[i] && sums[i] >= 1 << 33 {
                return None;
            }
            prev = start;
            start = end;
        }
        let (mut start, mut next) = (0, 0);
        for (end, &repeat) in ends.iter_mut().zip(&doubled) {
            if !repeat {
                entries.copy_within(start..*end, next);
                next += *end - start;
            }
            start = *end;
            *end = next;
        }
        entries.truncate(next);
        entries.shrink_to_fit();
        Some(Self {
            rows: rows as usize,
            ends,
            doubled,
            entries,
            wide,
        })
    }

    pub(super) fn add(&self, dst: &mut [E4], mut power: E4, gamma: E4) {
        let mut powers = Vec::with_capacity(self.rows);
        for _ in 0..self.rows {
            // Split each row once, retaining the same 32-byte footprint.
            powers.push(power.0.map(|x| [(x & ((1 << 30) - 1)) as i32, (x >> 30) as i32]));
            power = power.mul(gamma);
        }
        let mut start = 0;
        let mut value = E4::ZERO;
        for ((w, &end), &repeat) in dst.iter_mut().zip(&self.ends).zip(&self.doubled) {
            if repeat {
                value = value.add(value);
                *w = w.add(value);
                continue;
            }
            if end == start {
                value = E4::ZERO;
                continue;
            }
            let mut low = [0i64; 4];
            let mut high = [0i64; 4];
            for &(row, k) in &self.entries[start..end] {
                let v = &powers[row as usize];
                for j in 0..4 {
                    low[j] += i64::from(v[j][0]) * i64::from(k);
                    high[j] += i64::from(v[j][1]) * i64::from(k);
                }
            }
            value = E4(core::array::from_fn(|j| {
                let sum = i128::from(low[j]) + (i128::from(high[j]) << 30);
                // A fixed multiple of P60 exceeds the largest negative lift.
                red128_p60((sum + (i128::from(P60) << 35)) as u128)
            }));
            *w = w.add(value);
            start = end;
        }
        for &(wire, row, k) in &self.wide {
            let v = powers[row as usize].map(|[lo, hi]| lo as u64 | ((hi as u64) << 30));
            add_scaled_i64(&mut dst[wire as usize], E4(v), k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::srel::SparseRow;

    #[test]
    fn prepared_rows_match_sparse_linear_and_cone_forms() {
        let spec = TableSpec {
            name: "mixed".into(),
            num_wires: 9,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks: vec![],
            forward_schedule: vec![],
            constraints: vec![
                SparseRow::linear(vec![(3, -1), (3, 2), (4, -2)]),
                SparseRow::product(vec![(1, 1), (2, -1), (3, -128)], 6, 6),
                SparseRow::linear(vec![]),
                SparseRow::weighted([(6, -3, 36), (7, 1, 1), (8, -1, 0)]),
                SparseRow::affine_bit(vec![(4, 2), (7, -3)]),
                SparseRow::bilinear_product(
                    vec![(7, 1), (2, -1)],
                    vec![(3, 2), (6, -1)],
                    vec![(4, -1), (5, 1)],
                ),
                SparseRow::bilinear_product(vec![(4, 1)], vec![(2, 1)], vec![(1, 1), (7, -1)]),
            ],
        };
        let plan = FoldedTablePlan::prepare(&spec);
        let mut tr = Transcript::cascade();
        for partial in [false, true] {
            let gamma = tr.draw_e4(b"gamma");
            let mut first = tr.draw_e4(b"first");
            let mut got = [E4::ONE; 9];
            let mut expected = got;
            plan.add(&mut got, first, gamma);
            for g in spec.constraints.iter().filter(|g| g.is_linear()) {
                for (w, k) in g.coefficients() {
                    add_scaled_i64(&mut expected[w as usize], first, k);
                }
                first = first.mul(gamma);
            }
            assert_eq!(got, expected);
            for (width, bits) in [(9, 0), (64, 3), (129, 0)] {
                let mut table = spec.clone();
                table.num_wires = width;
                let count = table_v_count(&table, partial);
                let n = count.next_power_of_two().ilog2() as usize + bits;
                let gv = draw_e4_vec(&mut tr, b"cone", n);
                let nw = (width.next_power_of_two().ilog2() as usize).max(6);
                let wire = draw_e4_vec(&mut tr, b"wire", nw);
                let coeff = eq_e4(&wire[..6]).try_into().unwrap();
                let w = transpose_v_spec(&table, partial, &eq_e4(&gv)[..count]);
                assert_eq!(
                    plan.cone_dot(width as usize, partial, &ConePoint::new(&gv), &wire, &coeff),
                    e4_dot(&w, &eq_e4(&wire))
                );
            }
        }
    }

    #[test]
    fn doubled_columns_exclude_prior_weights_and_wide_exceptions() {
        let mut spec = TableSpec {
            name: "limbs".into(),
            num_wires: 512,
            num_hints: 0,
            public_ties: 0,
            constraints: vec![],
            forward_schedule: vec![],
            onehot_chunks: vec![],
        };
        for i in 0..128 {
            spec.constraints.push(SparseRow::weighted(
                (0..512).map(|w| (w, if i % 2 == 0 { 3 } else { -5 }, (w % 8) as u8)),
            ));
        }
        spec.constraints.push(SparseRow::weighted([(3, -1, 36)]));
        let plan = Columns::prepare(&spec).unwrap();
        assert_eq!(plan.entries.len(), 128 * 64);
        let mut tr = Transcript::cascade();
        let gamma = tr.draw_e4(b"gamma");
        let mut power = tr.draw_e4(b"power");
        let mut got = draw_e4_vec(&mut tr, b"existing", 512);
        let mut want = got.clone();
        plan.add(&mut got, power, gamma);
        for g in &spec.constraints {
            for (w, k) in g.coefficients() {
                add_scaled_i64(&mut want[w as usize], power, k);
            }
            power = power.mul(gamma);
        }
        assert_eq!(got, want);
    }

    #[test]
    fn weighted_columns_match_scalar_equations_and_fall_back_on_overflow() {
        let mut spec = TableSpec {
            name: "dense".into(),
            num_wires: 512,
            num_hints: 0,
            public_ties: 0,
            constraints: vec![],
            forward_schedule: vec![],
            onehot_chunks: vec![],
        };
        for i in 0..128 {
            spec.constraints.push(SparseRow::weighted(
                (0..512).flat_map(|w| [(w, (w + i) as i8, 0), (w, -7, 16)]),
            ));
        }
        spec.constraints.push(SparseRow::weighted([(1, -1, 34)]));
        let mut tr = Transcript::cascade();
        let gamma = tr.draw_e4(b"gamma");
        let mut power = tr.draw_e4(b"first");
        let mut got = [E4::ONE; 512];
        let mut want = got;
        Columns::prepare(&spec).unwrap().add(&mut got, power, gamma);
        for g in &spec.constraints {
            for (w, k) in g.coefficients() {
                add_scaled_i64(&mut want[w as usize], power, k);
            }
            power = power.mul(gamma);
        }
        assert_eq!(got, want);
        for _ in 0..8 {
            spec.constraints.push(SparseRow::weighted([(1, 1, 30)]));
        }
        assert!(Columns::prepare(&spec).is_none());
    }
}
