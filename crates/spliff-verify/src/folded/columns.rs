//! Transpose dense weighted gates once per relation. The verifier still
//! evaluates every gate at fresh transcript weights on every opening.
use super::*;

pub(crate) struct Columns {
    rows: usize,
    ends: Vec<usize>,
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
                // Each half of a field element is below 2^30. Bounding the
                // column l1 norm keeps all signed partial dots below 2^63.
                sums[i] += u64::from(small.unsigned_abs());
                if sums[i] >= 1 << 33 {
                    return None;
                }
                *count += 1;
            } else {
                wide.push((i as u32, row, k));
            }
            Some(())
        })?;
        drop(sums);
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
        Some(Self {
            rows: rows as usize,
            ends,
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
        for (w, &end) in dst.iter_mut().zip(&self.ends) {
            if end == start {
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
            *w = w.add(E4(core::array::from_fn(|j| {
                let sum = i128::from(low[j]) + (i128::from(high[j]) << 30);
                // A fixed multiple of P60 exceeds the largest negative lift.
                red128_p60((sum + (i128::from(P60) << 35)) as u128)
            })));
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
