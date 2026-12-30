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
    pub(super) fn prepare(t: &TableSpec) -> Option<Self> {
        let width = t.num_wires as usize;
        let gates = || t.constraints.iter().filter(|g| g.is_linear());
        let terms = gates().map(|g| g.coefficients().len()).sum::<usize>();
        if terms < 65_536 || terms / 8 < width {
            return None;
        }
        let mut columns = vec![Vec::new(); width];
        let mut rows = 0u32;
        let mut wide = Vec::new();
        for g in gates() {
            let mut terms = g.coefficients().peekable();
            while let Some((i, mut k)) = terms.next() {
                // Consecutive seven-bit pieces often describe one coefficient.
                while let Some((_, extra)) = terms.next_if(|&(w, _)| w == i) {
                    k = k.checked_add(extra)?;
                }
                if k != 0 {
                    let col = columns.get_mut(i as usize)?;
                    if let Ok(small) = i32::try_from(k) {
                        col.push((rows, small));
                    } else {
                        // Signed radix carries can exceed 32 bits even where
                        // every digit coefficient is at most 23 bits.
                        wide.push((i, rows, k));
                    }
                }
            }
            rows = rows.checked_add(1u32)?;
        }
        let mut ends = Vec::with_capacity(width);
        let mut entries = Vec::with_capacity(columns.iter().map(Vec::len).sum());
        for col in columns {
            // Each half of a canonical field element is below 2^30.
            // This bound keeps every signed partial dot strictly below 2^63.
            if col
                .iter()
                .map(|&(_, k)| u64::from(k.unsigned_abs()))
                .sum::<u64>()
                >= 1 << 33
            {
                return None;
            }
            entries.extend(col);
            ends.push(entries.len());
        }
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
            powers.push(power.0);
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
                let v = powers[row as usize];
                for j in 0..4 {
                    low[j] += (v[j] as i64 & ((1 << 30) - 1)) * i64::from(k);
                    high[j] += (v[j] as i64 >> 30) * i64::from(k);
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
            add_scaled_i64(&mut dst[wire as usize], E4(powers[row as usize]), k);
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
