//! Sparse address-side Twist. Each occupied address owns a time-ordered
//! run of events. Binding a bit merges only sibling runs. A run without a
//! sibling can carry its common equality factor without visiting its events.
use super::*;
use spliff_core::{field::add60, TwistMemSpec};
use spliff_verify::links::protocol::{row_log, Read};
use std::ops::Range;

#[derive(Clone)]
struct Run {
    addr: u64,
    events: Range<usize>,
    scale: F,
    pending: usize,
    // Sum of reads times strictly earlier writes, including all bound bits.
    sum: F,
    // Mixed term with the odd sibling, computed while merging their indices.
    cross: F,
}

impl Run {
    fn apply_pending(&mut self, weights: &[F]) {
        if self.pending != 1 {
            self.scale = self.scale.mul(weights[self.pending]);
            self.pending = 1;
        }
    }
}

pub(crate) struct Sparse {
    runs: Vec<Run>,
    order: Vec<usize>,
    merged: Vec<usize>,
    values: Vec<F>,
    weights: Vec<F>,
    pending_max: usize,
    lanes: usize,
    n: usize,
}

impl Twist for Matrix<'_> {
    fn twist_spec(&self, id: usize) -> (&Layout, &TwistMemSpec) {
        (self.l, &self.s.twist_memories[id])
    }
    fn twist_address(&self, t: usize, u: usize, chunks: &[Chunk]) -> Option<u64> {
        self.address(t, u, chunks)
    }
    fn twist_word(&self, t: usize, u: usize, w: usize, bits: usize) -> u64 {
        word_slice(&self.w[u % self.l.k], self.index(t, u) + w, bits)
    }
}

/// The matrix and packed folded witness use the same memory and sumcheck order.
pub(crate) trait Twist: Sync {
    fn twist_spec(&self, id: usize) -> (&Layout, &TwistMemSpec);
    fn twist_address(&self, t: usize, u: usize, chunks: &[Chunk]) -> Option<u64>;
    fn twist_word(&self, t: usize, u: usize, w: usize, bits: usize) -> u64;

    fn deltas(&self, id: usize) -> Vec<u64> {
        let (layout, mem) = self.twist_spec(id);
        let t = mem.accessor_table as usize;
        // Old and new bits can be interleaved. Group the signed integer
        // coefficients once, without assuming any particular wire order.
        let mut wires = mem.delta_wires.clone();
        wires.sort_unstable_by_key(|&(i, _)| i);
        let mut limbs = Vec::new();
        for group in wires
            .chunk_by(|&(i, k), &(j, l)| i.checked_add(1) == Some(j) && k.checked_mul(2) == Some(l))
        {
            for limb in group.chunks(64) {
                let (w, k) = limb[0];
                if k != 0 {
                    limbs.push((w as usize, limb.len(), i128::from(k)));
                }
            }
        }
        let mut result = vec![0; layout.n[t]];
        fill_link_rows(&mut result, |(u, dst)| {
            let sum = limbs
                .iter()
                .map(|&(w, bits, c)| c * i128::from(self.twist_word(t, u, w, bits)))
                .sum();
            *dst = signed60(sum);
        });
        result
    }

    // Event IDs sort by time, with all reads before the write at that time.
    fn events(&self, id: usize, offsets: &[usize]) -> Option<Vec<(u64, usize)>> {
        let (layout, mem) = self.twist_spec(id);
        let t = mem.accessor_table as usize;
        let mut events = Vec::with_capacity(layout.n[t].checked_mul(offsets.len() + 1)?);
        for u in 0..layout.n[t] {
            let addr = self.twist_address(t, u, &mem.addr_chunks)?;
            for &offset in offsets {
                events.push((addr.checked_add(offset as u64)?, events.len()));
            }
            events.push((addr, events.len()));
        }
        if events.len() >= 16384 {
            events.par_sort_unstable();
        } else {
            events.sort_unstable();
        }
        Some(events)
    }

    fn memory(&self, id: usize, offset: usize) -> Option<Vec<u64>> {
        let mut deltas = self.deltas(id);
        if offset == 0 && self.twist_spec(id).1.addr_chunks.is_empty() {
            let mut prefix = 0;
            for v in &mut deltas {
                let next = add60(prefix, *v);
                *v = prefix;
                prefix = next;
            }
            return Some(deltas);
        }
        let events = self.events(id, &[offset])?;
        let mut values = vec![0; events.len() / 2];
        for run in events.chunk_by(|a, b| a.0 == b.0) {
            let mut prefix = 0;
            for &(_, i) in run {
                if i & 1 == 0 {
                    values[i / 2] = prefix;
                } else {
                    prefix = add60(prefix, deltas[i / 2]);
                }
            }
        }
        Some(values)
    }

    fn sparse(&self, id: usize, reads: &[Read]) -> Option<Sparse> {
        let (layout, mem) = self.twist_spec(id);
        let t = mem.accessor_table as usize;
        let offsets: Vec<_> = reads.iter().map(|r| r.offset).collect();
        let lanes = reads.len() + 1;
        let n = 1 << row_log(layout, t);
        let single = mem.addr_chunks.is_empty() && offsets.iter().all(|&v| v == 0);
        let events = if single {
            Vec::new()
        } else {
            self.events(id, &offsets)?
        };
        let mut values = vec![F::ZERO; layout.n[t].checked_mul(lanes)?];
        for (j, read) in reads.iter().enumerate() {
            // Fold the coefficient into the high equality weights. Each
            // live row requires only one product and no padded write.
            let (lo, hi) = read.pt.split_at(read.pt.len().min(8));
            let low = eq_table(lo);
            let high = eq_table(hi);
            let stride = low.len() * lanes;
            let fill = |(i, block): (usize, &mut [F])| {
                let weight = read.coeff.mul(high[i]);
                for (row, &x) in block.chunks_exact_mut(lanes).zip(&low) {
                    row[j] = weight.mul(x);
                }
            };
            if layout.n[t] >= 16384 {
                values.par_chunks_mut(stride).enumerate().for_each(fill);
            } else {
                values.chunks_mut(stride).enumerate().for_each(fill);
            }
        }
        for (row, delta) in values.chunks_exact_mut(lanes).zip(self.deltas(id)) {
            row[lanes - 1] = F::from_scalar(delta);
        }
        // Width zero goes straight to the time reduction, which reads
        // values in original order and needs no sorted event streams.
        Some(Sparse::new(events, values, lanes, n))
    }
}

impl Sparse {
    fn new(events: Vec<(u64, usize)>, values: Vec<F>, lanes: usize, n: usize) -> Self {
        let mut runs = Vec::new();
        let mut order = Vec::with_capacity(events.len());
        for run in events.chunk_by(|a, b| a.0 == b.0) {
            let start = order.len();
            let mut prefix = 0;
            let mut sum = F::ZERO;
            for &(_, i) in run {
                // Keep original time IDs for the final prefix, but a
                // zero event remains zero under every address bind.
                if values[i] == F::ZERO {
                    continue;
                }
                order.push(i);
                if i % lanes == lanes - 1 {
                    // The unbound write deltas are still base-field scalars.
                    prefix = add60(prefix, values[i].0[0]);
                } else if prefix != 0 {
                    sum = sum.add(values[i].scale(prefix));
                }
            }
            if order.len() == start {
                continue;
            }
            runs.push(Run {
                addr: run[0].0,
                events: start..order.len(),
                scale: F::ONE,
                pending: 1,
                sum,
                cross: F::ZERO,
            });
        }
        // Share up to five consecutive equality factors across unpaired runs.
        let mut weights = vec![F::ZERO; 2 * runs.len().clamp(2, 32).next_power_of_two()];
        weights[1] = F::ONE;
        Self {
            weights,
            pending_max: 1,
            runs,
            merged: vec![0; order.len()],
            order,
            values,
            lanes,
            n,
        }
    }

    pub fn round(&mut self) -> [F; 3] {
        let mut diag = [F::ZERO; 2];
        let mut cross = F::ZERO;
        for pair in self.runs.chunk_by_mut(|a, b| a.addr >> 1 == b.addr >> 1) {
            for run in pair.iter() {
                let side = run.addr as usize & 1;
                diag[side] = diag[side].add(run.sum);
            }
            let [left, right] = pair else { continue };
            left.apply_pending(&self.weights);
            right.apply_pending(&self.weights);
            // Merge the two chronological streams once, keeping only indices
            // in scratch. A read sees the other side's prefix before its row.
            let mut a = &self.order[left.events.clone()];
            let mut b = &self.order[right.events.clone()];
            let mut prefix = [F::ZERO; 2];
            let mixed = F::sum_products(
                self.merged[left.events.start..right.events.end]
                    .iter_mut()
                    .filter_map(|dst| {
                        let side = if b.is_empty() || (!a.is_empty() && a[0] < b[0]) {
                            *dst = a[0];
                            a = &a[1..];
                            0
                        } else {
                            *dst = b[0];
                            b = &b[1..];
                            1
                        };
                        let value = self.values[*dst];
                        if *dst % self.lanes == self.lanes - 1 {
                            prefix[side] = prefix[side].add(value);
                            None
                        } else {
                            let other = prefix[1 - side];
                            (other != F::ZERO).then_some((value, other))
                        }
                    }),
            );
            left.cross = if mixed == F::ZERO {
                mixed
            } else {
                mixed.mul(left.scale).mul(right.scale)
            };
            cross = cross.add(left.cross);
        }
        // g(t) = (1-t)² diag[0] + t² diag[1] + t(1-t) cross.
        let twice = diag[1].add(diag[1]).sub(cross);
        [diag[0], diag[1], diag[0].add(twice).add(twice)]
    }

    pub fn bind(&mut self, x: F) {
        // The leading 1 encodes the empty suffix. Appending bit b maps
        // index i to 2*i+b. Descending order preserves the old products.
        let limit = self.weights.len() / 2;
        for i in (1..=self.pending_max).rev() {
            let high = self.weights[i].mul(x);
            self.weights[2 * i] = self.weights[i].sub(high);
            self.weights[2 * i + 1] = high;
        }
        self.pending_max = 1;
        let factor = [F::ONE.sub(x), x];
        let square = factor.map(|v| v.mul(v));
        let mixed = factor[0].mul(x);
        let (mut src, mut dst) = (0, 0);
        while src < self.runs.len() {
            let mut run = self.runs[src].clone();
            src += 1;
            let side = run.addr as usize & 1;
            run.addr >>= 1;
            // Isolated addresses with a single access have no earlier write.
            if run.sum != F::ZERO {
                run.sum = run.sum.mul(square[side]);
            }
            if let Some(next) = self.runs.get(src).filter(|b| b.addr >> 1 == run.addr) {
                if next.sum != F::ZERO {
                    run.sum = run.sum.add(next.sum.mul(square[1]));
                }
                if run.cross != F::ZERO {
                    run.sum = run.sum.add(run.cross.mul(mixed));
                }
                for (range, weight) in [
                    (run.events.clone(), run.scale.mul(factor[0])),
                    (next.events.clone(), next.scale.mul(x)),
                ] {
                    for &i in &self.order[range] {
                        self.values[i] = self.values[i].mul(weight);
                    }
                }
                run.events.end = next.events.end;
                self.order[run.events.clone()].copy_from_slice(&self.merged[run.events.clone()]);
                run.scale = F::ONE;
                src += 1;
            } else {
                run.pending = 2 * run.pending + side;
                if run.pending >= limit {
                    run.apply_pending(&self.weights);
                }
                self.pending_max = self.pending_max.max(run.pending);
            }
            self.runs[dst] = run;
            dst += 1;
        }
        self.runs.truncate(dst);
    }

    pub fn time(mut self) -> (Vec<F>, Vec<F>) {
        for mut run in self.runs {
            run.apply_pending(&self.weights);
            if run.scale != F::ONE {
                for &i in &self.order[run.events] {
                    self.values[i] = self.values[i].mul(run.scale);
                }
            }
        }
        let mut a = vec![F::ZERO; self.n];
        let mut v = vec![F::ZERO; self.n];
        let mut prev = F::ZERO;
        for (u, row) in self.values.chunks_exact(self.lanes).enumerate() {
            let (&write, reads) = row.split_last().unwrap();
            a[u] = reads.iter().copied().fold(F::ZERO, F::add);
            v[u] = prev;
            prev = prev.add(write);
        }
        // Padded time points have no access but still observe the final prefix.
        v[self.values.len() / self.lanes..].fill(prev);
        (a, v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_rounds_match_strict_time_prefixes() {
        // Interleaved siblings, repeated reads/writes, and a long gap
        // between occupied address bits. The last three time rows are padding.
        let high = 1u64 << 60;
        let bases = [high, 0, 1, 3, high + 1, 0, 7, high, 1, 7, 3, high + 3, 0];
        let offsets = [0, 1, 3, 1];
        let lanes = offsets.len() + 1;
        let mut tr = Transcript::new(&[7; 32], &[1; 32]);
        let mut values = Vec::new();
        let mut addr = Vec::new();
        for (u, base) in bases.iter().enumerate() {
            for offset in offsets {
                addr.push(base + offset);
                values.push(tr.draw_e4(b"read"));
            }
            addr.push(*base);
            values.push(F::from_scalar(signed60(u as i128 - 6)));
        }
        let mut events: Vec<_> = addr.iter().copied().zip(0..).collect();
        events.sort_unstable();
        let mut state = Sparse::new(events, values.clone(), lanes, 16);
        for depth in 0..61 {
            // Enumerate each read and all strictly earlier writes at grid points.
            let expected = [0, 1, 2].map(|t| {
                let weight = [F::from_scalar(signed60(1 - t)), F::from_scalar(t as u64)];
                let eval = |i: usize| values[i].mul(weight[addr[i] as usize & 1]);
                let mut sum = F::ZERO;
                for u in 0..bases.len() {
                    for i in u * lanes..(u + 1) * lanes - 1 {
                        for j in (lanes - 1..u * lanes).step_by(lanes) {
                            if addr[i] >> 1 == addr[j] >> 1 {
                                sum = sum.add(eval(i).mul(eval(j)));
                            }
                        }
                    }
                }
                sum
            });
            assert_eq!(state.round(), expected, "address bit {depth}");
            let x = match depth {
                3 => F::ZERO,
                60 => F::ONE,
                _ => tr.draw_e4(b"bind"),
            };
            state.bind(x);
            for (a, v) in addr.iter_mut().zip(&mut values) {
                *v = v.mul(if *a & 1 == 0 { F::ONE.sub(x) } else { x });
                *a >>= 1;
            }
        }
        let (a, v) = state.time();
        let mut prefix = F::ZERO;
        for u in 0..16 {
            assert_eq!(v[u], prefix);
            let mut reads = F::ZERO;
            if u < bases.len() {
                for &v in &values[u * lanes..(u + 1) * lanes - 1] {
                    reads = reads.add(v);
                }
                prefix = prefix.add(values[(u + 1) * lanes - 1]);
            }
            assert_eq!(a[u], reads);
        }
    }
}
