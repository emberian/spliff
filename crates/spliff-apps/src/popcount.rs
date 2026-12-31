use crate::{BitSliceOp, SparseRow, TableSpec};

/// Append physical wires, their witness schedule and their integer constraints together.
pub struct Builder<'a> {
    table: &'a mut TableSpec,
}

impl<'a> Builder<'a> {
    pub fn new(table: &'a mut TableSpec) -> Self {
        Self { table }
    }

    /// Count a triple into preallocated destinations. When only the high
    /// bit is live, Booleanity of the remainder fixes the majority exactly.
    pub(crate) fn count3(&mut self, [a, b, c]: [u32; 3], low: Option<u32>, high: u32) {
        let t = &mut self.table;
        let mut terms = Vec::with_capacity(5);
        terms.extend([a, b, c].into_iter().filter(|&x| x != 0).map(|x| (x, 1)));
        terms.push((high, -2));
        if let Some(low) = low {
            t.forward_schedule.push(BitSliceOp::SkipAdd {
                dst_lo: low,
                dst_hi: high,
                inputs: [a, a, b, b, c, c, 0],
            });
            terms.push((low, -1));
            t.constraints.push(SparseRow::linear(terms));
        } else {
            t.forward_schedule
                .push(BitSliceOp::Maj3 { dst: high, a, b, c });
            t.constraints.push(SparseRow::affine_bit(terms));
        }
    }

    /// Return the four (1..=15 inputs) or five (16..=31 inputs) physical
    /// count bits, least significant first. Repeated operands count repeatedly.
    pub fn popcount(&mut self, inputs: &[u32]) -> std::ops::Range<u32> {
        let width = spliff_core::srel::popcount_width(inputs.len()).expect("expected 1..=31 bits");
        let t = &mut self.table;
        let dst = t.num_wires;
        assert!(inputs.iter().all(|&i| i < dst));
        t.num_wires = dst.checked_add(width as u32).expect("wire limit");
        let outputs = dst..t.num_wires;
        let mut terms = Vec::with_capacity(inputs.len() + outputs.len());
        // Keep the opcode's exact arity. Adjacent equal inputs need only
        // one matrix term, and the maximum multiplicity is 31.
        for run in inputs.chunk_by(|a, b| a == b) {
            if run[0] != 0 {
                terms.push((run[0], run.len() as i8));
            }
        }
        terms.extend(outputs.clone().enumerate().map(|(j, w)| (w, -(1i8 << j))));
        t.constraints.push(SparseRow::linear(terms));
        t.forward_schedule.push(BitSliceOp::PopCount {
            dst,
            inputs: inputs.to_vec(),
        });
        outputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::{srel::POPCOUNT_SCRATCH, SrelBundle};

    #[test]
    fn repeated_inputs_keep_their_multiplicity() {
        let mut t = crate::table("repeated", 1);
        let bits = Builder::new(&mut t).popcount(&[2; 16]);
        for value in [false, true] {
            let row = t.checked_row(&[], &[value]).unwrap();
            assert_eq!(
                &row[bits.start as usize..bits.end as usize],
                &[false, false, false, false, value]
            );
        }
    }

    #[test]
    fn popcount_forward_matrix_and_device_lowering() {
        for arity in 1..=31 {
            let mut t = crate::table("count", arity);
            let inputs: Vec<_> = (2..2 + arity).collect();
            let bits = Builder::new(&mut t).popcount(&inputs);
            assert_eq!(bits.len(), if arity <= 15 { 4 } else { 5 });
            assert_eq!(t.constraints.len(), 1);
            assert!(t.constraints[0].linear_terms().is_some());
            assert!(t.check_schedule());
            let mut lowered = t.clone();
            lowered.forward_schedule = t.lower_popcounts().unwrap().into_owned();
            lowered.num_wires += POPCOUNT_SCRATCH as u32;
            assert!(lowered.check_schedule());
            for count in 0..=arity {
                let hints: Vec<_> = (0..arity).map(|i| i < count).collect();
                let mut row = t.checked_row(&[], &hints).unwrap();
                let device = lowered.checked_row(&[], &hints).unwrap();
                assert_eq!(row, &device[..row.len()]);
                for (j, w) in bits.clone().enumerate() {
                    let v = w as usize;
                    assert_eq!(row[v], (count >> j) & 1 != 0);
                    row[v] ^= true;
                    assert!(!t.check_assignment(&row));
                    row[v] ^= true;
                }
            }
            let s = SrelBundle {
                name: "count".into(),
                tables: vec![t],
                shout_roms: vec![],
                twist_memories: vec![],
                hotwire: None,
            };
            let bytes = s.encode();
            assert_eq!(SrelBundle::decode(&bytes).unwrap(), s);
            let (_, digest) = SrelBundle::decode_single_table_for_verify(&bytes).unwrap();
            assert_eq!(digest, s.vk_digest());
            let tag = bytes.len() - 9 - 6 - arity as usize * 4;
            assert_eq!(&bytes[tag..tag + 2], &[6, arity as u8]);
            for n in [0, 32] {
                let mut bad = bytes.clone();
                bad[tag + 1] = n;
                assert!(SrelBundle::decode(&bad).is_none());
                assert!(SrelBundle::decode_single_table_for_verify(&bad).is_none());
            }
        }
    }

    #[test]
    fn popcount_invalid_schedule() {
        let mut t = crate::table("bad", 1);
        t.num_wires += 4;
        for (dst, inputs) in [
            (0, vec![2]),
            (3, vec![]),
            (3, vec![2; 32]),
            (3, vec![3]),
            (3, vec![7]),
            (3, vec![2; 16]),
            (u32::MAX, vec![2]),
        ] {
            t.forward_schedule
                .push(BitSliceOp::PopCount { dst, inputs });
            assert!(!t.check_schedule());
            assert!(t.lower_popcounts().is_none());
            t.forward_schedule.pop();
        }
    }
}
