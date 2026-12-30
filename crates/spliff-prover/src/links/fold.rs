use super::*;
use spliff_core::{b4, B4_N};
use spliff_verify::links::{
    bin1::{Bin1, R},
    fold::{self, Row, TAU},
};

impl Matrix<'_> {
    /// Bit-pack each V column once. All panel/table boundaries are
    /// internal to the bit string, so each popcount accumulates globally.
    fn gram(&self) -> Option<Vec<u32>> {
        let l = self.l;
        let cols: Vec<_> = self
            .w
            .par_iter()
            .map(|w| {
                let mut bits = vec![];
                let mut len = 0usize;
                let mut valid = true;
                for (t, spec) in self.s.tables.iter().enumerate() {
                    for p in 0..l.n[t].div_ceil(l.k) {
                        let b = l.offsets[t] + p * spec.num_wires as usize;
                        fold::visit_v(
                            spec,
                            (p + 1) * l.k > l.n[t],
                            |i| w[b + i] as i64,
                            |x| {
                                valid &= (0..=1).contains(&x);
                                if len.is_multiple_of(64) {
                                    bits.push(0u64)
                                }
                                bits[len / 64] |= (x as u64) << (len % 64);
                                len += 1;
                            },
                        )?;
                    }
                }
                (valid && len <= u32::MAX as usize).then_some(bits)
            })
            .collect::<Option<_>>()?;
        Some(crate::binary::gram(&cols))
    }
    /// Two masks per Bin1 row. Popcount the positive and negative
    /// intersections before applying the second small integer matrix.
    fn project(&self, j: &Bin1) -> Option<Vec<i32>> {
        let n = 1 << j.low;
        let masks: Vec<Vec<(u64, u64)>> = j
            .inner
            .chunks_exact(n)
            .map(|row| {
                row.chunks(64)
                    .map(|part| {
                        part.iter().rev().fold((0, 0), |(p, q), &v| {
                            (2 * p + u64::from(v == 1), 2 * q + u64::from(v == -1))
                        })
                    })
                    .collect()
            })
            .collect();
        let cols: Vec<Vec<i32>> = self
            .w
            .par_iter()
            .map(|w| {
                let mut mid = vec![0i32; j.blocks * R];
                for (block, dst) in w.chunks(n).zip(mid.chunks_exact_mut(R)) {
                    let packed: Vec<u64> = block
                        .chunks(64)
                        .map(|c| c.iter().rev().fold(0, |z, &x| 2 * z + u64::from(x)))
                        .collect();
                    for (v, row) in dst.iter_mut().zip(&masks) {
                        *v = packed
                            .iter()
                            .zip(row)
                            .map(|(&x, &(p, q))| {
                                (x & p).count_ones() as i32 - (x & q).count_ones() as i32
                            })
                            .sum();
                    }
                }
                j.outer
                    .chunks_exact(mid.len())
                    .map(|row| {
                        let y = row
                            .iter()
                            .zip(&mid)
                            .map(|(&x, &v)| i64::from(x) * i64::from(v))
                            .sum::<i64>();
                        i32::try_from(y).ok()
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<_>>()?;
        Some(cols.into_iter().flatten().collect())
    }
    pub(super) fn commit(
        &self,
        backend: Option<&dyn FusedTableEngine>,
        privacy: PrivacyMode,
        tr: &mut Transcript,
        out: &mut Vec<u8>,
    ) -> Result<(Bin1, Vec<i32>, Vec<u32>, Vec<u32>), ProveError> {
        let l = self.l;
        let start = out.len();
        let accelerated = if let Some(engine) = backend {
            let mut chunks = Vec::new();
            for (t, spec) in self.s.tables.iter().enumerate() {
                for p in 0..l.n[t].div_ceil(l.k) {
                    let offset = l.offsets[t] + p * spec.num_wires as usize;
                    chunks.extend(l.chunks[t].iter().map(|c| Chunk {
                        base_wire: offset as u32 + c.base_wire,
                        log_width: c.log_width,
                    }));
                }
            }
            engine.commit_binary(&self.w, &chunks, privacy)
        } else {
            Err(ProveError::Unsupported)
        };
        let images = match accelerated {
            Ok(v) if v.len() == l.k * b4::IMAGE => v,
            Ok(_) => return Err(ProveError::Layout),
            Err(ProveError::Unsupported) => {
                let key = b4::key(l.m.div_ceil(B4_N));
                self.w
                    .par_iter()
                    .flat_map_iter(|w| fold::image(&key, w.iter().copied().map(i16::from)))
                    .collect()
            }
            Err(e) => return Err(e),
        };
        for v in &images {
            out.extend(v.to_le_bytes());
        }
        tr.absorb_bytes(b"b4", &out[start..]);
        let j = Bin1::new(tr, fold::bits(l.m)).ok_or(ProveError::Layout)?;
        let (y, g) = rayon::join(|| self.project(&j), || self.gram());
        let start = out.len();
        let y = y.ok_or(ProveError::Layout)?;
        l.check_y(&y).ok_or(ProveError::InvalidRow)?;
        for v in &y {
            out.extend(v.to_le_bytes());
        }
        tr.absorb_bytes(b"y", &out[start..]);
        let start = out.len();
        let gram = g.ok_or(ProveError::InvalidRow)?;
        for v in &gram {
            out.extend(v.to_le_bytes());
        }
        tr.absorb_bytes(b"gram", &out[start..]);
        Ok((j, y, gram, images))
    }
    pub(super) fn fold(
        &self,
        alpha: &[Row],
        tr: &mut Transcript,
        out: &mut Vec<u8>,
        fold_only: bool,
    ) -> Option<Vec<Row>> {
        let l = self.l;
        let mut z = vec![[0i16; TAU]; l.m];
        use crate::binary::{FoldTable, TILE};
        let tables = FoldTable::build(alpha);
        z.par_chunks_mut(TILE).enumerate().for_each(|(i, rows)| {
            for (table, cols) in tables.iter().zip(self.w.chunks(8)) {
                table.bytes(rows, cols, i * TILE);
            }
        });
        let start = out.len();
        l.check_z(&z)?;
        if fold_only {
            return Some(z);
        }
        for v in z.iter().flatten() {
            out.extend(v.to_le_bytes());
        }
        tr.absorb_bytes(b"z", &out[start..]);
        // Independently gather raw ROM answers. The verifier computes
        // their transpose from the folded one-hot wires instead.
        for t in 0..l.n.len() {
            let roms: Vec<_> = self
                .s
                .shout_roms
                .iter()
                .filter(|r| r.reader_table as usize == t && r.addr_chunks.len() < 2)
                .collect();
            if roms.is_empty() {
                continue;
            }
            for p in 0..l.n[t].div_ceil(l.k) {
                let live = (l.n[t] - p * l.k).min(l.k);
                for j in 0..TAU {
                    for rom in &roms {
                        for col in &rom.value_cols {
                            let mut v = 0i128;
                            for (a, coin) in alpha[..live].iter().enumerate() {
                                let addr = self.address(t, p * l.k + a, &rom.addr_chunks)? as usize;
                                v += i128::from(coin[j]) * i128::from(col[addr]);
                            }
                            out.extend(v.to_le_bytes());
                        }
                    }
                }
            }
        }
        Some(z)
    }
}
