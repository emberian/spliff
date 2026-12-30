use super::*;
use spliff_core::{b4, B4_N};
use spliff_verify::links::{
    bin1::{Bin1, R},
    fold::{self, Row, TAU},
};

impl Matrix<'_> {
    /// Bit-pack each V column once. All panel/table boundaries are
    /// internal to the bit string, so each popcount accumulates globally.
    fn gram(&self) -> Option<Vec<u64>> {
        let l = self.l;
        let rows = l.explicit_gram_rows(self.s)?;
        if rows >= spliff_core::field::P60 / 2 {
            return None;
        }
        let count = usize::try_from(rows).ok()?;
        let mut cols = zeroize::Zeroizing::new(vec![Vec::new(); self.w.len()]);
        cols.par_iter_mut()
            .zip(&self.w)
            .try_for_each(|(bits, w)| {
                bits.try_reserve_exact(count.div_ceil(64)).ok()?;
                let mut len = 0usize;
                let mut valid = true;
                for (t, spec) in self.s.tables.iter().enumerate() {
                    for p in 0..l.n[t].div_ceil(l.k) {
                        let b = l.offsets[t] + p * spec.num_wires as usize;
                        fold::visit_v(
                            spec,
                            (p + 1) * l.k > l.n[t],
                            |i| i64::from(bit(w, b + i)),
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
                (valid && len == count).then_some(())
            })?;
        Some(crate::binary::gram(&cols))
    }
    /// Two masks per Bin1 row. Popcount the positive and negative
    /// intersections before applying the second small integer matrix.
    fn project(&self, j: &Bin1) -> Option<Vec<i32>> {
        let n = 1usize << j.low;
        let pitch = n.div_ceil(64);
        // The row length is a power of two, so no chunk spans two rows.
        let masks: Vec<(u64, u64)> = j
            .inner
            .par_chunks_exact(n.min(64))
            .map(|part| {
                part.iter().rev().fold((0, 0), |(p, q), &v| {
                    (2 * p + u64::from(v == 1), 2 * q + u64::from(v == -1))
                })
            })
            .collect();
        let mut out = vec![0i32; self.w.len() * R];
        let outer_stride = j.blocks * R;
        out.par_chunks_exact_mut(R).zip(&self.w).try_for_each_init(
            || zeroize::Zeroizing::new(Vec::<i32>::new()),
            |mid, (col, w)| {
                // Skip whole padding blocks in the outer product.
                mid.resize(w.len().div_ceil(pitch) * R, 0);
                for (packed, dst) in w.chunks(pitch).zip(mid.chunks_exact_mut(R)) {
                    for (v, row) in dst.iter_mut().zip(masks.chunks_exact(pitch)) {
                        *v = packed
                            .iter()
                            .zip(row)
                            .map(|(&x, &(p, q))| {
                                (x & p).count_ones() as i32 - (x & q).count_ones() as i32
                            })
                            .sum();
                    }
                }
                for (dst, row) in col.iter_mut().zip(j.outer.chunks_exact(outer_stride)) {
                    let y = row
                        .iter()
                        .zip(mid.iter())
                        .map(|(&x, &v)| i64::from(x) * i64::from(v))
                        .sum::<i64>();
                    *dst = i32::try_from(y).ok()?;
                }
                Some(())
            },
        )?;
        Some(out)
    }
    pub(super) fn commit(
        &self,
        backend: Option<&dyn FusedTableEngine>,
        privacy: PrivacyMode,
        tr: &mut Transcript,
        out: &mut Vec<u8>,
    ) -> Result<(Bin1, Vec<i32>, Vec<u64>, Vec<u32>), ProveError> {
        let l = self.l;
        let start = out.len();
        // Device chunk addresses are u32. Wider columns use the tiled host path.
        let accelerated = if let Some(engine) = backend.filter(|_| u32::try_from(l.m).is_ok()) {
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
            engine.commit_binary_packed(&self.w, l.m, &chunks, privacy)
        } else {
            Err(ProveError::Unsupported)
        };
        let images = match accelerated {
            Ok(v) if v.len() == l.k * b4::IMAGE => v,
            Ok(_) => return Err(ProveError::Layout),
            Err(ProveError::Unsupported) => {
                // Keep the reference path bounded too. Reuse one key tile
                // across columns and accumulate its images modulo each prime.
                const TILE: usize = 256;
                let mut images = vec![0u32; l.k * b4::IMAGE];
                for (i, key) in b4::key_tiles(l.m.div_ceil(B4_N), TILE).enumerate() {
                    let start = i * TILE * B4_N;
                    let end = l.m.min(start + TILE * B4_N);
                    images.par_chunks_mut(b4::IMAGE).zip(&self.w).for_each(|(dst, w)| {
                        let part = fold::image(&key, (start..end).map(|j| i16::from(bit(w, j))));
                        for (j, (x, y)) in dst.iter_mut().zip(part).enumerate() {
                            let sum = *x + y;
                            *x = sum.min(sum.wrapping_sub(b4::PRIMES[j / B4_N % 2]));
                        }
                    });
                }
                images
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
        let bytes = l.gram_entry_bytes(self.s).ok_or(ProveError::Layout)?;
        for v in &gram {
            out.extend_from_slice(&v.to_le_bytes()[..bytes]);
        }
        tr.absorb_bytes(b"gram", &out[start..]);
        Ok((j, y, gram, images))
    }
    pub(super) fn fold(
        &self,
        alpha: &[Row],
        privacy: PrivacyMode,
        tr: &mut Transcript,
        out: &mut Vec<u8>,
        fold_only: bool,
    ) -> Option<Vec<Row>> {
        let l = self.l;
        let mut z = vec![[0i16; TAU]; l.m];
        if privacy == PrivacyMode::ZkConstantTime {
            z.par_chunks_mut(64).enumerate().try_for_each(|(i, rows)| {
                crate::binary::fold_word(rows, alpha, |a| self.w[a][i])
            })?;
        } else {
            use crate::binary::{FoldTable, TILE};
            let tables = FoldTable::build(alpha);
            z.par_chunks_mut(TILE).enumerate().for_each(|(i, rows)| {
                for (table, cols) in tables.iter().zip(self.w.chunks(8)) {
                    table.columns(rows, cols, i * TILE);
                }
            });
        }
        let start = out.len();
        l.check_z(&z)?;
        if fold_only {
            return Some(z);
        }
        for v in z.iter().flatten() {
            out.extend(v.to_le_bytes());
        }
        tr.absorb_bytes(b"z", &out[start..]);
        Some(z)
    }
}
