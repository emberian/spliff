//! Row-major hint import for identity schedules.
use super::*;
use crate::TableInputStream;

/// Row stride in u64s when hints map directly to wires after the two
/// constants. This checks only the schedule; selectors, gates and links
/// must still be checked against the trace used by the prover.
pub fn packed_hint_stride(spec: &TableSpec) -> Option<usize> {
    (spec.public_ties == 0
        && spec.num_hints != 0
        && spec.num_hints.checked_add(2) == Some(spec.num_wires)
        && spec.forward_schedule.len() == spec.num_hints as usize
        && spec.forward_schedule.iter().enumerate().all(|(i, op)| {
            matches!(*op, BitSliceOp::Hint { dst, hint_idx } if hint_idx as usize == i && dst == 2 + hint_idx)
        }))
    .then_some(spec.num_hints.div_ceil(64) as usize)
}

/// Borrow the exact row-major hint matrix for an identity schedule.
/// The caller supplies the validated active row count, before K padding.
pub fn packed_hints<'a>(
    spec: &TableSpec,
    stream: &'a dyn crate::TableInputStream,
    rows: usize,
) -> Option<&'a [u64]> {
    let data = stream.packed_words()?;
    let stride = packed_hint_stride(spec)?;
    (rows.checked_mul(stride)? == data.len()).then_some(data)
}

/// A single immutable view for the entire proof. A stateful source must
/// not be queried separately for resident execution and host link rows.
pub(crate) struct PackedHints<'a> {
    data: &'a [u64],
    hints: usize,
}

impl<'a> PackedHints<'a> {
    pub(crate) fn capture(
        spec: &TableSpec,
        stream: &'a dyn TableInputStream,
        rows: usize,
    ) -> Option<Self> {
        Some(Self {
            data: packed_hints(spec, stream, rows)?,
            hints: spec.num_hints as usize,
        })
    }

    // The only change in physical layout is prepending the constant zero
    // and live bits. A hint count of 63 or 64 mod 64 needs a carry word.
    fn write(&self, first: usize, dst: &mut [u64]) {
        let pitch = self.hints.div_ceil(64);
        let wr = (self.hints + 2).div_ceil(64);
        let last = u64::MAX >> (wr * 64 - self.hints - 2);
        let src = &self.data[first * pitch..];
        for (row, hints) in dst.chunks_exact_mut(wr).zip(src.chunks_exact(pitch)) {
            row[0] = 2 | (hints[0] << 2);
            for (out, pair) in row[1..].iter_mut().zip(hints.windows(2)) {
                *out = (pair[0] >> 62) | (pair[1] << 2);
            }
            if wr > pitch {
                row[pitch] = hints[pitch - 1] >> 62;
            }
            row[wr - 1] &= last;
        }
    }

    /// Import only the live prefix, leaving K padding untouched.
    pub(crate) fn link_rows(&self, dst: &mut [u64]) {
        let wr = (self.hints + 2).div_ceil(64);
        assert_eq!(dst.len(), self.total_rows() as usize * wr);
        dst.par_chunks_mut(64 * wr)
            .enumerate()
            .for_each(|(block, out)| self.write(64 * block, out));
    }

    fn planes(&self, first: usize, rows: usize, mut emit: impl FnMut(usize, u64)) {
        let pitch = self.hints.div_ceil(64);
        let src = &self.data[first * pitch..][..rows * pitch];
        for j in 0..pitch {
            let mut tile = [0; 64];
            for (v, row) in tile.iter_mut().zip(src.chunks_exact(pitch)) {
                *v = row[j];
            }
            transpose(&mut tile);
            let width = (self.hints - 64 * j).min(64);
            for (i, &plane) in tile[..width].iter().enumerate() {
                emit(j * 64 + i, plane);
            }
        }
    }
}

impl TableInputStream for PackedHints<'_> {
    fn total_rows(&self) -> u64 {
        (self.data.len() / self.hints.div_ceil(64)) as u64
    }

    fn packed_words(&self) -> Option<&[u64]> {
        Some(self.data)
    }

    fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
        public.fill(0);
        hints.fill(0);
        let pitch = count.div_ceil(32);
        for r in (0..count).step_by(64) {
            let n = (count - r).min(64);
            self.planes(start as usize + r, n, |i, word| {
                let j = i * pitch + r / 32;
                hints[j] = word as u32;
                if n > 32 {
                    hints[j + 1] = (word >> 32) as u32;
                }
            });
        }
    }
}

impl Trace<'_> {
    /// Check the transposed input once, then shift the original hints
    /// directly into the packed destination without an inverse transpose.
    pub(crate) fn try_packed(
        &self,
        stream: &dyn TableInputStream,
        first: usize,
        dst: &mut [u64],
    ) -> Result<bool, ProveError> {
        let count = self.layout.n[self.table];
        let Some(input) = PackedHints::capture(self.spec, stream, count) else {
            return Ok(false);
        };
        let nw = self.spec.num_wires as usize;
        let wr = nw.div_ceil(64);
        if !dst.len().is_multiple_of(wr) || first > count || dst.len() / wr > count - first {
            return Err(ProveError::Layout);
        }
        let parallel = dst.len() / wr < 256;
        dst.par_chunks_mut(64 * wr).enumerate().try_for_each_init(
            || Zeroizing::new(vec![0u64; nw]),
            |wp, (block, rows)| {
                let start = first + block * 64;
                let len = rows.len() / wr;
                let live = u64::MAX >> (64 - len);
                wp[1] = live;
                input.planes(start, len, |i, bits| wp[i + 2] = bits);
                check_planes(self.spec, self.layout, self.table, wp, live, parallel)?;
                input.write(start, rows);
                Ok(())
            },
        )?;
        Ok(true)
    }
}
