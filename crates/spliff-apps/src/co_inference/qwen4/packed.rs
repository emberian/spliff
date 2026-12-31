//! Pack both linked tables directly into the engine's plane buffer. Only
//! one tile of 64 rows needs scratch, even for a multi-panel submission.
use super::transpose64;
use crate::{Inputs, Row};
use spliff_prover::TableInputStream;
use zeroize::{Zeroize, Zeroizing};

pub(super) struct Packed<F>(pub Inputs<F>);

impl<F: Fn(usize, &mut Row) + Send + Sync> TableInputStream for Packed<F> {
    fn total_rows(&self) -> u64 {
        self.0.total_rows()
    }

    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], dst: &mut [u32]) {
        assert!(start <= self.total_rows() && n as u64 <= self.total_rows() - start);
        public.fill(0);
        let width = self.0.width;
        let pitch = n.div_ceil(32);
        let (planes, extra) = dst.split_at_mut(width.checked_mul(pitch).unwrap());
        extra.fill(0);
        if n == 0 {
            return;
        }
        let words = width.div_ceil(64);
        let mut rows = Zeroizing::new(vec![0u64; words * n.min(64)]);
        let mut tile = [0u64; 64];
        for first in (0..n).step_by(64) {
            let live = (n - first).min(64);
            rows.fill(0);
            for (i, data) in rows.chunks_exact_mut(words).take(live).enumerate() {
                let mut row = Row { data, pos: 0 };
                (self.0.write)(start as usize + first + i, &mut row);
                assert_eq!(row.pos, width);
            }
            for (j, chunk) in planes.chunks_mut(pitch * 64).enumerate() {
                for (v, row) in tile.iter_mut().zip(rows.chunks_exact(words)) {
                    *v = row[j];
                }
                tile[live..].fill(0);
                transpose64(&mut tile);
                for (plane, &word) in chunk.chunks_exact_mut(pitch).zip(&tile) {
                    plane[first / 32] = word as u32;
                    if live > 32 {
                        plane[first / 32 + 1] = (word >> 32) as u32;
                    }
                }
            }
        }
        tile.zeroize();
    }
}

#[test]
fn matches_row_writer_at_unaligned_boundaries() {
    let stream = Packed(Inputs {
        rows: 180,
        width: 137,
        write: |i: usize, row: &mut Row<'_>| {
            row.put(i as u64, 9);
            row.put((i as u64).wrapping_mul(0x9e3779b97f4a7c15), 64);
            row.put(!(i as u64), 64);
        },
    });
    for n in [0, 1, 31, 32, 33, 63, 64, 65, 128, 161usize] {
        let mut packed = vec![u32::MAX; 137 * n.div_ceil(32) + 5];
        let mut reference = vec![0; packed.len()];
        stream.0.fill_batch(13, n, &mut [], &mut reference);
        stream.fill_batch(13, n, &mut [], &mut packed);
        assert_eq!(packed, reference);
    }
}
