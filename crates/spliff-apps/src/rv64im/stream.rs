//! Write a fixed stack tile once, then transpose it straight into pairs
//! of 32-row masks. Only the final group can have inactive lanes.
use super::*;

pub(super) struct Tiles<const N: usize, F> {
    rows: usize,
    width: usize,
    write: F,
}

impl<const N: usize, F: Fn(usize, &mut Row)> Tiles<N, F> {
    pub fn new(rows: usize, t: &TableSpec, write: F) -> Self {
        let width = t.num_hints as usize;
        assert!(width <= 64 * N);
        Self { rows, width, write }
    }
}

// At distance d, swap the upper d bits of each 2d-bit field with
// the lower d bits of its partner d lanes away.
#[inline]
fn transpose(x: &mut [u64; 64]) {
    #[inline(always)]
    fn swap<const D: usize>(x: &mut [u64; 64], mask: u64) {
        let mut i = 0;
        while i < 64 {
            let v = ((x[i] >> D) ^ x[i + D]) & mask;
            x[i] ^= v << D;
            x[i + D] ^= v;
            i = (i + D + 1) & !D;
        }
    }
    swap::<32>(x, 0x0000_0000_ffff_ffff);
    swap::<16>(x, 0x0000_ffff_0000_ffff);
    swap::<8>(x, 0x00ff_00ff_00ff_00ff);
    swap::<4>(x, 0x0f0f_0f0f_0f0f_0f0f);
    swap::<2>(x, 0x3333_3333_3333_3333);
    swap::<1>(x, 0x5555_5555_5555_5555);
}

impl<const N: usize, F: Fn(usize, &mut Row) + Send + Sync> TableInputStream for Tiles<N, F> {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }

    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(start <= self.total_rows() && n as u64 <= self.total_rows() - start);
        let pitch = n.div_ceil(32);
        public.fill(0);
        hints.fill(0);
        let dst = &mut hints[..self.width * pitch];
        for first in (0..n).step_by(64) {
            let live = (n - first).min(64);
            let mut tile = [[0u64; N]; 64];
            for (lane, data) in tile[..live].iter_mut().enumerate() {
                let mut r = Row { data, pos: 0 };
                (self.write)(start as usize + first + lane, &mut r);
                debug_assert_eq!(r.pos, self.width);
            }
            for (j, planes) in dst.chunks_mut(64 * pitch).enumerate() {
                let mut field = [0; 64];
                let mut i = 0;
                while i < live {
                    field[i] = tile[i][j];
                    i += 1;
                }
                if field == [0; 64] {
                    continue;
                }
                transpose(&mut field);
                let mut pos = first / 32;
                let mut bit = 0;
                while pos < planes.len() {
                    planes[pos] = field[bit] as u32;
                    if live > 32 {
                        planes[pos + 1] = (field[bit] >> 32) as u32;
                    }
                    pos += pitch;
                    bit += 1;
                }
            }
        }
    }
}

pub(super) fn install<const N: usize>(
    w: &mut Witness,
    t: TableSpec,
    rows: usize,
    write: impl Fn(usize, &mut Row) + Send + Sync + 'static,
) {
    let stream = Tiles::<N, _>::new(rows, &t, write);
    w.push(t, stream);
}
