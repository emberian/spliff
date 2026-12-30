//! Pack 32 consecutive rows at a time. Each field owns disjoint, complete
//! planes, including the last partial word. No row buffer or shared scratch.
use super::*;
use rayon::prelude::*;

pub(super) struct Packed<F> {
    rows: usize,
    width: usize,
    write: F,
}

impl<F: Fn(&mut Planes) + Send + Sync> Packed<F> {
    pub fn new(rows: usize, spec: &TableSpec, write: F) -> Self {
        Self {
            rows,
            width: spec.num_hints as usize,
            write,
        }
    }
}

impl<F: Fn(&mut Planes) + Send + Sync> TableInputStream for Packed<F> {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }

    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(start <= self.total_rows() && n as u64 <= self.total_rows() - start);
        public.fill(0);
        let words = self.width.checked_mul(n.div_ceil(32)).expect("packed batch size");
        let (dst, extra) = hints.split_at_mut(words);
        extra.fill(0);
        if n != 0 {
            let mut out = Planes::new(start as usize, n, dst);
            (self.write)(&mut out);
            assert!(out.remaining.is_empty(), "packed schema differs from input");
        }
    }
}

pub(super) struct Planes<'a> {
    start: usize,
    n: usize,
    remaining: &'a mut [u32],
}

pub(super) use spliff_core::srel::transpose32 as transpose;

impl<'a> Planes<'a> {
    pub fn new(start: usize, n: usize, remaining: &'a mut [u32]) -> Self {
        Self {
            start,
            n,
            remaining,
        }
    }

    fn take(&mut self, bits: usize) -> &'a mut [u32] {
        let words = bits.checked_mul(self.n.div_ceil(32)).expect("packed field size");
        let (field, rest) = std::mem::take(&mut self.remaining).split_at_mut(words);
        self.remaining = rest;
        field
    }

    /// Copy already bit-sliced fields stored in groups of 64 rows.
    pub fn copy_groups(&mut self, width: usize, groups: &[u64]) {
        let pitch = self.n.div_ceil(32);
        let field = self.take(width);
        for k in 0..pitch {
            let row = self.start + 32 * k;
            let shift = row % 64;
            let live = (self.n - 32 * k).min(32);
            let mask = u32::MAX >> (32 - live);
            let src = &groups[row / 64 * width..];
            for (j, dst) in field.chunks_exact_mut(pitch).enumerate() {
                let mut bits = src[j] >> shift;
                if shift + live > 64 {
                    bits |= src[width + j] << (64 - shift);
                }
                dst[k] = bits as u32 & mask;
            }
        }
    }

    /// Give each task contiguous ownership of whole fields. This is
    /// also safe when the caller already parallelizes across panels.
    pub fn split(
        &mut self,
        width: usize,
        first: impl FnOnce(&mut Planes) + Send,
        rest: impl FnOnce(&mut Planes) + Send,
    ) {
        let mut left = Planes::new(self.start, self.n, self.take(width));
        if self.n >= 2048 {
            rayon::join(|| first(&mut left), || rest(self));
        } else {
            first(&mut left);
            rest(self);
        }
        assert!(left.remaining.is_empty());
    }

    /// Load one 32-bit field at a time, with no concurrent writes to
    /// neighboring lanes. Thin requests stay on the calling thread.
    pub fn words(&mut self, count: usize, load: impl Fn(usize, usize) -> u32 + Sync) {
        let (start, n) = (self.start, self.n);
        let pitch = n.div_ceil(32);
        let dst = self.take(32usize.checked_mul(count).expect("packed word width"));
        let write = |(j, field): (usize, &mut [u32])| {
            for k in 0..pitch {
                let offset = k * 32;
                let live = (n - offset).min(32);
                let mut x = [0; 32];
                for (i, v) in x[..live].iter_mut().enumerate() {
                    *v = load(start + offset + i, j);
                }
                transpose(&mut x);
                for (plane, v) in field.chunks_exact_mut(pitch).zip(x) {
                    plane[k] = v;
                }
            }
        };
        if n.saturating_mul(count) >= 16384 && count > 1 {
            dst.par_chunks_exact_mut(32 * pitch)
                .enumerate()
                .for_each(write);
        } else {
            dst.chunks_exact_mut(32 * pitch).enumerate().for_each(write);
        }
    }

    // Sequential producers such as Keccak can carry state across
    // consecutive rows. Transpose one stack-resident tile before advancing.
    pub fn generated<const N: usize>(&mut self, mut next: impl FnMut(usize) -> [u64; N]) {
        let pitch = self.n.div_ceil(32);
        let field = self.take(64 * N);
        for k in 0..pitch {
            let offset = k * 32;
            let live = (self.n - offset).min(32);
            let mut tile = [[0; N]; 32];
            for (i, row) in tile[..live].iter_mut().enumerate() {
                *row = next(self.start + offset + i);
            }
            Self::store_tile(field, pitch, k, &tile);
        }
    }

    // Generate both sides of a transition once, with selector planes
    // between them. Keep the producer state live across tile boundaries.
    pub fn transitions<const N: usize>(
        &mut self,
        selectors: impl FnOnce(&mut Self),
        mut next: impl FnMut(usize) -> ([u64; N], [u64; N]),
    ) {
        let pitch = self.n.div_ceil(32);
        let before = self.take(64 * N);
        selectors(self);
        let after = self.take(64 * N);
        for k in 0..pitch {
            let offset = k * 32;
            let mut inputs = [[0; N]; 32];
            let mut outputs = [[0; N]; 32];
            for lane in 0..(self.n - offset).min(32) {
                (inputs[lane], outputs[lane]) = next(self.start + offset + lane);
            }
            Self::store_tile(before, pitch, k, &inputs);
            Self::store_tile(after, pitch, k, &outputs);
        }
    }

    fn store_tile<const N: usize>(field: &mut [u32], pitch: usize, k: usize, tile: &[[u64; N]; 32]) {
        for (j, dst) in field.chunks_exact_mut(32 * pitch).enumerate() {
            let mut x = std::array::from_fn(|i| (tile[i][j / 2] >> (32 * (j % 2))) as u32);
            transpose(&mut x);
            for (plane, v) in dst.chunks_exact_mut(pitch).zip(x) {
                plane[k] = v;
            }
        }
    }

    pub fn bits(&mut self, width: usize, load: impl Fn(usize) -> u64) {
        self.field(width, false, load)
    }

    pub fn pointer(&mut self, width: u8, load: impl Fn(usize) -> u64) {
        self.field(width as usize, true, load)
    }

    // Radix four digits use two binary planes to select four masks.
    // Keep padding lanes zero even in the complement (digit zero).
    fn field(&mut self, width: usize, pointer: bool, load: impl Fn(usize) -> u64) {
        assert!(width <= 64);
        let (start, n) = (self.start, self.n);
        let pitch = n.div_ceil(32);
        let field = self.take(if pointer { 2 * width } else { width });
        for k in 0..pitch {
            let offset = k * 32;
            let live = (n - offset).min(32);
            let mask = u32::MAX >> (32 - live);
            let mut lo = [0; 32];
            let mut hi = [0; 32];
            for i in 0..live {
                let v = load(start + offset + i);
                debug_assert!(width == 64 || v >> width == 0);
                lo[i] = v as u32;
                if width > 32 {
                    hi[i] = (v >> 32) as u32;
                }
            }
            transpose(&mut lo);
            if width > 32 {
                transpose(&mut hi);
            }
            let mut dst = field.chunks_exact_mut(pitch);
            let mut put = |v| dst.next().unwrap()[k] = v;
            for (x, bits) in [(&lo, width.min(32)), (&hi, width.saturating_sub(32))] {
                if !pointer {
                    for &v in &x[..bits] {
                        put(v);
                    }
                    continue;
                }
                for digit in x[..bits].chunks(2) {
                    let a = digit[0];
                    if digit.len() == 2 {
                        let b = digit[1];
                        put(!(a | b) & mask);
                        put(a & !b);
                        put(!a & b);
                        put(a & b);
                    } else {
                        put(!a & mask);
                        put(a);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unaligned_groups_and_zero_padding() {
        let groups = [!0u64, 0x55, 1, !0, 0xa5, !0];
        for start in 0..64 {
            for n in [1usize, 32, 33, 64, 65] {
                let pitch = n.div_ceil(32);
                let mut words = vec![!0; 2 * pitch];
                Planes::new(start, n, &mut words).copy_groups(2, &groups);
                for j in 0..2 {
                    for i in 0..32 * pitch {
                        let row = i + start;
                        let expected = i < n && (groups[row / 64 * 2 + j] >> (row % 64)) & 1 == 1;
                        assert_eq!(words[j * pitch + i / 32] >> (i % 32) & 1, u32::from(expected));
                    }
                }
            }
        }
    }

    #[test]
    fn tiles_match_scalar_on_unaligned_ranges() {
        let value = |i: usize| (i as u64).wrapping_mul(0x931d_ed49_13d8_96d7);
        let width = 2 * 61 + 24 * 32 + 3 * 64 + 17;
        let reference = Inputs {
            rows: 10000,
            width,
            write: |i: usize, r: &mut Row| {
                r.pointer(value(i) >> 3, 61);
                for j in 0..24 {
                    r.put(value(i + j) as u32 as u64, 32);
                }
                for j in 0..3 {
                    r.put(value(i + j), 64);
                }
                r.put(value(i) >> 47, 17);
            },
        };
        let packed = Packed::new(10000, &table("tiles", width as u32), |out| {
            out.split(
                122,
                |l| l.pointer(61, |i| value(i) >> 3),
                |r| {
                    r.words(24, |i, j| value(i + j) as u32);
                    r.generated::<3>(|i| std::array::from_fn(|j| value(i + j)));
                    r.bits(17, |i| value(i) >> 47);
                },
            );
        });
        for (start, count) in [
            (17, 2051),
            (53, 33),
            (3, 31),
            (60, 32),
            (9999, 1),
            (10000, 0),
        ] {
            let mut expected = vec![0; width * (count as usize).div_ceil(32) + 7];
            let mut actual = vec![!0; expected.len()];
            let mut public = [!0; 5];
            reference.fill_batch(start, count, &mut [], &mut expected);
            packed.fill_batch(start, count, &mut public, &mut actual);
            assert_eq!(public, [0; 5]);
            assert!(actual == expected, "range {start} + {count}");
        }
    }
}
