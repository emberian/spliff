//! Pack 32 consecutive rows at a time. Each field owns disjoint, complete
//! planes, including the last partial word. Row writers use disjoint scratch.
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
        let words = self
            .width
            .checked_mul(n.div_ceil(32))
            .expect("packed batch size");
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

// Two independent 32x32 transposes share each butterfly. The masks
// stop bits crossing the u32 boundary even in the 16-bit exchange.
#[inline]
pub(super) fn transpose_pair(tile: &mut [u64; 32]) {
    #[inline(always)]
    fn swap<const D: usize>(tile: &mut [u64; 32], mask: u64) {
        for pair in tile.chunks_exact_mut(2 * D) {
            let (lo, hi) = pair.split_at_mut(D);
            for (x, y) in lo.iter_mut().zip(hi) {
                let moved = ((*x >> D) ^ *y) & mask;
                *x ^= moved << D;
                *y ^= moved;
            }
        }
    }
    swap::<16>(tile, 0x0000_ffff_0000_ffff);
    swap::<8>(tile, 0x00ff_00ff_00ff_00ff);
    swap::<4>(tile, 0x0f0f_0f0f_0f0f_0f0f);
    swap::<2>(tile, 0x3333_3333_3333_3333);
    swap::<1>(tile, 0x5555_5555_5555_5555);
}

#[inline]
fn store_pair(mut tile: [u64; 32], planes: &mut [u32], stride: usize, k: usize) {
    transpose_pair(&mut tile);
    let (lo, hi) = planes.split_at_mut(planes.len().min(32 * stride));
    for (plane, &v) in lo.chunks_exact_mut(stride).zip(&tile) {
        plane[k] = v as u32;
    }
    for (plane, &v) in hi.chunks_exact_mut(stride).zip(&tile) {
        plane[k] = (v >> 32) as u32;
    }
}

// An 8x8 transpose packs one byte per row and returns one byte per bit.
#[inline]
fn transpose_byte(mut x: u64) -> u64 {
    for (d, mask) in [
        (7, 0x00aa_00aa_00aa_00aa),
        (14, 0x0000_cccc_0000_cccc),
        (28, 0x0000_0000_f0f0_f0f0),
    ] {
        let moved = (x ^ (x >> d)) & mask;
        x ^= moved ^ (moved << d);
    }
    x
}

/// Write one interval of lane groups from u64-padded rows. Each worker
/// owns all the output planes of one source word, including a partial tail.
fn transpose_rows(
    batch: &[u64],
    words: usize,
    dst: &mut [u32],
    stride: usize,
    first: usize,
    parallel: bool,
) {
    let pack = |(word, planes): (usize, &mut [u32])| {
        for (group, rows) in batch.chunks(32 * words).enumerate() {
            let mut tile = [0; 32];
            for (v, row) in tile.iter_mut().zip(rows.chunks_exact(words)) {
                *v = row[word];
            }
            store_pair(tile, planes, stride, first + group);
        }
    };
    if parallel {
        dst.par_chunks_mut(64 * stride).enumerate().for_each(pack);
    } else {
        dst.chunks_mut(64 * stride).enumerate().for_each(pack);
    }
}

impl Witness {
    /// Install complete plane-major columns, including a masked final tile.
    pub(super) fn plane_table(
        &mut self,
        spec: TableSpec,
        rows: usize,
        public: Option<Vec<u8>>,
        planes: zeroize::Zeroizing<Vec<u32>>,
    ) -> u16 {
        let width = spec.num_hints as usize;
        let pitch = rows.div_ceil(32);
        assert_eq!(width.checked_mul(pitch), Some(planes.len()));
        let source = Packed::new(rows, &spec, move |out| {
            out.copy_planes(width, pitch, &planes);
        });
        self.with_outputs(spec, source, public, 1)
    }

    /// Stream materialized hints directly, without rebuilding each row in scratch.
    pub(super) fn prepacked_table(
        &mut self,
        spec: TableSpec,
        rows: usize,
        public: impl Into<Option<Vec<u8>>>,
        data: zeroize::Zeroizing<Vec<u64>>,
    ) -> u16 {
        let width = spec.num_hints as usize;
        let words = width.div_ceil(64);
        assert!(words > 0 && rows.checked_mul(words) == Some(data.len()));
        // Retain plane order when conversion fits a bounded temporary
        // buffer. Large materializations stay row-major and stream tiles.
        let pitch = rows.div_ceil(32);
        if rows >= 32 && width.saturating_mul(pitch) <= (64 << 20) / 4 {
            let mut packed = zeroize::Zeroizing::new(vec![0u32; width * pitch]);
            transpose_rows(
                &data,
                words,
                &mut packed,
                pitch,
                0,
                data.len() >= 8192 && words > 1,
            );
            drop(data);
            return self.plane_table(spec, rows, public.into(), packed);
        }
        let source = Packed::new(rows, &spec, move |out| {
            let batch = &data[out.start * words..][..out.n * words];
            let pitch = out.n.div_ceil(32);
            let parallel = batch.len() >= 8192 && words > 1;
            transpose_rows(batch, words, out.take(width), pitch, 0, parallel);
        });
        self.with_outputs(spec, source, public.into(), 1)
    }
}

impl<'a> Planes<'a> {
    pub fn new(start: usize, n: usize, remaining: &'a mut [u32]) -> Self {
        Self {
            start,
            n,
            remaining,
        }
    }

    fn take(&mut self, bits: usize) -> &'a mut [u32] {
        let words = bits
            .checked_mul(self.n.div_ceil(32))
            .expect("packed field size");
        let (field, rest) = std::mem::take(&mut self.remaining).split_at_mut(words);
        self.remaining = rest;
        field
    }

    /// Initialize a writer once per tile of up to 32 contiguous rows.
    /// A paged reader can keep its cache locked until the tile is complete.
    pub fn row_tiles<S>(
        &mut self,
        width: usize,
        init: impl Fn() -> S + Sync,
        emit: impl Fn(&mut S, usize, &mut Row) + Sync,
    ) {
        let (start, count) = (self.start, self.n);
        let stride = count.div_ceil(32);
        let dst = self.take(width);
        // Writers own consecutive rows. Transposers own whole planes, so
        // even adjacent lane groups never need a shared mutable buffer.
        let parallel = count >= 256 && rayon::current_num_threads() > 1;
        let words = width.div_ceil(64).max(1);
        let groups = if parallel {
            // Amortize the two parallel passes over up to 2 MiB of rows,
            // retaining at least two lane groups per worker for wide rows.
            (8192 / words).max(2 * rayon::current_num_threads())
        } else {
            1
        };
        let len = count
            .min(32 * groups)
            .checked_mul(words)
            .expect("row scratch size");
        let mut scratch = zeroize::Zeroizing::new(vec![0u64; len]);
        for first in (0..stride).step_by(groups) {
            let n = (count - first * 32).min(groups * 32);
            let batch = &mut scratch[..n * words];
            let write = |(group, rows): (usize, &mut [u64])| {
                if first != 0 {
                    rows.fill(0);
                }
                let mut state = init();
                for (lane, data) in rows.chunks_exact_mut(words).enumerate() {
                    let mut row = Row { data, pos: 0 };
                    emit(&mut state, start + (first + group) * 32 + lane, &mut row);
                    assert_eq!(row.pos, width, "row schema differs from input");
                }
            };
            if parallel {
                batch.par_chunks_mut(32 * words).enumerate().for_each(write);
            } else {
                write((0, batch));
            }
            transpose_rows(batch, words, dst, stride, first, parallel);
        }
    }

    fn copy_planes(&mut self, width: usize, pitch: usize, planes: &[u32]) {
        let (first, shift) = (self.start / 32, self.start % 32);
        let stride = self.n.div_ceil(32);
        let tail = u32::MAX >> ((32 - self.n % 32) % 32);
        let field = self.take(width);
        if self.start == 0 && stride == pitch && tail == u32::MAX {
            field.copy_from_slice(planes);
            return;
        }
        for (dst, src) in field
            .chunks_exact_mut(stride)
            .zip(planes.chunks_exact(pitch))
        {
            let src = &src[first..];
            if shift == 0 {
                dst.copy_from_slice(&src[..stride]);
            } else {
                for (v, pair) in dst.iter_mut().zip(src.windows(2)) {
                    *v = (pair[0] >> shift) | (pair[1] << (32 - shift));
                }
                if src.len() == stride {
                    dst[stride - 1] = src[stride - 1] >> shift;
                }
            }
            dst[stride - 1] &= tail;
        }
    }

    /// Copy already bit-sliced fields stored in groups of 64 rows.
    pub fn copy_groups(&mut self, width: usize, groups: &[u64]) {
        let pitch = self.n.div_ceil(32);
        let field = self.take(width);
        // A single aligned tile is already in plane order.
        if self.n <= 32 && self.start % 32 == 0 && self.n != 0 {
            let shift = self.start % 64;
            let mask = u32::MAX >> (32 - self.n);
            let src = &groups[self.start / 64 * width..][..width];
            for (dst, &word) in field.iter_mut().zip(src) {
                *dst = (word >> shift) as u32 & mask;
            }
            return;
        }
        if self.n == 64 && self.start % 64 == 0 {
            let src = &groups[self.start / 64 * width..][..width];
            for (pair, &word) in field.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                *pair = [word as u32, (word >> 32) as u32];
            }
            return;
        }
        if self.start % 64 == 0 {
            let src = &groups[self.start / 64 * width..][..self.n.div_ceil(64) * width];
            let mask = u32::MAX >> ((32 - self.n % 32) % 32);
            let copy = |(j, dst): (usize, &mut [u32])| {
                for (pair, group) in dst.chunks_mut(2).zip(src.chunks_exact(width)) {
                    let word = group[j];
                    pair[0] = word as u32;
                    if pair.len() == 2 {
                        pair[1] = (word >> 32) as u32;
                    }
                }
                dst[pitch - 1] &= mask;
            };
            if field.len() >= 16384 {
                field
                    .par_chunks_exact_mut(pitch)
                    .enumerate()
                    .with_min_len(8)
                    .for_each(copy);
            } else {
                field.chunks_exact_mut(pitch).enumerate().for_each(copy);
            }
            return;
        }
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

    fn store_tile<const N: usize>(
        field: &mut [u32],
        pitch: usize,
        k: usize,
        tile: &[[u64; N]; 32],
    ) {
        for (j, dst) in field.chunks_exact_mut(64 * pitch).enumerate() {
            store_pair(std::array::from_fn(|i| tile[i][j]), dst, pitch, k);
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
            if width <= 8 {
                for first in (0..live).step_by(8) {
                    let mut bytes = [0; 8];
                    for (i, byte) in bytes.iter_mut().take(live - first).enumerate() {
                        let v = load(start + offset + first + i);
                        debug_assert!(v >> width == 0);
                        *byte = v as u8;
                    }
                    let masks = transpose_byte(u64::from_le_bytes(bytes)).to_le_bytes();
                    for (word, byte) in lo.iter_mut().zip(masks) {
                        *word |= u32::from(byte) << first;
                    }
                }
            } else if width <= 32 {
                for (i, dst) in lo[..live].iter_mut().enumerate() {
                    let v = load(start + offset + i);
                    debug_assert!(v >> width == 0);
                    *dst = v as u32;
                }
                transpose(&mut lo);
            } else {
                let mut tile = [0; 32];
                for (i, dst) in tile[..live].iter_mut().enumerate() {
                    *dst = load(start + offset + i);
                    debug_assert!(width == 64 || *dst >> width == 0);
                }
                if !pointer {
                    store_pair(tile, field, pitch, k);
                    continue;
                }
                transpose_pair(&mut tile);
                lo = tile.map(|v| v as u32);
                hi = tile.map(|v| (v >> 32) as u32);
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
    fn materialized_hints_preserve_unaligned_rows_and_clear_tails() {
        let mut t = table("materialized", 130);
        Builder::new(&mut t).popcount(&[2, 3]);
        let mut w = Witness::new("materialized", &[]);
        let rows = 3000;
        let data: Vec<_> = (0..rows as u64).flat_map(|i| [i, !i, i & 3]).collect();
        w.prepacked_table(t, rows, None, zeroize::Zeroizing::new(data));
        for (start, n) in [
            (0, 3000usize),
            (32, 64),
            (63, 33),
            (3, 2997),
            (2999, 1),
            (3000, 0),
        ] {
            let pitch = n.div_ceil(32);
            let mut actual = vec![!0; 130 * pitch + 2];
            w.streams[0].fill_batch(start, n, &mut [], &mut actual);
            for j in 0..130 {
                for i in 0..pitch * 32 {
                    let row = start + i as u64;
                    let value = [row, !row, row & 3][j / 64];
                    let bit = i < n && value >> (j % 64) & 1 != 0;
                    assert_eq!((actual[j * pitch + i / 32] >> (i % 32)) & 1, u32::from(bit));
                }
            }
            assert_eq!(&actual[130 * pitch..], &[0, 0]);
        }
    }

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
                        assert_eq!(
                            words[j * pitch + i / 32] >> (i % 32) & 1,
                            u32::from(expected)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tiles_match_scalar_on_unaligned_ranges() {
        let value = |i: usize| (i as u64).wrapping_mul(0x931d_ed49_13d8_96d7);
        let width = 2 * 61 + 24 * 32 + 3 * 64 + 17 + 8 + 2 * 7;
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
                r.put(value(i) >> 56, 8);
                r.pointer(value(i) >> 57, 7);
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
                    r.bits(8, |i| value(i) >> 56);
                    r.pointer(7, |i| value(i) >> 57);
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
