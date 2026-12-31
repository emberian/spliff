//! Materialize the hint planes once. A slab matches the folded prover's
//! 4096-row batch. The last slab has its own (possibly shorter) pitch.
use super::*;
use zeroize::Zeroizing;

const ROWS: usize = 4096;
const PITCH: usize = ROWS / 32;

pub(super) struct Slabs {
    rows: usize,
    width: usize,
    planes: Zeroizing<Vec<u32>>,
}

impl Slabs {
    pub(super) fn new(rows: usize, t: &TableSpec, write: impl Fn(usize, &mut Row) + Sync) -> Self {
        let width = t.num_hints as usize;
        let len = width
            .checked_mul(rows.div_ceil(32))
            .expect("RV64IM hint size");
        let mut planes = Zeroizing::new(vec![0; len]);
        // The shared writer transposes pairs of 32x32 fields in bounded
        // scratch. Even very wide compiled blocks go straight to planes.
        for (slab, dst) in planes.chunks_mut((PITCH * width).max(1)).enumerate() {
            let start = slab * ROWS;
            let mut out = Planes::new(start, (rows - start).min(ROWS), dst);
            out.row_tiles(width, || (), |_, i, row| write(i, row));
        }
        Self {
            rows,
            width,
            planes,
        }
    }

    fn slab(&self, index: usize) -> (&[u32], usize) {
        let size = PITCH * self.width;
        let rest = &self.planes[index * size..];
        let src = &rest[..rest.len().min(size)];
        (src, src.len() / self.width)
    }
}

impl TableInputStream for Slabs {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }

    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(start <= self.total_rows() && n as u64 <= self.total_rows() - start);
        public.fill(0);
        let pitch = n.div_ceil(32);
        let (dst, extra) = hints.split_at_mut(self.width * pitch);
        extra.fill(0);
        if n == 0 || self.width == 0 {
            return;
        }
        let start = start as usize;
        if start % ROWS == 0 && n == (self.rows - start).min(ROWS) {
            dst.copy_from_slice(self.slab(start / ROWS).0);
            return;
        }

        // Copy whole runs of words even when the request spans slabs.
        // For an unaligned start, shift the concatenated run in place,
        // pulling at most one extra word from the following slab.
        let shift = start % 32;
        let mut first = start / 32;
        let mut copied = 0;
        while copied < pitch {
            let (src, stride) = self.slab(first / PITCH);
            let offset = first % PITCH;
            let take = (stride - offset).min(pitch - copied);
            for (out, plane) in dst.chunks_exact_mut(pitch).zip(src.chunks_exact(stride)) {
                out[copied..copied + take].copy_from_slice(&plane[offset..offset + take]);
            }
            first += take;
            copied += take;
        }
        if shift != 0 {
            let carry = (first * 32 < start + n).then(|| self.slab(first / PITCH));
            for (bit, out) in dst.chunks_exact_mut(pitch).enumerate() {
                let mut next = carry.map_or(0, |(src, stride)| src[bit * stride + first % PITCH]);
                for word in out.iter_mut().rev() {
                    let x = *word;
                    *word = (x >> shift) | (next << (32 - shift));
                    next = x;
                }
            }
        }
        if n % 32 != 0 {
            for out in dst.chunks_exact_mut(pitch) {
                out[pitch - 1] &= (1 << (n % 32)) - 1;
            }
        }
    }
}

pub(super) fn install(
    w: &mut Witness,
    t: TableSpec,
    rows: usize,
    write: impl Fn(usize, &mut Row) + Sync,
) {
    let stream = Slabs::new(rows, &t, write);
    w.push(t, stream);
}

#[test]
fn slices_match_scalar_rows_across_word_and_slab_boundaries() {
    let n = ROWS * 2 + 37;
    let value = |i: usize| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let stream = Slabs::new(n, &table("slice", 73), |i, row| {
        row.put(i as u64 & 511, 9);
        row.put(value(i), 64);
    });
    for start in [n, ROWS * 2, ROWS + 17, ROWS, ROWS - 1, ROWS - 31, 32, 1, 0] {
        for count in [0, 1, 31, 32, 33, 63, 64, 65, ROWS, n - start] {
            if count > n - start {
                continue;
            }
            let pitch = count.div_ceil(32);
            let mut dst = vec![!0; 73 * pitch + 7];
            let mut public = [!0; 2];
            stream.fill_batch(start as u64, count, &mut public, &mut dst);
            assert_eq!(public, [0; 2]);
            let mut expected = vec![0; dst.len()];
            for i in 0..count {
                let row = ((start + i) as u128 & 511) | (u128::from(value(start + i)) << 9);
                for bit in 0..73 {
                    expected[bit * pitch + i / 32] |= ((row >> bit) as u32 & 1) << (i % 32);
                }
            }
            assert_eq!(dst, expected, "start={start} count={count}");
        }
    }
}

#[test]
#[ignore = "release microbenchmark for interpreter and hint stream throughput"]
fn guest_throughput() -> Result<()> {
    use std::{hint::black_box, time::Instant};
    for (guest, n) in [("sha256", 65536), ("ram_pointer_chase", 131072)] {
        let code = image(guest)?;
        let rom = decode_image(code)?;
        let mut state = Machine::default();
        let mut times = Vec::new();
        for _ in 0..31 {
            let start = Instant::now();
            let trace = interpret(&mut state, code, &rom, &[], Schedule::Prefix(n))?;
            black_box((&trace, &state));
            times.push(start.elapsed());
        }
        times.sort();
        let mhz = n as f64 / times[15].as_secs_f64() / 1e6;
        let w = execute(guest, n)?;
        let mut bytes = 0;
        let mut elapsed = std::time::Duration::ZERO;
        for (spec, stream) in w.srel.tables.iter().zip(w.streams()) {
            if spec.public_ties != 0 {
                continue;
            }
            let width = spec.num_hints as usize;
            let rows = stream.total_rows() as usize;
            let mut hints = vec![0; width * PITCH];
            let start = Instant::now();
            for _ in 0..32 {
                for i in (0..rows).step_by(ROWS) {
                    let count = (rows - i).min(ROWS);
                    let dst = &mut hints[..count.div_ceil(32) * width];
                    stream.fill_batch(i as u64, count, &mut [], dst);
                    bytes += 4 * black_box(dst).len();
                }
            }
            elapsed += start.elapsed();
        }
        let rate = bytes as f64 / elapsed.as_secs_f64() / 1e9;
        eprintln!("{guest} {n} interpret {mhz:.2} MHz, fill {rate:.2} GB/s");
    }
    Ok(())
}
