//! Masked bitness sumcheck over a rewindable, packed Q4TEXT02 layout.
//! The endpoints still need a linear opening against the committed columns.
use super::{scan, validate, Part, H};
use crate::{
    backend,
    field::{eq, log, F, ONE, ZERO},
    metal::Table,
    millis,
    outer::{encode_f, encode_mask, Root},
    sumcheck::{self as sc, End, Pair, Rounds},
    transcript::{Coins, Tape},
    Result,
};
use qwen4_wasm_verify::{parse_request, prepare_verifier};
use rayon::prelude::*;
use std::{fs, path::Path, time::Instant};

const WINDOW: usize = 1 << 16;
const BATCH_BYTES: usize = 8 << 20;

struct Layout<'a> {
    streams: &'a [(&'a Path, &'a [Part])],
    column_bytes: usize,
    batch: usize,
}

impl Layout<'_> {
    fn bits(&self) -> usize {
        self.streams
            .iter()
            .map(|(_, parts)| {
                let bytes: usize = parts.iter().map(|p| p.bytes).sum();
                8 * bytes.next_multiple_of(self.column_bytes)
            })
            .sum()
    }

    fn pass(&self, mut visit: impl FnMut(usize, &[u8]) -> Result<()>) -> Result<()> {
        let mut offset = 0;
        // Weight and activation roots have separate final-column padding.
        for &(src, parts) in self.streams {
            scan(src, parts, self.column_bytes, self.batch, |bytes| {
                visit(offset, bytes)?;
                offset += bytes.len();
                Ok(())
            })?;
        }
        if offset * 8 != self.bits() {
            return Err("short bitness pass".into());
        }
        Ok(())
    }
}

// Split the high equality vector into a tensor product. Even the first
// pass has only two 17-variable vectors for the full checkpoint.
struct Factors {
    lo: Vec<F>,
    hi: Vec<F>,
}

impl Factors {
    fn new(point: &[F]) -> Self {
        let mid = point.len() / 2;
        Self {
            lo: eq(&point[..mid]),
            hi: eq(&point[mid..]),
        }
    }

    fn at(&self, i: usize) -> F {
        self.lo[i % self.lo.len()] * self.hi[i / self.lo.len()]
    }
}

fn add(dst: &mut [F], src: &[F]) {
    assert_eq!(dst.len(), src.len());
    for (a, &b) in dst.iter_mut().zip(src) {
        *a += b;
    }
}

fn histogram(layout: &Layout, sr: &[F], gpu: bool) -> Result<Vec<F>> {
    let high = Factors::new(&sr[4..]);
    let mut hist = vec![ZERO; WINDOW];
    if gpu {
        backend::bitness_init(0, &high.lo, &high.hi, &[])?;
    }
    layout.pass(|offset, bytes| {
        if gpu {
            let last = (offset + bytes.len()) * 8 == layout.bits();
            let result = backend::bitness_batch(offset, bytes, if last { WINDOW } else { 0 })?;
            if last {
                hist = result;
            }
        } else {
            for (j, pair) in bytes.chunks_exact(2).enumerate() {
                let word = u16::from_le_bytes([pair[0], pair[1]]);
                hist[word as usize] += high.at(offset / 2 + j);
            }
        }
        Ok(())
    })?;
    let low = eq(&sr[..4]);
    let mut g = vec![ZERO; 256];
    for (word, weight) in hist.into_iter().enumerate() {
        if weight == ZERO {
            continue;
        }
        for i in 0..16 {
            if (word >> i) & 1 == 1 {
                let mut zeros = !word & 65535;
                while zeros != 0 {
                    g[16 * i + zeros.trailing_zeros() as usize] -= weight;
                    zeros &= zeros - 1;
                }
            }
        }
    }
    for (row, factor) in g.chunks_exact_mut(16).zip(low) {
        for x in row {
            *x = *x * factor;
        }
    }
    Ok(g)
}

// After s low variables, the two multilinear factors on row j are
//   eq(sr_high,j) sum_i r[i] eq(sr_low,i) w[j,i]
//   sum_i r[i] w[j,i] - 1.
// A nibble table keeps both factors below 13 MB even at s = 16.
struct Fold {
    lookup: Vec<Pair>,
    high: Factors,
    width: usize,
}

impl Fold {
    fn new(sr: &[F], r: &[F], gpu: bool) -> Result<Self> {
        let s = log(r.len());
        let high = Factors::new(&sr[s..]);
        let low = eq(&sr[..s]);
        let mut lookup = vec![[ZERO; 2]; r.len() * 4];
        for (j, table) in lookup.chunks_exact_mut(16).enumerate() {
            for n in 1usize..16 {
                let i = j * 4 + n.trailing_zeros() as usize;
                let [a, b] = table[n & (n - 1)];
                table[n] = [a + r[i] * low[i], b + r[i]];
            }
        }
        if gpu {
            backend::bitness_init(s, &high.lo, &high.hi, &lookup)?;
        }
        Ok(Self {
            lookup,
            high,
            width: r.len() / 8,
        })
    }

    fn row(&self, j: usize, bytes: &[u8]) -> Pair {
        let mut x = ZERO;
        let mut y = -ONE;
        for (&b, t) in bytes.iter().zip(self.lookup.chunks_exact(32)) {
            let a = t[usize::from(b & 15)];
            let b = t[16 + usize::from(b >> 4)];
            x += a[0] + b[0];
            y += a[1] + b[1];
        }
        [x * self.high.at(j), y]
    }

    fn cross(&self, layout: &Layout, gpu: bool) -> Result<Vec<F>> {
        let mut g = vec![ZERO; 16];
        layout.pass(|offset, bytes| {
            if gpu {
                add(&mut g, &backend::bitness_batch(offset, bytes, 16)?);
            } else {
                let sums = bytes
                    .par_chunks_exact(self.width * 4)
                    .enumerate()
                    .fold(
                        || [ZERO; 16],
                        |mut a, (i, chunk)| {
                            let start = offset / self.width + 4 * i;
                            let p: [Pair; 4] = std::array::from_fn(|j| {
                                self.row(start + j, &chunk[j * self.width..][..self.width])
                            });
                            for u in 0..4 {
                                for v in 0..4 {
                                    a[4 * u + v] += p[u][0] * p[v][1];
                                }
                            }
                            a
                        },
                    )
                    .reduce(
                        || [ZERO; 16],
                        |mut a, b| {
                            add(&mut a, &b);
                            a
                        },
                    );
                add(&mut g, &sums);
            }
            Ok(())
        })?;
        Ok(g)
    }

    fn tail(&self, layout: &Layout, gpu: bool, out: &mut [Pair]) -> Result<()> {
        layout.pass(|offset, bytes| {
            let start = offset / self.width;
            let dst = &mut out[start..][..bytes.len() / self.width];
            if gpu {
                let rows = backend::bitness_batch(offset, bytes, 2 * dst.len())?;
                for (p, f) in dst.iter_mut().zip(rows.chunks_exact(2)) {
                    *p = [f[0], f[1]];
                }
            } else {
                dst.par_iter_mut()
                    .zip(bytes.par_chunks_exact(self.width))
                    .enumerate()
                    .for_each(|(i, (p, b))| *p = self.row(start + i, b));
            }
            Ok(())
        })
    }
}

fn reduce(
    tr: &mut Tape,
    layout: &Layout,
    sr: &[F],
    mask: &[Pair],
    [u, v]: Pair,
    gpu: bool,
) -> Result<End> {
    let n = layout.bits();
    if n == 0 || layout.column_bytes % (WINDOW / 8) != 0 || sr.len() != log(n + 2) {
        return Err("invalid bitness geometry".into());
    }
    let mut rounds = Rounds::new(tr, ZERO, n + 2, mask, ZERO);
    let mut g = histogram(layout, sr, gpu)?;
    // The two extra rows are (u,0), (0,v). Their low-index cross
    // term moves to the diagonal once the first four variables fold.
    g[1] += u * v;
    let mut r = rounds.prefix(g, 16)?;
    while r.len() < WINDOW {
        let mut g = Fold::new(sr, &r, gpu)?.cross(layout, gpu)?;
        g[0] += (u * r[0]) * (v * r[1]);
        r = rounds.prefix(g, 4)?;
    }
    let rows = n / WINDOW;
    let mut table = Table::new(rows + 1);
    Fold::new(sr, &r, gpu)?.tail(layout, gpu, &mut table.data()[..rows])?;
    table.data()[rows] = [u * r[0], v * r[1]];
    Ok(rounds.finish(rows + 1, Some(table))?)
}

pub fn audit(src: &Path, model: &Path, request: &Path) -> Result<()> {
    let parts = validate(src)?;
    let model = fs::read(model)?;
    let request = fs::read(request)?;
    prepare_verifier(&model).ok_or("invalid model")?;
    parse_request(&request).ok_or("invalid request")?;
    let mut tr = Tape::new(None, &model, &request);
    tr.seed("qwen4/text/private weight bitness/v1");
    let (_, report) = check(&mut tr, &[(src, &parts)])?;
    println!("{report}");
    Ok(())
}

// Re-evaluate both endpoint forms during the column fold. Save only the
// high equality factors and the two remaining dot products. All private
// checks happen before discarding the trace and the root preimages.
pub(super) struct Replay {
    pub(super) sr: Vec<F>,
    pub(super) point: Vec<F>,
    high: Factors,
    cpu: Option<Fold>,
    pub(super) remaining: Pair,
    offset: usize,
    bytes: usize,
}

impl Replay {
    pub(super) fn batch(&mut self, packed: &[u8]) -> Result<()> {
        for chunk in packed.chunks(BATCH_BYTES) {
            let rows = chunk.len() / (WINDOW / 8);
            let data = if let Some(fold) = &self.cpu {
                let start = self.offset / fold.width;
                chunk
                    .chunks_exact(fold.width)
                    .enumerate()
                    .flat_map(|(i, b)| fold.row(start + i, b))
                    .collect()
            } else {
                backend::bitness_batch(self.offset, chunk, 2 * rows)?
            };
            self.consume(&data)?;
        }
        Ok(())
    }

    fn consume(&mut self, data: &[F]) -> Result<()> {
        let size = (data.len() / 2) * (WINDOW / 8);
        if data.len() % 2 != 0 || self.offset + size > self.bytes {
            return Err("invalid endpoint batch".into());
        }
        for (j, pair) in data.chunks_exact(2).enumerate() {
            let a = self.high.at(self.offset / (WINDOW / 8) + j);
            self.remaining[0] -= a * pair[0];
            self.remaining[1] -= a * pair[1];
        }
        self.offset += size;
        Ok(())
    }

    pub(super) fn finish(self) -> Result<()> {
        if self.offset != self.bytes || self.remaining != [ZERO; 2] {
            return Err("bitness replay mismatch".into());
        }
        Ok(())
    }
}

pub(super) fn check(tr: &mut Tape, streams: &[(&Path, &[Part])]) -> Result<(Replay, String)> {
    let start = Instant::now();
    let layout = Layout {
        streams,
        column_bytes: H / 8,
        batch: BATCH_BYTES / (H / 8),
    };
    let n = layout.bits();
    let m = log(n + 2);
    let mut secret = Coins::secret();
    let guards = [secret.f(), secret.f()];
    let mask = sc::rand_mask(&mut secret, m);
    let mut data = Vec::new();
    for x in guards {
        encode_f(&mut data, x);
    }
    encode_mask(&mut data, &mask);
    Root::send(tr, "weight bitness masks", data.len(), data)?;
    let mut coins = tr.coins("weight bitness point");
    let sr: Vec<_> = (0..m).map(|_| coins.f()).collect();
    let gpu = backend::bitness_enabled();
    let end = reduce(tr, &layout, &sr, &mask, guards, gpu)?;
    let correction = end
        .r
        .iter()
        .zip(&mask)
        .fold(ZERO, |s, (&r, pair)| s + sc::dot(&sc::basis(r), pair));
    if end.value != end.last[0] * end.last[1] + correction {
        return Err("bitness endpoint mismatch".into());
    }
    let low = eq(&end.r[..log(WINDOW)]);
    let high = Factors::new(&end.r[log(WINDOW)..]);
    let last = high.at(n / WINDOW);
    let mut remaining = end.last;
    for i in 0..2 {
        tr.send(end.last[i])?;
        remaining[i] -= last * low[i] * guards[i];
    }
    let fold = Fold::new(&sr, &low, gpu)?;
    let replay = Replay {
        sr,
        point: end.r,
        cpu: (!gpu).then_some(fold),
        high,
        remaining,
        offset: 0,
        bytes: n / 8,
    };
    let bytes = (n / WINDOW + 1) * size_of::<Pair>();
    let report = format!("{{\"padded_bits\":{n},\"passes\":8,\"rounds\":{m},\"table_bytes\":{bytes},\"cuda\":{gpu},\"endpoint_checked\":true,\"ms\":{:.3}}}", millis(start));
    Ok((replay, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract;

    #[test]
    fn two_layer_packed_layout_matches_dense_transcript() -> Result<()> {
        let mut rng = Coins::new(&[27; 32]);
        let root = std::env::temp_dir().join(format!("q4-layout-{}", std::process::id()));
        fs::create_dir(&root)?;
        let mut parts = vec![];
        let mut packed = vec![];
        // Two reduced-width layers with a W4 matrix followed by row scales.
        // The second matrix straddles both a window and a batch boundary.
        for i in 0..2 {
            let name = format!("layers.{i}.mlp.experts.gate_up_proj");
            for (name, bytes) in [
                (name.clone(), 192 * 128 / 2),
                (format!("{name}.scale"), 192 * 4),
            ] {
                let start = packed.len();
                packed.extend((0..bytes).map(|_| rng.word() as u8));
                fs::write(root.join(&name), &packed[start..])?;
                parts.push(Part { name, bytes });
            }
        }
        let mut layout = Layout {
            streams: &[(&root, &parts)],
            column_bytes: WINDOW / 8,
            batch: 1,
        };
        let n = layout.bits();
        packed.resize(n / 8, 0);
        let words: Vec<_> = packed
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let sr: Vec<_> = (0..log(n + 2)).map(|_| rng.f()).collect();
        let mask = sc::rand_mask(&mut rng, sr.len());
        let (u, v) = (rng.f(), rng.f());
        let tape = || Tape::new(None, b"two-layer packed fixture", b"bitness");
        let mut reference = tape();
        let expected = contract::bitness(&mut reference, n, &words, &sr, &mask, u, v)?;
        for batch in [1, 3] {
            layout.batch = batch;
            let mut tr = tape();
            let actual = reduce(
                &mut tr,
                &layout,
                &sr,
                &mask,
                [u, v],
                backend::bitness_enabled(),
            )?;
            assert_eq!(tr.bytes, reference.bytes);
            assert_eq!(actual.r, expected.r);
            assert_eq!(actual.last, expected.last);
            assert_eq!(actual.value, expected.value);
        }
        // Check both linear endpoint forms by replaying the packed bytes,
        // including the two private guard rows at the end of the sumcheck.
        let low = eq(&expected.r[..16]);
        let fold = Fold::new(&sr, &low, false)?;
        let replay = |input: &[u8]| -> Result<()> {
            let high = Factors::new(&expected.r[16..]);
            let last = high.at(n / WINDOW);
            let mut check = Replay {
                sr: sr.clone(),
                point: expected.r.clone(),
                cpu: None,
                high,
                remaining: [
                    expected.last[0] - last * u * low[0],
                    expected.last[1] - last * v * low[1],
                ],
                offset: 0,
                bytes: n / 8,
            };
            for (i, row) in input.chunks_exact(WINDOW / 8).enumerate() {
                check.consume(&fold.row(i, row))?;
            }
            check.finish()
        };
        replay(&packed)?;
        assert!(replay(&packed[..packed.len() - 1]).is_err());
        packed[WINDOW / 8] ^= 128;
        assert!(replay(&packed).is_err());

        // A second independently padded stream starts at a column boundary.
        let joined = Layout {
            streams: &[(&root, &parts), (&root, &parts[..2])],
            column_bytes: WINDOW / 8,
            batch: 3,
        };
        assert_eq!(joined.bits(), 6 * WINDOW);
        let mut joined_bytes = vec![];
        joined.pass(|_, x| {
            joined_bytes.extend_from_slice(x);
            Ok(())
        })?;
        assert_eq!(&joined_bytes[..12288], &joined_bytes[n / 8..n / 8 + 12288]);
        assert!(joined_bytes[n / 8 + 12288 + 768..].iter().all(|&v| v == 0));
        fs::remove_dir_all(&root)?;
        Ok(())
    }
}
