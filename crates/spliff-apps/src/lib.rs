//! Domain witnesses for the shared SPLIFF relation engine.
//! Keep proof dispatch, device selection and receipt handling in the CLI.
#![forbid(unsafe_code)]

use spliff_core::{srel::SparseRow, BitSliceOp, OneHotChunkSpec, SrelBundle, TableSpec};
use spliff_prover::TableInputStream;
mod planes;
mod popcount;
pub use popcount::Builder;
use planes::{Packed, Planes};

pub mod co_spliff;
pub mod hashes;
pub mod osaka_evm;
pub mod pq_sigs;
pub mod recursion;
pub mod rv64im;
pub mod solana_slot;
pub mod unsloth_gguf;
pub mod zkml_and_contracts;

pub use zkml_and_contracts::{contract, qwen};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const APP_DOMAIN: &[u8] = b"SPLIFF-APP\x01";

pub struct Witness {
    pub srel: SrelBundle,
    /// Dense public row bits, then the domain, workload and row counts.
    pub statement: Vec<u8>,
    public_bits: usize,
    streams: Vec<Box<dyn TableInputStream>>,
}

impl Witness {
    /// The trailer payload is application context. The statement digest
    /// authenticates these bytes, but only public row wires carry equations.
    fn new(name: &str, public: &[u8]) -> Self {
        let mut statement = APP_DOMAIN.to_vec();
        let name_len = u32::try_from(name.len()).expect("application name too long");
        statement.extend_from_slice(&name_len.to_le_bytes());
        statement.extend_from_slice(name.as_bytes());
        statement.extend_from_slice(&(public.len() as u64).to_le_bytes());
        statement.extend_from_slice(public);
        Self {
            srel: SrelBundle {
                name: name.into(),
                tables: vec![],
                shout_roms: vec![],
                twist_memories: vec![],
                hotwire: None,
            },
            statement,
            public_bits: 0,
            streams: vec![],
        }
    }

    pub fn streams(&self) -> Vec<&dyn TableInputStream> {
        self.streams.iter().map(Box::as_ref).collect()
    }

    fn push(&mut self, spec: TableSpec, stream: impl TableInputStream + 'static) -> u16 {
        assert!(
            !spec.constraints.is_empty() || !spec.onehot_chunks.is_empty(),
            "application table {} has no equations or one-hot constraints",
            spec.name
        );
        let index = u16::try_from(self.srel.tables.len()).expect("too many application tables");
        self.statement
            .extend_from_slice(&stream.total_rows().to_le_bytes());
        self.srel.tables.push(spec);
        self.streams.push(Box::new(stream));
        index
    }

    fn table(
        &mut self,
        spec: TableSpec,
        rows: usize,
        write: impl Fn(usize, &mut Row) + Send + Sync + 'static,
    ) -> u16 {
        let width = spec.num_hints as usize;
        self.push(spec, Inputs { rows, width, write })
    }

    fn packed(
        &mut self,
        spec: TableSpec,
        rows: usize,
        write: impl Fn(&mut Planes) + Send + Sync + 'static,
    ) -> u16 {
        let source = Packed::new(rows, &spec, write);
        self.push(spec, source)
    }
}

// Public words are row-major, hints are plane-major. A public output
// may occur only on the last row of a fixed-length group of rounds.
struct PublicRows<S> {
    source: S,
    words: Vec<u32>,
    period: usize,
    width: usize,
}
impl<S: TableInputStream> TableInputStream for PublicRows<S> {
    fn total_rows(&self) -> u64 {
        self.source.total_rows()
    }
    fn fill_batch(&self, start: u64, n: usize, pub_out: &mut [u32], hints: &mut [u32]) {
        self.source.fill_batch(start, n, &mut [], hints);
        assert!(n <= pub_out.len() / self.width);
        if self.period == 1 {
            let offset = start as usize * self.width;
            let (live, tail) = pub_out.split_at_mut(n * self.width);
            live.copy_from_slice(&self.words[offset..offset + live.len()]);
            tail.fill(0);
            return;
        }
        pub_out.fill(0);
        let first = self.period - 1 - start as usize % self.period;
        let offset = start as usize / self.period * self.width;
        for (j, words) in (first..n)
            .step_by(self.period)
            .zip(self.words[offset..].chunks_exact(self.width))
        {
            pub_out[j * self.width..][..self.width].copy_from_slice(words);
        }
    }
}
impl Witness {
    fn output_table(
        &mut self,
        t: TableSpec,
        n: usize,
        outputs: Option<Vec<u8>>,
        period: usize,
        write: impl Fn(usize, &mut Row) + Send + Sync + 'static,
    ) -> u16 {
        let source = Inputs {
            rows: n,
            width: t.num_hints as usize,
            write,
        };
        self.with_outputs(t, source, outputs, period)
    }

    fn with_outputs(
        &mut self,
        t: TableSpec,
        source: impl TableInputStream + 'static,
        outputs: Option<Vec<u8>>,
        period: usize,
    ) -> u16 {
        if let Some(data) = outputs {
            let n = usize::try_from(source.total_rows()).expect("too many public rows");
            let width = t.public_ties.div_ceil(32) as usize;
            // A public row in the engine is u32-padded. The statement is
            // instead bit-contiguous across all rows and tables.
            assert_eq!(n % period, 0);
            let bits = t.public_ties as usize;
            assert!(bits > 0);
            assert_eq!((4 * width).checked_mul(n / period), Some(data.len()));
            let end = n
                .checked_mul(bits)
                .and_then(|len| self.public_bits.checked_add(len))
                .expect("public bit count overflow");
            let old_len = self.public_bits.div_ceil(8);
            let new_len = end.div_ceil(8);
            let old_end = self.statement.len();
            self.statement.resize(new_len + (old_end - old_len), 0);
            self.statement.copy_within(old_len..old_end, new_len);
            if period == 1 && self.public_bits % 8 == 0 && bits % 32 == 0 {
                self.statement[old_len..new_len].copy_from_slice(&data);
            } else {
                self.statement[old_len..new_len.min(old_end)].fill(0);
                for (i, bytes) in data.chunks_exact(width * 4).enumerate() {
                    let offset = self.public_bits + ((i + 1) * period - 1) * bits;
                    pack_public(&mut self.statement, offset, bits, bytes);
                }
            }
            self.public_bits = end;
            let words = data
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            self.push(
                t,
                PublicRows {
                    source,
                    words,
                    period,
                    width,
                },
            )
        } else {
            self.push(t, source)
        }
    }
}

// Append only the live bits of a padded row. Bytes beyond the current
// public prefix are zero, including any skipped rows in a round table.
fn pack_public(statement: &mut [u8], offset: usize, bits: usize, bytes: &[u8]) {
    let dst = &mut statement[offset / 8..(offset + bits).div_ceil(8)];
    let shift = offset % 8;
    let whole = bits / 8;
    if shift == 0 {
        dst[..whole].copy_from_slice(&bytes[..whole]);
    } else {
        let mut carry = dst[0];
        for (out, &byte) in dst.iter_mut().zip(&bytes[..whole]) {
            *out = carry | (byte << shift);
            carry = byte >> (8 - shift);
        }
        dst[whole] = carry;
    }
    if bits % 8 != 0 {
        let tail = bytes[whole] & ((1 << (bits % 8)) - 1);
        dst[whole] |= tail << shift;
        if shift + bits % 8 > 8 {
            dst[whole + 1] = tail >> (8 - shift);
        }
    }
}

struct Inputs<F> {
    rows: usize,
    width: usize,
    write: F,
}

impl<F: Fn(usize, &mut Row) + Send + Sync> TableInputStream for Inputs<F> {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }

    fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
        use rayon::prelude::*;

        assert!(start <= self.total_rows() && count as u64 <= self.total_rows() - start);
        public.fill(0);
        let stride = count.div_ceil(32);
        let len = self.width.checked_mul(stride).expect("hint batch size");
        let (dst, extra) = hints.split_at_mut(len);
        extra.fill(0);
        if count == 0 {
            return;
        }

        // Writers own consecutive rows. Transposers own whole planes, so
        // even adjacent lane groups never need a shared mutable buffer.
        let parallel = count >= 256 && rayon::current_num_threads() > 1;
        let words = self.width.div_ceil(64).max(1);
        let groups = if parallel {
            // Amortize the two parallel passes over up to 2 MiB of rows,
            // retaining at least two lane groups per worker for wide rows.
            (8192 / words).max(2 * rayon::current_num_threads())
        } else {
            1
        };
        let len = count.min(32 * groups).checked_mul(words).expect("row scratch size");
        let mut scratch = zeroize::Zeroizing::new(vec![0u64; len]);
        for first in (0..stride).step_by(groups) {
            let n = (count - first * 32).min(groups * 32);
            let batch = &mut scratch[..n * words];
            let write = |(group, rows): (usize, &mut [u64])| {
                if first != 0 {
                    rows.fill(0);
                }
                for (lane, data) in rows.chunks_exact_mut(words).enumerate() {
                    let mut row = Row { data, pos: 0 };
                    (self.write)(start as usize + (first + group) * 32 + lane, &mut row);
                    assert_eq!(row.pos, self.width, "row schema differs from input");
                }
            };
            if parallel {
                batch.par_chunks_mut(32 * words).enumerate().for_each(write);
            } else {
                write((0, batch));
            }
            let pack = |(word, planes): (usize, &mut [u32])| {
                for (group, rows) in batch.chunks(32 * words).enumerate() {
                    let mut lo = [0; 32];
                    let mut hi = [0; 32];
                    for (lane, row) in rows.chunks_exact(words).enumerate() {
                        lo[lane] = row[word] as u32;
                        hi[lane] = (row[word] >> 32) as u32;
                    }
                    for (out, tile) in planes.chunks_mut(32 * stride).zip([&mut lo, &mut hi]) {
                        planes::transpose(tile);
                        for (plane, &mask) in out.chunks_exact_mut(stride).zip(tile.iter()) {
                            plane[first + group] = mask;
                        }
                    }
                }
            };
            if parallel {
                dst.par_chunks_mut(64 * stride).enumerate().for_each(pack);
            } else {
                dst.chunks_mut(64 * stride).enumerate().for_each(pack);
            }
        }
    }
}

// All integer fields run least-significant bit first. Batch-local lane zero
// always refers to start, including unaligned and out-of-order requests.
struct Row<'a> {
    data: &'a mut [u64],
    pos: usize,
}

impl Row<'_> {
    fn put(&mut self, value: u64, bits: usize) {
        debug_assert!(bits <= 64 && (bits == 64 || value >> bits == 0));
        if bits == 0 {
            return;
        }
        let value = value & (u64::MAX >> (64 - bits));
        let (word, shift) = (self.pos / 64, self.pos % 64);
        self.data[word] |= value << shift;
        if shift + bits > 64 {
            self.data[word + 1] |= value >> (64 - shift);
        }
        self.pos += bits;
    }

    fn bytes(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<8>();
        for &word in words {
            self.put(u64::from_le_bytes(word), 64);
        }
        for &b in tail {
            self.put(b.into(), 8);
        }
    }

    fn pointer(&mut self, mut addr: u64, bits: u8) {
        for shift in (0..bits).step_by(2) {
            let width = 1 << (bits - shift).min(2);
            self.select(addr as usize & (width - 1), width);
            addr >>= 2;
        }
        debug_assert_eq!(addr, 0);
    }

    fn select(&mut self, index: usize, width: usize) {
        debug_assert!(index < width);
        let bit = self.pos + index;
        self.data[bit / 64] |= 1 << (bit % 64);
        self.pos += width;
    }
}

fn table(name: &str, hints: u32) -> TableSpec {
    TableSpec {
        name: name.into(),
        num_wires: hints + 2,
        public_ties: 0,
        num_hints: hints,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: (0..hints)
            .map(|hint_idx| BitSliceOp::Hint {
                dst: hint_idx + 2,
                hint_idx,
            })
            .collect(),
    }
}

pub(crate) fn public_table(name: &str, public: u32, hints: u32) -> TableSpec {
    let mut t = table(name, hints);
    t.public_ties = public;
    t.num_wires += public;
    for op in &mut t.forward_schedule {
        if let BitSliceOp::Hint { dst, .. } = op {
            *dst += public;
        }
    }
    t
}

fn pointer(t: &mut TableSpec, mut base: u32, bits: u8) -> Vec<OneHotChunkSpec> {
    let mut chunks = Vec::new();
    for shift in (0..bits).step_by(2) {
        let log_width = (bits - shift).min(2);
        chunks.push(OneHotChunkSpec {
            base_wire: base,
            log_width,
        });
        base += 1 << log_width;
    }
    assert!(base <= t.num_wires);
    t.onehot_chunks.extend(&chunks);
    chunks
}

fn decode_pointer(t: &mut TableSpec, chunks: &[OneHotChunkSpec], mut base: u32) {
    for c in chunks {
        for bit in 0..c.log_width {
            linear(
                t,
                (0..1u32 << c.log_width)
                    .filter(|v| (v >> bit) & 1 == 1)
                    .map(|v| (c.base_wire + v, 1))
                    .chain([(base, -1)]),
            );
            base += 1;
        }
    }
}

fn signed_delta(base: u32, bits: u32) -> Vec<(u32, i64)> {
    (0..bits)
        .map(|i| {
            (
                base + i,
                if i + 1 == bits {
                    (1i64 << i).wrapping_neg()
                } else {
                    1i64 << i
                },
            )
        })
        .collect()
}

fn linear(t: &mut TableSpec, terms: impl IntoIterator<Item = (u32, i8)>) {
    t.constraints
        .push(SparseRow::linear(terms.into_iter().collect()));
}

// Integer equations use i8 coefficients. Splitting a weight across terms
// preserves the byte radix, including the high bit and the outgoing carry.
fn weighted(terms: &mut Vec<(u32, i8)>, wire: u32, mut k: i32) {
    while k != 0 {
        let v = k.clamp(-128, 127);
        terms.push((wire, v as i8));
        k -= v;
    }
}

// x + y = z (+ 2^bits on overflow). One bit per byte boundary.
fn byte_add(t: &mut TableSpec, [x, y, z]: [u32; 3], carry: u32, bytes: u32, wrapping: bool) {
    for i in 0..bytes {
        let mut eq = vec![];
        if i != 0 {
            eq.push((carry + i - 1, 1));
        }
        for b in 0..8 {
            for (base, k) in [(x, 1), (y, 1), (z, -1)] {
                weighted(&mut eq, base + 8 * i + b, k << b);
            }
        }
        weighted(&mut eq, carry + i, -256);
        linear(t, eq);
    }
    if !wrapping {
        linear(t, [(carry + bytes - 1, 1)]);
    }
}

fn byte_carries(r: &mut Row, x: &[u8], y: &[u8]) {
    let mut carry = 0u16;
    for (&a, &b) in x.iter().zip(y) {
        carry = (a as u16 + b as u16 + carry) >> 8;
        r.put(carry.into(), 1);
    }
}

// False claims that reach the verifier. Shared with the integration tests.
#[cfg(test)]
#[path = "../tests/support/mod.rs"]
pub(crate) mod reprove;

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn check_row(w: &Witness, id: usize, row: u64) -> Vec<bool> {
        let t = &w.srel.tables[id];
        let mut p = vec![!0; t.public_ties.div_ceil(32) as usize];
        let mut h = vec![!0; t.num_hints as usize];
        w.streams[id].fill_batch(row, 1, &mut p, &mut h);
        let public: Vec<_> = (0..t.public_ties as usize)
            .map(|i| p[i / 32] >> (i % 32) & 1 != 0)
            .collect();
        assert!(h.iter().all(|&x| x <= 1));
        let bits: Vec<_> = h.iter().map(|&x| x == 1).collect();
        t.checked_row(&public, &bits)
            .unwrap_or_else(|| panic!("{} row {row}", t.name))
    }

    // Exercise the backend, including packed columns and a short last
    // panel. Compare complete wire vectors with the scalar interpreter.
    pub(crate) fn check_stage1(w: &Witness, id: usize) {
        use spliff_prover::FusedTableEngine;
        struct Prefix<'a>(&'a dyn TableInputStream, u64);
        impl TableInputStream for Prefix<'_> {
            fn total_rows(&self) -> u64 {
                self.1
            }
            fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
                self.0.fill_batch(start, n, p, h);
            }
        }
        let t = &w.srel.tables[id];
        let width = t.num_wires as usize;
        let (pack, k) = spliff_core::b4::layout(width).unwrap();
        let rows = w.streams[id].total_rows().min((k * pack + 33) as u64);
        let stream = Prefix(w.streams[id].as_ref(), rows);
        let mut base = 0;
        let engine = spliff_cpu::composite::CompositeEngine::new(2);
        engine
            .trace_table(
                t,
                &stream,
                spliff_core::PrivacyMode::default(),
                &mut |n, pack, words| {
                    let stride = (pack * width).next_multiple_of(256);
                    for i in [0, n / 2, n - 1] {
                        let row = base + i as u64;
                        let expected = check_row(w, id, row);
                        let first = (i / pack) * stride + (i % pack) * width;
                        for (j, bit) in expected.into_iter().enumerate() {
                            let pos = first + j;
                            let actual = words[pos / 32] >> (pos % 32) & 1 != 0;
                            assert_eq!(bit, actual, "{} row {row} wire {j}", t.name);
                        }
                    }
                    base += n as u64;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(base, rows);
    }

    #[test]
    fn public_bits_cross_byte_and_table_boundaries() {
        let mut w = Witness::new("packed", &[]);
        for (width, v) in [(3, 0b101u32), (6, 0b101011u32)] {
            let mut t = public_table("public", width, 0);
            for i in 0..width {
                linear(&mut t, [(2 + i, 1), ((v >> i) & 1, -1)]);
            }
            w.output_table(t, 1, Some(v.to_le_bytes().to_vec()), 1, |_, _| {});
        }
        assert_eq!(&w.statement[..2], &[0b0101_1101, 1]);
        assert_eq!(&w.statement[2..8], b"SPLIFF");
    }

    #[test]
    fn public_packing_ignores_padding_at_every_alignment() {
        for offset in 0..8 {
            for bits in 1..=65 {
                let bytes = [0xad; 12];
                let mut expected = [0u8; 10];
                expected[0] = (1u8 << offset) - 1;
                let mut actual = expected;
                pack_public(&mut actual, offset, bits, &bytes);
                for j in 0..bits {
                    expected[(offset + j) / 8] |=
                        ((bytes[j / 8] >> (j % 8)) & 1) << ((offset + j) % 8);
                }
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn fast_fill_batch_matches_reference() {
        let value = |i: usize| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for shift in 0..64 {
                    let stream = Inputs {
                        rows: 1024,
                        width: shift + 64 + 88 + 10 + 256,
                        write: |i: usize, r: &mut Row| {
                            r.put(0, shift);
                            r.put(value(i), 64);
                            r.bytes(&[i as u8; 11]);
                            r.pointer((i % 32) as u64, 5);
                            r.select(i % 256, 256);
                        },
                    };
                    let start = 63 - shift;
                    let count: usize = [0, 1, 31, 32, 33, 255, 256, 257, 641][shift % 9];
                    let stride = count.div_ceil(32);
                    let mut public = [!0; 7];
                    let mut got = vec![!0; stride * stream.width + 3];
                    stream.fill_batch(start as u64, count, &mut public, &mut got);
                    let mut want = vec![0; got.len()];
                    for lane in 0..count {
                        let i = start + lane;
                        let mut set =
                            |bit: usize| want[bit * stride + lane / 32] |= 1u32 << (lane % 32);
                        for b in 0..64 {
                            if value(i) >> b & 1 != 0 {
                                set(shift + b);
                            }
                        }
                        for b in 0..88 {
                            if i >> (b % 8) & 1 != 0 {
                                set(shift + 64 + b);
                            }
                        }
                        let ptr = shift + 64 + 88;
                        set(ptr + i % 4);
                        set(ptr + 4 + i / 4 % 4);
                        set(ptr + 8 + i / 16 % 2);
                        set(ptr + 10 + i % 256);
                    }
                    assert_eq!(got, want, "shift {shift}, count {count}");
                    assert_eq!(public, [0; 7]);
                }
            });
        }
    }

    #[test]
    fn unaligned_tail_and_repeat() {
        let s = Inputs {
            rows: 50,
            width: 8,
            write: |i: usize, r: &mut Row| r.put(i as u64, 8),
        };
        let mut h = [!0; 16];
        s.fill_batch(5, 33, &mut [], &mut h);
        for bit in 0..8 {
            assert_eq!(h[bit * 2 + 1], (37 >> bit) & 1);
            for i in 0..32 {
                assert_eq!((h[bit * 2] >> i) & 1, ((i + 5) >> bit) & 1);
            }
        }
        let mut out = [0; 8];
        s.fill_batch(37, 1, &mut [], &mut out);
        assert_eq!(out, [1, 0, 1, 0, 0, 1, 0, 0]);
        s.fill_batch(50, 0, &mut [], &mut []);
    }
}
