//! Explicit Stage-1 opening of a linked relation. See LINKS.md.
use spliff_core::SrelBundle;
pub mod bin1;
pub mod protocol;

pub fn required(s: &SrelBundle) -> bool {
    s.has_link_protocol()
        || !s.shout_roms.is_empty()
        || !s.twist_memories.is_empty()
        || s.tables.iter().any(|t| !t.onehot_chunks.is_empty())
}

pub mod fold;
use alloc::{vec, vec::Vec};
use bin1::{Bin1, R};
pub use fold::MAGIC;
use fold::{bits, Layout, Row, TAU};
use protocol::{Channel, Query, Work};
use spliff_core::{b4, field::P60, B4_N, E4 as F};

// Both standalone layouts read the same packed E4 stream. Only the
// direct layout ends it early to resume the matrix rounds.
impl Channel for crate::pcs::E4Cursor<'_> {
    fn value(&mut self, _: Query<'_>) -> Option<F> {
        self.next_e4()
    }
    fn start(&mut self, _: Work<'_>) -> Option<()> {
        Some(())
    }
    fn round(&mut self, d: usize) -> Option<Vec<F>> {
        self.round_reusing(d, Vec::new())
    }
    fn round_reusing(&mut self, d: usize, mut grid: Vec<F>) -> Option<Vec<F>> {
        grid.clear();
        for _ in 0..=d {
            grid.push(self.next_e4()?);
        }
        Some(grid)
    }
    fn bind(&mut self, _: F) {}
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (x, y) = self.0.split_at_checked(n)?;
        self.0 = y;
        Some(x)
    }
    fn word<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }
}
impl Channel for Reader<'_> {
    fn value(&mut self, _: Query<'_>) -> Option<F> {
        let mut v = F::ZERO;
        for x in &mut v.0 {
            *x = u64::from_le_bytes(self.word()?);
            if *x >= P60 {
                return None;
            }
        }
        Some(v)
    }
    fn start(&mut self, _: Work<'_>) -> Option<()> {
        Some(())
    }
    fn round(&mut self, d: usize) -> Option<Vec<F>> {
        self.round_reusing(d, Vec::new())
    }
    fn round_reusing(&mut self, d: usize, mut grid: Vec<F>) -> Option<Vec<F>> {
        grid.clear();
        for _ in 0..=d {
            grid.push(self.value(Query::At(0, 0))?);
        }
        Some(grid)
    }
    fn bind(&mut self, _: F) {}
}

/// Check an explicit SPLL60 receipt from spliff_prover::links::prove.
/// These receipts disclose witness combinations. Keep this opt-in check
/// separate from standalone proofs and keys that require a replay binding.
pub fn verify_explicit(vk: &crate::VerifierKey, statement: &[u8], proof: &[u8]) -> bool {
    vk.binding.is_none() && required(&vk.srel) && verify(vk, statement, proof).is_some()
}

/// Verify the explicit response. Every variable-size allocation from
/// untrusted row counts is preceded by a remaining-length check.
pub(crate) fn verify(vk: &crate::VerifierKey, statement: &[u8], proof: &[u8]) -> Option<()> {
    let s = &vk.srel;
    if s.has_uniform_columns() {
        return None;
    }
    let mut input = Reader(proof.strip_prefix(MAGIC)?);
    if input.word::<32>()? != vk.vk_digest
        || &input.word::<32>()? != blake3::hash(statement).as_bytes()
    {
        return None;
    }
    let n = s
        .tables
        .iter()
        .map(|_| usize::try_from(u64::from_le_bytes(input.word()?)).ok())
        .collect::<Option<Vec<_>>>()?;
    let l = Layout::new(s, n, statement)?;
    if l.m > input.0.len() / (TAU * 2) {
        return None;
    }
    let mut tr = l.begin(&vk.vk_digest, statement);
    let raw = input.take(l.k * b4::IMAGE * 4)?;
    let mut cm = Vec::with_capacity(l.k * b4::IMAGE);
    for (i, b) in raw.chunks_exact(4).enumerate() {
        let v = u32::from_le_bytes(b.try_into().ok()?);
        if v >= b4::PRIMES[i / B4_N % 2] {
            return None;
        }
        cm.push(v);
    }
    tr.absorb_bytes(b"b4", raw);
    let j = Bin1::new(&mut tr, bits(l.m))?;
    let raw = input.take(l.k * R * 4)?;
    let y = raw
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    l.check_y(&y)?;
    tr.absorb_bytes(b"y", raw);
    // Encode the lower triangle only. Symmetry holds by construction.
    let bytes = l.gram_entry_bytes(s)?;
    let raw = input.take(bytes * l.k * (l.k + 1) / 2)?;
    let mut g = vec![0; l.k * l.k];
    let mut entries = raw.chunks_exact(bytes);
    for a in 0..l.k {
        for b in 0..=a {
            let mut entry = [0u8; 8];
            entry[..bytes].copy_from_slice(entries.next()?);
            let x = u64::from_le_bytes(entry);
            if x >= spliff_core::P60 / 2 {
                return None;
            }
            g[a * l.k + b] = x;
            g[b * l.k + a] = x;
        }
    }
    tr.absorb_bytes(b"gram", raw);
    let op = if protocol::non_linear(s) {
        Some(protocol::links(s, &l, &mut tr, &mut input)?)
    } else {
        None
    };
    let alpha = fold::alpha(&mut tr, l.k);
    let raw = input.take(l.m.checked_mul(TAU * 2)?)?;
    let mut z = Vec::<Row>::with_capacity(l.m);
    for b in raw.chunks_exact(TAU * 2) {
        z.push(core::array::from_fn(|i| {
            i16::from_le_bytes([b[2 * i], b[2 * i + 1]])
        }));
    }
    l.check_z(&z)?;
    tr.absorb_bytes(b"z", raw);
    fold::check_fold(s, &l, statement, &alpha, &z, &g)?;
    if let Some(op) = op {
        op.tie(&l, &alpha, &z)?;
        protocol::projection(&mut input, &mut tr, &j, &y, &alpha, &z)?;
    } else {
        let mut column = Vec::with_capacity(z.len());
        for h in 0..TAU {
            column.clear();
            column.extend(z.iter().map(|row| row[h]));
            let projected = j.apply(&column);
            for (i, &v) in projected.iter().enumerate() {
                if v != alpha
                    .iter()
                    .enumerate()
                    .map(|(a, c)| i64::from(c[h]) * i64::from(y[a * R + i]))
                    .sum::<i64>()
                {
                    return None;
                }
            }
        }
    }
    if !input.0.is_empty() {
        return None;
    }
    // Read each key block once for all folded columns.
    const TILE: usize = 64;
    let mut sums = vec![vec![[0u128; 2 * B4_N]; spliff_core::field::B4_RANK]; TAU];
    let tiles = b4::key_tiles(l.m.div_ceil(B4_N), TILE);
    for (key, rows) in tiles.zip(z.chunks(TILE * B4_N)) {
        for (keys, block) in key.chunks_exact(spliff_core::B4_RANK).zip(rows.chunks(B4_N)) {
            for h in 0..TAU {
                let a = b4::spectrum(block.iter().map(|row| i32::from(row[h])));
                for (sum, k) in sums[h].iter_mut().zip(keys) {
                    for i in 0..B4_N {
                        sum[i] += u128::from(a.p1[i]) * u128::from(k.p1[i]);
                        sum[i + B4_N] += u128::from(a.p2[i]) * u128::from(k.p2[i]);
                    }
                }
            }
        }
    }
    for h in 0..TAU {
        for (i, &acc) in sums[h].iter().flatten().enumerate() {
            let prime = u128::from(b4::PRIMES[i / B4_N % 2]);
            let v = (acc % prime) as i64;
            let sum = alpha
                .iter()
                .enumerate()
                .map(|(a, c)| i64::from(c[h]) * i64::from(cm[a * b4::IMAGE + i]))
                .sum::<i64>();
            if v != sum.rem_euclid(prime as i64) {
                return None;
            }
        }
    }
    Some(())
}
