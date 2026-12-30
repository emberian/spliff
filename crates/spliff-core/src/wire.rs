//! Little-endian SPLF60 v2 receipt encoding.

use crate::field::{Ring60, Slot8};
use alloc::vec::Vec;

/// Independent base-field projections of the terminal evaluations.
pub const TIES: usize = 3;
pub type TieRings = [Ring60; TIES];

pub const PROOF_MAGIC: &[u8; 8] = b"SPLF60\x02\x00";
const TABLE_BYTES: usize = 48;
const _: () = assert!(60 - crate::codec::DROP_T == 42);
const ROOT_BYTES: usize = 64 * 42 / 8;
const ROUND_BYTES: usize = 16 * 60 / 8;
const RING_BYTES: usize = 64 * 60 / 8;
const TAIL_BYTES: usize = TIES * RING_BYTES + 32 + 4;

fn cascade_bytes(columns: u8) -> usize {
    if columns >= 3 {
        64 * 4
    } else {
        RING_BYTES
    }
}

/// Exclusive byte limit for replay and direct receipts (wire modes 0 and 2).
pub const fn direct_size_limit(tables: usize) -> usize {
    if tables == 1 {
        42_000
    } else {
        52_000
    }
}

/// Exclusive byte limit for a three-party direct receipt (profile tag 5).
/// This parser guard covers all responses within the verifier's norm bound.
/// At the widest opening (208 data rings, 138 bank rings, rank 26, 16 rounds, k = 30)
/// the Rice code takes at most 93,926 bytes and everything else at most
/// 15,950 bytes. The co-SPLIFF tests recompute both numbers.
pub const CO_SPLIFF_SIZE_LIMIT: usize = 112_000;

/// Compact per-table folded summary entering the joint `PM60` closure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableFoldSummary {
    pub table_idx: u16,
    pub active_rows: u64,
    pub num_panels: u32,
    pub pack_rows: u16,
    /// Folded `B4` commitment digest / root tie.
    pub stage1_digest: [u8; 32],
}

/// Experimental PM60 receipt. Only replay-bound openings require an independent binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpliffProof {
    pub vk_digest: [u8; 32],
    pub statement_digest: [u8; 32],
    /// 0 for pinned replay, 1 for direct matrices, 3 for PM60 folds, 5 for B4 folds.
    pub columns: u8,
    pub profile: TerminalProfile,
    pub tables: Vec<TableFoldSummary>,
    /// Compressed PM60 image in coefficient order, 42 bits per coefficient.
    pub root_commitment: Vec<Ring60>,
    /// Each pair holds four packed E4 messages for links and folded rounds,
    /// or two Slot8 evaluations for a direct matrix round.
    pub sumcheck_rounds: Vec<(Slot8, Slot8)>,
    /// Replay path or standalone fold commitments. Direct matrices have none.
    pub cascade_commitments: Vec<Ring60>,
    /// Independently masked linear ties, each with a checked constant term.
    pub linear_tie_rings: TieRings,
    /// Schnorr nonce digest binding the transcript, linear ties and recovered high bits.
    pub schnorr_digest: [u8; 32],
    /// Packed lift, carry hints and Rice-packed data and secret response.
    pub rice_response: Vec<u8>,
}

use crate::{TerminalProfile, P60};

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (a, b) = self.0.split_at_checked(N)?;
        self.0 = b;
        a.try_into().ok()
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.array()?))
    }
    fn field<const N: usize>(&mut self) -> Option<[u64; N]> {
        const { assert!(N % 2 == 0) };
        let mut a = [0; N];
        for pair in a.chunks_exact_mut(2) {
            let b = self.array::<15>()?;
            pair[0] = u64::from_le_bytes(b[..8].try_into().ok()?) & ((1 << 60) - 1);
            pair[1] = u64::from_le_bytes(b[7..].try_into().ok()?) >> 4;
        }
        a.iter().all(|&x| x < P60).then_some(a)
    }

    fn root(&mut self) -> Option<Ring60> {
        const MASK: u64 = (1 << 42) - 1;
        let mut a = [0; 64];
        for group in a.as_chunks_mut::<4>().0 {
            let b = self.array::<21>()?;
            let lo = u64::from_le_bytes(b[..8].try_into().ok()?);
            let mid = u64::from_le_bytes(b[8..16].try_into().ok()?);
            // The last full word begins at bit 104. Limb 3 starts at bit 126.
            let tail = u64::from_le_bytes(b[13..].try_into().ok()?);
            *group = [
                lo & MASK,
                (lo >> 42 | mid << 22) & MASK,
                (mid >> 20) & MASK,
                tail >> 22,
            ];
        }
        Some(a)
    }
    fn root32(&mut self) -> Option<Ring60> {
        let mut a = [0; 64];
        for v in &mut a {
            *v = u64::from(self.u32()?);
        }
        Some(a)
    }
}

fn root32(out: &mut Vec<u8>, high: &Ring60) -> Option<()> {
    for &v in high {
        out.extend_from_slice(&u32::try_from(v).ok()?.to_le_bytes());
    }
    Some(())
}

fn root(out: &mut Vec<u8>, high: &Ring60) -> Option<()> {
    for &[a, b, c, d] in high.as_chunks::<4>().0 {
        if (a | b | c | d) >= 1 << 42 {
            return None;
        }
        out.extend_from_slice(&(a | b << 42).to_le_bytes());
        out.extend_from_slice(&(b >> 22 | c << 20 | d << 62).to_le_bytes());
        out.extend_from_slice(&(d >> 2).to_le_bytes()[..5]);
    }
    Some(())
}

fn field<const N: usize>(out: &mut Vec<u8>, values: &[u64; N]) -> Option<()> {
    const { assert!(N % 2 == 0) };
    for &[x, y] in values.as_chunks::<2>().0 {
        if x >= P60 || y >= P60 {
            return None;
        }
        let both = u128::from(x) | (u128::from(y) << 60);
        out.extend_from_slice(&both.to_le_bytes()[..15]);
    }
    Some(())
}

impl SpliffProof {
    pub fn profile_from_bytes(bytes: &[u8]) -> Option<TerminalProfile> {
        TerminalProfile::from_tag(*bytes.strip_prefix(PROOF_MAGIC)?.get(64)?)
    }

    pub fn needs_replay(&self) -> bool {
        self.columns == 0 && !self.cascade_commitments.is_empty()
    }

    /// Encode a proof. Panics if [`Self::try_to_bytes`] fails.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes().expect("cannot encode SPLF60 receipt")
    }

    /// Check wire widths, column tag and root rank before returning an encoding.
    /// The parser separately enforces profile and table constraints.
    pub fn try_to_bytes(&self) -> Option<Vec<u8>> {
        if !matches!(self.columns, 0 | 1 | 3 | 5)
            || self.root_commitment.len() != self.profile.rank()
        {
            return None;
        }
        let tables = u16::try_from(self.tables.len()).ok()?;
        let rounds = u16::try_from(self.sumcheck_rounds.len()).ok()?;
        let cascade = u16::try_from(self.cascade_commitments.len()).ok()?;
        let response = u32::try_from(self.rice_response.len()).ok()?;
        // Magic, two digests, two tags and three u16 counts.
        let len = PROOF_MAGIC.len() + 64 + 2 + 6
            + self.tables.len() * TABLE_BYTES
            + self.profile.rank() * ROOT_BYTES
            + self.sumcheck_rounds.len() * ROUND_BYTES
            + self.cascade_commitments.len() * cascade_bytes(self.columns)
            + TAIL_BYTES;
        let len = len.checked_add(self.rice_response.len())?;
        let mut out = Vec::new();
        out.try_reserve_exact(len).ok()?;
        out.extend(PROOF_MAGIC);
        out.extend(self.vk_digest);
        out.extend(self.statement_digest);
        out.push(self.profile as u8);
        out.push(if self.columns == 0 { 0 } else { self.columns + 1 });
        out.extend(tables.to_le_bytes());
        for t in &self.tables {
            out.extend(t.table_idx.to_le_bytes());
            out.extend(t.active_rows.to_le_bytes());
            out.extend(t.num_panels.to_le_bytes());
            out.extend(t.pack_rows.to_le_bytes());
            out.extend(t.stage1_digest);
        }
        for x in &self.root_commitment {
            root(&mut out, x)?;
        }
        out.extend(rounds.to_le_bytes());
        for (a, b) in &self.sumcheck_rounds {
            field(&mut out, &a.0)?;
            field(&mut out, &b.0)?;
        }
        out.extend(cascade.to_le_bytes());
        for x in &self.cascade_commitments {
            if self.columns >= 3 {
                root32(&mut out, x)?;
            } else {
                field(&mut out, x)?;
            }
        }
        for tie in &self.linear_tie_rings {
            field(&mut out, tie)?;
        }
        out.extend(self.schnorr_digest);
        out.extend(response.to_le_bytes());
        out.extend_from_slice(&self.rice_response);
        debug_assert_eq!(out.len(), len);
        Some(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::parse(bytes, TerminalProfile::from_tag)
    }

    /// Parse a three-party direct receipt. `from_bytes` rejects its tag,
    /// and this rejects every other tag and every longer input.
    pub fn from_bytes_co_spliff(bytes: &[u8]) -> Option<Self> {
        if bytes.len() >= CO_SPLIFF_SIZE_LIMIT {
            return None;
        }
        Self::parse(bytes, TerminalProfile::from_co_spliff_tag)
    }

    fn parse(bytes: &[u8], tag: fn(u8) -> Option<TerminalProfile>) -> Option<Self> {
        let mut r = Reader(bytes.strip_prefix(PROOF_MAGIC)?);
        let vk_digest = r.array()?;
        let statement_digest = r.array()?;
        let profile = tag(r.array::<1>()?[0])?;
        let columns = match r.array::<1>()?[0] {
            0 => 0,
            mode @ (2 | 4 | 6) => mode - 1,
            _ => return None,
        };
        if profile == TerminalProfile::CoSpliffZk && columns != 1 {
            return None;
        }
        let n = usize::from(r.u16()?);
        if n == 0 || n * TABLE_BYTES + profile.rank() * ROOT_BYTES + 4 + TAIL_BYTES > r.0.len() {
            return None;
        }
        let mut tables = Vec::with_capacity(n);
        for i in 0..n {
            let t = TableFoldSummary {
                table_idx: r.u16()?,
                active_rows: r.u64()?,
                num_panels: r.u32()?,
                pack_rows: r.u16()?,
                stage1_digest: r.array()?,
            };
            if t.table_idx as usize != i || t.pack_rows == 0 {
                return None;
            }
            tables.push(t);
        }
        let mut root_commitment = Vec::with_capacity(profile.rank());
        for _ in 0..profile.rank() {
            root_commitment.push(r.root()?);
        }
        let n = usize::from(r.u16()?);
        if n * ROUND_BYTES + 2 + TAIL_BYTES > r.0.len() {
            return None;
        }
        let mut sumcheck_rounds = Vec::with_capacity(n);
        for _ in 0..n {
            sumcheck_rounds.push((Slot8(r.field()?), Slot8(r.field()?)));
        }
        let n = usize::from(r.u16()?);
        if n * cascade_bytes(columns) + TAIL_BYTES > r.0.len() {
            return None;
        }
        let mut cascade_commitments = Vec::with_capacity(n);
        for _ in 0..n {
            cascade_commitments.push(if columns >= 3 { r.root32()? } else { r.field()? });
        }
        let mut linear_tie_rings = [[0; 64]; TIES];
        for tie in &mut linear_tie_rings {
            *tie = r.field()?;
        }
        let schnorr_digest = r.array()?;
        let len = r.u32()? as usize;
        if len != r.0.len() {
            return None;
        }
        Some(Self {
            vk_digest,
            statement_digest,
            columns,
            profile,
            tables,
            root_commitment,
            sumcheck_rounds,
            cascade_commitments,
            linear_tie_rings,
            schnorr_digest,
            rice_response: r.0.to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn roots_match_bitwise_encoding() {
        let mut high: Ring60 =
            core::array::from_fn(|i| (i as u64 * 0x1234_5678_9abc) & ((1 << 42) - 1));
        high[..4].copy_from_slice(&[0, (1 << 42) - 1, 1 << 41, 3]);
        let mut reference = [0u8; 336];
        for (i, x) in high.iter().enumerate() {
            for j in 0..42 {
                let bit = i * 42 + j;
                reference[bit / 8] |= ((x >> j) as u8 & 1) << (bit % 8);
            }
        }
        let mut bytes = Vec::new();
        root(&mut bytes, &high).unwrap();
        assert_eq!(bytes, reference);
        assert_eq!(Reader(&reference).root(), Some(high));
        assert!(Reader(&reference[..335]).root().is_none());
    }

    #[test]
    fn receipt_lengths_and_column_tags() {
        let profile = TerminalProfile::StatisticalLhlZk;
        let mut proof = SpliffProof {
            vk_digest: [1; 32],
            statement_digest: [2; 32],
            columns: 0,
            profile,
            tables: vec![TableFoldSummary {
                table_idx: 0,
                active_rows: 7,
                num_panels: 1,
                pack_rows: 1,
                stage1_digest: [3; 32],
            }],
            root_commitment: vec![[(1 << 42) - 1; 64]; profile.rank()],
            sumcheck_rounds: vec![(Slot8([P60 - 1; 8]), Slot8::ONE)],
            cascade_commitments: vec![[u32::MAX as u64; 64]],
            linear_tie_rings: [[P60 - 1; 64]; TIES],
            schnorr_digest: [4; 32],
            rice_response: vec![5, 6],
        };
        for (columns, tag) in [(0, 0), (1, 2), (3, 4), (5, 6)] {
            proof.columns = columns;
            let mut bytes = proof.to_bytes();
            assert_eq!(&bytes[..8], b"SPLF60\x02\x00");
            assert_eq!(bytes[73], tag);
            assert_eq!(SpliffProof::from_bytes(&bytes).as_ref(), Some(&proof));
            assert!(SpliffProof::from_bytes(&bytes[..bytes.len() - 1]).is_none());
            bytes.push(0);
            assert!(SpliffProof::from_bytes(&bytes).is_none());
            bytes.pop();
            bytes[72] = TerminalProfile::CoSpliffZk as u8;
            assert!(SpliffProof::from_bytes(&bytes).is_none());
            assert_eq!(SpliffProof::from_bytes_co_spliff(&bytes).is_some(), columns == 1);
        }
        proof.columns = 2;
        assert!(proof.try_to_bytes().is_none());
        proof.columns = 5;
        proof.cascade_commitments[0][63] = 1 << 32;
        assert!(proof.try_to_bytes().is_none());
        proof.columns = 1;
        assert!(proof.try_to_bytes().is_some());
        proof.linear_tie_rings[0][0] = P60;
        assert!(proof.try_to_bytes().is_none());
        proof.linear_tie_rings[0][0] = 0;
        proof.root_commitment[0][3] = 1 << 42;
        assert!(proof.try_to_bytes().is_none());
    }
}
