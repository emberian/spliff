//! Little-endian SPLF60 v2 receipt encoding.

use crate::field::{Ring60, Slot8};
use alloc::vec::Vec;

/// Independent base-field projections of the terminal evaluations.
pub const TIES: usize = 3;
pub type TieRings = [Ring60; TIES];

pub const PROOF_MAGIC: &[u8; 8] = b"SPLF60\x02\x00";

/// Exclusive byte limit for direct and replay receipts (column tags 0 and 1).
pub const fn direct_size_limit(tables: usize) -> usize {
    if tables == 1 {
        42_000
    } else {
        52_000
    }
}

/// Exclusive byte limit for a three-party direct receipt (profile tag 5).
/// A parser guard, not a security parameter. No response inside the
/// verifier's norm bound is cut off by it: at the widest opening the tag
/// allows (208 data rings, 138 bank rings, rank 26, 16 rounds, k = 30)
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
    /// Implicit `32 B` Schnorr nonce digest `d = H(tr, A_term * z - c * T)`.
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
        let mut a = [0; N];
        for pair in a.chunks_exact_mut(2) {
            let b = self.array::<15>()?;
            pair[0] = u64::from_le_bytes(b[..8].try_into().ok()?) & ((1 << 60) - 1);
            pair[1] = u64::from_le_bytes(b[7..].try_into().ok()?) >> 4;
        }
        a.iter().all(|&x| x < P60).then_some(a)
    }

    fn root(&mut self) -> Option<Ring60> {
        let mut a = [0; 64];
        for group in a.chunks_exact_mut(4) {
            let b = self.array::<21>()?;
            for (j, v) in group.iter_mut().enumerate() {
                let mut t = [0; 8];
                t[..6].copy_from_slice(&b[5 * j..5 * j + 6]);
                *v = (u64::from_le_bytes(t) >> (2 * j)) & ((1 << 42) - 1);
            }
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

fn root32(out: &mut Vec<u8>, high: &Ring60) {
    for &v in high {
        assert!(v < 1 << 32);
        out.extend_from_slice(&(v as u32).to_le_bytes());
    }
}

fn root(out: &mut Vec<u8>, high: &Ring60) {
    for group in high.chunks_exact(4) {
        let mut bits = 0u64;
        let mut n = 0;
        for &v in group {
            assert!(v < 1 << 42);
            bits |= v << n;
            n += 42;
            while n >= 8 {
                out.push(bits as u8);
                bits >>= 8;
                n -= 8;
            }
        }
    }
}

fn field(out: &mut Vec<u8>, values: &[u64]) {
    for pair in values.chunks_exact(2) {
        let both = u128::from(pair[0]) | (u128::from(pair[1]) << 60);
        out.extend_from_slice(&both.to_le_bytes()[..15]);
    }
}

impl SpliffProof {
    pub fn profile_from_bytes(bytes: &[u8]) -> Option<TerminalProfile> {
        TerminalProfile::from_tag(*bytes.strip_prefix(PROOF_MAGIC)?.get(64)?)
    }

    pub fn needs_replay(&self) -> bool {
        self.columns == 0 && !self.cascade_commitments.is_empty()
    }
    /// Lengths are little-endian. The rank fixes the root length. The
    /// response is the last field and has its own byte count.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12000 + self.rice_response.len());
        out.extend(PROOF_MAGIC);
        out.extend(self.vk_digest);
        out.extend(self.statement_digest);
        out.push(self.profile as u8);
        assert!(matches!(self.columns, 0 | 1 | 3 | 5));
        out.push(if self.columns == 0 { 0 } else { self.columns + 1 });
        out.extend(u16::try_from(self.tables.len()).unwrap().to_le_bytes());
        for t in &self.tables {
            out.extend(t.table_idx.to_le_bytes());
            out.extend(t.active_rows.to_le_bytes());
            out.extend(t.num_panels.to_le_bytes());
            out.extend(t.pack_rows.to_le_bytes());
            out.extend(t.stage1_digest);
        }
        assert_eq!(self.root_commitment.len(), self.profile.rank());
        for x in &self.root_commitment {
            root(&mut out, x);
        }
        out.extend(
            u16::try_from(self.sumcheck_rounds.len())
                .unwrap()
                .to_le_bytes(),
        );
        for (a, b) in &self.sumcheck_rounds {
            field(&mut out, &a.0);
            field(&mut out, &b.0);
        }
        out.extend(
            u16::try_from(self.cascade_commitments.len())
                .unwrap()
                .to_le_bytes(),
        );
        for x in &self.cascade_commitments {
            if self.columns >= 3 {
                root32(&mut out, x);
            } else {
                field(&mut out, x);
            }
        }
        for tie in &self.linear_tie_rings {
            field(&mut out, tie);
        }
        out.extend(self.schnorr_digest);
        out.extend(
            u32::try_from(self.rice_response.len())
                .unwrap()
                .to_le_bytes(),
        );
        out.extend_from_slice(&self.rice_response);
        out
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
        Self::parse(bytes, TerminalProfile::from_co_spliff_tag).filter(|p| p.columns == 1)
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
        let n = usize::from(r.u16()?);
        if n == 0 || n > r.0.len() / 48 {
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
        if n > r.0.len() / 120 {
            return None;
        }
        let mut sumcheck_rounds = Vec::with_capacity(n);
        for _ in 0..n {
            sumcheck_rounds.push((Slot8(r.field()?), Slot8(r.field()?)));
        }
        let n = usize::from(r.u16()?);
        if n > r.0.len() / 256 {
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
