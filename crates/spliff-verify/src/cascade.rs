//! Verification with an independently computed image of the last split
//! column. A digest supplied with a receipt cannot serve as this image.
//! This checks a folded opening, not execution of the upstream trace.
use crate::{
    sumcheck::{set_tie_mask, Rows, Targets},
    terminal, VerifierKey,
};
use alloc::vec::Vec;
use spliff_core::{field::*, SpliffProof, TableFoldSummary, Transcript};

pub const LEAF: usize = 8;
pub const COORDS: usize = LEAF * PM60_D;

/// Public projection of a trusted fold. Only construct this by replaying
/// the intended inputs. Never import a reference from the proof producer.
pub struct FoldBinding {
    pub vk_digest: [u8; 32],
    pub statement_digest: [u8; 32],
    pub tables: Vec<TableFoldSummary>,
    pub path: Ring60,
    pub image: Vec<Ring60>,
}

impl FoldBinding {
    /// Project the trusted reference independently for every tie. This is
    /// already linear in the leaf. It needs no product sumcheck or private
    /// endpoint. Each public projection gets its own committed mask.
    pub fn linear(
        &self,
        key: &[Ring60],
        tr: &mut Transcript,
        p: &SpliffProof,
    ) -> Option<(Rows, Targets)> {
        let stride = key.len() / PM60_RANK;
        if self.image.len() != PM60_RANK
            || stride < LEAF
            || key.len() != PM60_RANK * stride
            || !p.sumcheck_rounds.is_empty()
        {
            return None;
        }
        tr.absorb_rings(b"split-path", &[self.path]);
        tr.absorb_rings(b"reference", &self.image);
        let mut rows = Rows::default();
        let mut targets = Targets::default();
        for (index, row) in rows.iter_mut().enumerate() {
            row.resize(
                LEAF + crate::sumcheck::bank_width(p.profile, 0, false),
                [0; PM60_D],
            );
            let mut target = [0; PM60_D];
            for (t, src) in self.image.iter().zip(key.chunks_exact(stride)) {
                let k = tr.draw_u64_p60(b"image");
                for (a, &v) in target.iter_mut().zip(t) {
                    *a = add60(*a, mul60(k, v));
                }
                for (out, r) in row[..LEAF].iter_mut().zip(src) {
                    for (a, &v) in out.iter_mut().zip(r) {
                        *a = add60(*a, mul60(k, v));
                    }
                }
            }
            let mut rot = [0; PM60_D];
            for chunk in rot.chunks_exact_mut(8) {
                chunk.copy_from_slice(&tr.draw_slot8(b"rotation").0);
            }
            let mut rhs = inner60(&[rot], &[target]);
            transform_ring60(&mut rhs, true);
            targets[index] = rhs[0];
            for r in &mut row[..LEAF] {
                *r = inner60(&[rot], core::slice::from_ref(r));
            }
            set_tie_mask(&mut row[LEAF..], index);
        }
        Some((rows, targets))
    }
}

impl VerifierKey {
    /// Check a large folded opening relative to an independent backend
    /// replay. The ordinary verifier always rejects unpinned cascades.
    pub fn verify_folded(&self, statement: &[u8], bytes: &[u8], binding: &FoldBinding) -> bool {
        let check = || {
            if self.srel.has_uniform_columns()
                || binding.vk_digest != self.vk_digest
                || binding.tables.len() != self.srel.tables.len()
            {
                return None;
            }
            let mut active = Vec::with_capacity(binding.tables.len());
            let mut public = 0usize;
            for (spec, (idx, t)) in self.srel.tables.iter().zip(binding.tables.iter().enumerate()) {
                if usize::from(t.table_idx) != idx {
                    return None;
                }
                let n = usize::try_from(t.active_rows).ok()?;
                public = public.checked_add(n.checked_mul(spec.public_ties as usize)?)?;
                active.push(n);
            }
            crate::relation::check_app_statement(&self.srel, &active, public, statement)?;
            binding.check(&self.terminal_key_slots, statement, bytes)
        };
        check().is_some()
    }
}

const MAGIC: &[u8; 8] = b"SPLB60\x02\0";

impl FoldBinding {
    /// Transfer a reference from a trusted replay to a prepared verifier.
    /// Never concatenate this with a proof or accept it from a prover.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(self.vk_digest);
        out.extend(self.statement_digest);
        out.extend(u16::try_from(self.tables.len()).unwrap().to_le_bytes());
        for t in &self.tables {
            out.extend(t.active_rows.to_le_bytes());
            out.extend(t.num_panels.to_le_bytes());
            out.extend(t.pack_rows.to_le_bytes());
            out.extend(t.stage1_digest);
        }
        for x in self.path.iter().chain(self.image.iter().flatten()) {
            out.extend(x.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        fn take<const N: usize>(b: &mut &[u8]) -> Option<[u8; N]> {
            let (v, t) = b.split_at_checked(N)?;
            *b = t;
            v.try_into().ok()
        }
        let mut b = bytes.strip_prefix(MAGIC)?;
        let vk_digest = take(&mut b)?;
        let statement_digest = take(&mut b)?;
        let count = u16::from_le_bytes(take(&mut b)?);
        if count == 0 || b.len() != usize::from(count) * 46 + (PM60_RANK + 1) * 512 {
            return None;
        }
        let mut tables = Vec::with_capacity(count.into());
        for table_idx in 0..count {
            let table = TableFoldSummary {
                table_idx,
                active_rows: u64::from_le_bytes(take(&mut b)?),
                num_panels: u32::from_le_bytes(take(&mut b)?),
                pack_rows: u16::from_le_bytes(take(&mut b)?),
                stage1_digest: take(&mut b)?,
            };
            if table.active_rows == 0 || table.num_panels == 0 || table.pack_rows == 0 {
                return None;
            }
            tables.push(table);
        }
        let mut path = [0; PM60_D];
        let mut image = alloc::vec![[0;PM60_D];PM60_RANK];
        for x in path.iter_mut().chain(image.iter_mut().flatten()) {
            *x = u64::from_le_bytes(take(&mut b)?);
            if *x >= P60 {
                return None;
            }
        }
        Some(Self {
            vk_digest,
            statement_digest,
            tables,
            path,
            image,
        })
    }

    pub(crate) fn check(&self, key: &[Ring60], statement: &[u8], bytes: &[u8]) -> Option<()> {
        if bytes.len() >= spliff_core::wire::direct_size_limit(self.tables.len()) {
            return None;
        }
        let p = SpliffProof::from_bytes(bytes)?;
        if p.vk_digest != self.vk_digest
            || p.statement_digest != self.statement_digest
            || &p.statement_digest != blake3::hash(statement).as_bytes()
            || p.columns != 0
            || p.tables != self.tables
            || p.cascade_commitments.as_slice() != [self.path]
        {
            return None;
        }
        let mut tr = terminal::begin(&p);
        let (row, rhs) = self.linear(key, &mut tr, &p)?;
        terminal::verify(key, &p, tr, &row, rhs)
    }
}
