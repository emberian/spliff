//! Streaming scan of Osaka SPLF60 receipts. The verifier reconstructs the
//! exact application statement and VK from each capture. It checks the
//! folded child (including PCS) before accumulating its masked response.
//!
//! The two-column checkpoint proves the last hash/root junction and the
//! two counter additions. Its context commits to the entire scan. A caller
//! must independently scan the children to authenticate that context. The
//! checkpoint is not a standalone recursive proof of Ethereum execution.
use super::{fold::ResetKey, *};
use crate::osaka_evm::{capture, Fixture};
use std::path::Path;

mod wire;
pub use wire::FRAME_BYTES;

const NAME: &str = "spliff/osaka-chain/v1";
const PUBLIC: u32 = 2 * 256 + 3 * 64;
const CARRY: u32 = 2 + PUBLIC;
const PROFILE: TerminalProfile = TerminalProfile::CompactZk;

fn junction() -> TableSpec {
    let mut t = table("osaka-junction", 8);
    t.public_ties = PUBLIC;
    t.num_wires = 12 * 64;
    for op in &mut t.forward_schedule {
        if let BitSliceOp::Hint { dst, .. } = op {
            *dst += PUBLIC;
        }
    }
    // Copy the two 256-bit endpoints exactly. A byte carry into bit
    // 64 is forbidden, even on the final step.
    for i in 2..258 {
        linear(&mut t, [(i, 1), (i + 256, -1)]);
    }
    byte_add(&mut t, [514, 578, 642], CARRY, 8, false);
    for i in CARRY + 8..t.num_wires {
        t.forward_schedule
            .push(BitSliceOp::Xor { dst: i, a: 0, b: 0 });
        linear(&mut t, [(i, 1)]);
    }
    t
}

/// The fields stay together so an arbitrary caller-supplied SREL cannot
/// serve as evidence for an unrelated block.
pub struct Block {
    fixture: Fixture,
    witness: Witness,
    transactions: u64,
}

impl Block {
    pub fn load(height: u64, dir: &Path) -> Result<Self> {
        let (fixture, witness) = capture(height, dir)?;
        let transactions = witness
            .srel
            .tables
            .iter()
            .zip(witness.streams())
            .find(|(t, _)| t.name == "tx_receipt_bloom")
            .map_or(0, |(_, s)| s.total_rows());
        Ok(Self {
            fixture,
            witness,
            transactions,
        })
    }

    pub fn fixture(&self) -> &Fixture {
        &self.fixture
    }
    pub fn witness(&self) -> &Witness {
        &self.witness
    }
    pub fn transactions(&self) -> u64 {
        self.transactions
    }

    /// Drop large witness streams before verifying the proof.
    pub fn verify(self, bytes: &[u8], profile: TerminalProfile) -> Result<CheckedBlock> {
        let Witness {
            srel, statement, ..
        } = self.witness;
        let vk = VerifierKey::from_srel(srel);
        let opening = vk
            .verify_folded_opening(&statement, bytes, profile)
            .ok_or_else(|| format!("folded block {} rejected", self.fixture.number))?;
        let id = *blake3::Hasher::new_derive_key("spliff/osaka-chain/child/v1")
            .update(&vk.vk_digest)
            .update(blake3::hash(&statement).as_bytes())
            .update(&opening.target_digest)
            .update(bytes)
            .finalize()
            .as_bytes();
        Ok(CheckedBlock {
            f: self.fixture,
            txs: self.transactions,
            id,
            profile,
            opening,
        })
    }
}

pub struct CheckedBlock {
    f: Fixture,
    txs: u64,
    id: Digest,
    profile: TerminalProfile,
    opening: OpeningSummary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Consecutive,
    Repeat,
}

struct Prefix {
    first: Fixture,
    last: Fixture,
    steps: u64,
    totals: [u64; 2],
    opening: PrivateOpening,
    statement: Vec<u8>,
    proof: Option<Vec<u8>>,
    child: Digest,
}

impl Prefix {
    fn check(&self, scan: &Scan) -> Result<ResetNorm> {
        if let Some(proof) = &self.proof {
            if !scan.vk.verify_pair(&self.statement, proof, PROFILE, None) {
                return Err("prior Osaka checkpoint rejected".into());
            }
        }
        let image = self.opening.digest();
        if self
            .statement
            .strip_suffix(&2u64.to_le_bytes())
            .is_none_or(|s| !s.ends_with(&image))
        {
            return Err("wrong accumulator image".into());
        }
        self.opening.decide_under(scan.key())
    }
}

pub struct Scan {
    vk: VerifierKey,
    mode: Mode,
    profile: TerminalProfile,
    prefix: Option<Prefix>,
}

impl Scan {
    pub fn new(mode: Mode, profile: TerminalProfile) -> Result<Self> {
        if !matches!(
            profile,
            TerminalProfile::CompactZk | TerminalProfile::ZeroAbortZk
        ) {
            return Err("expected compact or zero-abort child proofs".into());
        }
        let mut srel = Witness::new(NAME, &[]).srel;
        srel.tables.push(junction());
        Ok(Self {
            vk: VerifierKey::from_srel(srel),
            mode,
            profile,
            prefix: None,
        })
    }

    fn key(&self) -> ResetKey<'_> {
        ResetKey::osaka(&self.vk, self.profile)
    }

    pub fn relation(&self) -> &SrelBundle {
        &self.vk.srel
    }

    /// Append one fully verified child. Proving produces a fresh checkpoint
    /// at each step. An independent audit uses None and never invokes the
    /// prover. Both compute exactly the same expected public statement.
    pub fn extend(
        &mut self,
        child: CheckedBlock,
        engine: Option<&dyn FusedTableEngine>,
    ) -> Result<ResetNorm> {
        let CheckedBlock {
            f,
            txs,
            id,
            profile,
            opening,
        } = child;
        if self.profile != profile {
            return Err("wrong Osaka child profile".into());
        }
        let prior = self.prefix.as_ref();
        let mut left = [f.parent_hash(), &f.roots[0]];
        let mut right = left;
        let mut previous = NONE;
        if let Some(p) = prior {
            p.check(self)?;
            previous = *blake3::hash(&p.statement).as_bytes();
            left = [&p.last.roots[1], &p.last.roots[2]];
            match self.mode {
                Mode::Consecutive => p.last.check_successor(&f)?,
                Mode::Repeat if p.last == f && p.child == id => {
                    right = [&f.roots[1], &f.roots[2]];
                }
                Mode::Repeat => return Err("repeat requires the identical block receipt".into()),
            }
        }
        let steps = prior
            .map_or(0, |p| p.steps)
            .checked_add(1)
            .ok_or("step overflow")?;
        let first = prior.map_or_else(|| f.clone(), |p| p.first.clone());
        let before = prior.map_or([0, 0], |p| p.totals);
        let delta = [f.gas, txs];
        let mut totals = [0; 2];
        let mut public = Vec::new();
        for i in 0..2 {
            totals[i] = before[i].checked_add(delta[i]).ok_or("total overflow")?;
            public.extend_from_slice(left[i]);
            public.extend_from_slice(right[i]);
            for v in [before[i], delta[i], totals[i]] {
                public.extend(v.to_le_bytes());
            }
        }
        let history = self
            .key()
            .absorb(prior.map(|p| &p.opening), opening, [previous, id])?;
        let mut context = vec![u8::from(self.mode == Mode::Repeat), profile as u8];
        for v in [first.number, f.number, steps] {
            context.extend(v.to_le_bytes());
        }
        context.extend(first.parent_hash());
        for digest in [
            first.roots[0],
            first.roots[1],
            f.roots[1],
            f.roots[2],
            previous,
            id,
            history.digest(),
        ] {
            context.extend(digest);
        }
        let mut w = Witness::new(NAME, &context);
        w.output_table(junction(), 2, Some(public), 1, move |i, row| {
            byte_carries(row, &before[i].to_le_bytes(), &delta[i].to_le_bytes());
        });
        let proof = engine
            .map(|engine| {
                try_prove_pair(
                    engine,
                    &self.vk,
                    &w.statement,
                    w.streams()[0],
                    PrivacyMode::ZkConstantTime,
                    PROFILE,
                )
                .map_err(|e| format!("checkpoint proof: {e:?}"))
            })
            .transpose()?;
        let next = Prefix {
            first,
            last: f,
            steps,
            totals,
            opening: history,
            child: id,
            statement: w.statement,
            proof,
        };
        let norm = next.check(self)?;
        self.prefix = Some(next);
        Ok(norm)
    }

    pub fn statement(&self) -> Option<&[u8]> {
        Some(&self.prefix.as_ref()?.statement)
    }
    pub fn proof(&self) -> Option<&[u8]> {
        self.prefix.as_ref()?.proof.as_deref()
    }

    pub fn frame(&self) -> Result<Vec<u8>> {
        let proof = self.proof().ok_or("missing checkpoint proof")?;
        let mut out = self.statement().ok_or("empty scan")?.to_vec();
        out.extend(u32::try_from(proof.len())?.to_le_bytes());
        out.extend(proof);
        if out.len() > FRAME_BYTES {
            return Err("checkpoint exceeds frame".into());
        }
        out.resize(FRAME_BYTES, 0);
        Ok(out)
    }

    /// Only a scan of authenticated children can build the expected statement.
    pub fn check_checkpoint(&self, frame: &[u8]) -> bool {
        self.statement()
            .is_some_and(|s| wire::check_frame(&self.vk, s, frame))
    }

    pub fn checkpoint_opening(&self) -> Option<OpeningSummary> {
        let mut summary = OpeningSummary::default();
        self.vk
            .verify_pair(
                self.statement()?,
                self.proof()?,
                PROFILE,
                Some(&mut summary),
            )
            .then_some(summary)
    }
}
