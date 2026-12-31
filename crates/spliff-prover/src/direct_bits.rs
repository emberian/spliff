//! A single-use, masked direct opening for applications with challenges
//! between committing a small binary matrix and compiling its equations.
//! The application must reconstruct the same system and transcript on the
//! verifier. Ordinary SREL receipts should use the routed prover instead.

use crate::{entropy, sumcheck, terminal, terminal_buffer, ProveError};
use spliff_core::{Ring60, SpliffProof, TerminalProfile, Transcript, PM60_D, PM60_RANK};
use spliff_verify::{relation::System, terminal::TerminalKey};
use zeroize::Zeroizing;

pub struct DirectBits {
    x: Zeroizing<Vec<i64>>,
    cm: terminal::Commitment,
    profile: TerminalProfile,
    rounds: usize,
    words: usize,
}

impl DirectBits {
    pub fn commit(
        key: &TerminalKey,
        data: &[u64],
        profile: TerminalProfile,
        rounds: usize,
    ) -> Result<Self, ProveError> {
        if data.is_empty()
            || data.len() > spliff_verify::hop::MULTI / PM60_D
            || rounds > 20
            || data.len() + spliff_verify::sumcheck::bank_width(profile, rounds, false)
                > key.len() / PM60_RANK
        {
            return Err(ProveError::Size);
        }
        let mut x = terminal_buffer(profile, data.len(), rounds);
        for &word in data {
            x.extend((0..64).map(|b| ((word >> b) & 1) as i64));
        }
        let cm = terminal::commit(key, &mut x, profile, rounds, &mut entropy()?)?;
        Ok(Self {
            x,
            cm,
            profile,
            rounds,
            words: data.len(),
        })
    }

    pub fn root(&self) -> &[Ring60] {
        &self.cm.root
    }

    /// Check the sum of streamed column images against this masked root,
    /// excluding the given data rings from the residual computation.
    pub fn matches_columns(&self, key: &TerminalKey, selected: &[bool], sum: &[Ring60]) -> bool {
        if selected.len() != self.words || sum.len() != self.profile.rank() {
            return false;
        }
        let residual = Zeroizing::new(
            self.x
                .chunks_exact(PM60_D)
                .enumerate()
                .map(|(i, r)| {
                    if selected.get(i) == Some(&true) {
                        [0; PM60_D]
                    } else {
                        spliff_core::field::slots60(r)
                    }
                })
                .collect::<Vec<_>>(),
        );
        let Some(rest) = key.map(&residual, self.profile.rank()) else {
            return false;
        };
        rest.as_flattened()
            .iter()
            .zip(sum.as_flattened())
            .zip(self.cm.exact.as_flattened())
            .all(|((&a, &b), &c)| spliff_core::field::add60(a, b) == c)
    }

    /// The caller has already absorbed the root and application messages.
    /// Consume the commitment so Libra pads cannot be reused.
    pub fn open(
        self,
        key: &TerminalKey,
        proof: &mut SpliffProof,
        sys: &System,
        mut tr: Transcript,
    ) -> Result<(), ProveError> {
        if proof.profile != self.profile
            || proof.columns != 1
            || proof.root_commitment != self.cm.root
            || sys.coords != self.words * PM60_D
            || (sys.equations.len() + 2).next_power_of_two().ilog2() as usize != self.rounds
        {
            return Err(ProveError::Layout);
        }
        proof.sumcheck_rounds =
            sumcheck::prove(sys, tr.clone(), &self.x).ok_or(ProveError::InvalidRow)?;
        let (linear, rhs) =
            spliff_verify::sumcheck::linear(sys, &mut tr, proof).ok_or(ProveError::Sumcheck)?;
        terminal::open(
            key,
            proof,
            tr,
            &linear,
            rhs,
            &self.x,
            self.cm.exact,
            entropy()?,
        )
        .ok_or(ProveError::Response)
    }
}
