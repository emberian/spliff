//! A hash chain of product receipts, extended by one child at a time.
//!
//! One extension is the two-proof split verifier for exactly one direct
//! product child. The previous value of each digest chain is a public
//! input in place of the pinned zero of a batch. The step proof also
//! computes one transition of a 32-byte application state,
//! `next = BLAKE3(state || input)` with a private 32-byte input.
//!
//! An extension proof does not verify the proof of the extension before
//! it. A verifier of one extension learns that its head follows from
//! the head it was given. To learn that a head follows from the genesis
//! head, a verifier checks every extension of the history, one after
//! the other. Prover work per extension is constant. Verifier work for a
//! history is linear in its length.
use super::*;

/// The two folded proofs of one extension with the two values that the
/// verifier cannot derive from the previous head and the tag.
#[derive(Clone)]
pub struct Extension {
    pub step_proof: Vec<u8>,
    pub matrix_proof: Vec<u8>,
    /// Commitment to the private boundary between the two circuits.
    pub link: Digest,
    /// The application state after this extension.
    pub state: Digest,
}

// Both witnesses of one extension of `head`. Without a child the
// zero-filled shape gives the relations alone. The caller supplies the
// published next state, which the step relation ties to its own hash.
fn extend(
    profile: TerminalProfile,
    head: &Head,
    private: Option<(&Child, Digest)>,
    state: Digest,
) -> Result<([Witness; 2], Digest)> {
    dimensions(1, profile)?;
    let setup = Setup::new(profile)?;
    let (p, statement) = setup.child(profile, private.map(|x| x.0))?;
    let mut g = Graph::new(true, SlotProduct::Ntt16);
    let mut s = Step::new(true, &setup.t, head.step);
    let (iv, out) = graph(
        &mut g,
        &p,
        statement,
        &setup.key,
        head.matrix,
        &setup.t,
        Some(&mut s),
    )?;
    let input = private.map_or([0; 32], |x| x.1);
    let [before, after] = s.transition(head.state, input);
    let link = s.link.joint;
    let (mut step, mut matrix) = (Component::default(), Component::default());
    step.append(s.g, s.iv, s.out, private.is_some());
    matrix.append(g, iv, out, private.is_some());
    let vk = setup.vk.vk_digest;
    let step = step.lower(
        1,
        vk,
        Output::Extension {
            name: "splf60-chain-step",
            previous: head.step,
            extra: vec![(before, head.state), (after, state)],
        },
    )?;
    let matrix = matrix.lower(
        1,
        vk,
        Output::Extension {
            name: "splf60-chain-matrix",
            previous: head.matrix,
            extra: vec![],
        },
    )?;
    Ok(([step, matrix], link))
}

/// Keys of the two extension relations. They depend on the profile and
/// the fixed child relation, and on no chain length or child data.
pub struct ChainKey {
    step: VerifierKey,
    matrix: VerifierKey,
    profile: TerminalProfile,
}

impl ChainKey {
    pub fn new(profile: TerminalProfile) -> Result<Self> {
        let ([step, matrix], _) = extend(profile, &Head::GENESIS, None, [0; 32])?;
        Ok(Self {
            step: VerifierKey::from_srel(step.srel),
            matrix: VerifierKey::from_srel(matrix.srel),
            profile,
        })
    }

    pub(in super::super) fn into_keys(self) -> [VerifierKey; 2] {
        [self.step, self.matrix]
    }

    /// Check one extension: two proof verifications, whatever the length
    /// of the chain. `Some(next)` means: if `previous` is the head of a
    /// chain, then `next` is the head of that chain extended by a valid
    /// child with this tag and by one state transition. It does not mean
    /// that `previous` is the head of any chain.
    pub fn verify_extension(
        &self,
        previous: &Head,
        tag: u8,
        extension: &Extension,
    ) -> Option<Head> {
        wire::verify_extension(
            [&self.step, &self.matrix],
            self.profile,
            child_relation().vk_digest(),
            previous,
            tag,
            extension.link,
            extension.state,
            [&extension.step_proof, &extension.matrix_proof],
        )
    }

    /// Check a whole history from the genesis head. This verifies every
    /// extension in order, so the work is linear in the length of the
    /// history: two proof verifications per extension. Nothing shorter
    /// establishes the returned head.
    pub fn verify_history(&self, tags: &[u8], extensions: &[Extension]) -> Option<Head> {
        if tags.len() != extensions.len() {
            return None;
        }
        tags.iter()
            .zip(extensions)
            .try_fold(Head::GENESIS, |head, (&tag, e)| {
                self.verify_extension(&head, tag, e)
            })
    }
}

/// The prover's end of a chain. It keeps the head and nothing else:
/// earlier children are not needed and are not proved again.
pub struct Chain {
    profile: TerminalProfile,
    head: Head,
}

impl Chain {
    pub fn new(profile: TerminalProfile) -> Result<Self> {
        Self::resume(profile, Head::GENESIS)
    }

    /// Continue from a head that the caller has verified.
    pub fn resume(profile: TerminalProfile, head: Head) -> Result<Self> {
        dimensions(1, profile)?;
        Ok(Self { profile, head })
    }

    pub fn head(&self) -> &Head {
        &self.head
    }

    /// Verify the child natively, then prove one extension of the head
    /// with this child and state input. The head is retained on failure.
    pub fn advance(
        &mut self,
        engine: &dyn FusedTableEngine,
        child: &Child,
        input: Digest,
    ) -> Result<Extension> {
        self.advance_with_privacy(engine, child, input, PrivacyMode::default())
    }

    /// Use the same local privacy policy for both proofs of this extension.
    pub fn advance_with_privacy(
        &mut self,
        engine: &dyn FusedTableEngine,
        child: &Child,
        input: Digest,
        privacy: PrivacyMode,
    ) -> Result<Extension> {
        let state = wire::combine(self.head.state, input);
        let ([step, matrix], link) = extend(self.profile, &self.head, Some((child, input)), state)?;
        let (expected, next) = wire::extension(
            child_relation().vk_digest(),
            &self.head,
            child.statement[0],
            link,
            state,
        );
        if [&step.statement, &matrix.statement] != [&expected[0], &expected[1]] {
            return Err("extension statement differs from its derivation".into());
        }
        let extension = Extension {
            step_proof: prove_one(engine, step, self.profile, privacy)?,
            matrix_proof: prove_one(engine, matrix, self.profile, privacy)?,
            link,
            state,
        };
        self.head = next;
        Ok(extension)
    }
}

#[cfg(test)]
mod tests;
