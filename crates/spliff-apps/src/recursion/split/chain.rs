//! Incremental verification of a sequence of direct receipts. Both
//! halves enforce genesis and the depth increment. The state accumulates
//! the statement digests, the two proof chains also bind each opening.
//! Replay from genesis checks two folded proofs per extension.
use super::*;

/// The two folded proofs, their common link and the derived state.
#[derive(Clone)]
pub struct Extension {
    pub step_proof: Vec<u8>,
    pub matrix_proof: Vec<u8>,
    /// Commitment to the private boundary between the two circuits.
    pub link: Digest,
    /// The application state after this extension.
    pub state: Digest,
}

// Bind depth in each half. With d=0, the nonnegative slack forces
// every previous bit to zero. For d>0 it permits the entire input.
// The exact integer increment has no outgoing carry.
fn depth_stage(g: &mut Graph, heights: Digest, prev: &[u32]) -> (Bits, Digest) {
    let id = g.stage("chain-depth", 1, |k| {
        let pair = k.input(256);
        let bits = k.input(prev.len());
        let mut increment = vec![(1, 1)];
        unsigned(&mut increment, &pair[..64], 1);
        unsigned(&mut increment, &pair[64..128], -1);
        k.zero(increment);
        k.equal(&pair[128..], &[0; 128]);
        let mut base: Form = pair[..64]
            .iter()
            .map(|&w| (w, prev.len() as i128))
            .collect();
        base.extend(bits.into_iter().map(|w| (w, -1)));
        k.nonnegative(base, 16);
    });
    let pair = g.data(&heights);
    g.call(id, pair.iter().chain(prev).copied());
    (pair, heights)
}

fn extend<S: AsRef<[u8]>>(
    setup: &DirectCircuit,
    head: &Head,
    private: Option<&Child<S>>,
) -> Result<([Witness; 2], Digest)> {
    let heights = head.heights().ok_or("chain depth overflow")?;
    let (p, statement) = setup.child(private)?;
    let mut g = Graph::new(true, SlotProduct::Ntt16);
    let mut s = Step::new(true, head.step);
    let (iv, out) = graph(&mut g, &p, statement, setup, head.matrix, Some(&mut s))?;
    let [before, after] = s.transition(head.state);
    let state = digest(&s.g, &after);
    let step_depth = depth_stage(&mut s.g, heights, &[s.iv.clone(), before.clone()].concat());
    let matrix_depth = depth_stage(&mut g, heights, &iv);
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
            extra: vec![(before, head.state), (after, state), step_depth],
        },
    )?;
    let matrix = matrix.lower(
        1,
        vk,
        Output::Extension {
            name: "splf60-chain-matrix",
            previous: head.matrix,
            extra: vec![matrix_depth],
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
    child_key: Digest,
}

impl ChainKey {
    pub fn new(profile: TerminalProfile) -> Result<Self> {
        Self::for_circuit(&DirectCircuit::product(profile)?)
    }

    pub fn for_circuit(setup: &DirectCircuit) -> Result<Self> {
        let ([step, matrix], _) = extend::<Vec<u8>>(setup, &Head::GENESIS, None)?;
        Ok(Self {
            step: VerifierKey::from_srel(step.srel),
            matrix: VerifierKey::from_srel(matrix.srel),
            profile: setup.profile,
            child_key: setup.vk.vk_digest,
        })
    }

    pub(in super::super) fn into_keys(self) -> [VerifierKey; 2] {
        [self.step, self.matrix]
    }

    /// Single-byte tag convenience for the product fixture.
    pub fn verify_extension(
        &self,
        previous: &Head,
        tag: u8,
        extension: &Extension,
    ) -> Option<Head> {
        self.verify_statement(previous, &[tag], extension)
    }

    pub fn verify_statement(
        &self,
        previous: &Head,
        statement: &[u8],
        extension: &Extension,
    ) -> Option<Head> {
        wire::verify_extension(
            [&self.step, &self.matrix],
            self.profile,
            self.child_key,
            previous,
            statement,
            extension.link,
            extension.state,
            [&extension.step_proof, &extension.matrix_proof],
        )
    }

    pub fn verify_statements<S: AsRef<[u8]>>(
        &self,
        statements: &[S],
        extensions: &[Extension],
    ) -> Option<Head> {
        if statements.len() != extensions.len() {
            return None;
        }
        statements
            .iter()
            .zip(extensions)
            .try_fold(Head::GENESIS, |head, (statement, e)| {
                self.verify_statement(&head, statement.as_ref(), e)
            })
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

/// The prover retains the circuit parameters and the current cursor.
pub struct Chain {
    setup: DirectCircuit,
    head: Head,
}

impl Chain {
    pub fn new(profile: TerminalProfile) -> Result<Self> {
        Self::resume(profile, Head::GENESIS)
    }

    pub fn resume(profile: TerminalProfile, head: Head) -> Result<Self> {
        Self::with_circuit(DirectCircuit::product(profile)?, head)
    }

    pub fn with_circuit(setup: DirectCircuit, head: Head) -> Result<Self> {
        if head != Head::GENESIS
            && (head.depth == 0
                || head.program != Some(ChainKey::for_circuit(&setup)?.step.vk_digest))
        {
            return Err("invalid head for this circuit".into());
        }
        Ok(Self { setup, head })
    }

    pub fn head(&self) -> &Head {
        &self.head
    }

    pub fn advance<S: AsRef<[u8]>>(
        &mut self,
        engine: &dyn FusedTableEngine,
        child: &Child<S>,
    ) -> Result<Extension> {
        self.advance_with_privacy(engine, child, PrivacyMode::default())
    }

    pub fn advance_with_privacy<S: AsRef<[u8]>>(
        &mut self,
        engine: &dyn FusedTableEngine,
        child: &Child<S>,
        privacy: PrivacyMode,
    ) -> Result<Extension> {
        let ([step, matrix], link) = extend(&self.setup, &self.head, Some(child))?;
        let (expected, next) = wire::extension(
            self.setup.vk.vk_digest,
            &self.head,
            child.statement.as_ref(),
            link,
            step.srel.vk_digest(),
        )
        .ok_or("invalid chain predecessor")?;
        if !step.statement.starts_with(&expected[0]) || !matrix.statement.starts_with(&expected[1])
        {
            return Err("extension statement differs from its derivation".into());
        }
        let extension = Extension {
            step_proof: prove_one(engine, step, self.setup.profile, privacy)?,
            matrix_proof: prove_one(engine, matrix, self.setup.profile, privacy)?,
            link,
            state: next.state,
        };
        self.head = next;
        Ok(extension)
    }
}

#[cfg(test)]
mod tests;
