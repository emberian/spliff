//! Shared statement derivation for native and Wasm verification. All
//! keys and the ordered statement bytes come from the relying party.
//! Every statement here is exactly the public row of its relation.
use spliff_verify::{TerminalProfile, VerifierKey};

pub type Digest = [u8; 32];

pub fn combine(left: Digest, right: Digest) -> Digest {
    *blake3::Hasher::new()
        .update(&left)
        .update(&right)
        .finalize()
        .as_bytes()
}

/// What a verifier holds between two extensions of a chain: the digest
/// chains of the two circuits and the application state.
///
/// The position is not a field and is not hashed into the chain values.
/// Both chains start at 32 zero bytes and each link is a BLAKE3 hash of
/// its predecessor, so two histories of different lengths with one head
/// would contain a collision or a preimage of zero. A counter would
/// repeat what the chain value already fixes, and a counter kept beside
/// the head would be a value that no proof constrains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub step: Digest,
    pub matrix: Digest,
    pub state: Digest,
}

impl Head {
    /// The head of the empty chain.
    pub const GENESIS: Self = Self {
        step: [0; 32],
        matrix: [0; 32],
        state: [0; 32],
    };

    /// Both chain values after one more child with this tag and link.
    fn advance(&self, tag: u8, link: Digest, state: Digest) -> Self {
        Self {
            step: combine(combine(self.step, *blake3::hash(&[tag]).as_bytes()), link),
            matrix: combine(self.matrix, link),
            state,
        }
    }
}

/// Statements of an ordered batch: `[child key, chain value]` each.
pub fn statements(child_key: Digest, tags: &[u8], links: &[Digest]) -> [Vec<u8>; 2] {
    let mut head = Head::GENESIS;
    for (&tag, &d) in tags.iter().zip(links) {
        head = head.advance(tag, d, head.state);
    }
    [head.step, head.matrix].map(|d| [child_key, d].concat())
}

pub fn verify_split(
    keys: [&VerifierKey; 2],
    profile: TerminalProfile,
    child_key: Digest,
    tags: &[u8],
    links: &[Digest],
    proofs: [&[u8]; 2],
) -> bool {
    if tags.is_empty() || tags.len() != links.len() {
        return false;
    }
    let [step, matrix] = statements(child_key, tags, links);
    keys[0].verify_with_profile(&step, proofs[0], profile)
        && keys[1].verify_with_profile(&matrix, proofs[1], profile)
}

/// Statements of the two proofs of one extension and the head they lead
/// to. The step proof publishes `[child key, previous, next, state
/// before, state after]` and the matrix proof `[child key, previous,
/// next]` of its own chain.
pub fn extension(
    child_key: Digest,
    previous: &Head,
    tag: u8,
    link: Digest,
    state: Digest,
) -> ([Vec<u8>; 2], Head) {
    let next = previous.advance(tag, link, state);
    let step = [child_key, previous.step, next.step, previous.state, state].concat();
    let matrix = [child_key, previous.matrix, next.matrix].concat();
    ([step, matrix], next)
}

/// Check one extension against the head it claims to extend. Acceptance
/// says that the returned head follows from `previous`. It says nothing
/// about how `previous` was reached.
pub fn verify_extension(
    keys: [&VerifierKey; 2],
    profile: TerminalProfile,
    child_key: Digest,
    previous: &Head,
    tag: u8,
    link: Digest,
    state: Digest,
    proofs: [&[u8]; 2],
) -> Option<Head> {
    let ([step, matrix], next) = extension(child_key, previous, tag, link, state);
    (keys[0].verify_with_profile(&step, proofs[0], profile)
        && keys[1].verify_with_profile(&matrix, proofs[1], profile))
    .then_some(next)
}
