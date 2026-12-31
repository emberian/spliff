//! Shared statement derivation for native and Wasm verification. All
//! keys and the ordered statement bytes come from the relying party.
//! Verification appends the table-count trailer fixed by the circuit key.
use super::key::framed_statement;
use spliff_verify::{TerminalProfile, VerifierKey};

pub type Digest = [u8; 32];

pub fn combine(left: Digest, right: Digest) -> Digest {
    *blake3::Hasher::new()
        .update(&left)
        .update(&right)
        .finalize()
        .as_bytes()
}

/// An authenticated cursor. Only genesis and successful extensions are
/// exposed to callers. The key identity prevents cross-program resumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub(super) step: Digest,
    pub(super) matrix: Digest,
    pub(super) state: Digest,
    pub(super) depth: u64,
    pub(super) program: Option<Digest>,
}

impl Head {
    pub const GENESIS: Self = Self {
        step: [0; 32],
        matrix: [0; 32],
        state: [0; 32],
        depth: 0,
        program: None,
    };

    pub fn step(&self) -> Digest {
        self.step
    }
    pub fn matrix(&self) -> Digest {
        self.matrix
    }
    pub fn state(&self) -> Digest {
        self.state
    }
    pub fn depth(&self) -> u64 {
        self.depth
    }

    pub(super) fn heights(&self) -> Option<Digest> {
        let mut pair = [0; 32];
        pair[..8].copy_from_slice(&self.depth.to_le_bytes());
        pair[8..16].copy_from_slice(&self.depth.checked_add(1)?.to_le_bytes());
        Some(pair)
    }
}

/// Statements of an ordered batch: `[child key, chain value]` each.
pub fn statements(child_key: Digest, tags: &[u8], links: &[Digest]) -> [Vec<u8>; 2] {
    statement_rows(child_key, tags.iter().map(std::slice::from_ref), links)
}

pub fn statement_rows<'a>(
    child_key: Digest,
    statements: impl Iterator<Item = &'a [u8]>,
    links: &[Digest],
) -> [Vec<u8>; 2] {
    let mut head = Head::GENESIS;
    for (statement, &d) in statements.zip(links) {
        head.step = combine(combine(head.step, *blake3::hash(statement).as_bytes()), d);
        head.matrix = combine(head.matrix, d);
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
    verify_rows(keys, profile, [step, matrix], proofs)
}

pub fn verify_rows(
    keys: [&VerifierKey; 2],
    profile: TerminalProfile,
    rows: [Vec<u8>; 2],
    proofs: [&[u8]; 2],
) -> bool {
    keys.into_iter()
        .zip(rows)
        .zip(proofs)
        .all(|((vk, row), proof)| {
            framed_statement(&vk.srel, &row)
                .is_some_and(|stmt| vk.verify_with_profile(&stmt, proof, profile))
        })
}

/// Both public rows end in the same non-wrapping (depth, depth+1)
/// pair. The application transition consumes the verified statement.
pub fn extension(
    child_key: Digest,
    previous: &Head,
    statement: &[u8],
    link: Digest,
    program: Digest,
) -> Option<([Vec<u8>; 2], Head)> {
    if (previous.depth == 0 && *previous != Head::GENESIS)
        || (previous.depth != 0 && previous.program != Some(program))
    {
        return None;
    }
    let heights = previous.heights()?;
    let msg = *blake3::hash(statement).as_bytes();
    let next = Head {
        step: combine(combine(previous.step, msg), link),
        matrix: combine(previous.matrix, link),
        state: combine(previous.state, msg),
        depth: previous.depth + 1,
        program: Some(program),
    };
    let step = [
        child_key,
        previous.step,
        next.step,
        previous.state,
        next.state,
        heights,
    ]
    .concat();
    let matrix = [child_key, previous.matrix, next.matrix, heights].concat();
    Some(([step, matrix], next))
}

pub fn verify_extension(
    keys: [&VerifierKey; 2],
    profile: TerminalProfile,
    child_key: Digest,
    previous: &Head,
    statement: &[u8],
    link: Digest,
    state: Digest,
    proofs: [&[u8]; 2],
) -> Option<Head> {
    let ([step, matrix], next) =
        extension(child_key, previous, statement, link, keys[0].vk_digest)?;
    (state == next.state && verify_rows(keys, profile, [step, matrix], proofs)).then_some(next)
}
