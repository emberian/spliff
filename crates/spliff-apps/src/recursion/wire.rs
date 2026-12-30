//! Shared statement derivation for native and Wasm verification. All
//! keys and the ordered statement bytes come from the relying party.
use spliff_verify::{TerminalProfile, VerifierKey};

pub type Digest = [u8; 32];

pub fn combine(left: Digest, right: Digest) -> Digest {
    *blake3::Hasher::new()
        .update(&left)
        .update(&right)
        .finalize()
        .as_bytes()
}

pub fn statements(
    child_key: Digest,
    tags: &[u8],
    links: &[Digest],
    history: Option<[Digest; 2]>,
) -> [Vec<u8>; 2] {
    let mut step = [0; 32];
    let mut matrix = [0; 32];
    for (&tag, &d) in tags.iter().zip(links) {
        step = combine(combine(step, *blake3::hash(&[tag]).as_bytes()), d);
        matrix = combine(matrix, d);
    }
    [step, matrix].map(|d| {
        let mut s = [child_key, d].concat();
        bind(&mut s, history);
        s
    })
}

pub fn bind(stmt: &mut Vec<u8>, history: Option<[Digest; 2]>) {
    if let Some([previous, reset]) = history {
        stmt.extend(b"SPLIFF-PREFIX\x01");
        stmt.extend(previous);
        stmt.extend(reset);
    }
}

pub fn verify_split(
    keys: [&VerifierKey; 2],
    profile: TerminalProfile,
    child_key: Digest,
    tags: &[u8],
    links: &[Digest],
    history: Option<[Digest; 2]>,
    proofs: [&[u8]; 2],
) -> bool {
    if tags.is_empty() || tags.len() != links.len() {
        return false;
    }
    let [step, matrix] = statements(child_key, tags, links, history);
    keys[0].verify_with_profile(&step, proofs[0], profile)
        && keys[1].verify_with_profile(&matrix, proofs[1], profile)
}
