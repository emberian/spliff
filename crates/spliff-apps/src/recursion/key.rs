//! Generated keys for the fixed product verifier. The file records the
//! complete choice of generator inputs and the expected canonical SREL
//! digest. Neither child data nor a proof is an input to expansion.
//! The digest also rejects a different generator with the same tag.
use super::*;

const MAGIC: &[u8; 8] = b"SRPG\x01\0\0\0";

#[derive(Clone, Copy)]
pub enum Program {
    Direct(SlotProduct),
    Step,
    Matrix,
    /// The two relations of one chain extension. Their count is one.
    ChainStep,
    ChainMatrix,
}

impl Program {
    pub fn encode(
        self,
        count: usize,
        profile: TerminalProfile,
        digest: [u8; 32],
    ) -> Result<Vec<u8>> {
        dimensions(count, profile)?;
        let tag = match self {
            Self::Direct(SlotProduct::Ntt16) => 0,
            Self::Direct(SlotProduct::Schoolbook) => 1,
            Self::Step => 2,
            Self::Matrix => 3,
            Self::ChainStep => 4,
            Self::ChainMatrix => 5,
        };
        if tag >= 4 && count != 1 {
            return Err("a chain extension has one child".into());
        }
        Ok([
            MAGIC.as_slice(),
            &[tag, count as u8, profile as u8],
            &digest,
        ]
        .concat())
    }
}

/// Complete an expected public row using the row counts fixed by the
/// generator's final zero-wire pins. No proof metadata is consulted.
pub fn framed_statement(s: &SrelBundle, row: &[u8]) -> Option<Vec<u8>> {
    let n = s.tables.len();
    if s.tables.last()?.public_ties as usize != row.len().checked_mul(8)? {
        return None;
    }
    let bindings = &s.hotwire.as_ref()?.bindings;
    let mut stmt = row.to_vec();
    stmt.extend(Witness::new(&s.name, &[]).statement);
    for (i, link) in bindings[bindings.len().checked_sub(n)?..]
        .iter()
        .enumerate()
    {
        let WireLink::Pin(Port(t, last, 0), 1, 0) = *link else {
            return None;
        };
        if usize::from(t) != i {
            return None;
        }
        stmt.extend_from_slice(&(u64::from(last) + 1).to_le_bytes());
    }
    Some(stmt)
}

/// Accept a generated product key or an ordinary expanded relation.
/// Always derive the identity from the expanded tables and bindings.
pub fn decode(bytes: &[u8]) -> Option<VerifierKey> {
    let Some(rest) = bytes.strip_prefix(MAGIC) else {
        return SrelBundle::decode(bytes).map(VerifierKey::from_srel);
    };
    let (&[tag, count, profile], digest) = rest.split_first_chunk::<3>()?;
    let digest: &[u8; 32] = digest.try_into().ok()?;
    let profile = TerminalProfile::from_tag(profile)?;
    let n = usize::from(count);
    dimensions(n, profile).ok()?;
    let key = match tag {
        0 | 1 => {
            let product = if tag == 0 {
                SlotProduct::Ntt16
            } else {
                SlotProduct::Schoolbook
            };
            VerifierKey::from_srel(relation(n, profile, product).ok()?)
        }
        2..=5 => {
            let [step, matrix] = split_keys(tag, n, profile)?;
            if tag % 2 == 0 {
                step
            } else {
                matrix
            }
        }
        _ => return None,
    };
    (&key.vk_digest == digest).then_some(key)
}

// Both keys of a batch (tags 2, 3) or of a chain extension (tags 4, 5).
fn split_keys(tag: u8, count: usize, profile: TerminalProfile) -> Option<[VerifierKey; 2]> {
    match tag {
        2 | 3 => Some(split::SplitKey::for_batch(count, profile).ok()?.into_keys()),
        4 | 5 if count == 1 => Some(split::ChainKey::new(profile).ok()?.into_keys()),
        _ => None,
    }
}

/// Load either the direct key or the ordered pair of generated keys.
/// Generate both split components together and check both identities.
pub fn decode_receipt_keys(bytes: &[u8]) -> Option<Vec<VerifierKey>> {
    if bytes.len() != 86 || !bytes.starts_with(MAGIC) {
        return Some(vec![decode(bytes)?]);
    }
    let (a, b) = bytes.split_at(43);
    let profile = TerminalProfile::from_tag(a[10])?;
    let count = usize::from(a[9]);
    if !b.starts_with(MAGIC) || a[8] % 2 != 0 || b[8] != a[8] + 1 || a[9..11] != b[9..11] {
        return None;
    }
    let keys = split_keys(a[8], count, profile)?;
    if keys[0].vk_digest != a[11..] || keys[1].vk_digest != b[11..] {
        return None;
    }
    Some(Vec::from(keys))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_key_rejects_wrong_digest_and_shape() -> Result<()> {
        let _guard = super::super::tests::lock();
        let profile = TerminalProfile::CompactZk;
        let mut encoded = Program::Direct(SlotProduct::Ntt16).encode(1, profile, [0; 32])?;
        assert!(decode(&encoded).is_none());
        assert!(decode(&encoded[..42]).is_none());
        encoded.push(0);
        assert!(decode(&encoded).is_none());
        encoded.pop();
        for index in [8, 9, 10] {
            let old = std::mem::replace(&mut encoded[index], 255);
            assert!(decode(&encoded).is_none());
            encoded[index] = old;
        }
        Ok(())
    }

    #[test]
    fn chain_keys_are_generated_for_one_child() -> Result<()> {
        let _guard = super::super::tests::lock();
        let profile = TerminalProfile::CompactZk;
        let [step, matrix] = split::ChainKey::new(profile)?.into_keys();
        let a = Program::ChainStep.encode(1, profile, step.vk_digest)?;
        let b = Program::ChainMatrix.encode(1, profile, matrix.vk_digest)?;
        assert!(Program::ChainStep
            .encode(2, profile, step.vk_digest)
            .is_err());
        assert_eq!(decode(&a).map(|k| k.vk_digest), Some(step.vk_digest));
        let keys = decode_receipt_keys(&[a.as_slice(), &b].concat()).unwrap();
        assert_eq!(
            keys.iter().map(|k| k.vk_digest).collect::<Vec<_>>(),
            [step.vk_digest, matrix.vk_digest]
        );
        assert!(decode_receipt_keys(&[b.as_slice(), &a].concat()).is_none());
        // A batch program with the digest of a chain relation, and a count of two.
        for (index, value) in [(8, 2), (9, 2)] {
            let mut bad = a.clone();
            bad[index] = value;
            assert!(decode(&bad).is_none());
        }
        Ok(())
    }
}
