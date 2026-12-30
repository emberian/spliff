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
        };
        Ok([
            MAGIC.as_slice(),
            &[tag, count as u8, profile as u8],
            &digest,
        ]
        .concat())
    }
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
        2 | 3 => {
            let [step, matrix] = split::SplitKey::for_batch(n, profile).ok()?.into_keys();
            if tag == 2 {
                step
            } else {
                matrix
            }
        }
        _ => return None,
    };
    (&key.vk_digest == digest).then_some(key)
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
    if !b.starts_with(MAGIC) || a[8] != 2 || b[8] != 3 || a[9..11] != b[9..11] {
        return None;
    }
    let keys = split::SplitKey::for_batch(count, profile).ok()?.into_keys();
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
}
