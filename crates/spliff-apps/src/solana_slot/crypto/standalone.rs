//! Signature-only relations. They have no bank, ledger or execution inputs.
use super::*;
use ed25519_dalek::{Signer, SigningKey, VerifyingKey};
use spliff_core::HotwireLinkSpec;
use zeroize::Zeroizing;

fn standalone(name: &str, context: &[u8]) -> Witness {
    let mut w = Witness::new(name, context);
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: vec![],
    });
    w
}

pub(crate) fn generate_ed25519(n: usize) -> Result<Zeroizing<Vec<u8>>> {
    if !(1..=1024).contains(&n) {
        return Err("expected 1..=1024 Ed25519 signatures".into());
    }
    let key = SigningKey::from_bytes(&[0x42; 32]);
    let mut data = Zeroizing::new(vec![0; n * 128]);
    for (i, record) in data.chunks_exact_mut(128).enumerate() {
        record[..32].copy_from_slice(key.verifying_key().as_bytes());
        record[32..40].copy_from_slice(&(i as u64).to_le_bytes());
        let sig = key.sign(&record[32..64]);
        record[64..].copy_from_slice(&sig.to_bytes());
    }
    Ok(data)
}

// A single public key specializes both the SHA-512 block and the joint
// Straus ROM. Reject mixed keys before compiling any rows.
fn edwards(data: &[u8], mode: Signatures, message_len: usize) -> Result<Witness> {
    let stride = if mode == Signatures::Private { 128 } else { 64 };
    if !data.len().is_multiple_of(stride) || !(1..=1024).contains(&(data.len() / stride)) {
        return Err("invalid Ed25519 batch length".into());
    }
    let key: Digest = data[..32].try_into()?;
    let records = data.chunks_exact(stride);
    if records.clone().any(|r| r[..32] != key) {
        return Err("the Ed25519 batch needs one common public key".into());
    }
    if VerifyingKey::from_bytes(&key)
        .map_err(|_| "invalid Ed25519 key")?
        .is_weak()
    {
        return Err("small-order Ed25519 key".into());
    }
    let mut w = standalone("ed25519", &key);
    let mut c = Circuit::new(&w);
    c.signatures = mode;
    ed::records(
        &c,
        key,
        records.map(|r| {
            let sig = if mode == Signatures::Private {
                r[64..].try_into().unwrap()
            } else {
                &[0; 64]
            };
            (sig, r[32..64].try_into().unwrap())
        }),
        message_len,
    )?;
    c.finish(&mut w)?;
    Ok(w)
}

/// Prove strict Ed25519 signatures over 32-byte messages. Each record is
/// public key (32), message (32), signature (64). The key must be common.
pub fn ed25519_batch(records: &[u8]) -> Result<Witness> {
    edwards(records, Signatures::Private, 32)
}

/// Compile from concatenated public key and message pairs, without signatures.
pub fn ed25519_relation(public: &[u8]) -> Result<(SrelBundle, Vec<u8>)> {
    let w = edwards(public, Signatures::Relation, 32)?;
    Ok((w.srel, w.statement))
}

// FastFinal for slot 482658242 from its successor. Epoch 1117, 426 signers.
pub(crate) const CERTIFICATE: &[u8; 220] =
    include_bytes!("../../../fixtures/pq/fast-final-482658242.kat");

fn certificate(data: &[u8], mode: Signatures) -> Result<Witness> {
    let len = if mode == Signatures::Private {
        220
    } else {
        124
    };
    if data.len() != len || data[80] >= 16 {
        return Err("invalid certificate length or bitmap padding".into());
    }
    let cert = Cert {
        agent: 0,
        bits: 644,
        selected: std::array::from_fn(|i| data[i / 8] >> (i % 8) & 1 != 0),
        target: u64::from_le_bytes(data[82..90].try_into()?),
        id: data[90..122].try_into()?,
        sig: if mode == Signatures::Private {
            data[124..].try_into()?
        } else {
            [0; 96]
        },
    };
    let msg = cert.message();
    if msg != data[81..124] {
        return Err("invalid FastFinal message domain".into());
    }
    let voters = registry();
    let (mut total, mut signed) = (0u128, 0u128);
    for (&(stake, _), voted) in voters.iter().zip(cert.selected) {
        total += u128::from(stake);
        signed += u128::from(stake) * u128::from(voted);
    }
    if 5 * signed < 4 * total {
        return Err("insufficient FastFinal stake".into());
    }
    let mut w = standalone("bls12-381-quorum", blake3::hash(REGISTRY).as_bytes());
    quorum(&mut w, &cert.selected, &voters)?;
    let mut sha = vec![];
    let xmd = sha::Xmd::new(&mut sha, &msg);
    hashes::compressions(&mut w, Hash::Sha256, sha)?;
    let mut c = Circuit::new(&w);
    c.registry_rom = true;
    c.signatures = mode;
    bls::prove(&c, &cert, &msg, &voters, 0, &xmd, 1)?;
    c.finish(&mut w)?;
    Ok(w)
}

/// Verify one min-pk POP aggregate for the fixed 644-key epoch registry.
/// Supply a little-endian rank bitmap (81), FastFinal vote (43), and
/// compressed G2 signature (96). Registry enrollment assumes proof of possession.
pub fn bls12_381_quorum(record: &[u8]) -> Result<Witness> {
    certificate(record, Signatures::Private)
}

/// Compile from the 81-byte rank bitmap and 43-byte vote alone.
pub fn bls12_381_quorum_relation(public: &[u8]) -> Result<(SrelBundle, Vec<u8>)> {
    let w = certificate(public, Signatures::Relation)?;
    Ok((w.srel, w.statement))
}

#[test]
fn rfc8032_empty_message() -> Result<()> {
    // RFC 8032, section 7.1, TEST 1.
    let mut data = [0u8; 128];
    let bytes = concat!(
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155",
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    );
    for (index, dst) in (0..32).chain(64..128).enumerate() {
        data[dst] = u8::from_str_radix(&bytes[2 * index..][..2], 16)?;
    }
    let w = edwards(&data, Signatures::Private, 0)?;
    let public = edwards(&data[..64], Signatures::Relation, 0)?;
    assert!(public.srel == w.srel);
    assert_eq!(public.statement, w.statement);
    let id = w
        .srel
        .tables
        .iter()
        .position(|t| t.name == "ed25519_message")
        .unwrap();
    let row = crate::tests::check_row(&w, id, 0);
    use sha2::{Digest as _, Sha512};
    let digest = Sha512::new()
        .chain_update(&data[64..96])
        .chain_update(&data[..32])
        .finalize();
    for i in 0..512 {
        assert_eq!(
            row[sha::DIGEST as usize + i],
            digest[i / 8] >> (i % 8) & 1 != 0
        );
    }
    data[96] ^= 1;
    assert!(edwards(&data, Signatures::Private, 0).is_err());
    Ok(())
}
