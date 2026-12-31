use super::*;
use crate::{
    hashes::{self, sha_chain, Block, Hash, IV},
    solana_slot::crypto::sha_byte,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use p256::{
    ecdsa::{
        signature::hazmat::{PrehashSigner, PrehashVerifier},
        Signature, SigningKey, VerifyingKey,
    },
    elliptic_curve::ops::Reduce,
    ProjectivePoint, Scalar, U256,
};

const DOMAIN: &[u8] = b"SPLIFF/WebAuthn/v1";
const PREFIX: &[u8] = br#"{"type":"webauthn.get","challenge":""#;

/// The verifier selects the exact clientDataJSON template and RP ID.
/// This profile requires a same-origin assertion with UP and UV and no
/// extension data. It does not implement registration or counter storage.
#[derive(Clone, Copy)]
pub struct RelyingParty<'a> {
    pub id: &'a str,
    pub origin: &'a str,
}

#[derive(Clone, Copy)]
pub struct Wallet {
    pub challenge: [u8; 32],
    pub commitment: [u8; 32],
}

/// Private opening and authenticator assertion for one public wallet claim.
#[derive(Clone, zeroize::ZeroizeOnDrop)]
pub struct Passkey {
    pub public_key: [u8; 64],
    pub salt: [u8; 32],
    pub authenticator_data: [u8; 37],
    pub signature: [u8; 64],
}

pub fn commitment(key: &[u8; 64], salt: &[u8; 32]) -> [u8; 32] {
    Sha256::new()
        .chain_update(DOMAIN)
        .chain_update(key)
        .chain_update(salt)
        .finalize()
        .into()
}

impl RelyingParty<'_> {
    fn suffix(&self) -> Result<Vec<u8>> {
        if self.id.is_empty() || !self.origin.starts_with("https://") {
            return Err("missing RP ID or HTTPS origin".into());
        }
        Ok(format!(
            r#"","origin":{},"crossOrigin":false}}"#,
            serde_json::to_string(self.origin)?
        )
        .into_bytes())
    }

    pub fn client_data_json(&self, challenge: &[u8; 32]) -> Result<Vec<u8>> {
        Ok([
            PREFIX,
            URL_SAFE_NO_PAD.encode(challenge).as_bytes(),
            &self.suffix()?,
        ]
        .concat())
    }

    /// Build a verifier key input from the trusted policy and public rows only.
    pub fn statement(&self, public: &[Wallet]) -> Result<(SrelBundle, Vec<u8>)> {
        let w = self.build(public, None)?;
        Ok((w.srel, w.statement))
    }

    pub fn passkeys(&self, public: &[Wallet], private: &[Passkey]) -> Result<Witness> {
        if private.len() != public.len() {
            return Err("one passkey assertion required per wallet".into());
        }
        self.build(public, Some(private))
    }

    fn build(&self, public: &[Wallet], private: Option<&[Passkey]>) -> Result<Witness> {
        let mut w = witness("ecdsa/p256-passkey", public.len())?;
        let suffix = self.suffix()?;
        let rp_hash = Sha256::digest(self.id.as_bytes());
        let mut blocks = Vec::new();
        let mut traces = Vec::with_capacity(public.len());
        let blank = Passkey {
            public_key: [0; 64],
            salt: [0; 32],
            authenticator_data: [0; 37],
            signature: [0; 64],
        };
        for (i, wallet) in public.iter().enumerate() {
            let data = private.map_or(&blank, |p| &p[i]);
            let encoded = URL_SAFE_NO_PAD.encode(wallet.challenge);
            let client = HashTrace::new(&mut blocks, &[PREFIX, encoded.as_bytes(), &suffix]);
            let signed = HashTrace::new(&mut blocks, &[&data.authenticator_data, &client.digest]);
            let com = HashTrace::new(&mut blocks, &[DOMAIN, &data.public_key, &data.salt]);
            let nonce = if private.is_some() {
                let flags = data.authenticator_data[32];
                if data.authenticator_data[..32] != rp_hash[..] || !matches!(flags, 5 | 13 | 29) {
                    return Err("wrong RP hash or invalid authenticator flags".into());
                }
                if wallet.commitment != com.digest {
                    return Err("passkey commitment mismatch".into());
                }
                data.nonce(&signed.digest)?
            } else {
                [0; 64]
            };
            traces.push((client, signed, com, nonce, encoded));
        }
        hashes::compressions(&mut w, Hash::Sha256, blocks)?;
        let c = if private.is_some() {
            Circuit::new(&w)
        } else {
            Circuit::relation(&w)
        };
        let curve = curve::Curve::new(&c, true);
        for (i, (client, signed, com, nonce, encoded)) in traces.into_iter().enumerate() {
            let wallet = public[i];
            let data = private.map_or(&blank, |p| &p[i]);
            let mut bytes = [0; 108];
            bytes[..32].copy_from_slice(&wallet.challenge);
            bytes[32..64].copy_from_slice(&wallet.commitment);
            bytes[64..107].copy_from_slice(encoded.as_bytes());
            bytes[107] = data.authenticator_data[32];
            let row = c.row("webauthn", wallet_table, &bytes);
            let q = curve.point(&data.public_key);
            let r = curve.point(&nonce);
            let sig = scalars(&curve.scalar, &data.signature, false);
            let (rx, reduced) = curve.reduce(&r.x.val());
            c.copy(r.x.port, rx, 256);
            reduced.eq(sig[0]);
            let (digest, z) = curve.reduce(&Nat::from_bytes_be(&signed.digest));
            for hash in [&client, &signed, &com] {
                hash.bind(&c);
            }
            client.pin(&c, 0, PREFIX);
            client.pin(&c, PREFIX.len() + 43, &suffix);
            for j in 0..43 {
                c.copy(at(row, 512 + 8 * j), client.byte(PREFIX.len() + j), 8);
            }
            signed.pin(&c, 0, &rp_hash);
            c.copy(at(row, 856), signed.byte(32), 8);
            com.pin(&c, 0, DOMAIN);
            for j in 0..32 {
                c.copy(client.output(j), signed.byte(37 + j), 8);
                c.copy(signed.output(j), at(digest, 8 * (31 - j)), 8);
                c.copy(at(q.x.port, 8 * (31 - j)), com.byte(DOMAIN.len() + j), 8);
                c.copy(
                    at(q.y.port, 8 * (31 - j)),
                    com.byte(DOMAIN.len() + 32 + j),
                    8,
                );
                c.copy(com.output(j), at(row, 256 + 8 * j), 8);
            }
            // Only the counter and salt remain free in the three hash inputs.
            curve.verify(q, r, sig, z);
        }
        c.finish(&mut w)?;
        Ok(w)
    }
}

impl Passkey {
    fn nonce(&self, digest: &[u8; 32]) -> Result<[u8; 64]> {
        let mut sec1 = [4; 65];
        sec1[1..].copy_from_slice(&self.public_key);
        let key = VerifyingKey::from_sec1_bytes(&sec1).map_err(|_| "invalid P-256 key")?;
        let sig = Signature::from_slice(&self.signature).map_err(|_| "invalid P-256 scalars")?;
        if sig.normalize_s().is_some() {
            return Err("high-s passkey signature".into());
        }
        key.verify_prehash(digest, &sig)
            .map_err(|_| "bad passkey signature")?;
        let (r, s) = sig.split_scalars();
        let z = <Scalar as Reduce<U256>>::reduce_bytes(&(*digest).into());
        let point = (ProjectivePoint::GENERATOR * z + ProjectivePoint::from(*key.as_affine()) * *r)
            * s.invert().unwrap();
        Ok(point.to_encoded_point(false).as_bytes()[1..].try_into()?)
    }
}

// One byte of flags follows the 43 bytes of unpadded base64url. Each ASCII
// output is the six-bit index plus an offset selected by four comparisons.
fn wallet_table() -> TableSpec {
    let mut t = public_table("", 512, 352);
    let flags = 2 + 856;
    for i in [0, 1, 2, 5, 6, 7] {
        linear(&mut t, [(flags + i, 1), ((5 >> i) & 1, -1)]);
    }
    // BS implies BE.
    t.constraints.push(SparseRow::product(
        vec![(flags + 4, 1)],
        flags + 3,
        flags + 4,
    ));
    let mut dag = SsaDag::new();
    let mut roots = Vec::new();
    let source = |bit: u32| if bit < 256 { 2 + (bit ^ 7) } else { 0 };
    for i in 0..43 {
        let value = dag.external_word(std::array::from_fn::<_, 6, _>(|j| {
            source(i * 6 + 5 - j as u32)
        }));
        for threshold in [26, 52, 62, 63] {
            let (_, borrow) = dag.sub_with_borrow(value, SsaDag::constant(threshold));
            roots.push(dag.not(borrow));
        }
    }
    let wires = dag.lower_into(&mut t, &roots);
    for (i, ge) in wires.chunks_exact(4).enumerate() {
        let i = i as u32;
        let mut terms = vec![
            (1, 65, 0),
            (ge[0], 6, 0),
            (ge[1], -75, 0),
            (ge[2], -13, 0),
            (ge[3], 49, 0),
        ];
        terms.extend((0..6).map(|j| (source(6 * i + 5 - j), 1, j as u8)));
        terms.extend((0..8).map(|j| (514 + 8 * i + j, -1, j as u8)));
        t.constraints.push(SparseRow::weighted(terms));
    }
    t
}

// The private compression table is first. Pin every IV, length and padding
// byte, and bind the entire chaining state between consecutive blocks.
struct HashTrace {
    start: usize,
    end: usize,
    len: usize,
    digest: [u8; 32],
}
impl HashTrace {
    fn new(blocks: &mut Vec<Block>, parts: &[&[u8]]) -> Self {
        let start = blocks.len();
        let digest = sha_chain(blocks, IV, 0, parts);
        Self {
            start,
            end: blocks.len(),
            len: parts.iter().map(|p| p.len()).sum(),
            digest,
        }
    }
    fn byte(&self, i: usize) -> Port {
        sha_byte(0, self.start, 514, i)
    }
    fn output(&self, i: usize) -> Port {
        sha_byte(0, self.end - 1, 2, i)
    }
    fn pin(&self, c: &Circuit, start: usize, data: &[u8]) {
        for (i, &x) in data.iter().enumerate() {
            c.pin(self.byte(start + i), &[x]);
        }
    }
    fn bind(&self, c: &Circuit) {
        c.pin(
            Port(0, self.start as u32, 258),
            IV.map(u32::to_le_bytes).as_flattened(),
        );
        for i in self.start + 1..self.end {
            c.copy(Port(0, i as u32 - 1, 2), Port(0, i as u32, 258), 256);
        }
        let mut tail = vec![0; 64 * (self.end - self.start) - self.len];
        tail[0] = 0x80;
        let end = tail.len();
        tail[end - 8..].copy_from_slice(&(8 * self.len as u64).to_be_bytes());
        self.pin(c, self.len, &tail);
    }
}

pub(super) const DEMO: RelyingParty<'static> = RelyingParty {
    id: "wallet.example",
    origin: "https://wallet.example",
};

pub(super) fn demo_row(i: usize) -> Result<(Wallet, Passkey)> {
    let derive = |label: &[u8]| -> [u8; 32] {
        Sha256::new()
            .chain_update(label)
            .chain_update((i as u64).to_be_bytes())
            .finalize()
            .into()
    };
    let key = SigningKey::from_bytes(&derive(b"spliff/demo/p256").into())
        .map_err(|_| "invalid demo key")?;
    let public_key = key.verifying_key().to_encoded_point(false).as_bytes()[1..].try_into()?;
    let salt = derive(b"spliff/demo/salt");
    let challenge = derive(b"spliff/demo/tx");
    let mut authenticator_data = [0; 37];
    authenticator_data[..32].copy_from_slice(&Sha256::digest(DEMO.id));
    authenticator_data[32] = 5;
    authenticator_data[36] = 1;
    let digest = Sha256::new()
        .chain_update(authenticator_data)
        .chain_update(Sha256::digest(DEMO.client_data_json(&challenge)?))
        .finalize();
    let sig: Signature = key
        .sign_prehash(&digest)
        .map_err(|_| "passkey signing failed")?;
    let signature = sig.normalize_s().unwrap_or(sig).to_bytes().into();
    Ok((
        Wallet {
            challenge,
            commitment: commitment(&public_key, &salt),
        },
        Passkey {
            public_key,
            salt,
            authenticator_data,
            signature,
        },
    ))
}

pub(super) fn demo(count: usize) -> Result<Witness> {
    let mut public = Vec::new();
    let mut private = Vec::new();
    public.try_reserve_exact(count)?;
    private.try_reserve_exact(count)?;
    for i in 0..count {
        let (wallet, assertion) = demo_row(i)?;
        public.push(wallet);
        private.push(assertion);
    }
    DEMO.passkeys(&public, &private)
}
